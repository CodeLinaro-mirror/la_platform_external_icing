// Copyright (C) 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "icing/store/deletion-store.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "icing/text_classifier/lib3/utils/hash/farmhash.h"
#include "icing/absl_ports/annotate.h"
#include "icing/absl_ports/canonical_errors.h"
#include "icing/absl_ports/str_cat.h"
#include "icing/file/file-backed-proto.h"
#include "icing/file/file-backed-vector.h"
#include "icing/file/filesystem.h"
#include "icing/file/memory-mapped-file.h"
#include "icing/file/portable-file-backed-proto-log.h"
#include "icing/proto/deletion.pb.h"
#include "icing/store/deletion-index-entry.h"
#include "icing/store/deletion-log-creator.h"
#include "icing/store/document-change.h"
#include "icing/util/data-loss.h"
#include "icing/util/logging.h"
#include "icing/util/status-macros.h"

namespace icing {
namespace lib {

namespace {

constexpr char kDeletionIndexFilename[] = "deletion_index";

constexpr char kDeletionStoreInfoFilename[] = "deletion_store_info";

constexpr int64_t kMillisPerMinute = 60 * 1000;

std::string MakeDeletionIndexFilename(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kDeletionIndexFilename);
}

std::string MakeDeletionStoreInfoFilename(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kDeletionStoreInfoFilename);
}

std::string MakeOptimizeTempDirectoryName(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "_optimize_tmp");
}

// SwapFiles uses this intermediate directory, and may leave it behind if it
// fails.
std::string MakeSwapTempDirectoryName(const std::string& temp_dir) {
  return absl_ports::StrCat(temp_dir, ".tmp");
}

DeletionIndexEntry CreateDeletionIndexEntry(const DeletionEvent& deletion_event,
                                            int64_t offset) {
  return DeletionIndexEntry(
      offset,
      static_cast<int32_t>(deletion_event.deletion_timestamp_ms() /
                           kMillisPerMinute),
      static_cast<int32_t>(deletion_event.last_update_timestamp_ms() /
                           kMillisPerMinute),
      tc3farmhash::Fingerprint32(deletion_event.schema()));
}

}  // namespace

std::string DeletionStore::GetDeletionIndexFilename() {
  return kDeletionIndexFilename;
}

std::string DeletionStore::GetDeletionStoreInfoFilename() {
  return kDeletionStoreInfoFilename;
}

libtextclassifier3::Status DeletionStore::Discard(const Filesystem& filesystem,
                                                  const std::string& base_dir) {
  std::string temp_dir = MakeOptimizeTempDirectoryName(base_dir);
  std::string swap_temp_dir = MakeSwapTempDirectoryName(temp_dir);
  for (const std::string& dir : {base_dir, temp_dir, swap_temp_dir}) {
    if (filesystem.DirectoryExists(dir.c_str()) &&
        !filesystem.DeleteDirectoryRecursively(dir.c_str())) {
      return absl_ports::InternalError(
          absl_ports::StrCat("Failed to delete directory: ", dir));
    }
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::StatusOr<DeletionStore::CreateResult> DeletionStore::Create(
    const Filesystem* filesystem, const std::string& base_dir,
    int32_t compression_level, uint32_t compression_threshold_bytes,
    int32_t compression_mem_level, bool enable_compression_mem_level) {
  ICING_RETURN_ERROR_IF_NULL(filesystem);

  auto deletion_store = std::unique_ptr<DeletionStore>(new DeletionStore(
      filesystem, base_dir, compression_level, compression_threshold_bytes,
      compression_mem_level, enable_compression_mem_level));
  ICING_ASSIGN_OR_RETURN(InitializeResult initialize_result,
                         deletion_store->Initialize());

  CreateResult create_result;
  create_result.deletion_store = std::move(deletion_store);
  create_result.data_loss = initialize_result.data_loss;
  create_result.derived_files_regenerated =
      initialize_result.derived_files_regenerated;
  return create_result;
}

DeletionStore::DeletionStore(const Filesystem* filesystem, std::string base_dir,
                             int32_t compression_level,
                             uint32_t compression_threshold_bytes,
                             int32_t compression_mem_level,
                             bool enable_compression_mem_level)
    : filesystem_(filesystem),
      base_dir_(std::move(base_dir)),
      compression_level_(compression_level),
      compression_threshold_bytes_(compression_threshold_bytes),
      compression_mem_level_(compression_mem_level),
      enable_compression_mem_level_(enable_compression_mem_level) {}

DeletionStore::~DeletionStore() {
  if (initialized_) {
    if (!PersistToDisk().ok()) {
      ICING_LOG(ERROR)
          << "Error persisting to disk in DeletionStore destructor";
    }
  }
}

libtextclassifier3::StatusOr<DeletionStore::InitializeResult>
DeletionStore::Initialize() {
  deletion_index_missing_trailing_entries_ = false;
  auto create_result_or = DeletionLogCreator::Create(
      filesystem_, base_dir_, compression_level_, compression_threshold_bytes_,
      compression_mem_level_, enable_compression_mem_level_);
  if (!create_result_or.ok()) {
    return absl_ports::Annotate(create_result_or.status(),
                                "Failed to initialize DeletionLog.");
  }
  DeletionLogCreator::CreateResult create_result =
      std::move(create_result_or).ValueOrDie();
  deletion_log_ = std::move(create_result.log_create_result.proto_log);
  DataLoss data_loss = create_result.log_create_result.data_loss;

  // Load the last persisted cutoff. It is still a lower bound for the cutoff
  // if the cutoff needs to be reset below.
  info_ = DeletionStoreInfo();
  cutoff_needs_reset_ = false;
  libtextclassifier3::StatusOr<DeletionStoreInfo> info_or = ReadInfo(base_dir_);
  libtextclassifier3::Status info_status = info_or.status();
  bool info_read = info_status.ok();
  if (info_read) {
    info_ = std::move(info_or).ValueOrDie();
  }
  // Whether the DeletionStoreInfo on disk already records that the cutoff
  // needs to be reset, from a previous initialization whose reset never
  // happened.
  bool reset_already_persisted = info_read && info_.cutoff_needs_reset();
  if (create_result.new_file || data_loss != DataLoss::NONE) {
    // DeletionEvents may have been lost without their deletion timestamps
    // being known, so the cutoff has to be reset by the caller.
    cutoff_needs_reset_ = true;
  } else if (!info_read) {
    ICING_LOG(WARNING) << info_status.error_message()
                       << "\nFailed to read DeletionStoreInfo.";
    cutoff_needs_reset_ = true;
  } else {
    cutoff_needs_reset_ = reset_already_persisted;
  }

  // The DeletionLog was already repaired on disk, so the next initialization
  // won't see the data loss again. Persist that the cutoff needs a reset, so
  // that a stale DeletionStoreInfo isn't trusted if the reset doesn't happen
  // before then.
  if (cutoff_needs_reset_ && !reset_already_persisted) {
    info_.set_cutoff_needs_reset(true);
    libtextclassifier3::Status status = WriteInfo(base_dir_, info_);
    if (!status.ok()) {
      if (!absl_ports::IsNotFound(info_status)) {
        // A stale DeletionStoreInfo may still be on disk. Even if it couldn't
        // be read, that may have been a transient error, so it could be
        // trusted by the next initialization.
        return absl_ports::Annotate(
            status, "Failed to persist that the cutoff needs to be reset.");
      }
      // There was no DeletionStoreInfo on disk to begin with, so the next
      // initialization requires a reset anyway.
      ICING_LOG(WARNING)
          << status.error_message()
          << "\nFailed to persist that the cutoff needs to be reset.";
    }
  }

  bool derived_files_regenerated = false;
  if (create_result.new_file || data_loss == DataLoss::COMPLETE) {
    // Either the DeletionLog is new or there is nothing in the DeletionLog that
    // an existing DeletionIndex could be consistent with, so generate the
    // DeletionIndex from scratch.
    libtextclassifier3::Status status = RegenerateDeletionIndex();
    if (!status.ok()) {
      return absl_ports::Annotate(status,
                                  "Failed to regenerate DeletionIndex.");
    }
    // Generating the DeletionIndex for a new DeletionLog isn't a recovery.
    derived_files_regenerated = !create_result.new_file;
  } else {
    libtextclassifier3::Status status = InitializeExistingDeletionIndex();
    if (!status.ok()) {
      ICING_LOG(WARNING)
          << status.error_message()
          << "\nFailed to initialize existing DeletionIndex, regenerating it.";
      status = RegenerateDeletionIndex();
      if (!status.ok()) {
        return absl_ports::Annotate(status,
                                    "Failed to regenerate DeletionIndex.");
      }
      derived_files_regenerated = true;
    }
  }

  initialized_ = true;
  return InitializeResult{
      .data_loss = data_loss,
      .derived_files_regenerated = derived_files_regenerated};
}

libtextclassifier3::Status DeletionStore::InitializeExistingDeletionIndex() {
  ICING_ASSIGN_OR_RETURN(deletion_index_,
                         FileBackedVector<DeletionIndexEntry>::Create(
                             *filesystem_, MakeDeletionIndexFilename(base_dir_),
                             MemoryMappedFile::READ_WRITE_AUTO_SYNC));

  // 1. Truncate DeletionIndexEntries pointing past the end of the DeletionLog.
  ICING_ASSIGN_OR_RETURN(int32_t num_entries,
                         GetNumDeletionIndexEntriesWithinDeletionLog());
  if (num_entries < deletion_index_->num_elements()) {
    // Less valid DeletionIndexEntries than the size of the DeletionIndex.
    ICING_LOG(WARNING) << "Truncating DeletionIndex from "
                       << deletion_index_->num_elements() << " to "
                       << num_entries << " entries.";
    ICING_RETURN_IF_ERROR(deletion_index_->TruncateTo(num_entries));
  }

  if (num_entries == 0) {
    // No DeletionIndexEntries are consistent with the DeletionLog, e.g. the
    // DeletionIndex file didn't exist or every entry pointed past the end of
    // the DeletionLog.
    PortableFileBackedProtoLog<DeletionEvent>::Iterator iterator =
        deletion_log_->GetIterator();
    libtextclassifier3::Status status = iterator.Advance();
    if (absl_ports::IsOutOfRange(status)) {
      // The DeletionLog was originally empty without data loss, so the empty
      // DeletionIndex is consistent with it.
      return libtextclassifier3::Status::OK;
    }
    ICING_RETURN_IF_ERROR(status);
    // The DeletionLog has DeletionEvents, so the whole DeletionIndex has to be
    // rebuilt from scratch. Let the caller regenerate it so that it's reported
    // as a recovery.
    return absl_ports::NotFoundError(
        "DeletionIndex has no entries for the non-empty DeletionLog.");
  }

  // 2. Verify the last DeletionIndexEntry, regardless of whether we truncated
  // any entries, and append DeletionIndexEntries for any DeletionEvents after
  // it.
  return AppendMissingDeletionIndexEntries();
}

libtextclassifier3::StatusOr<int32_t>
DeletionStore::GetNumDeletionIndexEntriesWithinDeletionLog() const {
  int32_t num_entries = deletion_index_->num_elements();
  const DeletionIndexEntry* entries = deletion_index_->array();
  while (num_entries > 0) {
    // Get an iterator to the DeletionEvent pointed to by the last
    // DeletionIndexEntry.
    PortableFileBackedProtoLog<DeletionEvent>::Iterator iterator =
        deletion_log_->GetIterator(entries[num_entries - 1].offset());
    libtextclassifier3::Status status = iterator.Advance();
    if (status.ok()) {
      // Found a valid DeletionEvent, so for the current num_entries, the
      // DeletionIndex is consistent with the DeletionLog.
      break;
    }
    if (!absl_ports::IsOutOfRange(status)) {
      // Encountered an error other than OutOfRange, so don't try to fix the
      // DeletionIndex.
      return status;
    }
    // DeletionIndexEntry points past the end of the DeletionLog.
    // Keep iterating until we hit a DeletionIndexEntry pointing to a valid
    // DeletionEvent or we run out of entries.
    --num_entries;
  }
  return num_entries;
}

libtextclassifier3::Status DeletionStore::VerifyDeletionIndexEntry(
    const DeletionIndexEntry& entry) const {
  libtextclassifier3::StatusOr<DeletionEvent> deletion_event_or =
      deletion_log_->ReadProto(entry.offset());
  if (!deletion_event_or.ok()) {
    return absl_ports::Annotate(
        deletion_event_or.status(),
        "DeletionIndexEntry doesn't point to a valid DeletionEvent.");
  }
  if (!(CreateDeletionIndexEntry(deletion_event_or.ValueOrDie(),
                                 entry.offset()) == entry)) {
    return absl_ports::InternalError(
        "DeletionIndexEntry doesn't match its DeletionEvent.");
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status DeletionStore::RegenerateDeletionIndex() {
  ICING_RETURN_IF_ERROR(ResetDeletionIndex());
  PortableFileBackedProtoLog<DeletionEvent>::Iterator iterator =
      deletion_log_->GetIterator();
  return AppendDeletionIndexEntries(&iterator);
}

libtextclassifier3::Status DeletionStore::AppendMissingDeletionIndexEntries() {
  int32_t num_entries = deletion_index_->num_elements();
  if (num_entries == 0) {
    PortableFileBackedProtoLog<DeletionEvent>::Iterator iterator =
        deletion_log_->GetIterator();
    return AppendDeletionIndexEntries(&iterator);
  }
  // Copy the last DeletionIndexEntry, since appending may remap the
  // DeletionIndex.
  const DeletionIndexEntry last_entry =
      deletion_index_->array()[num_entries - 1];
  ICING_RETURN_IF_ERROR(VerifyDeletionIndexEntry(last_entry));
  PortableFileBackedProtoLog<DeletionEvent>::Iterator iterator =
      deletion_log_->GetIterator(last_entry.offset());
  // Positions the iterator at the last DeletionEvent with a DeletionIndexEntry.
  ICING_RETURN_IF_ERROR(iterator.Advance());
  return AppendDeletionIndexEntries(&iterator);
}

libtextclassifier3::Status
DeletionStore::AppendMissingDeletionIndexEntriesIfNeeded() {
  if (!deletion_index_missing_trailing_entries_) {
    return libtextclassifier3::Status::OK;
  }
  ICING_RETURN_IF_ERROR(AppendMissingDeletionIndexEntries());
  deletion_index_missing_trailing_entries_ = false;
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status DeletionStore::AppendDeletionIndexEntries(
    PortableFileBackedProtoLog<DeletionEvent>::Iterator* iterator) {
  libtextclassifier3::Status status = iterator->Advance();
  while (status.ok()) {
    int64_t offset = iterator->GetOffset();
    ICING_ASSIGN_OR_RETURN(DeletionEvent deletion_event,
                           deletion_log_->ReadProto(offset));
    ICING_RETURN_IF_ERROR(deletion_index_->Append(
        CreateDeletionIndexEntry(deletion_event, offset)));
    status = iterator->Advance();
  }
  if (!absl_ports::IsOutOfRange(status)) {
    return status;
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status DeletionStore::ResetDeletionIndex() {
  deletion_index_.reset();
  ICING_RETURN_IF_ERROR(FileBackedVector<DeletionIndexEntry>::Delete(
      *filesystem_, MakeDeletionIndexFilename(base_dir_)));
  ICING_ASSIGN_OR_RETURN(deletion_index_,
                         FileBackedVector<DeletionIndexEntry>::Create(
                             *filesystem_, MakeDeletionIndexFilename(base_dir_),
                             MemoryMappedFile::READ_WRITE_AUTO_SYNC));
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status DeletionStore::CheckInitialized() const {
  if (!initialized_) {
    return absl_ports::FailedPreconditionError(
        "DeletionStore is not initialized, e.g. a previous Optimize failed.");
  }
  return libtextclassifier3::Status::OK;
}

int64_t DeletionStore::cutoff_timestamp_ms() const {
  if (!initialized_ || cutoff_needs_reset_) {
    // If DeletionStore is not initialized or the cutoff needs to be reset, the
    // cutoff is unknown, so return the largest int64_t, i.e. any deletion may
    // be missing.
    return std::numeric_limits<int64_t>::max();
  }
  return info_.cutoff_timestamp_ms();
}

libtextclassifier3::Status DeletionStore::ResetCutoff(int64_t timestamp_ms) {
  ICING_RETURN_IF_ERROR(CheckInitialized());
  if (!cutoff_needs_reset_) {
    return libtextclassifier3::Status::OK;
  }
  info_.set_cutoff_timestamp_ms(
      std::max(info_.cutoff_timestamp_ms(), timestamp_ms));
  info_.clear_cutoff_needs_reset();
  cutoff_needs_reset_ = false;
  return WriteInfo(base_dir_, info_);
}

libtextclassifier3::StatusOr<DeletionStoreInfo> DeletionStore::ReadInfo(
    const std::string& dir) const {
  FileBackedProto<DeletionStoreInfo> info_file(
      *filesystem_, MakeDeletionStoreInfoFilename(dir));
  ICING_ASSIGN_OR_RETURN(const DeletionStoreInfo* info, info_file.Read());
  return *info;
}

libtextclassifier3::Status DeletionStore::WriteInfo(
    const std::string& dir, const DeletionStoreInfo& info) const {
  std::string info_path = MakeDeletionStoreInfoFilename(dir);
  // Write to a temporary file and rename it over the existing file, so that
  // the previous DeletionStoreInfo (and its cutoff_timestamp_ms lower bound)
  // stays intact if the write fails or crashes partway through.
  std::string temp_info_path = absl_ports::StrCat(info_path, ".tmp");
  if (!filesystem_->DeleteFile(temp_info_path.c_str())) {
    return absl_ports::InternalError(
        absl_ports::StrCat("Failed to delete file: ", temp_info_path));
  }
  {
    FileBackedProto<DeletionStoreInfo> temp_info_file(*filesystem_,
                                                      temp_info_path);
    ICING_RETURN_IF_ERROR(
        temp_info_file.Write(std::make_unique<DeletionStoreInfo>(info)));
  }
  if (!filesystem_->RenameFile(temp_info_path.c_str(), info_path.c_str())) {
    return absl_ports::InternalError(absl_ports::StrCat(
        "Failed to rename file: ", temp_info_path, " to ", info_path));
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status DeletionStore::PersistToDisk() {
  ICING_RETURN_IF_ERROR(CheckInitialized());
  ICING_RETURN_IF_ERROR(deletion_log_->PersistToDisk());
  ICING_RETURN_IF_ERROR(AppendMissingDeletionIndexEntriesIfNeeded());
  return deletion_index_->PersistToDisk();
}

libtextclassifier3::Status DeletionStore::Put(
    const DeletionEvent& deletion_event) {
  ICING_RETURN_IF_ERROR(CheckInitialized());
  // If a previous Put failed to append its DeletionIndexEntry, appending this
  // DeletionEvent's DeletionIndexEntry after it would leave a gap in the
  // DeletionIndex, so append the missing DeletionIndexEntries first.
  ICING_RETURN_IF_ERROR(AppendMissingDeletionIndexEntriesIfNeeded());
  if (deletion_index_->num_elements() > 0) {
    const DeletionIndexEntry& last_entry =
        deletion_index_->array()[deletion_index_->num_elements() - 1];
    // The DeletionIndex must stay sorted by deletion_timestamp_m so that it can
    // be binary searched. DeletionIndexEntries only store minutes, so
    // out-of-order DeletionEvents within the same minute can't be detected
    // here.
    int32_t deletion_timestamp_m = static_cast<int32_t>(
        deletion_event.deletion_timestamp_ms() / kMillisPerMinute);
    if (deletion_timestamp_m < last_entry.deletion_timestamp_m()) {
      return absl_ports::InvalidArgumentError(absl_ports::StrCat(
          "DeletionEvent has deletion_timestamp_ms ",
          std::to_string(deletion_event.deletion_timestamp_ms()),
          ", which is in an earlier minute than the last DeletionEvent."));
    }
  }
  // Record the largest deletion timestamp in the DeletionLog's header, so that
  // it is kept even if this DeletionEvent is later purged or lost. The header
  // is persisted by the WriteProto below.
  deletion_log_->SetLastIssuedTimestampMs(
      std::max(deletion_log_->GetLastIssuedTimestampMs(),
               deletion_event.deletion_timestamp_ms()));
  ICING_ASSIGN_OR_RETURN(int64_t offset,
                         deletion_log_->WriteProto(deletion_event));
  libtextclassifier3::Status append_status =
      deletion_index_->Append(CreateDeletionIndexEntry(deletion_event, offset));
  if (append_status.ok()) {
    return libtextclassifier3::Status::OK;
  }
  // The DeletionEvent is in the DeletionLog, but its DeletionIndexEntry isn't
  // in the DeletionIndex. A failed Append leaves the existing
  // DeletionIndexEntries intact, so only this one is missing. Mark the
  // DeletionIndex as missing trailing DeletionIndexEntries, so that the next
  // Put, PersistToDisk or Optimize appends it from the DeletionLog before using
  // the DeletionIndex.
  ICING_LOG(WARNING) << append_status.error_message()
                     << "\nFailed to append DeletionIndexEntry, will append it "
                        "from the DeletionLog later.";
  deletion_index_missing_trailing_entries_ = true;
  return append_status;
}

libtextclassifier3::StatusOr<int64_t> DeletionStore::GetMaxDeletionTimestampMs()
    const {
  if (!initialized_) {
    return absl_ports::FailedPreconditionError(
        "DeletionStore is not initialized.");
  }
  int64_t max_deletion_timestamp_ms = deletion_log_->GetLastIssuedTimestampMs();
  if (deletion_index_->num_elements() == 0) {
    return max_deletion_timestamp_ms;
  }
  // The header may have been reset, so also check the last DeletionEvent, which
  // has the largest remaining deletion timestamp since DeletionEvents are put
  // in non-decreasing order. The DeletionIndexEntry only stores minutes, so
  // read the DeletionEvent for the exact value.
  const DeletionIndexEntry& last_entry =
      deletion_index_->array()[deletion_index_->num_elements() - 1];
  ICING_ASSIGN_OR_RETURN(DeletionEvent deletion_event,
                         deletion_log_->ReadProto(last_entry.offset()));
  return std::max(max_deletion_timestamp_ms,
                  deletion_event.deletion_timestamp_ms());
}

libtextclassifier3::StatusOr<std::vector<DeletionEvent>> DeletionStore::Get(
    int64_t timestamp_ms,
    const std::unordered_set<std::string>& schemas) const {
  return InternalGet(timestamp_ms, schemas,
                     /*max_events=*/std::numeric_limits<int64_t>::max());
}

libtextclassifier3::StatusOr<DocumentChangeResult>
DeletionStore::GetDocumentChanges(
    int64_t timestamp_ms, const std::unordered_set<std::string>& schemas,
    int max_changes) const {
  if (max_changes < 0) {
    return absl_ports::InvalidArgumentError(absl_ports::StrCat(
        "max_changes must be non-negative, but was ",
        std::to_string(max_changes)));
  }
  // Get one extra DeletionEvent to find out where the next page starts.
  ICING_ASSIGN_OR_RETURN(
      std::vector<DeletionEvent> deletion_events,
      InternalGet(timestamp_ms, schemas,
                  /*max_events=*/int64_t{max_changes} + 1));

  DocumentChangeResult result;
  if (deletion_events.size() > static_cast<size_t>(max_changes)) {
    // The page is full, so the last DeletionEvent belongs to the next page.
    result.next_change_timestamp_ms =
        deletion_events.back().deletion_timestamp_ms();
    deletion_events.pop_back();
  }
  result.changes.reserve(deletion_events.size());
  for (DeletionEvent& deletion_event : deletion_events) {
    result.changes.push_back(DocumentChange{
        .name_space = std::move(*deletion_event.mutable_name_space()),
        .schema = std::move(*deletion_event.mutable_schema()),
        .uri = std::move(*deletion_event.mutable_uri()),
        .operation_timestamp_ms = deletion_event.deletion_timestamp_ms()});
  }
  return result;
}

libtextclassifier3::StatusOr<std::optional<int64_t>>
DeletionStore::FindLastDeletionTimestampMs(
    int64_t min_timestamp_ms, int64_t max_timestamp_ms,
    const std::unordered_set<std::string>& schemas) const {
  std::optional<int64_t> last_deletion_timestamp_ms;
  // The first matching DeletionEvent in reverse order is the last one put,
  // which has the largest deletion timestamp given Put's ordering requirement.
  ICING_RETURN_IF_ERROR(VisitDeletionEvents(
      min_timestamp_ms, max_timestamp_ms, schemas, /*reverse=*/true,
      [&](DeletionEvent&& deletion_event) {
        last_deletion_timestamp_ms = deletion_event.deletion_timestamp_ms();
        return false;
      }));
  return last_deletion_timestamp_ms;
}

libtextclassifier3::StatusOr<std::vector<DeletionEvent>>
DeletionStore::InternalGet(int64_t timestamp_ms,
                           const std::unordered_set<std::string>& schemas,
                           int64_t max_events) const {
  std::vector<DeletionEvent> deletion_events;
  if (max_events <= 0) {
    ICING_RETURN_IF_ERROR(CheckReadable());
    return deletion_events;
  }
  // Collects up to max_events DeletionEvents, oldest first. Deliberately
  // doesn't filter on last_update_timestamp_ms, which can be after timestamp_ms
  // for documents that existed at timestamp_ms (e.g. re-put with the same uri,
  // or backfilled): missing a deletion is worse than reporting one the caller
  // never saw.
  ICING_RETURN_IF_ERROR(VisitDeletionEvents(
      timestamp_ms, /*max_timestamp_ms=*/std::numeric_limits<int64_t>::max(),
      schemas, /*reverse=*/false, [&](DeletionEvent&& deletion_event) {
        deletion_events.push_back(std::move(deletion_event));
        return static_cast<int64_t>(deletion_events.size()) < max_events;
      }));
  return deletion_events;
}

libtextclassifier3::Status DeletionStore::CheckReadable() const {
  ICING_RETURN_IF_ERROR(CheckInitialized());
  if (deletion_index_missing_trailing_entries_) {
    // Reads can't append to the DeletionIndex, so fail rather than return
    // results that may be missing deletions.
    return absl_ports::FailedPreconditionError(
        "DeletionIndex is missing DeletionIndexEntries after a failed write. "
        "They are appended on the next Put, PersistToDisk or Optimize.");
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status DeletionStore::VisitDeletionEvents(
    int64_t min_timestamp_ms, int64_t max_timestamp_ms,
    const std::unordered_set<std::string>& schemas, bool reverse,
    const std::function<bool(DeletionEvent&&)>& visit) const {
  ICING_RETURN_IF_ERROR(CheckReadable());
  if (max_timestamp_ms <= min_timestamp_ms) {
    return libtextclassifier3::Status::OK;
  }
  // Not narrowed to int32_t, since min_timestamp_ms may be INT64_MAX.
  int64_t min_timestamp_m = min_timestamp_ms / kMillisPerMinute;
  // Not narrowed to int32_t, since max_timestamp_ms may be INT64_MAX.
  int64_t max_timestamp_m = max_timestamp_ms / kMillisPerMinute;
  std::unordered_set<uint32_t> schema_fps;
  for (const std::string& schema : schemas) {
    schema_fps.insert(tc3farmhash::Fingerprint32(schema));
  }

  // All DeletionIndexEntries, sorted by deletion_timestamp_m (the deletion
  // timestamp in whole minutes, rounded down), since DeletionEvents are put in
  // deletion timestamp order.
  const DeletionIndexEntry* entries_begin = deletion_index_->array();
  const DeletionIndexEntry* entries_end =
      entries_begin + deletion_index_->num_elements();

  // The DeletionIndexEntries that may match are [range_begin, range_end). The
  // range is found by binary search on deletion_timestamp_m, so it is only
  // accurate to the minute: entries in the same minute as min_timestamp_ms or
  // max_timestamp_ms may be just outside the range in milliseconds, and are
  // filtered out below using the DeletionEvent itself.
  //
  // Lower bound of the DeletionIndexEntries to search for min_timestamp_m.
  const DeletionIndexEntry* range_begin = std::lower_bound(
      entries_begin, entries_end, min_timestamp_m,
      [](const DeletionIndexEntry& index_entry, int64_t target_m) {
        return index_entry.deletion_timestamp_m() < target_m;
      });
  // Upper bound (exclusive) of the DeletionIndexEntries to search for
  // max_timestamp_m.
  const DeletionIndexEntry* range_end = std::upper_bound(
      range_begin, entries_end, max_timestamp_m,
      [](int64_t target_m, const DeletionIndexEntry& index_entry) {
        return target_m < index_entry.deletion_timestamp_m();
      });

  for (ptrdiff_t i = 0; i < range_end - range_begin; ++i) {
    // If true, iterate backwards from the end of the range.
    const DeletionIndexEntry& entry =
        reverse ? *(range_end - 1 - i) : *(range_begin + i);
    // Pre-filter by schema using the DeletionIndexEntry to avoid reading
    // DeletionEvents from the DeletionLog.
    if (!schema_fps.empty() &&
        schema_fps.find(entry.schema_fp()) == schema_fps.end()) {
      continue;
    }

    // DeletionIndexEntries have lossy timestamps and schema fingerprints, so
    // check the DeletionEvent itself.
    ICING_ASSIGN_OR_RETURN(DeletionEvent deletion_event,
                           deletion_log_->ReadProto(entry.offset()));
    int64_t deletion_timestamp_ms = deletion_event.deletion_timestamp_ms();
    if (deletion_timestamp_ms <= min_timestamp_ms ||
        deletion_timestamp_ms > max_timestamp_ms) {
      continue;
    }
    if (!schemas.empty() &&
        schemas.find(deletion_event.schema()) == schemas.end()) {
      continue;
    }
    if (!visit(std::move(deletion_event))) {
      break;
    }
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status DeletionStore::Optimize(int64_t timestamp_ms) {
  ICING_RETURN_IF_ERROR(CheckInitialized());
  ICING_RETURN_IF_ERROR(AppendMissingDeletionIndexEntriesIfNeeded());
  int32_t timestamp_m = static_cast<int32_t>(timestamp_ms / kMillisPerMinute);
  const DeletionIndexEntry* entries_begin = deletion_index_->array();
  const DeletionIndexEntry* entries_end =
      entries_begin + deletion_index_->num_elements();

  // DeletionIndexEntries are sorted by deletion timestamp. Every entry before
  // the first one with deletion_timestamp_m >= timestamp_m was deleted before
  // timestamp_ms, so it should be purged.
  const DeletionIndexEntry* first_kept = std::lower_bound(
      entries_begin, entries_end, timestamp_m,
      [](const DeletionIndexEntry& index_entry, int32_t target_m) {
        return index_entry.deletion_timestamp_m() < target_m;
      });
  // Entries with deletion_timestamp_m == timestamp_m may have been deleted
  // before or after timestamp_ms. Since DeletionEvents are also sorted by
  // deletion_timestamp_ms, read them to find the exact cutoff.
  while (first_kept != entries_end &&
         first_kept->deletion_timestamp_m() == timestamp_m) {
    ICING_ASSIGN_OR_RETURN(DeletionEvent deletion_event,
                           deletion_log_->ReadProto(first_kept->offset()));
    if (deletion_event.deletion_timestamp_ms() > timestamp_ms) {
      break;
    }
    ++first_kept;
  }

  if (first_kept == entries_begin) {
    // Nothing to purge, so no deletions go missing and the cutoff stays.
    return libtextclassifier3::Status::OK;
  }

  // The largest deletion timestamp may belong to a DeletionEvent that is about
  // to be purged, or lost if the swap fails, so carry it over explicitly.
  ICING_ASSIGN_OR_RETURN(int64_t max_deletion_timestamp_ms,
                         GetMaxDeletionTimestampMs());

  // Deletions at or before timestamp_ms are purged, so they may be missing
  // once the optimized files are swapped in.
  DeletionStoreInfo optimized_info;
  optimized_info.set_cutoff_timestamp_ms(
      std::max(info_.cutoff_timestamp_ms(), timestamp_ms));

  // Copy the remaining DeletionEvents into a new DeletionStore in a temporary
  // directory.
  std::string temp_dir = MakeOptimizeTempDirectoryName(base_dir_);
  // TODO(b/568469091): If a previous Optimize failed to swap
  // and couldn't restore base_dir, temp_dir holds the only copy of the old
  // DeletionLog, but it is deleted here anyway. Detect and recover it, e.g. in
  // Create/Initialize, before it can be deleted.
  if (!filesystem_->DeleteDirectoryRecursively(temp_dir.c_str()) ||
      !filesystem_->CreateDirectoryRecursively(temp_dir.c_str())) {
    return absl_ports::InternalError(
        absl_ports::StrCat("Failed to create temporary directory: ", temp_dir));
  }
  {
    ICING_ASSIGN_OR_RETURN(
        CreateResult temp_create_result,
        Create(filesystem_, temp_dir, compression_level_,
               compression_threshold_bytes_, compression_mem_level_,
               enable_compression_mem_level_));
    DeletionStore* temp_store = temp_create_result.deletion_store.get();
    for (const DeletionIndexEntry* entry = first_kept; entry != entries_end;
         ++entry) {
      ICING_ASSIGN_OR_RETURN(DeletionEvent deletion_event,
                             deletion_log_->ReadProto(entry->offset()));
      ICING_RETURN_IF_ERROR(temp_store->Put(deletion_event));
    }
    temp_store->deletion_log_->SetLastIssuedTimestampMs(
        std::max(temp_store->deletion_log_->GetLastIssuedTimestampMs(),
                 max_deletion_timestamp_ms));
    ICING_RETURN_IF_ERROR(temp_store->PersistToDisk());
  }
  // Write the new cutoff into temp_dir, so that it is swapped in together with
  // the purged DeletionLog. If the cutoff needs to be reset, it is unknown:
  // lost DeletionEvents may have deletion timestamps after timestamp_ms, so the
  // purge can't stand in for the reset. It is carried over as needing a reset,
  // with the new cutoff as a lower bound for the reset.
  if (cutoff_needs_reset_) {
    optimized_info.set_cutoff_needs_reset(true);
  }
  ICING_RETURN_IF_ERROR(WriteInfo(temp_dir, optimized_info));
  // Snapshot the cutoff state before the swap, since Initialize() below
  // overwrites info_ and cutoff_needs_reset_.
  bool previous_cutoff_needs_reset = cutoff_needs_reset_;
  // If the cutoff needs to be reset, the current cutoff is a lower bound that
  // may not be on disk, e.g. if writing the DeletionStoreInfo failed. Save it
  // so it can be restored if the old files are swapped back in.
  int64_t previous_cutoff_timestamp_ms = info_.cutoff_timestamp_ms();
  // If the swap fails and the old files can't be restored, every DeletionEvent
  // is lost. They were all deleted at or before the last one.
  int64_t data_loss_cutoff_timestamp_ms =
      std::max(info_.cutoff_timestamp_ms(), max_deletion_timestamp_ms);

  // Close the current files and swap in the new ones. Persist first so that
  // the current files are consistent in case the swap fails.
  ICING_RETURN_IF_ERROR(PersistToDisk());
  initialized_ = false;
  deletion_log_.reset();
  deletion_index_.reset();

  ICING_ASSIGN_OR_RETURN(SwapOutcome outcome, SwapInOptimizedFiles(temp_dir));

  // Re-initialize from whatever is now in base_dir (see SwapOutcome).
  ICING_RETURN_IF_ERROR(Initialize().status());
  if (outcome == SwapOutcome::kStranded) {
    // The new, empty DeletionLog doesn't have the largest deletion timestamp,
    // so record it again.
    deletion_log_->SetLastIssuedTimestampMs(max_deletion_timestamp_ms);
    libtextclassifier3::Status persist_status = deletion_log_->PersistToDisk();
    if (!persist_status.ok()) {
      ICING_LOG(ERROR) << persist_status.error_message()
                       << "\nFailed to persist the last deletion timestamp.";
    }
  }

  // DeletionEvents at or before this may now be missing from the store.
  int64_t lower_bound_ms;
  switch (outcome) {
    case SwapOutcome::kSwapped:
      // The purged DeletionLog was swapped in, so everything at or before the
      // purge timestamp may be missing.
      lower_bound_ms = optimized_info.cutoff_timestamp_ms();
      break;
    case SwapOutcome::kStranded:
      // The old DeletionLog is stuck in temp_dir and base_dir is empty, so
      // every DeletionEvent is missing, up to the last deletion timestamp.
      lower_bound_ms = data_loss_cutoff_timestamp_ms;
      break;
    case SwapOutcome::kRestored:
      // The old files were restored, so nothing more is missing than before,
      // but the previous lower bound (which may not be on disk) still applies.
      lower_bound_ms = previous_cutoff_timestamp_ms;
      break;
  }
  RestoreCutoffAfterOptimize(outcome, previous_cutoff_needs_reset,
                             lower_bound_ms);

  switch (outcome) {
    case SwapOutcome::kSwapped:
      return libtextclassifier3::Status::OK;
    case SwapOutcome::kRestored:
      return absl_ports::InternalError(
          "Failed to swap DeletionStore directory.");
    case SwapOutcome::kStranded:
      return absl_ports::DataLossError(absl_ports::StrCat(
          "Failed to swap DeletionStore directory, deletion history may be "
          "incomplete. Old files are in: ",
          temp_dir));
  }
}

libtextclassifier3::StatusOr<DeletionStore::SwapOutcome>
DeletionStore::SwapInOptimizedFiles(const std::string& temp_dir) {
  SwapOutcome outcome = SwapOutcome::kSwapped;
  if (!filesystem_->SwapFiles(temp_dir.c_str(), base_dir_.c_str())) {
    ICING_LOG(ERROR) << "Failed to swap DeletionStore directory.";
    outcome = SwapOutcome::kRestored;
    // SwapFiles renames temp_dir -> temp_dir.tmp, base_dir -> temp_dir, then
    // temp_dir.tmp -> base_dir. If the last rename fails, base_dir is gone and
    // temp_dir holds the old files, so try to move them back.
    if (!filesystem_->DirectoryExists(base_dir_.c_str())) {
      if (filesystem_->RenameFile(temp_dir.c_str(), base_dir_.c_str())) {
        ICING_LOG(WARNING) << "Restored DeletionStore directory after failed "
                              "swap.";
      } else {
        // The old DeletionLog is stranded in temp_dir. Keep temp_dir and fall
        // back to an empty store so the caller can keep going.
        ICING_LOG(ERROR) << "Failed to restore DeletionStore directory from "
                         << temp_dir;
        if (!filesystem_->CreateDirectoryRecursively(base_dir_.c_str())) {
          return absl_ports::InternalError(absl_ports::StrCat(
              "Failed to recreate DeletionStore directory: ", base_dir_));
        }
        return SwapOutcome::kStranded;
      }
    }
  }
  // No old files are stranded, so we can delete the temporary directory.
  if (!filesystem_->DeleteDirectoryRecursively(temp_dir.c_str())) {
    ICING_LOG(WARNING) << "Failed to delete temporary directory: " << temp_dir;
  }
  // SwapFiles may leave its intermediate directory behind if it fails.
  std::string swap_temp_dir = MakeSwapTempDirectoryName(temp_dir);
  if (!filesystem_->DeleteDirectoryRecursively(swap_temp_dir.c_str())) {
    ICING_LOG(WARNING) << "Failed to delete temporary directory: "
                       << swap_temp_dir;
  }
  return outcome;
}

void DeletionStore::RestoreCutoffAfterOptimize(SwapOutcome outcome,
                                               bool previous_cutoff_needs_reset,
                                               int64_t lower_bound_ms) {
  // The cutoff needs to be reset if it already did before the swap, or if
  // Initialize() just required it, e.g. because the swapped-in
  // DeletionStoreInfo couldn't be read, in which case it loaded a cutoff of 0.
  // Lost DeletionEvents may have deletion timestamps after the purge
  // timestamp, so the purge can't stand in for the reset.
  //
  // If the old files are stranded, Initialize() always requires a reset
  // because the DeletionLog is new. But the lost DeletionEvents are known, so
  // only a reset that was already pending is kept.
  bool stranded = outcome == SwapOutcome::kStranded;
  bool needs_reset =
      previous_cutoff_needs_reset || (cutoff_needs_reset_ && !stranded);
  if (!needs_reset && !stranded) {
    // Initialize() read the expected, trusted DeletionStoreInfo.
    return;
  }

  // Either way, ResetCutoff() must not set the cutoff below lower_bound_ms.
  cutoff_needs_reset_ = needs_reset;
  if (info_.cutoff_needs_reset() == needs_reset &&
      info_.cutoff_timestamp_ms() == lower_bound_ms) {
    // Initialize() already read exactly this DeletionStoreInfo, e.g. the one
    // written into temp_dir, so it doesn't need to be written again.
    return;
  }
  info_.set_cutoff_timestamp_ms(lower_bound_ms);
  if (needs_reset) {
    info_.set_cutoff_needs_reset(true);
  } else {
    info_.clear_cutoff_needs_reset();
  }
  // Persist the lower bound in case the DeletionStore is re-initialized before
  // the reset. If this fails, the DeletionStoreInfo on disk still requires a
  // reset, or is missing, which requires one too.
  libtextclassifier3::Status write_status = WriteInfo(base_dir_, info_);
  if (!write_status.ok()) {
    ICING_LOG(ERROR) << write_status.error_message()
                     << "\nFailed to write DeletionStoreInfo after Optimize.";
  }
}

}  // namespace lib
}  // namespace icing
