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

#ifndef ICING_STORE_DELETION_STORE_H_
#define ICING_STORE_DELETION_STORE_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "icing/file/file-backed-vector.h"
#include "icing/file/filesystem.h"
#include "icing/file/portable-file-backed-proto-log.h"
#include "icing/proto/deletion.pb.h"
#include "icing/store/deletion-index-entry.h"
#include "icing/store/document-change.h"
#include "icing/util/data-loss.h"

namespace icing {
namespace lib {

// Stores DeletionEvents, which record document deletions, so that they can
// later be retrieved (e.g. by offline observers).
//
// The DeletionStore is made up of:
//   - The DeletionLog: the ground truth, an append-only
//     PortableFileBackedProtoLog of DeletionEvents.
//   - The DeletionIndex: a derived FileBackedVector of DeletionIndexEntries,
//     one per DeletionEvent and in the same order as the DeletionLog, used to
//     filter DeletionEvents without reading them from the DeletionLog.
class DeletionStore {
 public:
  struct CreateResult {
    // A successfully initialized DeletionStore.
    std::unique_ptr<DeletionStore> deletion_store;

    // The data status of the DeletionLog after initializing from a previous
    // state. Data loss can happen if the file is corrupted or some previously
    // added data was unpersisted.
    DataLoss data_loss;

    // Whether the DeletionIndex had to be fully regenerated from the
    // DeletionLog. This does not include generating the DeletionIndex for the
    // first time for a new DeletionLog.
    bool derived_files_regenerated;
  };

  // Creates a DeletionStore in base_dir, creating the underlying files if they
  // don't already exist. base_dir must already exist.
  //
  // Returns:
  //   A DeletionStore::CreateResult on success.
  //   FAILED_PRECONDITION if filesystem is null.
  //   INTERNAL on any I/O error.
  //   INVALID_ARGUMENT on invalid compression options.
  static libtextclassifier3::StatusOr<DeletionStore::CreateResult> Create(
      const Filesystem* filesystem, const std::string& base_dir,
      int32_t compression_level, uint32_t compression_threshold_bytes,
      int32_t compression_mem_level, bool enable_compression_mem_level = false);

  // Deletes base_dir and any temporary directories left behind by a failed or
  // interrupted Optimize, since they may also hold DeletionEvents. Missing
  // directories are skipped.
  //
  // Returns:
  //   OK on success.
  //   INTERNAL on I/O error.
  static libtextclassifier3::Status Discard(const Filesystem& filesystem,
                                            const std::string& base_dir);

  // Not copyable.
  DeletionStore(const DeletionStore&) = delete;
  DeletionStore& operator=(const DeletionStore&) = delete;

  // Persists all data to disk if the DeletionStore was successfully
  // initialized.
  ~DeletionStore();

  // Persists all data to disk. If the DeletionIndex is missing trailing
  // DeletionIndexEntries (see Put), they are appended first.
  //
  // Returns:
  //   OK on success.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized, e.g. after
  //     a failed Optimize.
  //   INTERNAL on I/O error, including if the missing DeletionIndexEntries
  //     couldn't be appended.
  libtextclassifier3::Status PersistToDisk();

  // Puts the DeletionEvent into the DeletionLog and appends its
  // DeletionIndexEntry to the DeletionIndex.
  //
  // If the DeletionEvent is written to the DeletionLog but appending its
  // DeletionIndexEntry fails, Put returns the error, but the DeletionEvent is
  // kept in the DeletionLog. The existing DeletionIndexEntries are left
  // intact, and the DeletionIndex is marked as missing trailing
  // DeletionIndexEntries, so that:
  //   - Put, PersistToDisk and Optimize append them from the DeletionLog
  //     before doing anything else, and fail if that fails. In particular,
  //     Put never appends after a missing DeletionIndexEntry, so the
  //     DeletionIndex never has a gap.
  //   - Get and GetDocumentChanges return FAILED_PRECONDITION instead of
  //     results that may be missing deletions.
  //
  // REQUIRES: deletion_event.deletion_timestamp_ms() is greater than or equal
  //   to that of every DeletionEvent previously put into the DeletionStore.
  //   The DeletionIndex relies on this ordering to binary search by deletion
  //   timestamp. This is only checked at minute granularity (the precision of
  //   the DeletionIndex), so violations within the same minute are not
  //   detected.
  //
  // Returns:
  //   OK on success.
  //   INVALID_ARGUMENT if deletion_event's deletion timestamp is in an earlier
  //     minute than that of the last DeletionEvent in the DeletionStore.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized, e.g. after
  //     a failed Optimize.
  //   INTERNAL on I/O error, including if missing DeletionIndexEntries
  //     couldn't be appended. If the DeletionEvent was already written to the
  //     DeletionLog, it is kept there and returned by later calls to Get once
  //     its DeletionIndexEntry is appended.
  libtextclassifier3::Status Put(const DeletionEvent& deletion_event);

  // Returns the largest deletion_timestamp_ms ever put into the DeletionStore,
  // or 0 if nothing was ever put. This includes DeletionEvents that were later
  // purged by Optimize or lost to data loss.
  //
  // Put records the largest deletion timestamp in the DeletionLog's header,
  // and Optimize carries it over. Since the header can be reset (e.g. after a
  // header checksum mismatch), this returns the larger of the header's value
  // and the deletion timestamp of the last DeletionEvent, which is the largest
  // remaining one as long as Put's ordering requirement was met.
  //
  // Returns:
  //   The largest deletion timestamp on success.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized.
  //   INTERNAL on I/O error.
  libtextclassifier3::StatusOr<int64_t> GetMaxDeletionTimestampMs() const;

  // Returns all DeletionEvents for documents deleted after timestamp_ms
  // (deletion_timestamp_ms > timestamp_ms), in the order they were put.
  //
  // DeletionEvents are not filtered by last_update_timestamp_ms, so this may
  // include deletions of documents that were added after timestamp_ms. Callers
  // must tolerate deletions of documents they never saw.
  //
  // If schemas is non-empty, only DeletionEvents whose schema is in schemas
  // are returned. If schemas is empty, DeletionEvents of all schemas are
  // returned.
  //
  // Returns:
  //   A vector of matching DeletionEvents on success.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized, e.g. after
  //     a failed Optimize, or if the DeletionIndex is missing trailing
  //     DeletionIndexEntries (see Put).
  //   INTERNAL on I/O error.
  libtextclassifier3::StatusOr<std::vector<DeletionEvent>> Get(
      int64_t timestamp_ms,
      const std::unordered_set<std::string>& schemas) const;

  // Returns the deletions after timestamp_ms as a page of DocumentChanges, with
  // operation_timestamp_ms set to the deletion time.
  //
  // Matches the same DeletionEvents as Get: every document deleted after
  // timestamp_ms (deletion_timestamp_ms > timestamp_ms), regardless of when it
  // was last added or updated. This may report deletions of documents the
  // caller never saw, which is harmless since the caller has to look up each
  // uri anyway. Filtering them out would be unsafe: a document re-put after
  // timestamp_ms still existed at timestamp_ms, a retry with the same
  // timestamp_ms must see the same deletions, and last_update_timestamp_ms may
  // be backfilled for old documents.
  //
  // If schemas is non-empty, only deletions of documents whose schema is in
  // schemas are returned.
  //
  // Returns at most max_changes changes, in the order they were put, which is
  // sorted by deletion_timestamp_ms as long as Put's ordering requirement was
  // met. If there are more changes, next_change_timestamp_ms is set to the
  // deletion_timestamp_ms of the first remaining one.
  //
  // Returns:
  //   A DocumentChangeResult on success.
  //   INVALID_ARGUMENT if max_changes is negative.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized, e.g. after
  //     a failed Optimize, or if the DeletionIndex is missing trailing
  //     DeletionIndexEntries (see Put).
  //   INTERNAL on I/O error.
  libtextclassifier3::StatusOr<DocumentChangeResult> GetDocumentChanges(
      int64_t timestamp_ms, const std::unordered_set<std::string>& schemas,
      int max_changes) const;

  // Returns the largest deletion_timestamp_ms among the DeletionEvents with
  // min_timestamp_ms < deletion_timestamp_ms <= max_timestamp_ms, or nullopt if
  // there are none. Used to find the newest deletion that is skipped when
  // GetDocumentChanges is called with max_timestamp_ms instead of
  // min_timestamp_ms.
  //
  // This returns the last matching DeletionEvent that was put, which has the
  // largest deletion_timestamp_ms as long as Put's ordering requirement was
  // met. If DeletionEvents were put out of order within the same minute
  // (which Put doesn't detect), a smaller matching timestamp may be returned.
  //
  // If schemas is non-empty, only DeletionEvents whose schema is in schemas
  // are considered.
  //
  // Returns:
  //   The largest matching deletion timestamp, or nullopt, on success.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized, e.g. after
  //     a failed Optimize, or if the DeletionIndex is missing trailing
  //     DeletionIndexEntries.
  //   INTERNAL on I/O error.
  libtextclassifier3::StatusOr<std::optional<int64_t>>
  FindLastDeletionTimestampMs(
      int64_t min_timestamp_ms, int64_t max_timestamp_ms,
      const std::unordered_set<std::string>& schemas) const;

  // Purges all DeletionEvents with deletion_timestamp_ms <= timestamp_ms, along
  // with their DeletionIndexEntries, and moves the cutoff (see
  // cutoff_timestamp_ms()) forward to at least timestamp_ms. If nothing needs
  // to be purged, the cutoff isn't moved.
  //
  // The remaining DeletionEvents and the new DeletionStoreInfo are written to a
  // new DeletionStore in a temporary directory, which is then swapped with
  // base_dir, so that the purged DeletionLog and the new cutoff are swapped in
  // together. If the swap fails, the old files are restored to base_dir if
  // needed and the DeletionStore is re-initialized from them. If the old files
  // can't be restored, they are left in the temporary directory and the
  // DeletionStore is re-initialized as empty, with the cutoff moved forward to
  // the last deletion timestamp it had. If the DeletionStore can't be
  // re-initialized, it is left uninitialized and all subsequent calls return
  // FAILED_PRECONDITION.
  //
  // If the cutoff needs to be reset (see cutoff_needs_reset()), it still needs
  // to be reset afterwards, but the reset won't set it below the purge
  // timestamp. Since the DeletionStore is re-initialized at the end, a reset
  // can also become needed here, e.g. if the swapped-in DeletionStoreInfo
  // can't be read, so callers must check cutoff_needs_reset() afterwards.
  //
  // Returns:
  //   OK on success.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized, e.g. after
  //     a previous failed Optimize.
  //   DATA_LOSS if the swap failed and the old files couldn't be restored, so
  //     the DeletionStore was re-initialized as empty and the deletion history
  //     may be incomplete.
  //   INTERNAL on I/O error, including if missing DeletionIndexEntries (see
  //     Put) couldn't be appended.
  libtextclassifier3::Status Optimize(int64_t timestamp_ms);

  // Returns whether the DeletionStore is initialized. It is only uninitialized
  // if a failed Optimize couldn't re-initialize it, in which case it can't be
  // used until it is recreated.
  bool is_initialized() const { return initialized_; }

  // Returns the cutoff: deletions with a deletion timestamp at or before it may
  // be missing from the DeletionStore, e.g. because Optimize purged them or
  // they were lost to data loss. Deletions after it are all in the
  // DeletionStore.
  //
  // If the DeletionStore is not initialized (e.g. after a failed Optimize) or
  // the cutoff needs to be reset (see cutoff_needs_reset()), it is unknown,
  // so this returns the largest int64_t, i.e. any deletion may be missing.
  int64_t cutoff_timestamp_ms() const;

  // Returns whether the cutoff needs to be reset with ResetCutoff(). This is
  // the case if, on initialization, the DeletionStore was new, its DeletionLog
  // lost data, or its DeletionStoreInfo was missing or corrupted. In all these
  // cases, DeletionEvents may have been lost without the DeletionStore knowing
  // their deletion timestamps, so it can't bound the cutoff by itself.
  //
  // The need for a reset is persisted, so it survives restarts until
  // ResetCutoff() succeeds, even if the DeletionLog was repaired in between.
  //
  // Callers must check this, and call ResetCutoff() if needed, after anything
  // that (re-)initializes the DeletionStore, i.e. Create() and Optimize().
  bool cutoff_needs_reset() const { return cutoff_needs_reset_; }

  // Resets the cutoff to the larger of timestamp_ms and the last persisted
  // cutoff (if any). timestamp_ms must be at or after the deletion timestamp
  // of any DeletionEvent that may have been lost, e.g. the largest timestamp
  // ever issued for a deletion. No-op if the cutoff doesn't need to be reset.
  //
  // Returns:
  //   OK on success.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized.
  //   INTERNAL on I/O error. The new cutoff is still used, but it may not be
  //     persisted, in which case the next initialization requires another
  //     reset.
  libtextclassifier3::Status ResetCutoff(int64_t timestamp_ms);

  // Returns the filename of the DeletionIndex, without any directory prefixes.
  // Used mainly for testing purposes.
  static std::string GetDeletionIndexFilename();

  // Returns the filename of the DeletionStoreInfo, without any directory
  // prefixes. Used mainly for testing purposes.
  static std::string GetDeletionStoreInfoFilename();

 private:
  // Use DeletionStore::Create() to instantiate.
  explicit DeletionStore(const Filesystem* filesystem, std::string base_dir,
                         int32_t compression_level,
                         uint32_t compression_threshold_bytes,
                         int32_t compression_mem_level,
                         bool enable_compression_mem_level);

  struct InitializeResult {
    DataLoss data_loss;
    bool derived_files_regenerated;
  };

  // Initializes the DeletionLog and the DeletionIndex.
  //
  // If the DeletionLog is new or completely lost, the DeletionIndex is
  // regenerated from the DeletionLog. Otherwise, the existing DeletionIndex is
  // initialized and repaired against the DeletionLog, falling back to fully
  // regenerating it if that fails.
  //
  // Returns:
  //   An InitializeResult on success.
  //   INTERNAL on I/O error.
  //   INVALID_ARGUMENT on invalid compression options.
  libtextclassifier3::StatusOr<InitializeResult> Initialize();

  // Initializes the existing DeletionIndex and repairs it so that it has
  // exactly one DeletionIndexEntry per DeletionEvent in the DeletionLog:
  //   1. Truncates DeletionIndexEntries whose offsets are past the end of the
  //      DeletionLog, e.g. if the DeletionLog was rewound after a crash.
  //   2. Verifies that the last remaining DeletionIndexEntry points to a valid
  //      DeletionEvent.
  //   3. Appends DeletionIndexEntries for any DeletionEvents after the last
  //      remaining DeletionIndexEntry, e.g. if we crashed after writing to the
  //      DeletionLog but before updating the DeletionIndex.
  //
  // Returns:
  //   OK on success.
  //   NOT_FOUND if no DeletionIndexEntries are consistent with a non-empty
  //     DeletionLog (e.g. the DeletionIndex file doesn't exist, is empty, or
  //     all of its entries point past the end of the DeletionLog), i.e. the
  //     DeletionIndex has to be regenerated from scratch.
  //   FAILED_PRECONDITION if the DeletionIndex's checksum doesn't match, e.g.
  //     if it wasn't persisted before a crash.
  //   INTERNAL on I/O error or if the DeletionIndex can't be repaired.
  libtextclassifier3::Status InitializeExistingDeletionIndex();

  // Returns the number of leading DeletionIndexEntries that point to offsets
  // within the DeletionLog, i.e. the number of entries to keep after
  // truncating the DeletionIndexEntries that point past the end of the
  // DeletionLog.
  //
  // Returns:
  //   The number of DeletionIndexEntries within the DeletionLog on success.
  //   INTERNAL on I/O error.
  libtextclassifier3::StatusOr<int32_t>
  GetNumDeletionIndexEntriesWithinDeletionLog() const;

  // Verifies that the offset in entry points to a valid DeletionEvent in the
  // DeletionLog, and that entry matches the DeletionIndexEntry created from
  // that DeletionEvent.
  //
  // Returns:
  //   OK if entry is consistent with its DeletionEvent.
  //   INTERNAL if entry doesn't match its DeletionEvent, or on I/O error.
  //   Any error from reading the DeletionEvent from the DeletionLog.
  libtextclassifier3::Status VerifyDeletionIndexEntry(
      const DeletionIndexEntry& entry) const;

  // Resets the DeletionIndex and regenerates it from the DeletionLog.
  //
  // Returns:
  //   OK on success.
  //   INTERNAL on I/O error.
  libtextclassifier3::Status RegenerateDeletionIndex();

  // Appends a DeletionIndexEntry to the DeletionIndex for every DeletionEvent
  // that the iterator advances over.
  //
  // Returns:
  //   OK on success.
  //   INTERNAL on I/O error.
  libtextclassifier3::Status AppendDeletionIndexEntries(
      PortableFileBackedProtoLog<DeletionEvent>::Iterator* iterator);

  // Appends DeletionIndexEntries for the DeletionEvents after the one pointed
  // to by the last DeletionIndexEntry, or for all DeletionEvents if the
  // DeletionIndex is empty. Verifies the last DeletionIndexEntry first.
  //
  // This only repairs DeletionIndexEntries missing from the end of the
  // DeletionIndex, which is all that a failed Append can leave missing.
  //
  // Returns:
  //   OK on success.
  //   INTERNAL if the last DeletionIndexEntry doesn't match its DeletionEvent,
  //     or on I/O error.
  //   Any error from reading the last DeletionEvent from the DeletionLog.
  libtextclassifier3::Status AppendMissingDeletionIndexEntries();

  // Resets the unique_ptr to the DeletionIndex, deletes the underlying file,
  // and re-creates a new, empty instance of the DeletionIndex.
  //
  // Returns:
  //   OK on success.
  //   INTERNAL on I/O error.
  libtextclassifier3::Status ResetDeletionIndex();

  // Returns:
  //   OK if the DeletionStore is initialized.
  //   FAILED_PRECONDITION otherwise, e.g. after a failed Optimize left
  //     deletion_log_ or deletion_index_ null.
  libtextclassifier3::Status CheckInitialized() const;

  // Calls AppendMissingDeletionIndexEntries() if
  // deletion_index_missing_trailing_entries_ is true, and clears it on
  // success.
  //
  // Returns:
  //   OK if no DeletionIndexEntries were missing or they were all appended.
  //   Any error from AppendMissingDeletionIndexEntries().
  libtextclassifier3::Status AppendMissingDeletionIndexEntriesIfNeeded();

  // Implementation of Get. Returns up to max_events DeletionEvents that match
  // timestamp_ms and schemas as described in Get, in the order they were put.
  //
  // Returns:
  //   A vector of matching DeletionEvents on success.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized, or if the
  //     DeletionIndex is missing trailing DeletionIndexEntries.
  //   INTERNAL on I/O error.
  libtextclassifier3::StatusOr<std::vector<DeletionEvent>> InternalGet(
      int64_t timestamp_ms, const std::unordered_set<std::string>& schemas,
      int64_t max_events) const;

  // Returns:
  //   OK if the DeletionStore is initialized and the DeletionIndex isn't
  //     missing trailing DeletionIndexEntries, so it can be read.
  //   FAILED_PRECONDITION otherwise.
  libtextclassifier3::Status CheckReadable() const;

  // Calls visit on each DeletionEvent with
  // min_timestamp_ms < deletion_timestamp_ms <= max_timestamp_ms whose
  // schema is in schemas (or any schema if schemas is empty), in the order
  // they were put, or in reverse order if reverse is true. Stops early when
  // visit returns false.
  //
  // Returns:
  //   OK on success, including when visit stops early.
  //   FAILED_PRECONDITION if the DeletionStore is not initialized, or if the
  //     DeletionIndex is missing trailing DeletionIndexEntries.
  //   INTERNAL on I/O error.
  libtextclassifier3::Status VisitDeletionEvents(
      int64_t min_timestamp_ms, int64_t max_timestamp_ms,
      const std::unordered_set<std::string>& schemas, bool reverse,
      const std::function<bool(DeletionEvent&&)>& visit) const;

  // Where the DeletionStore files ended up after SwapInOptimizedFiles().
  enum class SwapOutcome {
    // The optimized files from temp_dir are now in base_dir.
    kSwapped,
    // The swap failed, but base_dir still (or again) holds the old files.
    kRestored,
    // The swap failed and the old files couldn't be moved back, so they are
    // left in temp_dir and base_dir is empty.
    kStranded,
  };

  // Swaps the optimized files in temp_dir into base_dir. If SwapFiles fails
  // partway and base_dir is gone, moves the old files back from temp_dir. If
  // that fails too, leaves them in temp_dir and recreates an empty base_dir.
  // Otherwise, deletes temp_dir.
  //
  // Returns:
  //   The SwapOutcome on success.
  //   INTERNAL if base_dir is gone and couldn't be recreated.
  libtextclassifier3::StatusOr<SwapOutcome> SwapInOptimizedFiles(
      const std::string& temp_dir);

  // Fixes up the cutoff that Initialize() loaded at the end of Optimize, so
  // that it is at least lower_bound_ms and still needs a reset if it did
  // before the swap. Persists it if it changed.
  void RestoreCutoffAfterOptimize(SwapOutcome outcome,
                                  bool previous_cutoff_needs_reset,
                                  int64_t lower_bound_ms);

  // Reads the DeletionStoreInfo from dir.
  //
  // Returns:
  //   The DeletionStoreInfo on success.
  //   NOT_FOUND if the file doesn't exist or is empty.
  //   INTERNAL on I/O error or if the file is corrupted.
  libtextclassifier3::StatusOr<DeletionStoreInfo> ReadInfo(
      const std::string& dir) const;

  // Writes info to dir. The info is first written to a temporary file, which
  // is then renamed over the existing file, so that if writing fails or is
  // interrupted, the previous DeletionStoreInfo (and its cutoff_timestamp_ms
  // lower bound) stays intact.
  //
  // Returns:
  //   OK on success.
  //   INTERNAL on I/O error.
  libtextclassifier3::Status WriteInfo(const std::string& dir,
                                       const DeletionStoreInfo& info) const;

  const Filesystem* const filesystem_;
  const std::string base_dir_;

  // Compression options for the DeletionLog.
  const int32_t compression_level_;
  const uint32_t compression_threshold_bytes_;
  const int32_t compression_mem_level_;
  const bool enable_compression_mem_level_;

  // Whether deletion_log_ and deletion_index_ are both valid. Public methods
  // return FAILED_PRECONDITION and the destructor skips persisting to disk if
  // this is false, e.g. if a failed Optimize couldn't re-initialize.
  bool initialized_ = false;

  // Whether the DeletionIndex may be missing DeletionIndexEntries for the last
  // DeletionEvents in the DeletionLog, because appending them failed. Every
  // DeletionIndexEntry it has is still valid. While this is true, the
  // DeletionIndex must not be searched or appended to until the missing
  // DeletionIndexEntries are appended. If initialized_ is true and this is
  // false, deletion_index_ has exactly one DeletionIndexEntry per
  // DeletionEvent.
  bool deletion_index_missing_trailing_entries_ = false;

  // The ground truth log of DeletionEvents.
  std::unique_ptr<PortableFileBackedProtoLog<DeletionEvent>> deletion_log_;

  // Derived from deletion_log_. Holds one DeletionIndexEntry per DeletionEvent,
  // in the same order as deletion_log_.
  std::unique_ptr<FileBackedVector<DeletionIndexEntry>> deletion_index_;

  // The last persisted DeletionStoreInfo, or the default instance if there is
  // none.
  DeletionStoreInfo info_;

  // Whether the cutoff in info_ can't be trusted until ResetCutoff() is called.
  bool cutoff_needs_reset_ = false;
};

}  // namespace lib
}  // namespace icing

#endif  // ICING_STORE_DELETION_STORE_H_
