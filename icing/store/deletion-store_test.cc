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

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "icing/text_classifier/lib3/utils/hash/farmhash.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "icing/absl_ports/str_cat.h"
#include "icing/file/file-backed-vector.h"
#include "icing/file/filesystem.h"
#include "icing/file/memory-mapped-file.h"
#include "icing/file/mock-filesystem.h"
#include "icing/file/portable-file-backed-proto-log.h"
#include "icing/portable/equals-proto.h"
#include "icing/portable/gzip_stream.h"
#include "icing/proto/deletion.pb.h"
#include "icing/store/deletion-index-entry.h"
#include "icing/store/deletion-log-creator.h"
#include "icing/store/document-change.h"
#include "icing/testing/common-matchers.h"
#include "icing/testing/tmp-directory.h"
#include "icing/util/data-loss.h"

namespace icing {
namespace lib {

namespace {

using ::icing::lib::portable_equals_proto::EqualsProto;
using ::testing::_;
using ::testing::AnyNumber;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsFalse;
using ::testing::IsTrue;
using ::testing::NotNull;
using ::testing::Optional;
using ::testing::Return;
using ::testing::StartsWith;
using ::testing::StrEq;

// DeletionIndexEntries store timestamps in minutes, so tests use timestamps
// that are multiples of (or offsets within) a minute to avoid truncating them
// all to 0.
constexpr int64_t kMillisPerMinute = 60 * 1000;

DeletionEvent CreateDeletionEvent(const std::string& uri,
                                  const std::string& schema,
                                  int64_t deletion_timestamp_ms,
                                  int64_t update_timestamp_ms) {
  DeletionEvent deletion_event;
  deletion_event.set_name_space("namespace");
  deletion_event.set_uri(uri);
  deletion_event.set_schema(schema);
  deletion_event.set_deletion_timestamp_ms(deletion_timestamp_ms);
  deletion_event.set_last_update_timestamp_ms(update_timestamp_ms);
  return deletion_event;
}

DeletionIndexEntry ExpectedDeletionIndexEntry(
    const DeletionEvent& deletion_event, int64_t offset) {
  return DeletionIndexEntry(
      offset,
      static_cast<int32_t>(deletion_event.deletion_timestamp_ms() /
                           (60 * 1000)),
      static_cast<int32_t>(deletion_event.last_update_timestamp_ms() /
                           (60 * 1000)),
      tc3farmhash::Fingerprint32(deletion_event.schema()));
}

class DeletionStoreTest : public ::testing::Test {
 protected:
  void SetUp() override {
    base_dir_ = GetTestTempDir() + "/deletion_store_test";
    filesystem_.DeleteDirectoryRecursively(base_dir_.c_str());
    ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(base_dir_.c_str()));
  }

  void TearDown() override {
    filesystem_.DeleteDirectoryRecursively(base_dir_.c_str());
    filesystem_.DeleteDirectoryRecursively(OptimizeTempDir().c_str());
    filesystem_.DeleteDirectoryRecursively(
        absl_ports::StrCat(OptimizeTempDir(), ".tmp").c_str());
  }

  // The temporary directory that Optimize builds the new DeletionStore in.
  std::string OptimizeTempDir() const {
    return absl_ports::StrCat(base_dir_, "_optimize_tmp");
  }

  // Returns a SwapFiles action that does the first two renames of
  // Filesystem::SwapFiles, then fails as if the last rename failed. This leaves
  // the old files in `one` and no directory at `two`.
  auto PartialSwapAction() {
    return [this](const char* one, const char* two) {
      std::string tmp = absl_ports::StrCat(one, ".tmp");
      EXPECT_TRUE(filesystem_.RenameFile(one, tmp.c_str()));
      EXPECT_TRUE(filesystem_.RenameFile(two, one));
      return false;
    };
  }

  libtextclassifier3::StatusOr<DeletionStore::CreateResult> CreateStore() {
    return DeletionStore::Create(&filesystem_, base_dir_, kCompressionLevel,
                                 kCompressionThresholdBytes,
                                 protobuf_ports::kDefaultMemLevel);
  }

  std::string DeletionStoreInfoPath() const {
    return absl_ports::StrCat(base_dir_, "/",
                              DeletionStore::GetDeletionStoreInfoFilename());
  }

  // Corrupts the DeletionLog's contents and sets its dirty flag, so that the
  // recomputed log checksum doesn't match and the DeletionLog throws out all of
  // its data on the next initialization.
  void CorruptDeletionLog() {
    using Header = PortableFileBackedProtoLog<DeletionEvent>::Header;
    std::string deletion_log_path = absl_ports::StrCat(
        base_dir_, "/", DeletionLogCreator::GetDeletionLogFilename());
    std::string garbage = "garbage";
    ASSERT_TRUE(filesystem_.PWrite(
        deletion_log_path.c_str(),
        PortableFileBackedProtoLog<DeletionEvent>::kHeaderReservedBytes,
        garbage.data(), garbage.size()));
    Header header;
    ASSERT_TRUE(filesystem_.PRead(deletion_log_path.c_str(), &header,
                                  sizeof(Header), /*offset=*/0));
    header.SetDirtyFlag(true);
    header.UpdateHeaderChecksums();
    ASSERT_TRUE(filesystem_.PWrite(deletion_log_path.c_str(), /*offset=*/0,
                                   &header, sizeof(Header)));
  }

  std::string DeletionIndexPath() const {
    return absl_ports::StrCat(base_dir_, "/",
                              DeletionStore::GetDeletionIndexFilename());
  }

  // Writes the DeletionEvents directly into the DeletionLog, bypassing the
  // DeletionStore, and returns their offsets.
  libtextclassifier3::StatusOr<std::vector<int64_t>> WriteToDeletionLog(
      const std::vector<DeletionEvent>& deletion_events) {
    ICING_ASSIGN_OR_RETURN(
        DeletionLogCreator::CreateResult create_result,
        DeletionLogCreator::Create(&filesystem_, base_dir_, kCompressionLevel,
                                   kCompressionThresholdBytes,
                                   protobuf_ports::kDefaultMemLevel));
    std::unique_ptr<PortableFileBackedProtoLog<DeletionEvent>> deletion_log =
        std::move(create_result.log_create_result.proto_log);
    std::vector<int64_t> offsets;
    for (const DeletionEvent& deletion_event : deletion_events) {
      ICING_ASSIGN_OR_RETURN(int64_t offset,
                             deletion_log->WriteProto(deletion_event));
      offsets.push_back(offset);
    }
    ICING_RETURN_IF_ERROR(deletion_log->PersistToDisk());
    return offsets;
  }

  // Sets the DeletionLog header's last issued timestamp directly, bypassing
  // the DeletionStore.
  libtextclassifier3::Status SetDeletionLogLastIssuedTimestampMs(
      int64_t timestamp_ms) {
    ICING_ASSIGN_OR_RETURN(
        DeletionLogCreator::CreateResult create_result,
        DeletionLogCreator::Create(&filesystem_, base_dir_, kCompressionLevel,
                                   kCompressionThresholdBytes,
                                   protobuf_ports::kDefaultMemLevel));
    std::unique_ptr<PortableFileBackedProtoLog<DeletionEvent>> deletion_log =
        std::move(create_result.log_create_result.proto_log);
    deletion_log->SetLastIssuedTimestampMs(timestamp_ms);
    return deletion_log->PersistToDisk();
  }

  // Overwrites the DeletionIndex file with the given DeletionIndexEntries.
  libtextclassifier3::Status WriteDeletionIndex(
      const std::vector<DeletionIndexEntry>& entries) {
    ICING_RETURN_IF_ERROR(FileBackedVector<DeletionIndexEntry>::Delete(
        filesystem_, DeletionIndexPath()));
    ICING_ASSIGN_OR_RETURN(
        std::unique_ptr<FileBackedVector<DeletionIndexEntry>> deletion_index,
        FileBackedVector<DeletionIndexEntry>::Create(
            filesystem_, DeletionIndexPath(),
            MemoryMappedFile::READ_WRITE_AUTO_SYNC));
    for (const DeletionIndexEntry& entry : entries) {
      ICING_RETURN_IF_ERROR(deletion_index->Append(entry));
    }
    return deletion_index->PersistToDisk();
  }

  // Reads all DeletionIndexEntries from the DeletionIndex file.
  libtextclassifier3::StatusOr<std::vector<DeletionIndexEntry>>
  ReadDeletionIndex() {
    ICING_ASSIGN_OR_RETURN(
        std::unique_ptr<FileBackedVector<DeletionIndexEntry>> deletion_index,
        FileBackedVector<DeletionIndexEntry>::Create(
            filesystem_, DeletionIndexPath(),
            MemoryMappedFile::READ_WRITE_AUTO_SYNC));
    return std::vector<DeletionIndexEntry>(
        deletion_index->array(),
        deletion_index->array() + deletion_index->num_elements());
  }

  struct LogContents {
    std::vector<DeletionEvent> events;
    std::vector<int64_t> offsets;
  };

  // Reads all DeletionEvents and their offsets from the DeletionLog file.
  libtextclassifier3::StatusOr<LogContents> ReadDeletionLog() {
    ICING_ASSIGN_OR_RETURN(
        DeletionLogCreator::CreateResult create_result,
        DeletionLogCreator::Create(&filesystem_, base_dir_, kCompressionLevel,
                                   kCompressionThresholdBytes,
                                   protobuf_ports::kDefaultMemLevel));
    std::unique_ptr<PortableFileBackedProtoLog<DeletionEvent>> deletion_log =
        std::move(create_result.log_create_result.proto_log);
    LogContents log_contents;
    PortableFileBackedProtoLog<DeletionEvent>::Iterator iterator =
        deletion_log->GetIterator();
    while (iterator.Advance().ok()) {
      ICING_ASSIGN_OR_RETURN(DeletionEvent deletion_event,
                             deletion_log->ReadProto(iterator.GetOffset()));
      log_contents.events.push_back(std::move(deletion_event));
      log_contents.offsets.push_back(iterator.GetOffset());
    }
    return log_contents;
  }

  static constexpr int32_t kCompressionLevel =
      PortableFileBackedProtoLog<DeletionEvent>::kDefaultCompressionLevel;
  static constexpr uint32_t kCompressionThresholdBytes =
      PortableFileBackedProtoLog<
          DeletionEvent>::kDefaultCompressionThresholdBytes;

  const Filesystem filesystem_;
  std::string base_dir_;
};

TEST_F(DeletionStoreTest, CreateWithNullFilesystemFails) {
  EXPECT_THAT(DeletionStore::Create(
                  /*filesystem=*/nullptr, base_dir_, kCompressionLevel,
                  kCompressionThresholdBytes, protobuf_ports::kDefaultMemLevel),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
}

TEST_F(DeletionStoreTest, CreateNewStoreCreatesDeletionLog) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store, NotNull());
  EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));

  std::string deletion_log_path = absl_ports::StrCat(
      base_dir_, "/", DeletionLogCreator::GetDeletionLogFilename());
  EXPECT_THAT(filesystem_.FileExists(deletion_log_path.c_str()), IsTrue());
}

TEST_F(DeletionStoreTest, CreateNewStoreCreatesDeletionIndex) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());

  std::string deletion_index_path = absl_ports::StrCat(
      base_dir_, "/", DeletionStore::GetDeletionIndexFilename());
  EXPECT_THAT(filesystem_.FileExists(deletion_index_path.c_str()), IsTrue());
}

TEST_F(DeletionStoreTest, PersistToDisk) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  ICING_EXPECT_OK(create_result.deletion_store->PersistToDisk());
}

TEST_F(DeletionStoreTest, DiscardDeletesBaseDirAndOptimizeTempDirs) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(
        CreateDeletionEvent("uri", "Email", /*deletion_timestamp_ms=*/10,
                            /*update_timestamp_ms=*/5)));
  }
  // Simulate temporary directories left behind by an interrupted Optimize.
  std::string swap_temp_dir = absl_ports::StrCat(OptimizeTempDir(), ".tmp");
  ASSERT_TRUE(
      filesystem_.CreateDirectoryRecursively(OptimizeTempDir().c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(swap_temp_dir.c_str()));

  ICING_EXPECT_OK(DeletionStore::Discard(filesystem_, base_dir_));

  EXPECT_THAT(filesystem_.DirectoryExists(base_dir_.c_str()), IsFalse());
  EXPECT_THAT(filesystem_.DirectoryExists(OptimizeTempDir().c_str()),
              IsFalse());
  EXPECT_THAT(filesystem_.DirectoryExists(swap_temp_dir.c_str()), IsFalse());
}

TEST_F(DeletionStoreTest, DiscardSucceedsIfDirectoriesDontExist) {
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(base_dir_.c_str()));

  ICING_EXPECT_OK(DeletionStore::Discard(filesystem_, base_dir_));

  EXPECT_THAT(filesystem_.DirectoryExists(base_dir_.c_str()), IsFalse());
}

TEST_F(DeletionStoreTest, RecreateStore) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->PersistToDisk());
  }

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store, NotNull());
  EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
  EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());
}

TEST_F(DeletionStoreTest, InitializeRegeneratesIfIndexIsEmpty) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/270000,
                                             /*update_timestamp_ms=*/210000);
  ICING_ASSERT_OK_AND_ASSIGN(std::vector<int64_t> offsets,
                             WriteToDeletionLog({event1, event2}));
  ICING_ASSERT_OK(WriteDeletionIndex({}));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
  }

  EXPECT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(
                  ElementsAre(ExpectedDeletionIndexEntry(event1, offsets[0]),
                              ExpectedDeletionIndexEntry(event2, offsets[1]))));
}

TEST_F(DeletionStoreTest, InitializeRegeneratesIfIndexDoesNotExist) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/270000,
                                             /*update_timestamp_ms=*/210000);
  ICING_ASSERT_OK_AND_ASSIGN(std::vector<int64_t> offsets,
                             WriteToDeletionLog({event1, event2}));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
  }

  EXPECT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(
                  ElementsAre(ExpectedDeletionIndexEntry(event1, offsets[0]),
                              ExpectedDeletionIndexEntry(event2, offsets[1]))));
}

TEST_F(DeletionStoreTest, InitializeAppendsMissingEntries) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/270000,
                                             /*update_timestamp_ms=*/210000);
  DeletionEvent event3 = CreateDeletionEvent("uri3", "schema1",
                                             /*deletion_timestamp_ms=*/360000,
                                             /*update_timestamp_ms=*/300000);
  ICING_ASSERT_OK_AND_ASSIGN(std::vector<int64_t> offsets,
                             WriteToDeletionLog({event1, event2, event3}));
  // Simulate the DeletionIndex missing the last two DeletionIndexEntries.
  ICING_ASSERT_OK(
      WriteDeletionIndex({ExpectedDeletionIndexEntry(event1, offsets[0])}));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());
  }

  EXPECT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(
                  ElementsAre(ExpectedDeletionIndexEntry(event1, offsets[0]),
                              ExpectedDeletionIndexEntry(event2, offsets[1]),
                              ExpectedDeletionIndexEntry(event3, offsets[2]))));
}

TEST_F(DeletionStoreTest, InitializeTruncatesEntriesPastEndOfLog) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  ICING_ASSERT_OK_AND_ASSIGN(std::vector<int64_t> offsets,
                             WriteToDeletionLog({event1}));
  // Simulate the DeletionLog having been rewound past the last two
  // DeletionIndexEntries.
  ICING_ASSERT_OK(WriteDeletionIndex(
      {ExpectedDeletionIndexEntry(event1, offsets[0]),
       DeletionIndexEntry(/*offset=*/1 << 20, /*deletion_timestamp_m=*/4,
                          /*last_update_timestamp_m=*/3, /*schema_fp=*/1),
       DeletionIndexEntry(/*offset=*/1 << 21, /*deletion_timestamp_m=*/6,
                          /*last_update_timestamp_m=*/5, /*schema_fp=*/2)}));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());
  }

  EXPECT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(
                  ElementsAre(ExpectedDeletionIndexEntry(event1, offsets[0]))));
}

TEST_F(DeletionStoreTest, InitializeRegeneratesIfAllEntriesArePastEndOfLog) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  ICING_ASSERT_OK_AND_ASSIGN(std::vector<int64_t> offsets,
                             WriteToDeletionLog({event1}));
  // Every DeletionIndexEntry points past the end of the non-empty DeletionLog.
  ICING_ASSERT_OK(WriteDeletionIndex(
      {DeletionIndexEntry(/*offset=*/1 << 20, /*deletion_timestamp_m=*/4,
                          /*last_update_timestamp_m=*/3, /*schema_fp=*/1),
       DeletionIndexEntry(/*offset=*/1 << 21, /*deletion_timestamp_m=*/6,
                          /*last_update_timestamp_m=*/5, /*schema_fp=*/2)}));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
  }

  EXPECT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(
                  ElementsAre(ExpectedDeletionIndexEntry(event1, offsets[0]))));
}

TEST_F(DeletionStoreTest, InitializeTruncatesAllEntriesForEmptyLog) {
  {
    // Create an empty DeletionLog.
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
  }
  ICING_ASSERT_OK(WriteDeletionIndex(
      {DeletionIndexEntry(/*offset=*/1 << 20, /*deletion_timestamp_m=*/2,
                          /*last_update_timestamp_m=*/1, /*schema_fp=*/1)}));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());
  }

  EXPECT_THAT(ReadDeletionIndex(), IsOkAndHolds(IsEmpty()));
}

TEST_F(DeletionStoreTest, InitializeRegeneratesIfLastEntryDoesNotMatch) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/270000,
                                             /*update_timestamp_ms=*/210000);
  ICING_ASSERT_OK_AND_ASSIGN(std::vector<int64_t> offsets,
                             WriteToDeletionLog({event1, event2}));
  // The last DeletionIndexEntry points to event2 but has the wrong schema
  // fingerprint.
  ICING_ASSERT_OK(WriteDeletionIndex(
      {ExpectedDeletionIndexEntry(event1, offsets[0]),
       DeletionIndexEntry(offsets[1], /*deletion_timestamp_m=*/4,
                          /*last_update_timestamp_m=*/3,
                          /*schema_fp=*/12345)}));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
  }

  EXPECT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(
                  ElementsAre(ExpectedDeletionIndexEntry(event1, offsets[0]),
                              ExpectedDeletionIndexEntry(event2, offsets[1]))));
}

TEST_F(DeletionStoreTest, InitializeRegeneratesIfIndexIsCorrupted) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  ICING_ASSERT_OK_AND_ASSIGN(std::vector<int64_t> offsets,
                             WriteToDeletionLog({event1}));
  ICING_ASSERT_OK(
      WriteDeletionIndex({ExpectedDeletionIndexEntry(event1, offsets[0])}));
  // Corrupt the DeletionIndex file so that its checksum no longer matches.
  std::string garbage = "garbage";
  ASSERT_TRUE(filesystem_.PWrite(DeletionIndexPath().c_str(),
                                 /*offset=*/0, garbage.data(), garbage.size()));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
  }

  EXPECT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(
                  ElementsAre(ExpectedDeletionIndexEntry(event1, offsets[0]))));
}

TEST_F(DeletionStoreTest, InitializeRegeneratesIndexOnCompleteDataLoss) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/270000,
                                             /*update_timestamp_ms=*/210000);
  ICING_ASSERT_OK_AND_ASSIGN(std::vector<int64_t> offsets,
                             WriteToDeletionLog({event1, event2}));
  {
    // Build a DeletionIndex that's consistent with the DeletionLog.
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
  }
  ASSERT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(
                  ElementsAre(ExpectedDeletionIndexEntry(event1, offsets[0]),
                              ExpectedDeletionIndexEntry(event2, offsets[1]))));

  // Corrupt the DeletionLog's contents and set its dirty flag, so that the
  // recomputed log checksum doesn't match and the DeletionLog throws out all
  // of its data on the next initialization.
  using Header = PortableFileBackedProtoLog<DeletionEvent>::Header;
  std::string deletion_log_path = absl_ports::StrCat(
      base_dir_, "/", DeletionLogCreator::GetDeletionLogFilename());
  std::string garbage = "garbage";
  ASSERT_TRUE(filesystem_.PWrite(
      deletion_log_path.c_str(),
      PortableFileBackedProtoLog<DeletionEvent>::kHeaderReservedBytes,
      garbage.data(), garbage.size()));
  Header header;
  ASSERT_TRUE(filesystem_.PRead(deletion_log_path.c_str(), &header,
                                sizeof(Header), /*offset=*/0));
  header.SetDirtyFlag(true);
  header.UpdateHeaderChecksums();
  ASSERT_TRUE(filesystem_.PWrite(deletion_log_path.c_str(), /*offset=*/0,
                                 &header, sizeof(Header)));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.data_loss, Eq(DataLoss::COMPLETE));
    // The existing DeletionIndex was thrown out and regenerated, which counts
    // as a recovery since this isn't a new DeletionLog.
    EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
  }

  // The DeletionLog is now empty, so the regenerated DeletionIndex should be
  // too.
  EXPECT_THAT(ReadDeletionIndex(), IsOkAndHolds(IsEmpty()));
}

TEST_F(DeletionStoreTest, CreateResetsPreexistingIndexWhenLogIsNew) {
  std::string deletion_index_path = absl_ports::StrCat(
      base_dir_, "/", DeletionStore::GetDeletionIndexFilename());

  // Write some entries into an existing DeletionIndex file.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<FileBackedVector<DeletionIndexEntry>> deletion_index,
        FileBackedVector<DeletionIndexEntry>::Create(
            filesystem_, deletion_index_path,
            MemoryMappedFile::READ_WRITE_AUTO_SYNC));
    ICING_ASSERT_OK(deletion_index->Append(DeletionIndexEntry(
        /*offset=*/0, /*deletion_timestamp_m=*/1,
        /*last_update_timestamp_m=*/1, /*schema_fp=*/123)));
    ICING_ASSERT_OK(deletion_index->Append(DeletionIndexEntry(
        /*offset=*/100, /*deletion_timestamp_m=*/2,
        /*last_update_timestamp_m=*/2, /*schema_fp=*/456)));
    ICING_ASSERT_OK(deletion_index->PersistToDisk());
  }
  // Sanity check that the entries were persisted, so that reloading the file
  // without deleting it would see them.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<FileBackedVector<DeletionIndexEntry>> deletion_index,
        FileBackedVector<DeletionIndexEntry>::Create(
            filesystem_, deletion_index_path,
            MemoryMappedFile::READ_WRITE_AUTO_SYNC));
    ASSERT_THAT(deletion_index->num_elements(), Eq(2));
  }

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.deletion_store, NotNull());
    EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());
  }

  // The old DeletionIndex file should have been deleted and replaced with a
  // new, empty DeletionIndex.
  ASSERT_THAT(filesystem_.FileExists(deletion_index_path.c_str()), IsTrue());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<FileBackedVector<DeletionIndexEntry>> deletion_index,
      FileBackedVector<DeletionIndexEntry>::Create(
          filesystem_, deletion_index_path,
          MemoryMappedFile::READ_WRITE_AUTO_SYNC));
  EXPECT_THAT(deletion_index->num_elements(), Eq(0));
}

TEST_F(DeletionStoreTest, CreateFailsIfDeletionIndexCannotBeReset) {
  // Put a directory at the DeletionIndex path so that deleting the old
  // DeletionIndex file fails.
  std::string deletion_index_path = absl_ports::StrCat(
      base_dir_, "/", DeletionStore::GetDeletionIndexFilename());
  ASSERT_THAT(filesystem_.CreateDirectory(deletion_index_path.c_str()),
              IsTrue());

  libtextclassifier3::StatusOr<DeletionStore::CreateResult> create_result_or =
      CreateStore();
  EXPECT_THAT(create_result_or,
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  EXPECT_THAT(create_result_or.status().error_message(),
              HasSubstr("Failed to regenerate DeletionIndex."));
}

TEST_F(DeletionStoreTest, PutWritesToDeletionLogAndDeletionIndex) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema1", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema2",
      /*deletion_timestamp_ms=*/4 * kMillisPerMinute + 30000,
      /*update_timestamp_ms=*/3 * kMillisPerMinute + 30000);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
    ICING_ASSERT_OK(create_result.deletion_store->Put(event2));
  }

  ICING_ASSERT_OK_AND_ASSIGN(LogContents log_contents, ReadDeletionLog());
  EXPECT_THAT(log_contents.events,
              ElementsAre(EqualsProto(event1), EqualsProto(event2)));
  EXPECT_THAT(
      ReadDeletionIndex(),
      IsOkAndHolds(ElementsAre(
          ExpectedDeletionIndexEntry(event1, log_contents.offsets[0]),
          ExpectedDeletionIndexEntry(event2, log_contents.offsets[1]))));
}

TEST_F(DeletionStoreTest, PutAfterReinitialize) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema1", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema2",
      /*deletion_timestamp_ms=*/4 * kMillisPerMinute + 30000,
      /*update_timestamp_ms=*/3 * kMillisPerMinute + 30000);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
  }
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
    EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());
    ICING_ASSERT_OK(create_result.deletion_store->Put(event2));
  }

  ICING_ASSERT_OK_AND_ASSIGN(LogContents log_contents, ReadDeletionLog());
  EXPECT_THAT(log_contents.events,
              ElementsAre(EqualsProto(event1), EqualsProto(event2)));
  EXPECT_THAT(
      ReadDeletionIndex(),
      IsOkAndHolds(ElementsAre(
          ExpectedDeletionIndexEntry(event1, log_contents.offsets[0]),
          ExpectedDeletionIndexEntry(event2, log_contents.offsets[1]))));
}

TEST_F(DeletionStoreTest, PutRejectsDeletionEventFromEarlierMinute) {
  // 2 minutes and 1 minute respectively.
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/1000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/60000,
                                             /*update_timestamp_ms=*/1000);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
    EXPECT_THAT(create_result.deletion_store->Put(event2),
                StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));
  }

  // The rejected DeletionEvent should not have been written anywhere.
  ICING_ASSERT_OK_AND_ASSIGN(LogContents log_contents, ReadDeletionLog());
  EXPECT_THAT(log_contents.events, ElementsAre(EqualsProto(event1)));
  EXPECT_THAT(ReadDeletionIndex(),
              IsOkAndHolds(ElementsAre(ExpectedDeletionIndexEntry(
                  event1, log_contents.offsets[0]))));
}

TEST_F(DeletionStoreTest, PutRejectsEarlierMinuteAfterReinitialize) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/1000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/60000,
                                             /*update_timestamp_ms=*/1000);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
  }
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->Put(event2),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));
}

TEST_F(DeletionStoreTest, PutAcceptsNonDecreasingDeletionTimestamps) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/61000,
                                             /*update_timestamp_ms=*/1000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/61000,
                                             /*update_timestamp_ms=*/1000);
  DeletionEvent event3 = CreateDeletionEvent("uri3", "schema3",
                                             /*deletion_timestamp_ms=*/90000,
                                             /*update_timestamp_ms=*/1000);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  ICING_EXPECT_OK(create_result.deletion_store->Put(event1));
  // Equal deletion timestamp.
  ICING_EXPECT_OK(create_result.deletion_store->Put(event2));
  // Later deletion timestamp within the same minute.
  ICING_EXPECT_OK(create_result.deletion_store->Put(event3));
}

TEST_F(DeletionStoreTest, GetFromEmptyStore) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->Get(/*timestamp_ms=*/0,
                                                /*schemas=*/{}),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(DeletionStoreTest, GetReturnsEventsDeletedAfterTimestamp) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema", /*deletion_timestamp_ms=*/6 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));

  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                                  /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event1), EqualsProto(event2),
                                       EqualsProto(event3))));
  EXPECT_THAT(
      deletion_store->Get(/*timestamp_ms=*/3 * kMillisPerMinute,
                          /*schemas=*/{}),
      IsOkAndHolds(ElementsAre(EqualsProto(event2), EqualsProto(event3))));
  // A deletion at exactly the timestamp is not returned.
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/4 * kMillisPerMinute,
                                  /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event3))));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/6 * kMillisPerMinute,
                                  /*schemas=*/{}),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(DeletionStoreTest, GetFiltersOutEventsWithinSameMinute) {
  // Both DeletionEvents have a deletion_timestamp_m of 2, so the
  // DeletionIndex alone can't tell them apart.
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute + 6000,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute + 54000,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));

  EXPECT_THAT(
      deletion_store->Get(/*timestamp_ms=*/2 * kMillisPerMinute + 30000,
                          /*schemas=*/{}),
      IsOkAndHolds(ElementsAre(EqualsProto(event2))));
}

TEST_F(DeletionStoreTest, GetIncludesDocumentsUpdatedAfterTimestamp) {
  // Updated before the timestamp.
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/5 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  // Updated at exactly the timestamp.
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/5 * kMillisPerMinute,
      /*update_timestamp_ms=*/3 * kMillisPerMinute);
  // Updated after the timestamp, but within the same minute.
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema", /*deletion_timestamp_ms=*/5 * kMillisPerMinute,
      /*update_timestamp_ms=*/3 * kMillisPerMinute + 30000);
  // Updated after the timestamp.
  DeletionEvent event4 = CreateDeletionEvent(
      "uri4", "schema", /*deletion_timestamp_ms=*/5 * kMillisPerMinute,
      /*update_timestamp_ms=*/4 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));
  ICING_ASSERT_OK(deletion_store->Put(event4));

  // The last update timestamp doesn't matter, since a document updated after
  // the timestamp may have also existed before it.
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/3 * kMillisPerMinute,
                                  /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event1), EqualsProto(event2),
                                       EqualsProto(event3),
                                       EqualsProto(event4))));
}

TEST_F(DeletionStoreTest, GetFiltersBySchema) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema1", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema2", /*deletion_timestamp_ms=*/3 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema3", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));

  EXPECT_THAT(
      deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                          /*schemas=*/{"schema1", "schema3"}),
      IsOkAndHolds(ElementsAre(EqualsProto(event1), EqualsProto(event3))));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                                  /*schemas=*/{"nonexistent"}),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(DeletionStoreTest, GetAfterReinitialize) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
    ICING_ASSERT_OK(create_result.deletion_store->Put(event2));
  }

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->Get(
                  /*timestamp_ms=*/3 * kMillisPerMinute, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event2))));
}

DocumentChange MakeDocumentChange(std::string uri, std::string schema,
                                  int64_t operation_timestamp_ms) {
  return DocumentChange{.name_space = "namespace",
                        .schema = std::move(schema),
                        .uri = std::move(uri),
                        .operation_timestamp_ms = operation_timestamp_ms};
}

TEST_F(DeletionStoreTest, GetDocumentChangesFromEmptyStore) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      create_result.deletion_store->GetDocumentChanges(
          /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/10));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_FALSE(result.has_more_changes());
}

TEST_F(DeletionStoreTest, GetDocumentChangesReturnsDeletionsAfterTimestamp) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  // Added after timestamp 3 minutes and then deleted.
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema", /*deletion_timestamp_ms=*/5 * kMillisPerMinute,
      /*update_timestamp_ms=*/3 * kMillisPerMinute + 1);
  DeletionEvent event4 = CreateDeletionEvent(
      "uri4", "schema", /*deletion_timestamp_ms=*/6 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));
  ICING_ASSERT_OK(deletion_store->Put(event4));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      deletion_store->GetDocumentChanges(
          /*timestamp_ms=*/3 * kMillisPerMinute + 1, /*schemas=*/{},
          /*max_changes=*/10));
  EXPECT_THAT(
      result.changes,
      ElementsAre(MakeDocumentChange("uri2", "schema", 4 * kMillisPerMinute),
                  MakeDocumentChange("uri3", "schema", 5 * kMillisPerMinute),
                  MakeDocumentChange("uri4", "schema", 6 * kMillisPerMinute)));
  EXPECT_FALSE(result.has_more_changes());

  // uri3 was last updated after timestamp 3 minutes, but its deletion is still
  // returned, e.g. in case it was re-put with the same uri after the caller
  // saw an earlier version.
  ICING_ASSERT_OK_AND_ASSIGN(
      result, deletion_store->GetDocumentChanges(
                  /*timestamp_ms=*/3 * kMillisPerMinute, /*schemas=*/{},
                  /*max_changes=*/10));
  EXPECT_THAT(
      result.changes,
      ElementsAre(MakeDocumentChange("uri2", "schema", 4 * kMillisPerMinute),
                  MakeDocumentChange("uri3", "schema", 5 * kMillisPerMinute),
                  MakeDocumentChange("uri4", "schema", 6 * kMillisPerMinute)));
  EXPECT_FALSE(result.has_more_changes());

  // A deletion at exactly the timestamp is not returned.
  ICING_ASSERT_OK_AND_ASSIGN(
      result, deletion_store->GetDocumentChanges(
                  /*timestamp_ms=*/6 * kMillisPerMinute, /*schemas=*/{},
                  /*max_changes=*/10));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_FALSE(result.has_more_changes());
}

TEST_F(DeletionStoreTest, FindLastDeletionTimestampMsEmptyStore) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/0,
                  /*max_timestamp_ms=*/10 * kMillisPerMinute,
                  /*schemas=*/{}),
              IsOkAndHolds(Eq(std::nullopt)));
}

// Returns the newest deletion at or before max_timestamp_ms, checking exact
// timestamps within the same minute.
TEST_F(DeletionStoreTest,
       FindLastDeletionTimestampMsReturnsNewestAtOrBeforeMaxTimestamp) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema1", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema2", /*deletion_timestamp_ms=*/3 * kMillisPerMinute + 10,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema1", /*deletion_timestamp_ms=*/3 * kMillisPerMinute + 20,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));

  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/0,
                  /*max_timestamp_ms=*/10 * kMillisPerMinute,
                  /*schemas=*/{}),
              IsOkAndHolds(Optional(3 * kMillisPerMinute + 20)));
  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/0,
                  /*max_timestamp_ms=*/3 * kMillisPerMinute + 19,
                  /*schemas=*/{}),
              IsOkAndHolds(Optional(3 * kMillisPerMinute + 10)));
  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/0,
                  /*max_timestamp_ms=*/3 * kMillisPerMinute + 9,
                  /*schemas=*/{}),
              IsOkAndHolds(Optional(2 * kMillisPerMinute)));
}

// Deletions at or before timestamp_ms don't count.
TEST_F(DeletionStoreTest,
       FindLastDeletionTimestampMsExcludesDeletionsAtOrBeforeTimestamp) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema1", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema2", /*deletion_timestamp_ms=*/3 * kMillisPerMinute + 10,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema1", /*deletion_timestamp_ms=*/3 * kMillisPerMinute + 20,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));

  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/2 * kMillisPerMinute,
                  /*max_timestamp_ms=*/3 * kMillisPerMinute + 9,
                  /*schemas=*/{}),
              IsOkAndHolds(Eq(std::nullopt)));
  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/3 * kMillisPerMinute + 20,
                  /*max_timestamp_ms=*/10 * kMillisPerMinute,
                  /*schemas=*/{}),
              IsOkAndHolds(Eq(std::nullopt)));
}

// An empty range has no deletions.
TEST_F(DeletionStoreTest, FindLastDeletionTimestampMsEmptyRange) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema1", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema2", /*deletion_timestamp_ms=*/3 * kMillisPerMinute + 10,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema1", /*deletion_timestamp_ms=*/3 * kMillisPerMinute + 20,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));

  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/10 * kMillisPerMinute,
                  /*max_timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(Eq(std::nullopt)));
}

// Only deletions of the given schemas count.
TEST_F(DeletionStoreTest, FindLastDeletionTimestampMsFiltersBySchema) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema1", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema2", /*deletion_timestamp_ms=*/3 * kMillisPerMinute + 10,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema1", /*deletion_timestamp_ms=*/3 * kMillisPerMinute + 20,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));

  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/0,
                  /*max_timestamp_ms=*/10 * kMillisPerMinute,
                  /*schemas=*/{"schema2"}),
              IsOkAndHolds(Optional(3 * kMillisPerMinute + 10)));
  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/0,
                  /*max_timestamp_ms=*/3 * kMillisPerMinute + 19,
                  /*schemas=*/{"schema1"}),
              IsOkAndHolds(Optional(2 * kMillisPerMinute)));
  EXPECT_THAT(deletion_store->FindLastDeletionTimestampMs(
                  /*timestamp_ms=*/0,
                  /*max_timestamp_ms=*/10 * kMillisPerMinute,
                  /*schemas=*/{"nonexistent"}),
              IsOkAndHolds(Eq(std::nullopt)));
}

TEST_F(DeletionStoreTest, GetDocumentChangesFiltersBySchema) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema1", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema2", /*deletion_timestamp_ms=*/3 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema3", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      deletion_store->GetDocumentChanges(
          /*timestamp_ms=*/1 * kMillisPerMinute,
          /*schemas=*/{"schema1", "schema3"}, /*max_changes=*/10));
  EXPECT_THAT(
      result.changes,
      ElementsAre(MakeDocumentChange("uri1", "schema1", 2 * kMillisPerMinute),
                  MakeDocumentChange("uri3", "schema3", 4 * kMillisPerMinute)));

  ICING_ASSERT_OK_AND_ASSIGN(
      result, deletion_store->GetDocumentChanges(
                  /*timestamp_ms=*/1 * kMillisPerMinute,
                  /*schemas=*/{"nonexistent"}, /*max_changes=*/10));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_FALSE(result.has_more_changes());
}

TEST_F(DeletionStoreTest, GetDocumentChangesPagination) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/3 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema", /*deletion_timestamp_ms=*/3 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event4 = CreateDeletionEvent(
      "uri4", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  // Filtered out by schema, so it doesn't count as a remaining change.
  DeletionEvent event5 = CreateDeletionEvent(
      "uri5", "other", /*deletion_timestamp_ms=*/5 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));
  ICING_ASSERT_OK(deletion_store->Put(event4));
  ICING_ASSERT_OK(deletion_store->Put(event5));

  // The page size is strictly respected, so the first page ends at uri2 even
  // though uri3 shares its timestamp.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      deletion_store->GetDocumentChanges(
          /*timestamp_ms=*/1 * kMillisPerMinute, /*schemas=*/{"schema"},
          /*max_changes=*/2));
  EXPECT_THAT(
      result.changes,
      ElementsAre(MakeDocumentChange("uri1", "schema", 2 * kMillisPerMinute),
                  MakeDocumentChange("uri2", "schema", 3 * kMillisPerMinute)));
  EXPECT_THAT(result.next_change_timestamp_ms, Optional(3 * kMillisPerMinute));

  ICING_ASSERT_OK_AND_ASSIGN(result,
                             deletion_store->GetDocumentChanges(
                                 /*timestamp_ms=*/3 * kMillisPerMinute - 1,
                                 /*schemas=*/{"schema"}, /*max_changes=*/2));
  EXPECT_THAT(
      result.changes,
      ElementsAre(MakeDocumentChange("uri2", "schema", 3 * kMillisPerMinute),
                  MakeDocumentChange("uri3", "schema", 3 * kMillisPerMinute)));
  EXPECT_THAT(result.next_change_timestamp_ms, Optional(4 * kMillisPerMinute));

  ICING_ASSERT_OK_AND_ASSIGN(result,
                             deletion_store->GetDocumentChanges(
                                 /*timestamp_ms=*/3 * kMillisPerMinute,
                                 /*schemas=*/{"schema"}, /*max_changes=*/2));
  EXPECT_THAT(result.changes, ElementsAre(MakeDocumentChange(
                                  "uri4", "schema", 4 * kMillisPerMinute)));
  EXPECT_FALSE(result.has_more_changes());
}

TEST_F(DeletionStoreTest, GetDocumentChangesZeroMaxChanges) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();

  // No changes at all.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      deletion_store->GetDocumentChanges(
          /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/0));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_FALSE(result.has_more_changes());

  // No changes are returned, but there are more changes.
  ICING_ASSERT_OK(deletion_store->Put(CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/0)));
  ICING_ASSERT_OK_AND_ASSIGN(
      result, deletion_store->GetDocumentChanges(
                  /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/0));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_THAT(result.next_change_timestamp_ms, Optional(2 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest, GetDocumentChangesNegativeMaxChanges) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->GetDocumentChanges(
                  /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/-1),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));
}

TEST_F(DeletionStoreTest, OptimizeEmptyStore) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  ICING_EXPECT_OK(create_result.deletion_store->Optimize(
      /*timestamp_ms=*/1 * kMillisPerMinute));
  EXPECT_THAT(create_result.deletion_store->Get(/*timestamp_ms=*/0,
                                                /*schemas=*/{}),
              IsOkAndHolds(IsEmpty()));
}

TEST_F(DeletionStoreTest, OptimizeWithNothingToPurge) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));

  ICING_ASSERT_OK(
      deletion_store->Optimize(/*timestamp_ms=*/2 * kMillisPerMinute - 1));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                                  /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event1))));
}

TEST_F(DeletionStoreTest, OptimizePurgesEventsDeletedAtOrBeforeTimestamp) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/1 * kMillisPerMinute,
      /*update_timestamp_ms=*/0);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute + 6000,
      /*update_timestamp_ms=*/0);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute + 30000,
      /*update_timestamp_ms=*/0);
  DeletionEvent event4 = CreateDeletionEvent(
      "uri4", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute + 54000,
      /*update_timestamp_ms=*/0);
  DeletionEvent event5 = CreateDeletionEvent(
      "uri5", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/0);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));
  ICING_ASSERT_OK(deletion_store->Put(event4));
  ICING_ASSERT_OK(deletion_store->Put(event5));

  // event2, event3 and event4 all have a deletion_timestamp_m of 2, but only
  // event2 and event3 were deleted at or before the timestamp.
  ICING_ASSERT_OK(deletion_store->Optimize(
      /*timestamp_ms=*/2 * kMillisPerMinute + 30000));

  EXPECT_THAT(
      deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
      IsOkAndHolds(ElementsAre(EqualsProto(event4), EqualsProto(event5))));
  EXPECT_THAT(filesystem_.DirectoryExists(
                  absl_ports::StrCat(base_dir_, "_optimize_tmp").c_str()),
              IsFalse());

  // The DeletionLog and DeletionIndex were rewritten with the remaining
  // DeletionEvents.
  create_result.deletion_store.reset();
  ICING_ASSERT_OK_AND_ASSIGN(LogContents log_contents, ReadDeletionLog());
  EXPECT_THAT(log_contents.events,
              ElementsAre(EqualsProto(event4), EqualsProto(event5)));
  EXPECT_THAT(
      ReadDeletionIndex(),
      IsOkAndHolds(ElementsAre(
          ExpectedDeletionIndexEntry(event4, log_contents.offsets[0]),
          ExpectedDeletionIndexEntry(event5, log_contents.offsets[1]))));
}

TEST_F(DeletionStoreTest, OptimizePurgesAllEvents) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/3 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));

  ICING_ASSERT_OK(
      deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                                  /*schemas=*/{}),
              IsOkAndHolds(IsEmpty()));

  // The DeletionStore is still usable after purging everything.
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK(deletion_store->Put(event3));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                                  /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event3))));
}

TEST_F(DeletionStoreTest, PutAndGetAfterOptimizeAndReinitialize) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema", /*deletion_timestamp_ms=*/6 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
    ICING_ASSERT_OK(create_result.deletion_store->Put(event2));
    ICING_ASSERT_OK(create_result.deletion_store->Optimize(
        /*timestamp_ms=*/3 * kMillisPerMinute));
    ICING_ASSERT_OK(create_result.deletion_store->Put(event3));
  }

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
  EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());
  EXPECT_THAT(
      create_result.deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                                        /*schemas=*/{}),
      IsOkAndHolds(ElementsAre(EqualsProto(event2), EqualsProto(event3))));
}

TEST_F(DeletionStoreTest, CallsAfterFailedOptimizeReturnFailedPrecondition) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));

  // Fail the swap after base_dir is moved away, then fail both restoring it and
  // recreating it so that Optimize returns before re-initializing.
  EXPECT_CALL(mock_filesystem, SwapFiles).WillOnce(PartialSwapAction());
  // Other calls use the default action.
  EXPECT_CALL(mock_filesystem, RenameFile).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem,
              RenameFile(StrEq(OptimizeTempDir()), StrEq(base_dir_)))
      .WillOnce(Return(false));
  EXPECT_CALL(mock_filesystem, CreateDirectoryRecursively).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, CreateDirectoryRecursively(StrEq(base_dir_)))
      .WillOnce(Return(false));
  EXPECT_THAT(deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  EXPECT_THAT(deletion_store->is_initialized(), IsFalse());

  EXPECT_THAT(deletion_store->Put(event2),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
  EXPECT_THAT(
      deletion_store->GetDocumentChanges(/*timestamp_ms=*/0, /*schemas=*/{},
                                         /*max_changes=*/10),
      StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
  EXPECT_THAT(deletion_store->PersistToDisk(),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
  EXPECT_THAT(deletion_store->GetMaxDeletionTimestampMs(),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
  EXPECT_THAT(deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
}

TEST_F(DeletionStoreTest, UninitializedStoreReturnsMaxCutoff) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->ResetCutoff(/*timestamp_ms=*/100));
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ASSERT_THAT(deletion_store->cutoff_needs_reset(), IsFalse());
  ASSERT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(100));

  // Fail the swap after base_dir is moved away, then fail both restoring it and
  // recreating it so that Optimize returns before re-initializing.
  EXPECT_CALL(mock_filesystem, SwapFiles).WillOnce(PartialSwapAction());
  // Other calls use the default action.
  EXPECT_CALL(mock_filesystem, RenameFile).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem,
              RenameFile(StrEq(OptimizeTempDir()), StrEq(base_dir_)))
      .WillOnce(Return(false));
  EXPECT_CALL(mock_filesystem, CreateDirectoryRecursively).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, CreateDirectoryRecursively(StrEq(base_dir_)))
      .WillOnce(Return(false));
  EXPECT_THAT(deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  ASSERT_THAT(deletion_store->is_initialized(), IsFalse());

  // The cutoff is unknown, so any deletion may be missing.
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(),
              Eq(std::numeric_limits<int64_t>::max()));
}

TEST_F(DeletionStoreTest, OptimizeSwapFailureKeepsOldDeletionLog) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));

  // Fail the swap after base_dir is moved away. Optimize should move the old
  // files back.
  EXPECT_CALL(mock_filesystem, SwapFiles).WillOnce(PartialSwapAction());
  EXPECT_THAT(deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  EXPECT_THAT(deletion_store->is_initialized(), IsTrue());

  // Nothing was purged.
  EXPECT_THAT(
      deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                          /*schemas=*/{}),
      IsOkAndHolds(ElementsAre(EqualsProto(event1), EqualsProto(event2))));
  EXPECT_THAT(filesystem_.DirectoryExists(OptimizeTempDir().c_str()),
              IsFalse());
  EXPECT_THAT(filesystem_.DirectoryExists(
                  absl_ports::StrCat(OptimizeTempDir(), ".tmp").c_str()),
              IsFalse());
}

TEST_F(DeletionStoreTest,
       OptimizeSwapAndRestoreFailureReturnsDataLossAndKeepsOldFiles) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->ResetCutoff(/*timestamp_ms=*/0));
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));

  // Fail the swap after base_dir is moved away, and fail moving it back.
  EXPECT_CALL(mock_filesystem, SwapFiles).WillOnce(PartialSwapAction());
  EXPECT_CALL(mock_filesystem, RenameFile).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem,
              RenameFile(StrEq(OptimizeTempDir()), StrEq(base_dir_)))
      .WillOnce(Return(false));
  EXPECT_THAT(deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute),
              StatusIs(libtextclassifier3::StatusCode::DATA_LOSS));

  // The store is usable but empty.
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1 * kMillisPerMinute,
                                  /*schemas=*/{}),
              IsOkAndHolds(IsEmpty()));
  // The lost DeletionEvents' largest deletion timestamp is kept.
  EXPECT_THAT(deletion_store->GetMaxDeletionTimestampMs(),
              IsOkAndHolds(4 * kMillisPerMinute));
  // Every DeletionEvent was lost, so the cutoff moves to the last one's
  // deletion timestamp, without needing a reset.
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsFalse());
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(4 * kMillisPerMinute));

  // The old DeletionLog is not deleted.
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult old_create_result,
      DeletionStore::Create(&filesystem_, OptimizeTempDir(), kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  EXPECT_THAT(
      old_create_result.deletion_store->Get(
          /*timestamp_ms=*/1 * kMillisPerMinute, /*schemas=*/{}),
      IsOkAndHolds(ElementsAre(EqualsProto(event1), EqualsProto(event2))));
}

TEST_F(DeletionStoreTest, GetMaxDeletionTimestampMsReturnsZeroWhenEmpty) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->GetMaxDeletionTimestampMs(),
              IsOkAndHolds(0));
}

TEST_F(DeletionStoreTest, GetMaxDeletionTimestampMsReturnsExactLastValue) {
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  // Both DeletionEvents are in the same minute, so the DeletionIndex can't
  // tell them apart.
  ICING_ASSERT_OK(create_result.deletion_store->Put(CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/kMillisPerMinute + 1,
      /*update_timestamp_ms=*/0)));
  ICING_ASSERT_OK(create_result.deletion_store->Put(CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/kMillisPerMinute + 2,
      /*update_timestamp_ms=*/0)));

  EXPECT_THAT(create_result.deletion_store->GetMaxDeletionTimestampMs(),
              IsOkAndHolds(kMillisPerMinute + 2));
}

TEST_F(DeletionStoreTest, GetMaxDeletionTimestampMsAfterRecreate) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(CreateDeletionEvent(
        "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute + 5,
        /*update_timestamp_ms=*/0)));
  }

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->GetMaxDeletionTimestampMs(),
              IsOkAndHolds(2 * kMillisPerMinute + 5));
}

TEST_F(DeletionStoreTest, GetMaxDeletionTimestampMsAfterOptimizePurgesAll) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->Put(CreateDeletionEvent(
        "uri1", "schema", /*deletion_timestamp_ms=*/kMillisPerMinute + 5,
        /*update_timestamp_ms=*/0)));
    ICING_ASSERT_OK(create_result.deletion_store->Optimize(
        /*timestamp_ms=*/2 * kMillisPerMinute));
    ASSERT_THAT(create_result.deletion_store->Get(/*timestamp_ms=*/0,
                                                  /*schemas=*/{}),
                IsOkAndHolds(IsEmpty()));

    // The purged DeletionEvent's timestamp is kept.
    EXPECT_THAT(create_result.deletion_store->GetMaxDeletionTimestampMs(),
                IsOkAndHolds(kMillisPerMinute + 5));
  }

  // And persisted.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->GetMaxDeletionTimestampMs(),
              IsOkAndHolds(kMillisPerMinute + 5));
}

TEST_F(DeletionStoreTest,
       GetMaxDeletionTimestampMsFallsBackToLastDeletionEvent) {
  // Writing to the DeletionLog directly leaves its header's last deletion
  // timestamp unset, e.g. as if the header was reset.
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/kMillisPerMinute + 1,
      /*update_timestamp_ms=*/0);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/kMillisPerMinute + 2,
      /*update_timestamp_ms=*/0);
  ICING_ASSERT_OK(WriteToDeletionLog({event1, event2}).status());

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->GetMaxDeletionTimestampMs(),
              IsOkAndHolds(kMillisPerMinute + 2));
}

TEST_F(DeletionStoreTest, PutKeepsLargerTimestampInDeletionLogHeader) {
  // Set up a DeletionLog whose header is ahead of its last DeletionEvent, e.g.
  // after later DeletionEvents were purged or lost.
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/1 * kMillisPerMinute,
      /*update_timestamp_ms=*/0);
  ICING_ASSERT_OK(WriteToDeletionLog({event1}).status());
  ICING_ASSERT_OK(SetDeletionLogLastIssuedTimestampMs(5 * kMillisPerMinute));

  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    // This DeletionEvent is after the last one, but behind the header, so it
    // must not lower the header's largest deletion timestamp.
    ICING_ASSERT_OK(create_result.deletion_store->Put(CreateDeletionEvent(
        "uri2", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
        /*update_timestamp_ms=*/0)));

    // The last DeletionEvent has the smaller timestamp, so the larger one can
    // only come from the header.
    EXPECT_THAT(create_result.deletion_store->GetMaxDeletionTimestampMs(),
                IsOkAndHolds(5 * kMillisPerMinute));
  }

  // And it is persisted.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->GetMaxDeletionTimestampMs(),
              IsOkAndHolds(5 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest, NewStoreRequiresCutoffReset) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    DeletionStore* deletion_store = create_result.deletion_store.get();
    // The cutoff is unknown until it is reset, so any deletion may be missing.
    EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
    EXPECT_THAT(deletion_store->cutoff_timestamp_ms(),
                Eq(std::numeric_limits<int64_t>::max()));

    ICING_ASSERT_OK(deletion_store->ResetCutoff(/*timestamp_ms=*/100));
    EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsFalse());
    EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(100));

    // Resetting again when the cutoff doesn't need to be reset is a no-op.
    ICING_ASSERT_OK(deletion_store->ResetCutoff(/*timestamp_ms=*/200));
    EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(100));
  }

  // The cutoff is persisted.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsFalse());
  EXPECT_THAT(create_result.deletion_store->cutoff_timestamp_ms(), Eq(100));
}

TEST_F(DeletionStoreTest, MissingInfoRequiresCutoffReset) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(
        create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/0));
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
  }
  ASSERT_TRUE(filesystem_.DeleteFile(DeletionStoreInfoPath().c_str()));

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/5 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(5 * kMillisPerMinute));
  // The DeletionEvents themselves are unaffected.
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event1))));
}

TEST_F(DeletionStoreTest, CorruptedInfoRequiresCutoffReset) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(
        create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/100));
  }
  std::string garbage = "garbage";
  ASSERT_TRUE(filesystem_.PWrite(DeletionStoreInfoPath().c_str(),
                                 /*offset=*/0, garbage.data(),
                                 garbage.size()));

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  // The corrupted cutoff can't be used as a lower bound.
  ICING_ASSERT_OK(deletion_store->ResetCutoff(/*timestamp_ms=*/50));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(50));
}

TEST_F(DeletionStoreTest, LogDataLossRequiresCutoffResetAndKeepsLargerCutoff) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/20 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->ResetCutoff(
        /*timestamp_ms=*/30 * kMillisPerMinute));
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
  }
  CorruptDeletionLog();

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  ASSERT_THAT(create_result.data_loss, Eq(DataLoss::COMPLETE));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  // The persisted cutoff is still a lower bound, so the larger one is kept.
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/25 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(30 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest, LogDataLossStillRequiresCutoffResetAfterRestart) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/20 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(create_result.deletion_store->ResetCutoff(
        /*timestamp_ms=*/10 * kMillisPerMinute));
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
  }
  CorruptDeletionLog();

  // The DeletionLog is repaired on disk, but the process restarts before the
  // cutoff is reset.
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ASSERT_THAT(create_result.data_loss, Eq(DataLoss::COMPLETE));
    ASSERT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
  }

  // The data loss isn't detected again, but the stale cutoff must not be
  // trusted, since event1 was lost after it.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  ASSERT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(),
              Eq(std::numeric_limits<int64_t>::max()));
  // The persisted cutoff is still a lower bound.
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/5 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(10 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest, NewLogWithStaleInfoStillRequiresResetAfterRestart) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(
        create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/100));
  }
  // Only the DeletionLog goes missing, so a stale DeletionStoreInfo is left.
  ASSERT_TRUE(filesystem_.DeleteFile(
      absl_ports::StrCat(base_dir_, "/",
                         DeletionLogCreator::GetDeletionLogFilename())
          .c_str()));
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ASSERT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
  }

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
}

TEST_F(DeletionStoreTest, EmptyLogWithStaleInfoRequiresReset) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(
        create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/100));
  }
  // The DeletionLog is truncated to 0 bytes, so a stale DeletionStoreInfo is
  // left.
  ASSERT_TRUE(filesystem_.Truncate(
      absl_ports::StrCat(base_dir_, "/",
                         DeletionLogCreator::GetDeletionLogFilename())
          .c_str(),
      /*new_size=*/0));
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ASSERT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
  }

  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
}

TEST_F(DeletionStoreTest, CreateFailsIfStaleInfoCannotBeMarkedForReset) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(
        create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/100));
  }
  CorruptDeletionLog();

  // If the stale DeletionStoreInfo can't be replaced, it would be trusted on
  // the next initialization, so Create fails instead.
  MockFilesystem mock_filesystem;
  EXPECT_CALL(mock_filesystem, RenameFile).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, RenameFile(_, StrEq(DeletionStoreInfoPath())))
      .WillOnce(Return(false));
  EXPECT_THAT(
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel),
      StatusIs(libtextclassifier3::StatusCode::INTERNAL));
}

TEST_F(DeletionStoreTest,
       CreateFailsIfUnreadableInfoCannotBeMarkedForReset) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(
        create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/100));
  }

  // Reading the DeletionStoreInfo fails transiently, so it may still be valid
  // on disk. If it can't be replaced, it would be trusted on the next
  // initialization, so Create fails instead.
  MockFilesystem mock_filesystem;
  EXPECT_CALL(mock_filesystem, OpenForRead).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, OpenForRead(StrEq(DeletionStoreInfoPath())))
      .WillOnce(Return(-1));
  EXPECT_CALL(mock_filesystem, RenameFile).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, RenameFile(_, StrEq(DeletionStoreInfoPath())))
      .WillOnce(Return(false));
  EXPECT_THAT(
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel),
      StatusIs(libtextclassifier3::StatusCode::INTERNAL));

  // The DeletionStoreInfo is still intact.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  EXPECT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsFalse());
  EXPECT_THAT(create_result.deletion_store->cutoff_timestamp_ms(), Eq(100));
}

TEST_F(DeletionStoreTest, FailedResetCutoffKeepsPersistedCutoff) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(
        create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/100));
  }
  CorruptDeletionLog();

  // Persisting the new DeletionStoreInfo fails after it was written to the
  // temporary file, so the previous DeletionStoreInfo must stay intact.
  {
    MockFilesystem mock_filesystem;
    ICING_ASSERT_OK_AND_ASSIGN(
        DeletionStore::CreateResult create_result,
        DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                              kCompressionThresholdBytes,
                              protobuf_ports::kDefaultMemLevel));
    ASSERT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
    EXPECT_CALL(mock_filesystem,
                RenameFile(_, StrEq(DeletionStoreInfoPath())))
        .WillOnce(Return(false));
    EXPECT_THAT(create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/50),
                StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  }

  // The persisted cutoff is still a lower bound, so a later reset can't move
  // the cutoff backwards.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  ASSERT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
  ICING_ASSERT_OK(
      create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/50));
  EXPECT_THAT(create_result.deletion_store->cutoff_timestamp_ms(), Eq(100));
}

TEST_F(DeletionStoreTest, FailedWriteDuringResetCutoffKeepsPersistedCutoff) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ICING_ASSERT_OK(
        create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/100));
  }
  CorruptDeletionLog();

  // Writing the new DeletionStoreInfo fails, so the previous
  // DeletionStoreInfo must stay intact.
  {
    MockFilesystem mock_filesystem;
    ICING_ASSERT_OK_AND_ASSIGN(
        DeletionStore::CreateResult create_result,
        DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                              kCompressionThresholdBytes,
                              protobuf_ports::kDefaultMemLevel));
    ASSERT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
    EXPECT_CALL(mock_filesystem,
                OpenForWrite(StartsWith(DeletionStoreInfoPath())))
        .WillOnce(Return(-1));
    EXPECT_THAT(create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/50),
                StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  }

  // The persisted cutoff is still a lower bound, so a later reset can't move
  // the cutoff backwards.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  ASSERT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
  ICING_ASSERT_OK(
      create_result.deletion_store->ResetCutoff(/*timestamp_ms=*/50));
  EXPECT_THAT(create_result.deletion_store->cutoff_timestamp_ms(), Eq(100));
}

TEST_F(DeletionStoreTest, OptimizeMovesCutoffForward) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    DeletionStore* deletion_store = create_result.deletion_store.get();
    ICING_ASSERT_OK(deletion_store->ResetCutoff(/*timestamp_ms=*/0));
    ICING_ASSERT_OK(deletion_store->Put(event1));
    ICING_ASSERT_OK(deletion_store->Put(event2));

    ICING_ASSERT_OK(
        deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));
    EXPECT_THAT(deletion_store->cutoff_timestamp_ms(),
                Eq(3 * kMillisPerMinute));
  }

  // The new cutoff was swapped in with the purged DeletionLog.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsFalse());
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(3 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event2))));
}

TEST_F(DeletionStoreTest, OptimizeWithNothingToPurgeKeepsCutoff) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/1 * kMillisPerMinute));
  ICING_ASSERT_OK(deletion_store->Put(event1));

  // No deletions go missing, so the cutoff stays.
  ICING_ASSERT_OK(
      deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(1 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest,
       OptimizeKeepsPendingCutoffResetWithPurgeTimestampAsLowerBound) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ASSERT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));

  ICING_ASSERT_OK(
      deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event2))));
  // Lost DeletionEvents may have deletion timestamps after the purge
  // timestamp, so the cutoff is still unknown and still needs a reset.
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(),
              Eq(std::numeric_limits<int64_t>::max()));

  // But event1 was purged, so the reset can't move the cutoff below the purge
  // timestamp.
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/1 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(3 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest,
       OptimizeWithPendingCutoffResetStillRequiresResetAfterRestart) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  {
    ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                               CreateStore());
    ASSERT_THAT(create_result.deletion_store->cutoff_needs_reset(), IsTrue());
    ICING_ASSERT_OK(create_result.deletion_store->Put(event1));
    ICING_ASSERT_OK(create_result.deletion_store->Optimize(
        /*timestamp_ms=*/3 * kMillisPerMinute));
  }

  // The purge timestamp isn't trusted as the cutoff while it's unknown, so the
  // reset is required again, but it is kept as a lower bound.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/1 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(3 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest,
       OptimizeSwapFailureWithPendingCutoffResetKeepsPreviousLowerBound) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event3 = CreateDeletionEvent(
      "uri3", "schema", /*deletion_timestamp_ms=*/6 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ASSERT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ICING_ASSERT_OK(deletion_store->Put(event3));

  // The first Optimize purges event1, so the cutoff can't be reset below its
  // purge timestamp.
  ICING_ASSERT_OK(
      deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));

  // Fail the swap of the second Optimize after base_dir is moved away.
  // Optimize should move the old files back.
  EXPECT_CALL(mock_filesystem, SwapFiles).WillOnce(PartialSwapAction());
  EXPECT_THAT(deletion_store->Optimize(/*timestamp_ms=*/5 * kMillisPerMinute),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  EXPECT_THAT(deletion_store->is_initialized(), IsTrue());
  EXPECT_THAT(
      deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
      IsOkAndHolds(ElementsAre(EqualsProto(event2), EqualsProto(event3))));
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());

  // The lower bound from the first Optimize still applies.
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/1 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(3 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest,
       OptimizeKeepsPurgeTimestampAsLowerBoundIfInfoCannotBeReadAfterSwap) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ICING_ASSERT_OK(deletion_store->ResetCutoff(/*timestamp_ms=*/0));
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));
  ASSERT_THAT(deletion_store->cutoff_needs_reset(), IsFalse());

  // The swap succeeds, but reading the swapped-in DeletionStoreInfo fails when
  // Optimize re-initializes, so the cutoff needs to be reset even though it
  // didn't before.
  EXPECT_CALL(mock_filesystem, OpenForRead).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, OpenForRead(StrEq(DeletionStoreInfoPath())))
      .WillOnce(Return(-1));
  ICING_ASSERT_OK(
      deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event2))));
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());

  // event1 was purged, so the reset can't move the cutoff below the purge
  // timestamp.
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/1 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(3 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest,
       OptimizeKeepsPurgeTimestampAsLowerBoundIfInfoUnreadableBeforeReset) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  {
    MockFilesystem mock_filesystem;
    ICING_ASSERT_OK_AND_ASSIGN(
        DeletionStore::CreateResult create_result,
        DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                              kCompressionThresholdBytes,
                              protobuf_ports::kDefaultMemLevel));
    DeletionStore* deletion_store = create_result.deletion_store.get();
    ICING_ASSERT_OK(deletion_store->ResetCutoff(/*timestamp_ms=*/0));
    ICING_ASSERT_OK(deletion_store->Put(event1));
    ICING_ASSERT_OK(deletion_store->Put(event2));

    EXPECT_CALL(mock_filesystem, OpenForRead).Times(AnyNumber());
    EXPECT_CALL(mock_filesystem, OpenForRead(StrEq(DeletionStoreInfoPath())))
        .WillOnce(Return(-1));
    ICING_ASSERT_OK(
        deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));
    ASSERT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  }

  // The DeletionStore is re-initialized before the reset. The reset is still
  // required, and the purge timestamp is still its lower bound.
  ICING_ASSERT_OK_AND_ASSIGN(DeletionStore::CreateResult create_result,
                             CreateStore());
  DeletionStore* deletion_store = create_result.deletion_store.get();
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  ICING_ASSERT_OK(
      deletion_store->ResetCutoff(/*timestamp_ms=*/1 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_timestamp_ms(), Eq(3 * kMillisPerMinute));
}

TEST_F(DeletionStoreTest,
       OptimizeWithPendingCutoffResetDoesNotRewriteSwappedInInfo) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/2 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  DeletionEvent event2 = CreateDeletionEvent(
      "uri2", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();
  ASSERT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
  ICING_ASSERT_OK(deletion_store->Put(event1));
  ICING_ASSERT_OK(deletion_store->Put(event2));

  // The DeletionStoreInfo written into the temporary directory already
  // requires a reset with the purge timestamp as its lower bound, so it isn't
  // written again into base_dir after the swap.
  EXPECT_CALL(mock_filesystem, RenameFile).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, RenameFile(_, StrEq(DeletionStoreInfoPath())))
      .Times(0);
  ICING_ASSERT_OK(
      deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->cutoff_needs_reset(), IsTrue());
}

TEST_F(DeletionStoreTest, PutAppendsEntryMissingFromFailedPut) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/270000,
                                             /*update_timestamp_ms=*/210000);
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();

  // The first Append grows the DeletionIndex file, so failing to open it for
  // appending once fails the Append after event1 is written to the
  // DeletionLog. Later attempts to open it succeed. The DeletionIndex is never
  // regenerated.
  EXPECT_CALL(mock_filesystem, OpenForAppend).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, OpenForAppend(StrEq(DeletionIndexPath())))
      .WillOnce(Return(-1))
      .WillRepeatedly([this](const char* file_name) {
        return filesystem_.OpenForAppend(file_name);
      });
  EXPECT_CALL(mock_filesystem, DeleteFile).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, DeleteFile(StrEq(DeletionIndexPath())))
      .Times(0);
  EXPECT_THAT(deletion_store->Put(event1),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));

  // The next Put appends event1's missing DeletionIndexEntry before event2's.
  ICING_ASSERT_OK(deletion_store->Put(event2));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event1),
                                       EqualsProto(event2))));
}

TEST_F(DeletionStoreTest, FailedAppendDoesNotLeaveGapInDeletionIndex) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  DeletionEvent event2 = CreateDeletionEvent("uri2", "schema2",
                                             /*deletion_timestamp_ms=*/270000,
                                             /*update_timestamp_ms=*/210000);
  // Declared before mock_filesystem and create_result, so that it outlives the
  // DeletionStore, whose destructor may call the mocked OpenForAppend below.
  bool fail_deletion_index_growth = true;
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();

  // Fail every attempt to grow the DeletionIndex file, so that both the Append
  // and appending the missing DeletionIndexEntry in the next Put fail.
  EXPECT_CALL(mock_filesystem, OpenForAppend).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, OpenForAppend(StrEq(DeletionIndexPath())))
      .WillRepeatedly([this, &fail_deletion_index_growth](
                          const char* file_name) {
        return fail_deletion_index_growth ? -1
                                          : filesystem_.OpenForAppend(file_name);
      });
  // event1 is written to the DeletionLog, but not to the DeletionIndex.
  EXPECT_THAT(deletion_store->Put(event1),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  // Reads fail rather than return results missing event1.
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
  EXPECT_THAT(
      deletion_store->GetDocumentChanges(/*timestamp_ms=*/0, /*schemas=*/{},
                                         /*max_changes=*/10),
      StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
  // Put doesn't append event2 after the missing DeletionIndexEntry.
  EXPECT_THAT(deletion_store->Put(event2),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));

  // Once the filesystem issue is fixed, the next Put appends the missing
  // DeletionIndexEntry for event1 before appending event2's, so event1 isn't
  // lost.
  fail_deletion_index_growth = false;
  ICING_ASSERT_OK(deletion_store->Put(event2));
  EXPECT_THAT(
      deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
      IsOkAndHolds(ElementsAre(EqualsProto(event1), EqualsProto(event2))));
  ICING_ASSERT_OK(deletion_store->PersistToDisk());
  create_result.deletion_store.reset();

  ICING_ASSERT_OK_AND_ASSIGN(LogContents log_contents, ReadDeletionLog());
  EXPECT_THAT(log_contents.events,
              ElementsAre(EqualsProto(event1), EqualsProto(event2)));
  EXPECT_THAT(
      ReadDeletionIndex(),
      IsOkAndHolds(ElementsAre(
          ExpectedDeletionIndexEntry(event1, log_contents.offsets[0]),
          ExpectedDeletionIndexEntry(event2, log_contents.offsets[1]))));
}

TEST_F(DeletionStoreTest, PersistToDiskAppendsMissingDeletionIndexEntries) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  // Declared before mock_filesystem and create_result, so that it outlives the
  // DeletionStore, whose destructor may call the mocked OpenForAppend below.
  bool fail_deletion_index_growth = true;
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();

  // Fail growing the DeletionIndex file, so that Put leaves the DeletionIndex
  // missing event1's DeletionIndexEntry.
  EXPECT_CALL(mock_filesystem, OpenForAppend).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, OpenForAppend(StrEq(DeletionIndexPath())))
      .WillRepeatedly([this, &fail_deletion_index_growth](
                          const char* file_name) {
        return fail_deletion_index_growth ? -1
                                          : filesystem_.OpenForAppend(file_name);
      });
  ASSERT_THAT(deletion_store->Put(event1),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  EXPECT_THAT(deletion_store->PersistToDisk(),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));

  fail_deletion_index_growth = false;
  ICING_ASSERT_OK(deletion_store->PersistToDisk());
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event1))));
}

TEST_F(DeletionStoreTest,
       GetMaxDeletionTimestampMsIncludesDeletionEventMissingFromDeletionIndex) {
  DeletionEvent event1 = CreateDeletionEvent("uri1", "schema1",
                                             /*deletion_timestamp_ms=*/120000,
                                             /*update_timestamp_ms=*/60000);
  // Declared before mock_filesystem and create_result, so that it outlives the
  // DeletionStore, whose destructor may call the mocked OpenForAppend below.
  bool fail_deletion_index_growth = true;
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();

  // Fail growing the DeletionIndex file, so that event1 is written to the
  // DeletionLog but its DeletionIndexEntry is missing.
  EXPECT_CALL(mock_filesystem, OpenForAppend).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, OpenForAppend(StrEq(DeletionIndexPath())))
      .WillRepeatedly([this, &fail_deletion_index_growth](
                          const char* file_name) {
        return fail_deletion_index_growth ? -1
                                          : filesystem_.OpenForAppend(file_name);
      });
  ASSERT_THAT(deletion_store->Put(event1),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));

  // event1's deletion timestamp is recorded in the DeletionLog header.
  EXPECT_THAT(deletion_store->GetMaxDeletionTimestampMs(),
              IsOkAndHolds(120000));

}

TEST_F(DeletionStoreTest, OptimizeAppendsMissingDeletionIndexEntries) {
  DeletionEvent event1 = CreateDeletionEvent(
      "uri1", "schema", /*deletion_timestamp_ms=*/4 * kMillisPerMinute,
      /*update_timestamp_ms=*/1 * kMillisPerMinute);
  // Declared before mock_filesystem and create_result, so that it outlives the
  // DeletionStore, whose destructor may call the mocked OpenForAppend below.
  bool fail_deletion_index_growth = true;
  MockFilesystem mock_filesystem;
  ICING_ASSERT_OK_AND_ASSIGN(
      DeletionStore::CreateResult create_result,
      DeletionStore::Create(&mock_filesystem, base_dir_, kCompressionLevel,
                            kCompressionThresholdBytes,
                            protobuf_ports::kDefaultMemLevel));
  DeletionStore* deletion_store = create_result.deletion_store.get();

  // Fail growing the DeletionIndex file, so that Put leaves the DeletionIndex
  // missing event1's DeletionIndexEntry.
  EXPECT_CALL(mock_filesystem, OpenForAppend).Times(AnyNumber());
  EXPECT_CALL(mock_filesystem, OpenForAppend(StrEq(DeletionIndexPath())))
      .WillRepeatedly([this, &fail_deletion_index_growth](
                          const char* file_name) {
        return fail_deletion_index_growth ? -1
                                          : filesystem_.OpenForAppend(file_name);
      });
  ASSERT_THAT(deletion_store->Put(event1),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
  EXPECT_THAT(deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));

  // Once the filesystem issue is fixed, Optimize appends the missing
  // DeletionIndexEntry, so event1, which is after the cutoff, is kept and can
  // be read again.
  fail_deletion_index_growth = false;
  ICING_ASSERT_OK(
      deletion_store->Optimize(/*timestamp_ms=*/3 * kMillisPerMinute));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(event1))));
}

}  // namespace

}  // namespace lib
}  // namespace icing
