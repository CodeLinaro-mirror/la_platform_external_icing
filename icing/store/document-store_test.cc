// Copyright (C) 2019 Google LLC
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

#include "icing/store/document-store.h"

#include <cctype>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "icing/absl_ports/str_cat.h"
#include "icing/document-builder.h"
#include "icing/feature-flags.h"
#include "icing/file/file-backed-vector.h"
#include "icing/file/filesystem.h"
#include "icing/file/memory-mapped-file.h"
#include "icing/file/mock-filesystem.h"
#include "icing/file/portable-file-backed-proto-log.h"
#include "icing/portable/equals-proto.h"
#include "icing/portable/gzip_stream.h"
#include "icing/portable/platform.h"
#include "icing/proto/debug.pb.h"
#include "icing/proto/deletion.pb.h"
#include "icing/proto/document.pb.h"
#include "icing/proto/document_wrapper.pb.h"
#include "icing/proto/internal/scorable_property_set.pb.h"
#include "icing/proto/logging.pb.h"
#include "icing/proto/schema.pb.h"
#include "icing/proto/storage.pb.h"
#include "icing/proto/term.pb.h"
#include "icing/proto/usage.pb.h"
#include "icing/schema-builder.h"
#include "icing/schema/schema-store.h"
#include "icing/store/corpus-associated-scoring-data.h"
#include "icing/store/corpus-id.h"
#include "icing/store/deletion-store.h"
#include "icing/store/document-associated-score-data.h"
#include "icing/store/document-change.h"
#include "icing/store/document-filter-data.h"
#include "icing/store/document-group-info.h"
#include "icing/store/document-id.h"
#include "icing/store/document-log-creator.h"
#include "icing/store/namespace-id-fingerprint.h"
#include "icing/store/namespace-id.h"
#include "icing/testing/common-matchers.h"
#include "icing/testing/fake-clock.h"
#include "icing/testing/test-data.h"
#include "icing/testing/test-feature-flags.h"
#include "icing/testing/tmp-directory.h"
#include "icing/tokenization/language-segmenter-factory.h"
#include "icing/tokenization/language-segmenter.h"
#include "icing/util/clock.h"
#include "icing/util/crc32.h"
#include "icing/util/data-loss.h"
#include "icing/util/document-util.h"
#include "icing/util/icu-data-file-helper.h"
#include "icing/util/logging.h"
#include "icing/util/scorable_property_set.h"
#include "icing/util/status-macros.h"
#include "unicode/uloc.h"

namespace icing {
namespace lib {

namespace {

using ::icing::lib::portable_equals_proto::EqualsProto;
using ::testing::_;
using ::testing::Contains;
using ::testing::ElementsAre;
using ::testing::Eq;
using ::testing::Ge;
using ::testing::Gt;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::IsFalse;
using ::testing::IsTrue;
using ::testing::Ne;
using ::testing::Not;
using ::testing::Optional;
using ::testing::Pair;
using ::testing::Pointee;
using ::testing::Property;
using ::testing::Return;
using ::testing::SizeIs;
using ::testing::UnorderedElementsAre;

const NamespaceStorageInfoProto& GetNamespaceStorageInfo(
    const DocumentStorageInfoProto& storage_info,
    const std::string& name_space) {
  for (const NamespaceStorageInfoProto& namespace_storage_info :
       storage_info.namespace_storage_info()) {
    if (namespace_storage_info.namespace_() == name_space) {
      return namespace_storage_info;
    }
  }
  // Didn't find our namespace, fail the test.
  EXPECT_TRUE(false) << "Failed to find namespace '" << name_space
                     << "' in DocumentStorageInfoProto.";
  static const auto& default_namespace_storage_info =
      *new NamespaceStorageInfoProto();
  return default_namespace_storage_info;
}

UsageReport CreateUsageReport(std::string name_space, std::string uri,
                              int64_t timestamp_ms,
                              UsageReport::UsageType usage_type) {
  UsageReport usage_report;
  usage_report.set_document_namespace(name_space);
  usage_report.set_document_uri(uri);
  usage_report.set_usage_timestamp_ms(timestamp_ms);
  usage_report.set_usage_type(usage_type);
  return usage_report;
}

PortableFileBackedProtoLog<DocumentWrapper>::Header ReadDocumentLogHeader(
    Filesystem filesystem, const std::string& file_path) {
  PortableFileBackedProtoLog<DocumentWrapper>::Header header;
  filesystem.PRead(file_path.c_str(), &header,
                   sizeof(PortableFileBackedProtoLog<DocumentWrapper>::Header),
                   /*offset=*/0);
  return header;
}

void WriteDocumentLogHeader(
    Filesystem filesystem, const std::string& file_path,
    PortableFileBackedProtoLog<DocumentWrapper>::Header& header) {
  filesystem.Write(file_path.c_str(), &header,
                   sizeof(PortableFileBackedProtoLog<DocumentWrapper>::Header));
}

ScorablePropertyProto BuildScorablePropertyProtoFromBoolean(
    bool boolean_value) {
  ScorablePropertyProto scorable_property;
  scorable_property.add_boolean_values(boolean_value);
  return scorable_property;
}

ScorablePropertyProto BuildScorablePropertyProtoFromInt64(
    const std::vector<int64_t>& int64_values) {
  ScorablePropertyProto scorable_property;
  scorable_property.mutable_int64_values()->Add(int64_values.begin(),
                                                int64_values.end());
  return scorable_property;
}

ScorablePropertyProto BuildScorablePropertyProtoFromDouble(
    const std::vector<double>& double_values) {
  ScorablePropertyProto scorable_property;
  scorable_property.mutable_double_values()->Add(double_values.begin(),
                                                 double_values.end());
  return scorable_property;
}

struct DocumentStoreTestParam {
  bool pre_mapping_fbv;
  bool use_persistent_hash_map;

  explicit DocumentStoreTestParam(bool pre_mapping_fbv_in,
                                  bool use_persistent_hash_map_in)
      : pre_mapping_fbv(pre_mapping_fbv_in),
        use_persistent_hash_map(use_persistent_hash_map_in) {}
};

class DocumentStoreTest
    : public ::testing::TestWithParam<DocumentStoreTestParam> {
 protected:
  DocumentStoreTest()
      : test_dir_(GetTestTempDir() + "/icing"),
        document_store_dir_(test_dir_ + "/document_store"),
        schema_store_dir_(test_dir_ + "/schema_store") {
    test_document1_ =
        DocumentBuilder()
            .SetKey("icing", "email/1")
            .SetSchema("email")
            .AddStringProperty("subject", "subject foo")
            .AddStringProperty("body", "body bar")
            .AddDoubleProperty("score", 1.5, 2.5)
            .SetScore(document1_score_)
            .SetCreationTimestampMs(
                document1_creation_timestamp_)  // A random timestamp
            .SetTtlMs(document1_ttl_)
            .Build();
    test_document2_ =
        DocumentBuilder()
            .SetKey("icing", "email/2")
            .SetSchema("email")
            .AddStringProperty("subject", "subject foo 2")
            .AddStringProperty("body", "body bar 2")
            .AddDoubleProperty("score", 3.5, 4.5)
            .SetScore(document2_score_)
            .SetCreationTimestampMs(
                document2_creation_timestamp_)  // A random timestamp
            .SetTtlMs(document2_ttl_)
            .Build();
  }

  void SetUp() override {
    feature_flags_ = std::make_unique<FeatureFlags>(GetTestFeatureFlags());
    if (!IsCfStringTokenization() && !IsReverseJniTokenization()) {
      // If we've specified using the reverse-JNI method for segmentation (i.e.
      // not ICU), then we won't have the ICU data file included to set up.
      // Technically, we could choose to use reverse-JNI for segmentation AND
      // include an ICU data file, but that seems unlikely and our current BUILD
      // setup doesn't do this.
      // File generated via icu_data_file rule in //icing/BUILD.
      std::string icu_data_file_path =
          GetTestFilePath("icing/icu.dat");
      ICING_ASSERT_OK(
          icu_data_file_helper::SetUpIcuDataFile(icu_data_file_path));
    }

    filesystem_.DeleteDirectoryRecursively(test_dir_.c_str());
    filesystem_.CreateDirectoryRecursively(test_dir_.c_str());
    filesystem_.CreateDirectoryRecursively(document_store_dir_.c_str());
    filesystem_.CreateDirectoryRecursively(schema_store_dir_.c_str());

    SchemaProto schema =
        SchemaBuilder()
            .AddType(
                SchemaTypeConfigBuilder()
                    .SetType("email")
                    .AddProperty(PropertyConfigBuilder()
                                     .SetName("subject")
                                     .SetDataTypeString(TERM_MATCH_EXACT,
                                                        TOKENIZER_PLAIN)
                                     .SetCardinality(CARDINALITY_OPTIONAL))
                    .AddProperty(PropertyConfigBuilder()
                                     .SetName("body")
                                     .SetDataTypeString(TERM_MATCH_EXACT,
                                                        TOKENIZER_PLAIN)
                                     .SetCardinality(CARDINALITY_OPTIONAL))
                    .AddProperty(
                        PropertyConfigBuilder()
                            .SetName("score")
                            .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                            .SetScorableType(SCORABLE_TYPE_ENABLED)
                            .SetCardinality(CARDINALITY_REPEATED)))
            .Build();
    ICING_ASSERT_OK_AND_ASSIGN(
        schema_store_, SchemaStore::Create(&filesystem_, schema_store_dir_,
                                           &fake_clock_, feature_flags_.get()));
    ASSERT_THAT(schema_store_->SetSchema(
                    schema, /*ignore_errors_and_delete_documents=*/false),
                IsOk());

    language_segmenter_factory::SegmenterOptions segmenter_options(ULOC_US);
    ICING_ASSERT_OK_AND_ASSIGN(
        lang_segmenter_,
        language_segmenter_factory::Create(std::move(segmenter_options)));
  }

  void TearDown() override {
    lang_segmenter_.reset();
    schema_store_.reset();
    filesystem_.DeleteDirectoryRecursively(test_dir_.c_str());
  }

  void CorruptDocStoreHeaderChecksumFile() {
    // Change the DocStore's header combined checksum so that it won't match the
    // recalculated checksum on initialization. This will force a regeneration
    // of derived files from ground truth.
    const std::string header_file =
        absl_ports::StrCat(document_store_dir_, "/document_store_header");
    DocumentStore::Header header;
    header.magic = DocumentStore::Header::kMagic;
    header.checksum = 10;  // Arbitrary garbage checksum
    filesystem_.DeleteFile(header_file.c_str());
    filesystem_.Write(header_file.c_str(), &header, sizeof(header));
  }

  // Opens the document log in dir directly. The document store on dir must
  // not be open.
  libtextclassifier3::StatusOr<DocumentLogCreator::CreateResult>
  OpenDocumentLog(const std::string& dir) {
    return DocumentLogCreator::Create(
        &filesystem_, dir, feature_flags_.get(),
        PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
        PortableFileBackedProtoLog<
            DocumentWrapper>::kDefaultCompressionThresholdBytes,
        protobuf_ports::kDefaultMemLevel);
  }

  libtextclassifier3::Status SetDocumentLogLastIssuedTimestamp(
      const std::string& dir, int64_t last_issued_timestamp_ms) {
    ICING_ASSIGN_OR_RETURN(DocumentLogCreator::CreateResult create_result,
                           OpenDocumentLog(dir));
    create_result.log_create_result.proto_log->SetLastIssuedTimestampMs(
        last_issued_timestamp_ms);
    return create_result.log_create_result.proto_log->PersistToDisk();
  }

  libtextclassifier3::StatusOr<int64_t> GetDocumentLogLastIssuedTimestamp(
      const std::string& dir) {
    ICING_ASSIGN_OR_RETURN(DocumentLogCreator::CreateResult create_result,
                           OpenDocumentLog(dir));
    return create_result.log_create_result.proto_log
        ->GetLastIssuedTimestampMs();
  }

  libtextclassifier3::StatusOr<DocumentStore::CreateResult> CreateDocumentStore(
      const Filesystem* filesystem, const std::string& base_dir,
      const Clock* clock, const SchemaStore* schema_store) {
    return DocumentStore::Create(
        filesystem, base_dir, clock, schema_store, feature_flags_.get(),
        /*force_recovery_and_revalidate_documents=*/false,
        GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
        PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
        PortableFileBackedProtoLog<
            DocumentWrapper>::kDefaultCompressionThresholdBytes,
        protobuf_ports::kDefaultMemLevel,
        /*initialize_stats=*/nullptr);
  }

  libtextclassifier3::StatusOr<std::unique_ptr<DeletionStore>>
  CreateDeletionStore() {
    std::string deletion_store_dir = test_dir_ + "/deletion_store";
    if (!filesystem_.CreateDirectoryRecursively(deletion_store_dir.c_str())) {
      return absl_ports::InternalError("Failed to create deletion store dir.");
    }
    ICING_ASSIGN_OR_RETURN(
        DeletionStore::CreateResult create_result,
        DeletionStore::Create(
            &filesystem_, deletion_store_dir,
            PortableFileBackedProtoLog<DeletionEvent>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DeletionEvent>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel));
    return std::move(create_result.deletion_store);
  }

  libtextclassifier3::StatusOr<DocumentStore::CreateResult>
  CreateDocumentStoreWithDeletionStore(const std::string& base_dir,
                                       DeletionStore* deletion_store,
                                       const FeatureFlags* feature_flags) {
    return DocumentStore::Create(
        &filesystem_, base_dir, &fake_clock_, schema_store_.get(),
        feature_flags,
        /*force_recovery_and_revalidate_documents=*/false,
        GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
        PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
        PortableFileBackedProtoLog<
            DocumentWrapper>::kDefaultCompressionThresholdBytes,
        protobuf_ports::kDefaultMemLevel,
        /*initialize_stats=*/nullptr, deletion_store);
  }

  libtextclassifier3::StatusOr<DocumentStore::CreateResult>
  CreateDocumentStoreWithDeletionStore(DeletionStore* deletion_store) {
    return CreateDocumentStoreWithDeletionStore(
        document_store_dir_, deletion_store, feature_flags_.get());
  }

  std::unique_ptr<FeatureFlags> feature_flags_;
  const Filesystem filesystem_;
  const std::string test_dir_;
  FakeClock fake_clock_;
  const std::string document_store_dir_;
  const std::string schema_store_dir_;
  DocumentProto test_document1_;
  DocumentProto test_document2_;
  std::unique_ptr<SchemaStore> schema_store_;
  std::unique_ptr<LanguageSegmenter> lang_segmenter_;

  // Document1 values
  const int document1_score_ = 1;
  const int64_t document1_creation_timestamp_ = 1;
  const int64_t document1_ttl_ = 0;
  const int64_t document1_expiration_timestamp_ =
      std::numeric_limits<int64_t>::max();  // special_case where ttl=0

  // Document2 values
  const int document2_score_ = 2;
  const int64_t document2_creation_timestamp_ = 2;
  const int64_t document2_ttl_ = 1;
  const int64_t document2_expiration_timestamp_ = 3;  // creation + ttl
};

DocumentWrapper CreateDocumentWrapper(DocumentProto document,
                                      int32_t num_string_tokens) {
  document.mutable_internal_fields()->set_length_in_tokens(num_string_tokens);
  return document_util::CreateDocumentWrapper(std::move(document));
}

TEST_P(DocumentStoreTest, CreationWithNullPointerShouldFail) {
  EXPECT_THAT(CreateDocumentStore(/*filesystem=*/nullptr, document_store_dir_,
                                  &fake_clock_, schema_store_.get()),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));

  EXPECT_THAT(CreateDocumentStore(&filesystem_, document_store_dir_,
                                  /*clock=*/nullptr, schema_store_.get()),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));

  EXPECT_THAT(CreateDocumentStore(&filesystem_, document_store_dir_,
                                  &fake_clock_, /*schema_store=*/nullptr),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
}

TEST_P(DocumentStoreTest, CreationWithBadFilesystemShouldFail) {
  MockFilesystem mock_filesystem;
  ON_CALL(mock_filesystem, OpenForWrite(_)).WillByDefault(Return(false));

  EXPECT_THAT(CreateDocumentStore(&mock_filesystem, document_store_dir_,
                                  &fake_clock_, schema_store_.get()),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
}

TEST_P(DocumentStoreTest, PutResult) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Put test_document1_ which never expires.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  EXPECT_THAT(put_result1.expiration_timestamp_ms,
              Eq(document1_expiration_timestamp_));

  // Put test_document2_.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document2_)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  EXPECT_THAT(put_result2.expiration_timestamp_ms,
              Eq(document2_expiration_timestamp_));
}

TEST_P(DocumentStoreTest, PutAndGetInSameNamespaceOk) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Both documents have namespace of "icing"
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document2_)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId document_id2 = put_result2.new_document_id;

  EXPECT_THAT(doc_store->Get(document_id1),
              IsOkAndHolds(EqualsProto(test_document1_)));
  EXPECT_THAT(doc_store->Get(document_id2),
              IsOkAndHolds(EqualsProto(test_document2_)));
}

TEST_P(DocumentStoreTest, PutAndGetAcrossNamespacesOk) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Can handle different namespaces with same url
  DocumentProto foo_document = DocumentBuilder()
                                   .SetKey("foo", "1")
                                   .SetSchema("email")
                                   .SetCreationTimestampMs(0)
                                   .Build();
  DocumentProto bar_document = DocumentBuilder()
                                   .SetKey("bar", "1")
                                   .SetSchema("email")
                                   .SetCreationTimestampMs(0)
                                   .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(foo_document)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(bar_document)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId document_id2 = put_result2.new_document_id;

  EXPECT_THAT(doc_store->Get(document_id1),
              IsOkAndHolds(EqualsProto(foo_document)));
  EXPECT_THAT(doc_store->Get(document_id2),
              IsOkAndHolds(EqualsProto(bar_document)));
}

// Validates that putting an document with the same key will overwrite previous
// document and old doc ids are not getting reused.
TEST_P(DocumentStoreTest, PutSameKey) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Creates two documents with the same key (namespace + uri)
  DocumentProto document1 = DocumentProto(test_document1_);
  DocumentProto document2 = DocumentProto(test_document1_);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(document2)));
  DocumentId document_id2 = put_result2.new_document_id;
  EXPECT_THAT(put_result2.old_document_id, Eq(document_id1));
  EXPECT_TRUE(put_result2.was_replacement);
  EXPECT_THAT(document_id1, Not(document_id2));
  // document2 overrides document1, so document_id1 becomes invalid
  EXPECT_THAT(doc_store->Get(document_id1),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->Get(document_id2),
              IsOkAndHolds(EqualsProto(document2)));

  // Makes sure that old doc ids are not getting reused.
  DocumentProto document3 = DocumentProto(test_document1_);
  document3.set_uri("another/uri/1");
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result3,
      doc_store->Put(document_util::CreateDocumentWrapper(document3)));
  EXPECT_THAT(put_result3.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_THAT(put_result3.new_document_id, Ne(document_id1));
  EXPECT_FALSE(put_result3.was_replacement);
}

TEST_P(DocumentStoreTest, IsDocumentExistingWithoutStatus) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document2_)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId document_id2 = put_result2.new_document_id;

  EXPECT_TRUE(doc_store->GetAliveDocumentFilterData(
      document_id1, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_TRUE(doc_store->GetAliveDocumentFilterData(
      document_id2, fake_clock_.GetSystemTimeMilliseconds()));

  DocumentId invalid_document_id_negative = -1;
  EXPECT_FALSE(doc_store->GetAliveDocumentFilterData(
      invalid_document_id_negative, fake_clock_.GetSystemTimeMilliseconds()));

  DocumentId invalid_document_id_greater_than_max = kMaxDocumentId + 2;
  EXPECT_FALSE(doc_store->GetAliveDocumentFilterData(
      invalid_document_id_greater_than_max,
      fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_FALSE(doc_store->GetAliveDocumentFilterData(
      kInvalidDocumentId, fake_clock_.GetSystemTimeMilliseconds()));

  DocumentId invalid_document_id_out_of_range = document_id2 + 1;
  EXPECT_FALSE(doc_store->GetAliveDocumentFilterData(
      invalid_document_id_out_of_range,
      fake_clock_.GetSystemTimeMilliseconds()));
}

TEST_P(DocumentStoreTest, GetDeletedDocumentNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(
      document_store->Get(test_document1_.namespace_(), test_document1_.uri()),
      IsOkAndHolds(EqualsProto(test_document1_)));

  ICING_EXPECT_OK(document_store->Delete(
      test_document1_.namespace_(), test_document1_.uri(),
      fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(
      document_store->Get(test_document1_.namespace_(), test_document1_.uri()),
      StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, GetExpiredDocumentNotFound) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "uri")
                               .SetSchema("email")
                               .SetCreationTimestampMs(10)
                               .SetTtlMs(100)
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(document)));
  EXPECT_THAT(document_store->Get("namespace", "uri"),
              IsOkAndHolds(EqualsProto(document)));

  // Some arbitrary time before the document's creation time (10) + ttl (100)
  fake_clock_.SetSystemTimeMilliseconds(109);
  EXPECT_THAT(document_store->Get("namespace", "uri"),
              IsOkAndHolds(EqualsProto(document)));

  // Some arbitrary time equal to the document's creation time (10) + ttl (100)
  fake_clock_.SetSystemTimeMilliseconds(110);
  EXPECT_THAT(document_store->Get("namespace", "uri"),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  // Some arbitrary time past the document's creation time (10) + ttl (100)
  fake_clock_.SetSystemTimeMilliseconds(200);
  EXPECT_THAT(document_store->Get("namespace", "uri"),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, GetInvalidDocumentId) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  DocumentId invalid_document_id_negative = -1;
  EXPECT_THAT(doc_store->Get(invalid_document_id_negative),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));

  DocumentId invalid_document_id_greater_than_max = kMaxDocumentId + 2;
  EXPECT_THAT(doc_store->Get(invalid_document_id_greater_than_max),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));

  EXPECT_THAT(doc_store->Get(kInvalidDocumentId),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));

  DocumentId invalid_document_id_out_of_range = document_id + 1;
  EXPECT_THAT(doc_store->Get(invalid_document_id_out_of_range),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, DeleteNonexistentDocumentNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Validates that deleting something non-existing won't append anything to
  // ground truth
  int64_t document_log_size_before = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());

  EXPECT_THAT(document_store->Delete("nonexistent_namespace", "nonexistent_uri",
                                     fake_clock_.GetSystemTimeMilliseconds()),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  int64_t document_log_size_after = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());
  EXPECT_THAT(document_log_size_before, Eq(document_log_size_after));
}

TEST_P(DocumentStoreTest, DeleteNonexistentDocumentPrintableErrorMessage) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Validates that deleting something non-existing won't append anything to
  // ground truth
  int64_t document_log_size_before = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());

  libtextclassifier3::Status status = document_store->Delete(
      "android$contacts/", "661", fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(status, StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  for (char c : status.error_message()) {
    EXPECT_THAT(std::isprint(c), IsTrue());
  }

  int64_t document_log_size_after = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());
  EXPECT_THAT(document_log_size_before, Eq(document_log_size_after));
}

TEST_P(DocumentStoreTest, DeleteAlreadyDeletedDocumentNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));

  // First time is OK
  ICING_EXPECT_OK(document_store->Delete(
      test_document1_.namespace_(), test_document1_.uri(),
      fake_clock_.GetSystemTimeMilliseconds()));

  // Deleting it again is NOT_FOUND
  EXPECT_THAT(document_store->Delete(test_document1_.namespace_(),
                                     test_document1_.uri(),
                                     fake_clock_.GetSystemTimeMilliseconds()),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, ForceDelete) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));
  DocumentId document_id = put_result.new_document_id;

  // Sanity check that the document is alive.
  ASSERT_TRUE(document_store->GetAliveDocumentFilterData(
      document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  ASSERT_TRUE(document_store->GetNonDeletedDocumentFilterData(document_id));

  EXPECT_THAT(document_store->ForceDelete(document_id),
              IsOkAndHolds(EqualsDocumentMetadata(
                  test_document1_.schema(), test_document1_.namespace_(),
                  test_document1_.uri(), document_id)));
  EXPECT_FALSE(document_store->GetAliveDocumentFilterData(
      document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(document_id));
}

TEST_P(DocumentStoreTest, ForceDeleteAlreadyDeletedDocumentReturnsNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));
  DocumentId document_id = put_result.new_document_id;

  // Sanity check that the document is alive.
  ASSERT_TRUE(document_store->GetAliveDocumentFilterData(
      document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  ASSERT_TRUE(document_store->GetNonDeletedDocumentFilterData(document_id));

  // First time is OK
  EXPECT_THAT(document_store->ForceDelete(document_id),
              IsOkAndHolds(EqualsDocumentMetadata(
                  test_document1_.schema(), test_document1_.namespace_(),
                  test_document1_.uri(), document_id)));

  // Deleting it again should get NOT_FOUND.
  EXPECT_THAT(document_store->ForceDelete(document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, ForceDeleteExpiredDocumentOk) {
  fake_clock_.SetSystemTimeMilliseconds(0);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "uri")
                               .SetSchema("email")
                               .SetCreationTimestampMs(0)
                               .SetTtlMs(1000)
                               .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      document_store->Put(document_util::CreateDocumentWrapper(document)));
  DocumentId document_id = put_result.new_document_id;

  // Sanity check that the document is alive.
  ASSERT_TRUE(document_store->GetAliveDocumentFilterData(
      document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  ASSERT_TRUE(document_store->GetNonDeletedDocumentFilterData(document_id));

  // Adjust the clock to make the document expired.
  fake_clock_.SetSystemTimeMilliseconds(2000);
  ASSERT_FALSE(document_store->GetAliveDocumentFilterData(
      document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  ASSERT_TRUE(document_store->GetNonDeletedDocumentFilterData(document_id));

  // Deleting an expired document is OK.
  EXPECT_THAT(document_store->ForceDelete(document_id),
              IsOkAndHolds(EqualsDocumentMetadata(
                  document.schema(), document.namespace_(), document.uri(),
                  document_id)));
  EXPECT_FALSE(document_store->GetAliveDocumentFilterData(
      document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(document_id));
}

TEST_P(DocumentStoreTest, DeleteByNamespaceOk) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 = test_document1_;
  document1.set_namespace_("namespace.1");
  document1.set_uri("uri1");
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));

  DocumentProto document2 = test_document1_;
  document2.set_namespace_("namespace.2");
  document2.set_uri("uri1");
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document2)));

  DocumentProto document3 = test_document1_;
  document3.set_namespace_("namespace.3");
  document3.set_uri("uri1");
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document3)));

  DocumentProto document4 = test_document1_;
  document4.set_namespace_("namespace.1");
  document4.set_uri("uri2");
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document4)));

  // DELETE namespace.1. document1 and document 4 should be deleted. document2
  // and document3 should still be retrievable.
  DocumentStore::DeleteByGroupResult group_result =
      doc_store->DeleteByNamespace("namespace.1");
  EXPECT_THAT(group_result.status, IsOk());
  EXPECT_THAT(group_result.num_docs_deleted, Eq(2));
  EXPECT_THAT(doc_store->Get(document1.namespace_(), document1.uri()),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->Get(document2.namespace_(), document2.uri()),
              IsOkAndHolds(EqualsProto(document2)));
  EXPECT_THAT(doc_store->Get(document3.namespace_(), document3.uri()),
              IsOkAndHolds(EqualsProto(document3)));
  EXPECT_THAT(doc_store->Get(document4.namespace_(), document4.uri()),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, DeleteByNamespaceNonexistentNamespaceNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Validates that deleting something non-existing won't append anything to
  // ground truth
  int64_t document_log_size_before = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());

  EXPECT_THAT(doc_store->DeleteByNamespace("nonexistent_namespace").status,
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  int64_t document_log_size_after = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());
  EXPECT_THAT(document_log_size_before, Eq(document_log_size_after));
}

TEST_P(DocumentStoreTest, DeleteByNamespaceNoExistingDocumentsNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));
  ICING_EXPECT_OK(document_store->Delete(
      test_document1_.namespace_(), test_document1_.uri(),
      fake_clock_.GetSystemTimeMilliseconds()));

  // At this point, there are no existing documents with the namespace, even
  // though Icing's derived files know about this namespace. We should still
  // return NOT_FOUND since nothing existing has this namespace.
  EXPECT_THAT(
      document_store->DeleteByNamespace(test_document1_.namespace_()).status,
      StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, DeleteByNamespaceRecoversOk) {
  DocumentProto document1 = test_document1_;
  document1.set_namespace_("namespace.1");
  document1.set_uri("uri1");

  DocumentProto document2 = test_document1_;
  document2.set_namespace_("namespace.2");
  document2.set_uri("uri1");

  DocumentProto document3 = test_document1_;
  document3.set_namespace_("namespace.3");
  document3.set_uri("uri1");

  DocumentProto document4 = test_document1_;
  document4.set_namespace_("namespace.1");
  document4.set_uri("uri2");

  int64_t document_log_size_before;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK(
        doc_store->Put(document_util::CreateDocumentWrapper(document1)));
    ICING_ASSERT_OK(
        doc_store->Put(document_util::CreateDocumentWrapper(document2)));
    ICING_ASSERT_OK(
        doc_store->Put(document_util::CreateDocumentWrapper(document3)));
    ICING_ASSERT_OK(
        doc_store->Put(document_util::CreateDocumentWrapper(document4)));

    // DELETE namespace.1. document1 and document 4 should be deleted. document2
    // and document3 should still be retrievable.
    DocumentStore::DeleteByGroupResult group_result =
        doc_store->DeleteByNamespace("namespace.1");
    EXPECT_THAT(group_result.status, IsOk());
    EXPECT_THAT(group_result.num_docs_deleted, Eq(2));

    document_log_size_before = filesystem_.GetFileSize(
        absl_ports::StrCat(document_store_dir_, "/",
                           DocumentLogCreator::GetDocumentLogFilename())
            .c_str());
  }  // Destructors should update checksum and persist all data to file.

  CorruptDocStoreHeaderChecksumFile();
  // Successfully recover from a corrupt derived file issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Make sure we didn't add anything to the ground truth after we recovered.
  int64_t document_log_size_after = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());
  EXPECT_EQ(document_log_size_before, document_log_size_after);

  EXPECT_THAT(doc_store->Get(document1.namespace_(), document1.uri()),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->Get(document2.namespace_(), document2.uri()),
              IsOkAndHolds(EqualsProto(document2)));
  EXPECT_THAT(doc_store->Get(document3.namespace_(), document3.uri()),
              IsOkAndHolds(EqualsProto(document3)));
  EXPECT_THAT(doc_store->Get(document4.namespace_(), document4.uri()),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, DeleteBySchemaTypeOk) {
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .AddType(SchemaTypeConfigBuilder().SetType("person"))
          .Build();

  std::string schema_store_dir = schema_store_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));

  ICING_ASSERT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto email_document_1 = DocumentBuilder()
                                       .SetKey("namespace1", "1")
                                       .SetSchema("email")
                                       .SetCreationTimestampMs(1)
                                       .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_put_result1,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_document_1)));
  EXPECT_THAT(email_put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_put_result1.was_replacement);
  DocumentId email_1_document_id = email_put_result1.new_document_id;

  DocumentProto email_document_2 = DocumentBuilder()
                                       .SetKey("namespace2", "2")
                                       .SetSchema("email")
                                       .SetCreationTimestampMs(1)
                                       .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_put_result2,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_document_2)));
  EXPECT_THAT(email_put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_put_result2.was_replacement);
  DocumentId email_2_document_id = email_put_result2.new_document_id;

  DocumentProto message_document = DocumentBuilder()
                                       .SetKey("namespace", "3")
                                       .SetSchema("message")
                                       .SetCreationTimestampMs(1)
                                       .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult message_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(message_document)));
  EXPECT_THAT(message_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(message_put_result.was_replacement);
  DocumentId message_document_id = message_put_result.new_document_id;

  DocumentProto person_document = DocumentBuilder()
                                      .SetKey("namespace", "4")
                                      .SetSchema("person")
                                      .SetCreationTimestampMs(1)
                                      .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult person_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(person_document)));
  EXPECT_THAT(person_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(person_put_result.was_replacement);
  DocumentId person_document_id = person_put_result.new_document_id;

  // Delete the "email" type and ensure that it works across both
  // email_document's namespaces. And that other documents aren't affected.
  DocumentStore::DeleteByGroupResult group_result =
      document_store->DeleteBySchemaType("email");
  EXPECT_THAT(group_result.status, IsOk());
  EXPECT_THAT(group_result.num_docs_deleted, Eq(2));
  EXPECT_THAT(document_store->Get(email_1_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(email_2_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(message_document_id),
              IsOkAndHolds(EqualsProto(message_document)));
  EXPECT_THAT(document_store->Get(person_document_id),
              IsOkAndHolds(EqualsProto(person_document)));

  // Delete the "message" type and check that other documents aren't affected
  group_result = document_store->DeleteBySchemaType("message");
  EXPECT_THAT(group_result.status, IsOk());
  EXPECT_THAT(group_result.num_docs_deleted, Eq(1));
  EXPECT_THAT(document_store->Get(email_1_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(email_2_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(message_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(person_document_id),
              IsOkAndHolds(EqualsProto(person_document)));
}

TEST_P(DocumentStoreTest, DeleteBySchemaTypeNonexistentSchemaTypeNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Validates that deleting something non-existing won't append anything to
  // ground truth
  int64_t document_log_size_before = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());

  EXPECT_THAT(document_store->DeleteBySchemaType("nonexistent_type").status,
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  int64_t document_log_size_after = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());

  EXPECT_THAT(document_log_size_before, Eq(document_log_size_after));
}

TEST_P(DocumentStoreTest, DeleteBySchemaTypeNoExistingDocumentsNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));
  ICING_EXPECT_OK(document_store->Delete(
      test_document1_.namespace_(), test_document1_.uri(),
      fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_THAT(
      document_store->DeleteBySchemaType(test_document1_.schema()).status,
      StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, DeleteBySchemaTypeRecoversOk) {
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  std::string schema_store_dir = schema_store_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));

  ICING_ASSERT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  DocumentId email_document_id;
  DocumentId message_document_id;

  DocumentProto email_document = DocumentBuilder()
                                     .SetKey("namespace", "1")
                                     .SetSchema("email")
                                     .SetCreationTimestampMs(1)
                                     .Build();

  DocumentProto message_document = DocumentBuilder()
                                       .SetKey("namespace", "2")
                                       .SetSchema("message")
                                       .SetCreationTimestampMs(1)
                                       .Build();
  int64_t document_log_size_before;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> document_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult email_put_result,
        document_store->Put(
            document_util::CreateDocumentWrapper(email_document)));
    EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(email_put_result.was_replacement);
    email_document_id = email_put_result.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult message_put_result,
        document_store->Put(
            document_util::CreateDocumentWrapper(message_document)));
    EXPECT_THAT(message_put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(message_put_result.was_replacement);
    message_document_id = message_put_result.new_document_id;
    // Delete "email". "message" documents should still be retrievable.
    DocumentStore::DeleteByGroupResult group_result =
        document_store->DeleteBySchemaType("email");
    EXPECT_THAT(group_result.status, IsOk());
    EXPECT_THAT(group_result.num_docs_deleted, Eq(1));

    document_log_size_before = filesystem_.GetFileSize(
        absl_ports::StrCat(document_store_dir_, "/",
                           DocumentLogCreator::GetDocumentLogFilename())
            .c_str());
  }  // Destructors should update checksum and persist all data to file.

  CorruptDocStoreHeaderChecksumFile();
  // Successfully recover from a corrupt derived file issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Make sure we didn't add anything to the ground truth after we recovered.
  int64_t document_log_size_after = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());
  EXPECT_EQ(document_log_size_before, document_log_size_after);

  EXPECT_THAT(document_store->Get(email_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(message_document_id),
              IsOkAndHolds(EqualsProto(message_document)));
}

TEST_P(DocumentStoreTest, PutDeleteThenPut) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  ICING_EXPECT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  ICING_EXPECT_OK(doc_store->Delete(test_document1_.namespace_(),
                                    test_document1_.uri(),
                                    fake_clock_.GetSystemTimeMilliseconds()));
  ICING_EXPECT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
}

TEST_P(DocumentStoreTest, DeletedSchemaTypeFromSchemaStoreRecoversOk) {
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  std::string schema_store_dir = schema_store_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));

  ICING_ASSERT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  DocumentId email_document_id;
  DocumentId message_document_id;

  DocumentProto email_document = DocumentBuilder()
                                     .SetKey("namespace", "email")
                                     .SetSchema("email")
                                     .SetCreationTimestampMs(1)
                                     .Build();

  DocumentProto message_document = DocumentBuilder()
                                       .SetKey("namespace", "message")
                                       .SetSchema("message")
                                       .SetCreationTimestampMs(1)
                                       .Build();
  int64_t document_log_size_before;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> document_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult email_put_result,
        document_store->Put(
            document_util::CreateDocumentWrapper(email_document)));
    EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(email_put_result.was_replacement);
    email_document_id = email_put_result.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult message_put_result,
        document_store->Put(
            document_util::CreateDocumentWrapper(message_document)));
    EXPECT_THAT(message_put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(message_put_result.was_replacement);
    message_document_id = message_put_result.new_document_id;

    // Delete "email". "message" documents should still be retrievable.
    DocumentStore::DeleteByGroupResult group_result =
        document_store->DeleteBySchemaType("email");
    EXPECT_THAT(group_result.status, IsOk());
    EXPECT_THAT(group_result.num_docs_deleted, Eq(1));

    EXPECT_THAT(document_store->Get(email_document_id),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    EXPECT_THAT(document_store->Get(message_document_id),
                IsOkAndHolds(EqualsProto(message_document)));

    document_log_size_before = filesystem_.GetFileSize(
        absl_ports::StrCat(document_store_dir_, "/",
                           DocumentLogCreator::GetDocumentLogFilename())
            .c_str());
  }  // Destructors should update checksum and persist all data to file.

  CorruptDocStoreHeaderChecksumFile();

  SchemaProto new_schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();
  ICING_EXPECT_OK(schema_store->SetSchema(
      new_schema, /*ignore_errors_and_delete_documents=*/true));

  // Successfully recover from a corrupt derived file issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Make sure we didn't add anything to the ground truth after we recovered.
  int64_t document_log_size_after = filesystem_.GetFileSize(
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str());
  EXPECT_EQ(document_log_size_before, document_log_size_after);

  EXPECT_THAT(document_store->Get(email_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(message_document_id),
              IsOkAndHolds(EqualsProto(message_document)));
}

TEST_P(DocumentStoreTest, PurgeExpiredDocuments) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto doc1 = DocumentBuilder()
                           .SetKey("namespace", "uri1")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(2000)
                           .Build();
  DocumentProto doc2 = DocumentBuilder()
                           .SetKey("namespace", "uri2")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1200)
                           .Build();
  DocumentProto doc3 = DocumentBuilder()
                           .SetKey("namespace", "uri3")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(500)
                           .Build();
  DocumentProto doc4 = DocumentBuilder()
                           .SetKey("namespace", "uri4")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1800)
                           .Build();
  DocumentProto doc5 = DocumentBuilder()
                           .SetKey("namespace", "uri5")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1000)
                           .Build();
  // Put doc1 to doc5.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(document_util::CreateDocumentWrapper(doc1)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      document_store->Put(document_util::CreateDocumentWrapper(doc2)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result3,
      document_store->Put(document_util::CreateDocumentWrapper(doc3)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result4,
      document_store->Put(document_util::CreateDocumentWrapper(doc4)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result5,
      document_store->Put(document_util::CreateDocumentWrapper(doc5)));
  DocumentId doc_id1 = put_result1.new_document_id;
  DocumentId doc_id2 = put_result2.new_document_id;
  DocumentId doc_id3 = put_result3.new_document_id;
  DocumentId doc_id4 = put_result4.new_document_id;
  DocumentId doc_id5 = put_result5.new_document_id;

  // Purge expired documents at t = 1200. doc2, doc3, doc5 should be purged.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentGroupInfo expired_docs_group_info,
      document_store->PurgeExpiredDocuments(/*current_time_ms=*/1200));
  EXPECT_THAT(expired_docs_group_info.Get(),
              UnorderedElementsAre(
                  Pair(EqualsDocumentGroupKey("email", "namespace"),
                       ElementsAre(EqualsDocumentUriId(doc2.uri(), doc_id2),
                                   EqualsDocumentUriId(doc3.uri(), doc_id3),
                                   EqualsDocumentUriId(doc5.uri(), doc_id5)))));
  EXPECT_TRUE(document_store->GetNonDeletedDocumentFilterData(doc_id1));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id2));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id3));
  EXPECT_TRUE(document_store->GetNonDeletedDocumentFilterData(doc_id4));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id5));
}

TEST_P(DocumentStoreTest, PurgeExpiredDocuments_shouldSkipDeletedDocuments) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto doc1 = DocumentBuilder()
                           .SetKey("namespace", "uri1")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(2000)
                           .Build();
  DocumentProto doc2 = DocumentBuilder()
                           .SetKey("namespace", "uri2")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1200)
                           .Build();
  DocumentProto doc3 = DocumentBuilder()
                           .SetKey("namespace", "uri3")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(500)
                           .Build();
  DocumentProto doc4 = DocumentBuilder()
                           .SetKey("namespace", "uri4")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1800)
                           .Build();
  DocumentProto doc5 = DocumentBuilder()
                           .SetKey("namespace", "uri5")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1000)
                           .Build();
  // Put doc1 to doc5.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(document_util::CreateDocumentWrapper(doc1)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      document_store->Put(document_util::CreateDocumentWrapper(doc2)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result3,
      document_store->Put(document_util::CreateDocumentWrapper(doc3)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result4,
      document_store->Put(document_util::CreateDocumentWrapper(doc4)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result5,
      document_store->Put(document_util::CreateDocumentWrapper(doc5)));
  DocumentId doc_id1 = put_result1.new_document_id;
  DocumentId doc_id2 = put_result2.new_document_id;
  DocumentId doc_id3 = put_result3.new_document_id;
  DocumentId doc_id4 = put_result4.new_document_id;
  DocumentId doc_id5 = put_result5.new_document_id;

  // Delete doc3.
  ICING_ASSERT_OK(document_store->Delete(doc3.namespace_(), doc3.uri(),
                                         /*current_time_ms=*/0));

  // Purge expired documents at t = 1200. doc2, doc5 should be purged. Since
  // doc3 was already deleted, it should be skipped.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentGroupInfo expired_docs_group_info,
      document_store->PurgeExpiredDocuments(/*current_time_ms=*/1200));
  EXPECT_THAT(expired_docs_group_info.Get(),
              UnorderedElementsAre(
                  Pair(EqualsDocumentGroupKey("email", "namespace"),
                       ElementsAre(EqualsDocumentUriId(doc2.uri(), doc_id2),
                                   EqualsDocumentUriId(doc5.uri(), doc_id5)))));
  EXPECT_TRUE(document_store->GetNonDeletedDocumentFilterData(doc_id1));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id2));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id3));
  EXPECT_TRUE(document_store->GetNonDeletedDocumentFilterData(doc_id4));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id5));
}

TEST_P(DocumentStoreTest,
       PurgeExpiredDocuments_shouldPurgeDocumentsThatExpireWithinThreshold) {
  auto custom_feature_flags = std::make_unique<FeatureFlags>(
      FeatureFlagsBuilder(GetTestFeatureFlags())
          .set_expired_document_purge_threshold_ms(1000)  // 1 second
          .Build());

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          custom_feature_flags.get(),
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));

  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto doc1 = DocumentBuilder()
                           .SetKey("namespace", "uri1")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(2000)
                           .Build();
  DocumentProto doc2 = DocumentBuilder()
                           .SetKey("namespace", "uri2")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(3000)
                           .Build();
  DocumentProto doc3 = DocumentBuilder()
                           .SetKey("namespace", "uri3")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(3001)
                           .Build();
  DocumentProto doc4 = DocumentBuilder()
                           .SetKey("namespace", "uri4")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1200)
                           .Build();
  // Put doc1 to doc4.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(document_util::CreateDocumentWrapper(doc1)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      document_store->Put(document_util::CreateDocumentWrapper(doc2)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result3,
      document_store->Put(document_util::CreateDocumentWrapper(doc3)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result4,
      document_store->Put(document_util::CreateDocumentWrapper(doc4)));
  DocumentId doc_id1 = put_result1.new_document_id;
  DocumentId doc_id2 = put_result2.new_document_id;
  DocumentId doc_id3 = put_result3.new_document_id;
  DocumentId doc_id4 = put_result4.new_document_id;

  // Purge expired documents at t = 2000. doc1, doc2, doc4 should be purged.
  // Doc3 should still be alive.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentGroupInfo expired_docs_group_info,
      document_store->PurgeExpiredDocuments(/*current_time_ms=*/2000));
  EXPECT_THAT(expired_docs_group_info.Get(),
              UnorderedElementsAre(
                  Pair(EqualsDocumentGroupKey("email", "namespace"),
                       ElementsAre(EqualsDocumentUriId(doc1.uri(), doc_id1),
                                   EqualsDocumentUriId(doc2.uri(), doc_id2),
                                   EqualsDocumentUriId(doc4.uri(), doc_id4)))));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id1));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id2));
  EXPECT_TRUE(document_store->GetNonDeletedDocumentFilterData(doc_id3));
  EXPECT_FALSE(document_store->GetNonDeletedDocumentFilterData(doc_id4));
}

TEST_P(DocumentStoreTest, GetNextExpiredDocumentTimestampMs) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto doc1 = DocumentBuilder()
                           .SetKey("namespace", "uri1")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(2000)  // Expires at 2000 ms.
                           .Build();
  DocumentProto doc2 = DocumentBuilder()
                           .SetKey("namespace", "uri2")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1200)  // Expires at 1200 ms.
                           .Build();
  DocumentProto doc3 = DocumentBuilder()
                           .SetKey("namespace", "uri3")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(500)  // Expires at 500 ms.
                           .Build();
  DocumentProto doc4 = DocumentBuilder()
                           .SetKey("namespace", "uri4")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1800)  // Expires at 1800 ms.
                           .Build();
  DocumentProto doc5 = DocumentBuilder()
                           .SetKey("namespace", "uri5")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1000)  // Expires at 1000 ms.
                           .Build();
  // Put doc1 to doc5.
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc1)));
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc2)));
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc3)));
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc4)));
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc5)));

  EXPECT_THAT(
      document_store->GetNextExpiredDocumentTimestampMs(/*current_time_ms=*/0),
      Eq(500));
  EXPECT_THAT(document_store->GetNextExpiredDocumentTimestampMs(
                  /*current_time_ms=*/500),
              Eq(1000));
  EXPECT_THAT(document_store->GetNextExpiredDocumentTimestampMs(
                  /*current_time_ms=*/1000),
              Eq(1200));
  EXPECT_THAT(document_store->GetNextExpiredDocumentTimestampMs(
                  /*current_time_ms=*/1200),
              Eq(1800));
  EXPECT_THAT(document_store->GetNextExpiredDocumentTimestampMs(
                  /*current_time_ms=*/1800),
              Eq(2000));
  EXPECT_THAT(document_store->GetNextExpiredDocumentTimestampMs(
                  /*current_time_ms=*/2000),
              Eq(-1));
}

TEST_P(DocumentStoreTest,
       GetNextExpiredDocumentTimestampMs_shouldSkipDeletedDocuments) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto doc1 = DocumentBuilder()
                           .SetKey("namespace", "uri1")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(2000)  // Expires at 2000 ms.
                           .Build();
  DocumentProto doc2 = DocumentBuilder()
                           .SetKey("namespace", "uri2")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(500)  // Expires at 500 ms.
                           .Build();
  DocumentProto doc3 = DocumentBuilder()
                           .SetKey("namespace", "uri3")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(1200)  // Expires at 1200 ms.
                           .Build();

  // Put doc1 to doc3.
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc1)));
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc2)));
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc3)));

  EXPECT_THAT(
      document_store->GetNextExpiredDocumentTimestampMs(/*current_time_ms=*/0),
      Eq(500));

  // Delete doc2 and get the next expired document timestamp again with current
  // time = 0.
  ICING_ASSERT_OK(
      document_store->Delete("namespace", "uri2", /*current_time_ms=*/0));
  EXPECT_THAT(
      document_store->GetNextExpiredDocumentTimestampMs(/*current_time_ms=*/0),
      Eq(1200));
}

TEST_P(
    DocumentStoreTest,
    GetNextExpiredDocumentTimestampMs_shouldReturnNegativeOneIfNoDocumentExpires) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto doc1 = DocumentBuilder()
                           .SetKey("namespace", "uri1")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(0)  // Never expires.
                           .Build();
  DocumentProto doc2 = DocumentBuilder()
                           .SetKey("namespace", "uri2")
                           .SetSchema("email")
                           .SetCreationTimestampMs(0)
                           .SetTtlMs(0)  // Never expires.
                           .Build();

  // Put doc1 to doc5.
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc1)));
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(doc2)));

  EXPECT_THAT(
      document_store->GetNextExpiredDocumentTimestampMs(/*current_time_ms=*/0),
      Eq(-1));
}

TEST_P(DocumentStoreTest, OptimizeIntoSingleNamespace) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 = DocumentBuilder()
                                .SetKey("namespace", "uri1")
                                .SetSchema("email")
                                .SetCreationTimestampMs(100)
                                .SetTtlMs(1000)
                                .Build();

  DocumentProto document2 = DocumentBuilder()
                                .SetKey("namespace", "uri2")
                                .SetSchema("email")
                                .SetCreationTimestampMs(100)
                                .SetTtlMs(1000)
                                .Build();

  DocumentProto document3 = DocumentBuilder()
                                .SetKey("namespace", "uri3")
                                .SetSchema("email")
                                .SetCreationTimestampMs(100)
                                .SetTtlMs(100)
                                .Build();

  // Nothing should have expired yet.
  fake_clock_.SetSystemTimeMilliseconds(100);

  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document1, /*num_string_tokens=*/0)));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document2, /*num_string_tokens=*/0)));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document3, /*num_string_tokens=*/0)));

  std::string original_document_log = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());

  int64_t original_size =
      filesystem_.GetFileSize(original_document_log.c_str());

  // Optimizing into the same directory is not allowed
  EXPECT_THAT(doc_store->OptimizeInto(
                  document_store_dir_, lang_segmenter_.get(),
                  /*expired_blob_handles=*/std::unordered_set<std::string>()),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT,
                       HasSubstr("directory is the same")));

  std::string optimized_dir = document_store_dir_ + "_optimize";
  std::string optimized_document_log =
      optimized_dir + "/" + DocumentLogCreator::GetDocumentLogFilename();

  // Validates that the optimized document log has the same size if nothing is
  // deleted. Also namespace ids remain the same.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result1,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result1.document_id_old_to_new, ElementsAre(0, 1, 2));
  EXPECT_THAT(optimize_result1.namespace_id_old_to_new, ElementsAre(0));
  EXPECT_THAT(optimize_result1.should_rebuild_index, IsFalse());
  int64_t optimized_size1 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_EQ(original_size, optimized_size1);

  // Validates that the optimized document log has a smaller size if something
  // is deleted. Namespace ids remain the same.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  ICING_ASSERT_OK(doc_store->Delete("namespace", "uri1",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  // DocumentId 0 is removed.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result2,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result2.document_id_old_to_new,
              ElementsAre(kInvalidDocumentId, 0, 1));
  EXPECT_THAT(optimize_result2.namespace_id_old_to_new, ElementsAre(0));
  EXPECT_THAT(optimize_result2.should_rebuild_index, IsFalse());
  int64_t optimized_size2 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_THAT(original_size, Gt(optimized_size2));

  // Document3 has expired since this is past its creation (100) + ttl (100).
  // But document1 and document2 should be fine since their ttl's were 1000.
  fake_clock_.SetSystemTimeMilliseconds(300);

  // Validates that the optimized document log has a smaller size if something
  // expired. Namespace ids remain the same.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  // DocumentId 0 is removed, and DocumentId 2 is expired.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result3,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result3.document_id_old_to_new,
              ElementsAre(kInvalidDocumentId, 0, kInvalidDocumentId));
  EXPECT_THAT(optimize_result3.namespace_id_old_to_new, ElementsAre(0));
  EXPECT_THAT(optimize_result3.should_rebuild_index, IsFalse());
  int64_t optimized_size3 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_THAT(optimized_size2, Gt(optimized_size3));

  // Delete the last document
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  ICING_ASSERT_OK(doc_store->Delete("namespace", "uri2",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  // DocumentId 0 and 1 is removed, and DocumentId 2 is expired. Since no
  // document with the namespace is added into new document store, the namespace
  // id will be invalid.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result4,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(
      optimize_result4.document_id_old_to_new,
      ElementsAre(kInvalidDocumentId, kInvalidDocumentId, kInvalidDocumentId));
  EXPECT_THAT(optimize_result4.namespace_id_old_to_new,
              ElementsAre(kInvalidNamespaceId));
  EXPECT_THAT(optimize_result4.should_rebuild_index, IsFalse());
  int64_t optimized_size4 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_THAT(optimized_size3, Gt(optimized_size4));
}

TEST_P(DocumentStoreTest, OptimizeIntoMultipleNamespaces) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document0 = DocumentBuilder()
                                .SetKey("namespace1", "uri0")
                                .SetSchema("email")
                                .SetCreationTimestampMs(100)
                                .SetTtlMs(1000)
                                .Build();

  DocumentProto document1 = DocumentBuilder()
                                .SetKey("namespace1", "uri1")
                                .SetSchema("email")
                                .SetCreationTimestampMs(100)
                                .SetTtlMs(1000)
                                .Build();

  DocumentProto document2 = DocumentBuilder()
                                .SetKey("namespace2", "uri2")
                                .SetSchema("email")
                                .SetCreationTimestampMs(100)
                                .SetTtlMs(1000)
                                .Build();

  DocumentProto document3 = DocumentBuilder()
                                .SetKey("namespace1", "uri3")
                                .SetSchema("email")
                                .SetCreationTimestampMs(100)
                                .SetTtlMs(1000)
                                .Build();

  DocumentProto document4 = DocumentBuilder()
                                .SetKey("namespace3", "uri4")
                                .SetSchema("email")
                                .SetCreationTimestampMs(100)
                                .SetTtlMs(1000)
                                .Build();

  // Nothing should have expired yet.
  fake_clock_.SetSystemTimeMilliseconds(100);

  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document0, /*num_string_tokens=*/0)));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document1, /*num_string_tokens=*/0)));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document2, /*num_string_tokens=*/0)));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document3, /*num_string_tokens=*/0)));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document4, /*num_string_tokens=*/0)));

  std::string original_document_log = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());

  int64_t original_size =
      filesystem_.GetFileSize(original_document_log.c_str());

  std::string optimized_dir = document_store_dir_ + "_optimize";
  std::string optimized_document_log =
      optimized_dir + "/" + DocumentLogCreator::GetDocumentLogFilename();

  // Validates that the optimized document log has the same size if nothing is
  // deleted. Also namespace ids remain the same.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result1,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result1.document_id_old_to_new,
              ElementsAre(0, 1, 2, 3, 4));
  EXPECT_THAT(optimize_result1.namespace_id_old_to_new, ElementsAre(0, 1, 2));
  EXPECT_THAT(optimize_result1.should_rebuild_index, IsFalse());
  int64_t optimized_size1 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_EQ(original_size, optimized_size1);

  // Validates that the optimized document log has a smaller size if something
  // is deleted.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  // Delete DocumentId 0 with namespace1.
  // - Before: ["namespace1#uri0", "namespace1#uri1", "namespace2#uri2",
  //   "namespace1#uri3", "namespace3#uri4"]
  // - After: [nil, "namespace1#uri1", "namespace2#uri2", "namespace1#uri3",
  //   "namespace3#uri4"]
  // In this case, new_doc_store will assign namespace ids in ["namespace1",
  // "namespace2", "namespace3"] order. Since new_doc_store has the same order
  // of namespace id assignment, namespace ids remain the same.
  ICING_ASSERT_OK(doc_store->Delete("namespace1", "uri0",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result2,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result2.document_id_old_to_new,
              ElementsAre(kInvalidDocumentId, 0, 1, 2, 3));
  EXPECT_THAT(optimize_result2.namespace_id_old_to_new, ElementsAre(0, 1, 2));
  EXPECT_THAT(optimize_result2.should_rebuild_index, IsFalse());
  int64_t optimized_size2 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_THAT(original_size, Gt(optimized_size2));

  // Validates that the optimized document log has a smaller size if something
  // is deleted.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  // Delete DocumentId 1 with namespace1.
  // - Before: [nil, "namespace1#uri1", "namespace2#uri2", "namespace1#uri3",
  //   "namespace3#uri4"]
  // - After: [nil, nil, "namespace2#uri2", "namespace1#uri3",
  //   "namespace3#uri4"]
  // In this case, new_doc_store will assign namespace ids in ["namespace2",
  // "namespace1", "namespace3"] order, so namespace_id_old_to_new should
  // reflect the change.
  ICING_ASSERT_OK(doc_store->Delete("namespace1", "uri1",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result3,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result3.document_id_old_to_new,
              ElementsAre(kInvalidDocumentId, kInvalidDocumentId, 0, 1, 2));
  EXPECT_THAT(optimize_result3.namespace_id_old_to_new, ElementsAre(1, 0, 2));
  EXPECT_THAT(optimize_result3.should_rebuild_index, IsFalse());
  int64_t optimized_size3 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_THAT(optimized_size2, Gt(optimized_size3));

  // Validates that the optimized document log has a smaller size if something
  // is deleted.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  // Delete DocumentId 3 with namespace1.
  // - Before: [nil, nil, "namespace2#uri2", "namespace1#uri3",
  //   "namespace3#uri4"]
  // - After: [nil, nil, "namespace2#uri2", nil, "namespace3#uri4"]
  // In this case, new_doc_store will assign namespace ids in ["namespace2",
  // "namespace3"] order and "namespace1" will be never assigned, so
  // namespace_id_old_to_new should reflect the change.
  ICING_ASSERT_OK(doc_store->Delete("namespace1", "uri3",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result4,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result4.document_id_old_to_new,
              ElementsAre(kInvalidDocumentId, kInvalidDocumentId, 0,
                          kInvalidDocumentId, 1));
  EXPECT_THAT(optimize_result4.namespace_id_old_to_new,
              ElementsAre(kInvalidNamespaceId, 0, 1));
  EXPECT_THAT(optimize_result4.should_rebuild_index, IsFalse());
  int64_t optimized_size4 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_THAT(optimized_size3, Gt(optimized_size4));

  // Validates that the optimized document log has a smaller size if something
  // is deleted.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  // Delete DocumentId 4 with namespace3.
  // - Before: [nil, nil, "namespace2#uri2", nil, "namespace3#uri4"]
  // - After: [nil, nil, "namespace2#uri2", nil, nil]
  // In this case, new_doc_store will assign namespace ids in ["namespace2"]
  // order and "namespace1", "namespace3" will be never assigned, so
  // namespace_id_old_to_new should reflect the change.
  ICING_ASSERT_OK(doc_store->Delete("namespace3", "uri4",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result5,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result5.document_id_old_to_new,
              ElementsAre(kInvalidDocumentId, kInvalidDocumentId, 0,
                          kInvalidDocumentId, kInvalidDocumentId));
  EXPECT_THAT(optimize_result5.namespace_id_old_to_new,
              ElementsAre(kInvalidNamespaceId, 0, kInvalidNamespaceId));
  EXPECT_THAT(optimize_result5.should_rebuild_index, IsFalse());
  int64_t optimized_size5 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_THAT(optimized_size4, Gt(optimized_size5));

  // Validates that the optimized document log has a smaller size if something
  // is deleted.
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  // Delete DocumentId 2 with namespace2.
  // - Before: [nil, nil, "namespace2#uri2", nil, nil]
  // - After: [nil, nil, nil, nil, nil]
  // In this case, all documents were deleted, so there will be no namespace ids
  // either. namespace_id_old_to_new should reflect the change.
  ICING_ASSERT_OK(doc_store->Delete("namespace2", "uri2",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result6,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(
      optimize_result6.document_id_old_to_new,
      ElementsAre(kInvalidDocumentId, kInvalidDocumentId, kInvalidDocumentId,
                  kInvalidDocumentId, kInvalidDocumentId));
  EXPECT_THAT(optimize_result6.namespace_id_old_to_new,
              ElementsAre(kInvalidNamespaceId, kInvalidNamespaceId,
                          kInvalidNamespaceId));
  EXPECT_THAT(optimize_result6.should_rebuild_index, IsFalse());
  int64_t optimized_size6 =
      filesystem_.GetFileSize(optimized_document_log.c_str());
  EXPECT_THAT(optimized_size5, Gt(optimized_size6));
}

TEST_P(DocumentStoreTest, OptimizeIntoForEmptyDocumentStore) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  std::string optimized_dir = document_store_dir_ + "_optimize";
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result.document_id_old_to_new, IsEmpty());
  EXPECT_THAT(optimize_result.namespace_id_old_to_new, IsEmpty());
  EXPECT_THAT(optimize_result.should_rebuild_index, IsFalse());
}

TEST_P(DocumentStoreTest, ShouldRecoverFromDataLoss) {
  DocumentId document_id1, document_id2;
  {
    // Can put and delete fine.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result1,
                               doc_store->Put(CreateDocumentWrapper(
                                   test_document1_, /*num_string_tokens=*/4)));
    EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result1.was_replacement);
    document_id1 = put_result1.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result2,
                               doc_store->Put(CreateDocumentWrapper(
                                   test_document2_, /*num_string_tokens=*/4)));
    EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result2.was_replacement);
    document_id2 = put_result2.new_document_id;
    EXPECT_THAT(doc_store->Get(document_id1),
                IsOkAndHolds(EqualsProto(test_document1_)));
    EXPECT_THAT(doc_store->Get(document_id2),
                IsOkAndHolds(EqualsProto(test_document2_)));
    // Checks derived score cache
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id1),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
            /*length_in_tokens=*/4,
            /*has_valid_scorable_property_cache_index=*/true)));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id2),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
            /*length_in_tokens=*/4,
            /*has_valid_scorable_property_cache_index=*/true)));
    EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
                IsOkAndHolds(CorpusAssociatedScoreData(
                    /*num_docs=*/2, /*sum_length_in_tokens=*/8)));

    // Checks derived scorable property set cache
    std::unique_ptr<ScorablePropertySet> scorable_property_set_doc1 =
        doc_store->GetScorablePropertySet(
            document_id1, fake_clock_.GetSystemTimeMilliseconds());
    EXPECT_THAT(
        scorable_property_set_doc1->GetScorablePropertyProto("score"),
        Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({1.5, 2.5}))));
    std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
        doc_store->GetScorablePropertySet(
            document_id2, fake_clock_.GetSystemTimeMilliseconds());
    EXPECT_THAT(
        scorable_property_set_doc2->GetScorablePropertyProto("score"),
        Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({3.5, 4.5}))));

    // Delete document 1
    EXPECT_THAT(doc_store->Delete("icing", "email/1",
                                  fake_clock_.GetSystemTimeMilliseconds()),
                IsOk());
    EXPECT_THAT(doc_store->Get(document_id1),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    EXPECT_THAT(doc_store->Get(document_id2),
                IsOkAndHolds(EqualsProto(test_document2_)));
  }

  // "Corrupt" the content written in the log by adding non-checksummed data to
  // it. This will mess up the checksum of the proto log, forcing it to rewind
  // to the last saved point.
  DocumentProto document = DocumentBuilder().SetKey("namespace", "uri").Build();
  const std::string serialized_document = document.SerializeAsString();

  const std::string document_log_file = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());
  int64_t file_size = filesystem_.GetFileSize(document_log_file.c_str());
  filesystem_.PWrite(document_log_file.c_str(), file_size,
                     serialized_document.data(), serialized_document.size());

  // Successfully recover from a data loss issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->Get(document_id1),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->Get(document_id2),
              IsOkAndHolds(EqualsProto(test_document2_)));
  // Checks derived filter cache
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData doc_filter_data,
      doc_store->GetAliveDocumentFilterData(
          document_id2, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_filter_data,
              Eq(DocumentFilterData(/*namespace_id=*/0, /*schema_type_id=*/0,
                                    document2_expiration_timestamp_)));

  // Checks derived score cache
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id2),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
          /*length_in_tokens=*/4,
          /*has_valid_scorable_property_cache_index=*/true)));
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
              IsOkAndHolds(CorpusAssociatedScoreData(
                  /*num_docs=*/1, /*sum_length_in_tokens=*/4)));

  // Checks derived scorable property set cache
  EXPECT_EQ(doc_store->GetScorablePropertySet(
                document_id1, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);
  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
      doc_store->GetScorablePropertySet(
          document_id2, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("score"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({3.5, 4.5}))));
}

TEST_P(DocumentStoreTest, ShouldRecoverFromCorruptDerivedFile) {
  DocumentId document_id1, document_id2;
  {
    // Can put and delete fine.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result1,
                               doc_store->Put(CreateDocumentWrapper(
                                   test_document1_, /*num_string_tokens=*/4)));
    EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result1.was_replacement);
    document_id1 = put_result1.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result2,
                               doc_store->Put(CreateDocumentWrapper(
                                   test_document2_, /*num_string_tokens=*/4)));
    EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result2.was_replacement);
    document_id2 = put_result2.new_document_id;
    EXPECT_THAT(doc_store->Get(document_id1),
                IsOkAndHolds(EqualsProto(test_document1_)));
    EXPECT_THAT(doc_store->Get(document_id2),
                IsOkAndHolds(EqualsProto(test_document2_)));
    // Checks derived score cache
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id1),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
            /*length_in_tokens=*/4,
            /*has_valid_scorable_property_cache_index=*/true)));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id2),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
            /*length_in_tokens=*/4,
            /*has_valid_scorable_property_cache_index=*/true)));
    EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
                IsOkAndHolds(CorpusAssociatedScoreData(
                    /*num_docs=*/2, /*sum_length_in_tokens=*/8)));
    // Checks derived scorable property set cache
    std::unique_ptr<ScorablePropertySet> scorable_property_set_doc1 =
        doc_store->GetScorablePropertySet(
            document_id1, fake_clock_.GetSystemTimeMilliseconds());
    EXPECT_THAT(
        scorable_property_set_doc1->GetScorablePropertyProto("score"),
        Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({1.5, 2.5}))));
    std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
        doc_store->GetScorablePropertySet(
            document_id2, fake_clock_.GetSystemTimeMilliseconds());
    EXPECT_THAT(
        scorable_property_set_doc2->GetScorablePropertyProto("score"),
        Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({3.5, 4.5}))));

    // Delete document 1
    EXPECT_THAT(doc_store->Delete("icing", "email/1",
                                  fake_clock_.GetSystemTimeMilliseconds()),
                IsOk());
    EXPECT_THAT(doc_store->Get(document_id1),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    EXPECT_THAT(doc_store->Get(document_id2),
                IsOkAndHolds(EqualsProto(test_document2_)));

    EXPECT_THAT(doc_store->ReportUsage(CreateUsageReport(
                    /*name_space=*/"icing", /*uri=*/"email/2",
                    /*timestamp_ms=*/0, UsageReport::USAGE_TYPE1)),
                IsOk());
  }

  // "Corrupt" one of the derived files by modifying an existing data without
  // calling PersistToDisk() or updating its checksum. This will mess up the
  // checksum and throw an error on the derived file's initialization.
  const std::string document_id_mapper_file =
      absl_ports::StrCat(document_store_dir_, "/document_id_mapper");
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<FileBackedVector<int64_t>> document_id_mapper,
      FileBackedVector<int64_t>::Create(
          filesystem_, document_id_mapper_file,
          MemoryMappedFile::READ_WRITE_AUTO_SYNC));
  int64_t corrupt_document_id = 1;
  int64_t corrupt_offset = 123456;
  EXPECT_THAT(document_id_mapper->Set(corrupt_document_id, corrupt_offset),
              IsOk());

  // Will get error when initializing document id mapper file, so it will
  // trigger RegenerateDerivedFiles.
  // Successfully recover from a corrupt derived file issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->Get(document_id1),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->Get(document_id2),
              IsOkAndHolds(EqualsProto(test_document2_)));

  // Checks derived filter cache
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData doc_filter_data,
      doc_store->GetAliveDocumentFilterData(
          document_id2, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_filter_data,
              Eq(DocumentFilterData(/*namespace_id=*/0, /*schema_type_id=*/0,
                                    document2_expiration_timestamp_)));

  // Checks derived score cache
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id2),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
          /*length_in_tokens=*/4,
          /*has_valid_scorable_property_cache_index=*/true)));
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
              IsOkAndHolds(CorpusAssociatedScoreData(
                  /*num_docs=*/1, /*sum_length_in_tokens=*/4)));

  // Checks usage score data - note that they aren't regenerated from
  // scratch.
  UsageStore::UsageScores expected_scores;
  expected_scores.usage_type1_count = 1;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      doc_store->GetUsageScores(document_id2,
                                fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Checks derived scorable property set cache
  EXPECT_EQ(doc_store->GetScorablePropertySet(
                document_id1, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);
  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
      doc_store->GetScorablePropertySet(
          document_id2, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("score"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({3.5, 4.5}))));
}

TEST_P(DocumentStoreTest, ShouldRecoverFromDiscardDerivedFiles) {
  DocumentId document_id1, document_id2;
  {
    // Can put and delete fine.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result1,
                               doc_store->Put(CreateDocumentWrapper(
                                   test_document1_, /*num_string_tokens=*/4)));
    EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result1.was_replacement);
    document_id1 = put_result1.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result2,
                               doc_store->Put(CreateDocumentWrapper(
                                   test_document2_, /*num_string_tokens=*/4)));
    EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result2.was_replacement);
    document_id2 = put_result2.new_document_id;
    EXPECT_THAT(doc_store->Get(document_id1),
                IsOkAndHolds(EqualsProto(test_document1_)));
    EXPECT_THAT(doc_store->Get(document_id2),
                IsOkAndHolds(EqualsProto(test_document2_)));
    // Checks derived score cache
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id1),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
            /*length_in_tokens=*/4,
            /*has_valid_scorable_property_cache_index=*/true)));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id2),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
            /*length_in_tokens=*/4,
            /*has_valid_scorable_property_cache_index=*/true)));
    EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
                IsOkAndHolds(CorpusAssociatedScoreData(
                    /*num_docs=*/2, /*sum_length_in_tokens=*/8)));

    // Checks derived scorable property set cache
    std::unique_ptr<ScorablePropertySet> scorable_property_set_doc1 =
        doc_store->GetScorablePropertySet(
            document_id1, fake_clock_.GetSystemTimeMilliseconds());
    EXPECT_THAT(
        scorable_property_set_doc1->GetScorablePropertyProto("score"),
        Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({1.5, 2.5}))));
    std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
        doc_store->GetScorablePropertySet(
            document_id2, fake_clock_.GetSystemTimeMilliseconds());
    EXPECT_THAT(
        scorable_property_set_doc2->GetScorablePropertyProto("score"),
        Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({3.5, 4.5}))));

    // Delete document 1
    EXPECT_THAT(doc_store->Delete("icing", "email/1",
                                  fake_clock_.GetSystemTimeMilliseconds()),
                IsOk());
    EXPECT_THAT(doc_store->Get(document_id1),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    EXPECT_THAT(doc_store->Get(document_id2),
                IsOkAndHolds(EqualsProto(test_document2_)));

    EXPECT_THAT(doc_store->ReportUsage(CreateUsageReport(
                    /*name_space=*/"icing", /*uri=*/"email/2",
                    /*timestamp_ms=*/0, UsageReport::USAGE_TYPE1)),
                IsOk());
  }

  // Discard all derived files.
  ICING_ASSERT_OK(
      DocumentStore::DiscardDerivedFiles(&filesystem_, document_store_dir_));

  // Successfully recover after discarding all derived files.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->Get(document_id1),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->Get(document_id2),
              IsOkAndHolds(EqualsProto(test_document2_)));

  // Checks derived filter cache
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData doc_filter_data,
      doc_store->GetAliveDocumentFilterData(
          document_id2, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_filter_data,
              Eq(DocumentFilterData(/*namespace_id=*/0, /*schema_type_id=*/0,
                                    document2_expiration_timestamp_)));

  // Checks derived score cache.
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id2),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
          /*length_in_tokens=*/4,
          /*has_valid_scorable_property_cache_index=*/true)));
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
              IsOkAndHolds(CorpusAssociatedScoreData(
                  /*num_docs=*/1, /*sum_length_in_tokens=*/4)));

  // Checks usage score data - note that they aren't regenerated from
  // scratch.
  UsageStore::UsageScores expected_scores;
  expected_scores.usage_type1_count = 1;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      doc_store->GetUsageScores(document_id2,
                                fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Checks derived scorable property set cache
  EXPECT_EQ(doc_store->GetScorablePropertySet(
                document_id1, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);
  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
      doc_store->GetScorablePropertySet(
          document_id2, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("score"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({3.5, 4.5}))));
}

TEST_P(DocumentStoreTest, ShouldRecoverFromBadChecksum) {
  DocumentId document_id1, document_id2;
  {
    // Can put and delete fine.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result1,
                               doc_store->Put(CreateDocumentWrapper(
                                   test_document1_, /*num_string_tokens=*/4)));
    EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result1.was_replacement);
    document_id1 = put_result1.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result2,
                               doc_store->Put(CreateDocumentWrapper(
                                   test_document2_, /*num_string_tokens=*/4)));
    EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result2.was_replacement);
    document_id2 = put_result2.new_document_id;
    EXPECT_THAT(doc_store->Get(document_id1),
                IsOkAndHolds(EqualsProto(test_document1_)));
    EXPECT_THAT(doc_store->Get(document_id2),
                IsOkAndHolds(EqualsProto(test_document2_)));
    // Checks derived score cache
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id1),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
            /*length_in_tokens=*/4,
            /*has_valid_scorable_property_cache_index=*/true)));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id2),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
            /*length_in_tokens=*/4,
            /*has_valid_scorable_property_cache_index=*/true)));
    EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
                IsOkAndHolds(CorpusAssociatedScoreData(
                    /*num_docs=*/2, /*sum_length_in_tokens=*/8)));

    // Checks derived scorable property set cache
    std::unique_ptr<ScorablePropertySet> scorable_property_set_doc1 =
        doc_store->GetScorablePropertySet(
            document_id1, fake_clock_.GetSystemTimeMilliseconds());
    EXPECT_THAT(
        scorable_property_set_doc1->GetScorablePropertyProto("score"),
        Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({1.5, 2.5}))));
    std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
        doc_store->GetScorablePropertySet(
            document_id2, fake_clock_.GetSystemTimeMilliseconds());
    EXPECT_THAT(
        scorable_property_set_doc2->GetScorablePropertyProto("score"),
        Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({3.5, 4.5}))));

    EXPECT_THAT(doc_store->Delete("icing", "email/1",
                                  fake_clock_.GetSystemTimeMilliseconds()),
                IsOk());
    EXPECT_THAT(doc_store->Get(document_id1),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    EXPECT_THAT(doc_store->Get(document_id2),
                IsOkAndHolds(EqualsProto(test_document2_)));
  }

  CorruptDocStoreHeaderChecksumFile();
  // Successfully recover from a corrupt derived file issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->Get(document_id1),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->Get(document_id2),
              IsOkAndHolds(EqualsProto(test_document2_)));

  // Checks derived filter cache
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData doc_filter_data,
      doc_store->GetAliveDocumentFilterData(
          document_id2, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_filter_data,
              Eq(DocumentFilterData(/*namespace_id=*/0, /*schema_type_id=*/0,
                                    document2_expiration_timestamp_)));
  // Checks derived score cache
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id2),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
          /*length_in_tokens=*/4,
          /*has_valid_scorable_property_cache_index=*/true)));
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
              IsOkAndHolds(CorpusAssociatedScoreData(
                  /*num_docs=*/1, /*sum_length_in_tokens=*/4)));

  // Checks derived scorable property set cache
  EXPECT_EQ(doc_store->GetScorablePropertySet(
                document_id1, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);
  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
      doc_store->GetScorablePropertySet(
          document_id2, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("score"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({3.5, 4.5}))));
}

TEST_P(DocumentStoreTest, GetStorageInfo) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentStorageInfoProto doc_store_storage_info = doc_store->GetStorageInfo();
  int64_t empty_doc_store_size = doc_store_storage_info.document_store_size();
  EXPECT_THAT(empty_doc_store_size, Gt(0));

  DocumentProto document = DocumentBuilder()
                               .SetKey("icing", "email/1")
                               .SetSchema("email")
                               .AddStringProperty("subject", "foo")
                               .Build();

  // Since GetStorageInfo can only get sizes in increments of block_size, we
  // need to insert enough documents so the disk usage will increase by at least
  // 1 block size. The number 100 is a bit arbitrary, gotten from manually
  // testing.
  for (int i = 0; i < 100; ++i) {
    ICING_ASSERT_OK(
        doc_store->Put(document_util::CreateDocumentWrapper(document)));
  }
  doc_store_storage_info = doc_store->GetStorageInfo();
  EXPECT_THAT(doc_store_storage_info.document_store_size(),
              Gt(empty_doc_store_size));
  doc_store.reset();

  // Bad file system
  MockFilesystem mock_filesystem;
  ON_CALL(mock_filesystem, GetDiskUsage(A<const char*>()))
      .WillByDefault(Return(Filesystem::kBadFileSize));
  ICING_ASSERT_OK_AND_ASSIGN(
      create_result, CreateDocumentStore(&mock_filesystem, document_store_dir_,
                                         &fake_clock_, schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store_with_mock_filesystem =
      std::move(create_result.document_store);

  doc_store_storage_info = doc_store_with_mock_filesystem->GetStorageInfo();
  EXPECT_THAT(doc_store_storage_info.document_store_size(), Eq(-1));
}

TEST_P(DocumentStoreTest, MaxDocumentId) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Since the DocumentStore is empty, we get an invalid DocumentId
  EXPECT_THAT(doc_store->last_added_document_id(), Eq(kInvalidDocumentId));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  EXPECT_THAT(doc_store->last_added_document_id(), Eq(document_id1));

  // Still returns the last DocumentId even if it was deleted
  ICING_ASSERT_OK(doc_store->Delete("icing", "email/1",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_store->last_added_document_id(), Eq(document_id1));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document2_)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId document_id2 = put_result2.new_document_id;
  EXPECT_THAT(doc_store->last_added_document_id(), Eq(document_id2));
}

TEST_P(DocumentStoreTest, GetNamespaceId) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document_namespace1 =
      DocumentBuilder().SetKey("namespace1", "1").SetSchema("email").Build();
  DocumentProto document_namespace2 =
      DocumentBuilder().SetKey("namespace2", "2").SetSchema("email").Build();

  ICING_ASSERT_OK(doc_store->Put(
      document_util::CreateDocumentWrapper(document_namespace1)));
  ICING_ASSERT_OK(doc_store->Put(
      document_util::CreateDocumentWrapper(document_namespace2)));

  // NamespaceId of 0 since it was the first namespace seen by the DocumentStore
  EXPECT_THAT(doc_store->GetNamespaceId("namespace1"), IsOkAndHolds(Eq(0)));

  // NamespaceId of 1 since it was the second namespace seen by the
  // DocumentStore
  EXPECT_THAT(doc_store->GetNamespaceId("namespace2"), IsOkAndHolds(Eq(1)));

  // DELETE namespace1 - document_namespace1 is deleted.
  DocumentStore::DeleteByGroupResult group_result =
      doc_store->DeleteByNamespace("namespace1");
  EXPECT_THAT(group_result.status, IsOk());
  EXPECT_THAT(group_result.num_docs_deleted, Eq(1));

  // NamespaceMapper doesn't care if the document has been deleted
  EXPECT_THAT(doc_store->GetNamespaceId("namespace1"), IsOkAndHolds(Eq(0)));
}

TEST_P(DocumentStoreTest, GetDuplicateNamespaceId) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  DocumentProto document2 =
      DocumentBuilder().SetKey("namespace", "2").SetSchema("email").Build();

  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document2)));

  // NamespaceId of 0 since it was the first namespace seen by the DocumentStore
  EXPECT_THAT(doc_store->GetNamespaceId("namespace"), IsOkAndHolds(Eq(0)));
}

TEST_P(DocumentStoreTest, NonexistentNamespaceNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->GetNamespaceId("nonexistent_namespace"),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, GetCorpusDuplicateCorpusId) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  DocumentProto document2 =
      DocumentBuilder().SetKey("namespace", "2").SetSchema("email").Build();

  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document2)));

  // CorpusId of 0 since it was the first namespace seen by the DocumentStore
  EXPECT_THAT(doc_store->GetCorpusId("namespace", "email"),
              IsOkAndHolds(Eq(0)));
}

TEST_P(DocumentStoreTest, GetCorpusId) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document_corpus1 =
      DocumentBuilder().SetKey("namespace1", "1").SetSchema("email").Build();
  DocumentProto document_corpus2 =
      DocumentBuilder().SetKey("namespace2", "2").SetSchema("email").Build();

  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document_corpus1)));
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document_corpus2)));

  // CorpusId of 0 since it was the first corpus seen by the DocumentStore
  EXPECT_THAT(doc_store->GetCorpusId("namespace1", "email"),
              IsOkAndHolds(Eq(0)));

  // CorpusId of 1 since it was the second corpus seen by the
  // DocumentStore
  EXPECT_THAT(doc_store->GetCorpusId("namespace2", "email"),
              IsOkAndHolds(Eq(1)));

  // DELETE namespace1 - document_corpus1 is deleted.
  DocumentStore::DeleteByGroupResult group_result =
      doc_store->DeleteByNamespace("namespace1");
  EXPECT_THAT(group_result.status, IsOk());
  EXPECT_THAT(group_result.num_docs_deleted, Eq(1));

  // CorpusMapper doesn't care if the document has been deleted
  EXPECT_THAT(doc_store->GetNamespaceId("namespace1"), IsOkAndHolds(Eq(0)));
}

TEST_P(DocumentStoreTest, NonexistentCorpusNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(
      doc_store->GetCorpusId("nonexistent_namespace", "nonexistent_schema"),
      StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  DocumentProto document_corpus =
      DocumentBuilder().SetKey("namespace1", "1").SetSchema("email").Build();
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document_corpus)));

  EXPECT_THAT(doc_store->GetCorpusId("nonexistent_namespace", "email"),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->GetCorpusId("namespace1", "nonexistent_schema"),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/1),
              StatusIs(libtextclassifier3::StatusCode::OUT_OF_RANGE));
}

TEST_P(DocumentStoreTest, GetCorpusAssociatedScoreDataSameCorpus) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  DocumentProto document2 =
      DocumentBuilder().SetKey("namespace", "2").SetSchema("email").Build();

  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document1, /*num_string_tokens=*/5)));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document2, /*num_string_tokens=*/7)));

  // CorpusId of 0 since it was the first namespace seen by the DocumentStore
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
              IsOkAndHolds(CorpusAssociatedScoreData(
                  /*num_docs=*/2, /*sum_length_in_tokens=*/12)));
  // Only one corpus exists
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/1),
              StatusIs(libtextclassifier3::StatusCode::OUT_OF_RANGE));
}

TEST_P(DocumentStoreTest, GetCorpusAssociatedScoreData) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document_corpus1 =
      DocumentBuilder().SetKey("namespace1", "1").SetSchema("email").Build();
  DocumentProto document_corpus2 =
      DocumentBuilder().SetKey("namespace2", "2").SetSchema("email").Build();

  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document_corpus1, /*num_string_tokens=*/5)));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document_corpus2, /*num_string_tokens=*/7)));

  // CorpusId of 0 since it was the first corpus seen by the DocumentStore
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
              IsOkAndHolds(CorpusAssociatedScoreData(
                  /*num_docs=*/1, /*sum_length_in_tokens=*/5)));

  // CorpusId of 1 since it was the second corpus seen by the
  // DocumentStore
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/1),
              IsOkAndHolds(CorpusAssociatedScoreData(
                  /*num_docs=*/1, /*sum_length_in_tokens=*/7)));

  // DELETE namespace1 - document_corpus1 is deleted.
  ICING_EXPECT_OK(doc_store->DeleteByNamespace("namespace1").status);

  // Corpus score cache doesn't care if the document has been deleted
  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
              IsOkAndHolds(CorpusAssociatedScoreData(
                  /*num_docs=*/1, /*sum_length_in_tokens=*/5)));
}

TEST_P(DocumentStoreTest, NonexistentCorpusAssociatedScoreDataOutOfRange) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->GetCorpusAssociatedScoreData(/*corpus_id=*/0),
              StatusIs(libtextclassifier3::StatusCode::OUT_OF_RANGE));
}

TEST_P(DocumentStoreTest, GetDocumentAssociatedScoreDataSameCorpus) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 =
      DocumentBuilder()
          .SetKey("namespace", "1")
          .SetSchema("email")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(
              document1_creation_timestamp_)  // A random timestamp
          .Build();
  DocumentProto document2 =
      DocumentBuilder()
          .SetKey("namespace", "2")
          .SetSchema("email")
          .SetScore(document2_score_)
          .SetCreationTimestampMs(
              document2_creation_timestamp_)  // A random timestamp
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result1,
                             doc_store->Put(CreateDocumentWrapper(
                                 document1, /*num_string_tokens=*/5)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result2,
                             doc_store->Put(CreateDocumentWrapper(
                                 document2, /*num_string_tokens=*/7)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId document_id2 = put_result2.new_document_id;

  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id1),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
          /*length_in_tokens=*/5,
          /*has_valid_scorable_property_cache_index=*/true)));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id2),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
          /*length_in_tokens=*/7,
          /*has_valid_scorable_property_cache_index=*/true)));
}

TEST_P(DocumentStoreTest, GetDocumentAssociatedScoreDataDifferentCorpus) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 =
      DocumentBuilder()
          .SetKey("namespace1", "1")
          .SetSchema("email")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(
              document1_creation_timestamp_)  // A random timestamp
          .Build();
  DocumentProto document2 =
      DocumentBuilder()
          .SetKey("namespace2", "2")
          .SetSchema("email")
          .SetScore(document2_score_)
          .SetCreationTimestampMs(
              document2_creation_timestamp_)  // A random timestamp
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result1,
                             doc_store->Put(CreateDocumentWrapper(
                                 document1, /*num_string_tokens=*/5)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result2,
                             doc_store->Put(CreateDocumentWrapper(
                                 document2, /*num_string_tokens=*/7)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId document_id2 = put_result2.new_document_id;

  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id1),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
          /*length_in_tokens=*/5,
          /*has_valid_scorable_property_cache_index=*/true)));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id2),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/1, document2_score_, document2_creation_timestamp_,
          /*length_in_tokens=*/7,
          /*has_valid_scorable_property_cache_index=*/true)));
}

TEST_P(DocumentStoreTest, NonexistentDocumentAssociatedScoreDataNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->GetDocumentAssociatedScoreData(/*document_id=*/0),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest,
       DocumentAssociatedScoreDataHoldsEffectiveLastUpdateTimestamp) {
  constexpr int64_t kLastUpdateTimestampMs1 = 1234;
  constexpr int64_t kLastUpdateTimestampMs2 = 5678;

  DocumentProto document1 =
      DocumentBuilder()
          .SetKey("namespace", "1")
          .SetSchema("email")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(document1_creation_timestamp_)
          .SetLastUpdateTimestampMs(kLastUpdateTimestampMs1)
          .Build();
  DocumentProto document2 =
      DocumentBuilder()
          .SetKey("namespace", "2")
          .SetSchema("email")
          .SetScore(document2_score_)
          .SetCreationTimestampMs(document2_creation_timestamp_)
          .SetLastUpdateTimestampMs(kLastUpdateTimestampMs2)
          .Build();
  // A document without the field should get 0 in the cache.
  DocumentProto document3 =
      DocumentBuilder()
          .SetKey("namespace", "3")
          .SetSchema("email")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(document1_creation_timestamp_)
          .Build();

  DocumentId document_id1, document_id2, document_id3;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result1,
                               doc_store->Put(CreateDocumentWrapper(
                                   document1, /*num_string_tokens=*/5)));
    document_id1 = put_result1.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result2,
                               doc_store->Put(CreateDocumentWrapper(
                                   document2, /*num_string_tokens=*/7)));
    document_id2 = put_result2.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result3,
                               doc_store->Put(CreateDocumentWrapper(
                                   document3, /*num_string_tokens=*/3)));
    document_id3 = put_result3.new_document_id;

    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id1),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
            /*length_in_tokens=*/5,
            /*has_valid_scorable_property_cache_index=*/true,
            /*effective_last_update_timestamp_ms=*/kLastUpdateTimestampMs1)));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id2),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document2_score_, document2_creation_timestamp_,
            /*length_in_tokens=*/7,
            /*has_valid_scorable_property_cache_index=*/true,
            /*effective_last_update_timestamp_ms=*/kLastUpdateTimestampMs2)));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id3),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
            /*length_in_tokens=*/3,
            /*has_valid_scorable_property_cache_index=*/true,
            /*effective_last_update_timestamp_ms=*/0)));

    // Deleting a document resets its score cache entry but keeps the last
    // update timestamp, so the cache stays ordered by timestamp.
    ICING_ASSERT_OK(doc_store->Delete("namespace", "2",
                                      fake_clock_.GetSystemTimeMilliseconds()));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id2),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            kInvalidCorpusId, /*document_score=*/-1,
            /*creation_timestamp_ms=*/-1, /*length_in_tokens=*/0,
            /*has_valid_scorable_property_cache_index=*/false,
            /*effective_last_update_timestamp_ms=*/kLastUpdateTimestampMs2)));

    ICING_ASSERT_OK(doc_store->PersistToDisk(PersistType::FULL));
  }

  // Force derived files to be regenerated from the document log and verify the
  // cache is rebuilt with the same values.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/true,
            /*pre_mapping_fbv=*/false, /*use_persistent_hash_map=*/true,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id1),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
            /*length_in_tokens=*/5,
            /*has_valid_scorable_property_cache_index=*/true,
            /*effective_last_update_timestamp_ms=*/kLastUpdateTimestampMs1)));
    // The deleted document's proto was erased from the log, and document3 has
    // no timestamp. Both are trailing entries, so they are filled with one
    // more than the largest timestamp.
    EXPECT_THAT(doc_store->GetDocumentAssociatedScoreData(document_id2),
                IsOkAndHolds(EqualsDocumentAssociatedScoreData(
                    kInvalidCorpusId, /*document_score=*/-1,
                    /*creation_timestamp_ms=*/-1, /*length_in_tokens=*/0,
                    /*has_valid_scorable_property_cache_index=*/false,
                    /*effective_last_update_timestamp_ms=*/
                    kLastUpdateTimestampMs1 + 1)));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_id3),
        IsOkAndHolds(EqualsDocumentAssociatedScoreData(
            /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
            /*length_in_tokens=*/3,
            /*has_valid_scorable_property_cache_index=*/true,
            /*effective_last_update_timestamp_ms=*/kLastUpdateTimestampMs1 +
                1)));
  }
}

TEST_P(DocumentStoreTest, IssueTimestampStartsFromZero) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(0));
}

TEST_P(DocumentStoreTest, IssueTimestampFollowsAdvancingClock) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(1000);
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(1000));
  EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(1000));

  fake_clock_.SetSystemTimeMilliseconds(2000);
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(2000));
  EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(2000));
}

TEST_P(DocumentStoreTest, IssueTimestampIncrementsWhenClockStalls) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Several events within the same millisecond get distinct timestamps, one
  // apart.
  fake_clock_.SetSystemTimeMilliseconds(1000);
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(1000));
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(1001));
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(1002));
  EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(1002));
}

TEST_P(DocumentStoreTest, IssueTimestampIncrementsWhenClockMovesBackwards) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(5000);
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(5000));

  // The clock moves backwards; issued timestamps keep advancing from the last
  // issued value instead of following the clock.
  fake_clock_.SetSystemTimeMilliseconds(3000);
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(5001));
  fake_clock_.SetSystemTimeMilliseconds(3001);
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(5002));

  // Once the clock passes the last issued value, it is followed again.
  fake_clock_.SetSystemTimeMilliseconds(9000);
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(9000));
  EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(9000));
}

TEST_P(DocumentStoreTest, LastIssuedTimestampIsRestoredFromDocumentLogHeader) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
  }
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/5000));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(5000));

  // The clock is behind the restored value, so issuing continues from it.
  fake_clock_.SetSystemTimeMilliseconds(1000);
  EXPECT_THAT(doc_store->IssueTimestampMs(), Eq(5001));
}

TEST_P(DocumentStoreTest, IssueTimestampMsRecordsTimestampInDocumentLogHeader) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    // Not only timestamps issued for puts are recorded, e.g. also those
    // issued for deletions.
    fake_clock_.SetSystemTimeMilliseconds(9000);
    EXPECT_THAT(create_result.document_store->IssueTimestampMs(), Eq(9000));
    ICING_ASSERT_OK(
        create_result.document_store->PersistToDisk(PersistType::FULL));
  }

  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(9000));
}

TEST_P(DocumentStoreTest,
       LastIssuedTimestampIsRestoredFromScoreCacheWhenAheadOfHeader) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(1)
                               .SetLastUpdateTimestampMs(5678)
                               .Build();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    ICING_ASSERT_OK(create_result.document_store->Put(
        CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
  }
  // E.g. the header was reset, or written by an older version.
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/3000));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
              Eq(5678));
}

TEST_P(DocumentStoreTest,
       LastIssuedTimestampIsRestoredFromHeaderWhenAheadOfScoreCache) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(1)
                               .SetLastUpdateTimestampMs(1234)
                               .Build();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    ICING_ASSERT_OK(create_result.document_store->Put(
        CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
  }
  // E.g. the largest timestamp was issued to a document that is now gone.
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/9000));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
              Eq(9000));
}

TEST_P(DocumentStoreTest, LastIssuedTimestampSkipsTrailingZeros) {
  DocumentProto document1 = DocumentBuilder()
                                .SetKey("namespace", "1")
                                .SetSchema("email")
                                .SetCreationTimestampMs(1)
                                .SetLastUpdateTimestampMs(1234)
                                .Build();
  DocumentProto document2 = DocumentBuilder()
                                .SetKey("namespace", "2")
                                .SetSchema("email")
                                .SetCreationTimestampMs(1)
                                .SetLastUpdateTimestampMs(5678)
                                .Build();
  // A trailing document without last_update_timestamp_ms, e.g. put by an
  // older version.
  DocumentProto document3 = DocumentBuilder()
                                .SetKey("namespace", "3")
                                .SetSchema("email")
                                .SetCreationTimestampMs(1)
                                .Build();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (const DocumentProto& document : {document1, document2, document3}) {
      ICING_ASSERT_OK(create_result.document_store->Put(
          CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
    }
    ICING_ASSERT_OK(create_result.document_store->PersistToDisk(
        PersistType::FULL));
  }
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/3000));

  // The last non-zero entry (5678) is larger than the header value.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
              Eq(5678));
}

TEST_P(DocumentStoreTest,
       LastIssuedTimestampIsRestoredFromScoreCacheWhenHeaderIsReset) {
  DocumentProto document1 = DocumentBuilder()
                                .SetKey("namespace", "1")
                                .SetSchema("email")
                                .SetCreationTimestampMs(1)
                                .SetLastUpdateTimestampMs(1234)
                                .Build();
  DocumentProto document2 = DocumentBuilder()
                                .SetKey("namespace", "2")
                                .SetSchema("email")
                                .SetCreationTimestampMs(1)
                                .SetLastUpdateTimestampMs(5678)
                                .Build();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (const DocumentProto& document : {document1, document2}) {
      ICING_ASSERT_OK(create_result.document_store->Put(
          CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
    }
    ICING_ASSERT_OK(create_result.document_store->PersistToDisk(
        PersistType::FULL));
  }
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/9000));

  // Corrupt the document log's header checksum. Everything is persisted, so
  // there is no unsynced tail to discard: the log resets the last issued
  // timestamp to 0 without reporting data loss, and the derived files are not
  // regenerated.
  using Header = PortableFileBackedProtoLog<DocumentWrapper>::Header;
  const std::string log_file = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());
  Header header;
  ASSERT_TRUE(filesystem_.PRead(log_file.c_str(), &header, sizeof(Header),
                                /*offset=*/0));
  header.SetHeaderChecksum(header.GetHeaderChecksum() + 12345);
  ASSERT_TRUE(filesystem_.PWrite(log_file.c_str(), /*offset=*/0, &header,
                                 sizeof(Header)));

  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
    EXPECT_FALSE(create_result.derived_files_regenerated);
    // The header value (9000) is gone; the value comes from the last entry.
    EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
                Eq(5678));
  }
  // The header was reset.
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(0));
}

TEST_P(DocumentStoreTest,
       LastIssuedTimestampSkipsTrailingZerosWhenHeaderIsReset) {
  DocumentProto document1 = DocumentBuilder()
                                .SetKey("namespace", "1")
                                .SetSchema("email")
                                .SetCreationTimestampMs(1)
                                .SetLastUpdateTimestampMs(1234)
                                .Build();
  DocumentProto document2 = DocumentBuilder()
                                .SetKey("namespace", "2")
                                .SetSchema("email")
                                .SetCreationTimestampMs(1)
                                .SetLastUpdateTimestampMs(5678)
                                .Build();
  // A trailing document without last_update_timestamp_ms, e.g. put by an
  // older version.
  DocumentProto document3 = DocumentBuilder()
                                .SetKey("namespace", "3")
                                .SetSchema("email")
                                .SetCreationTimestampMs(1)
                                .Build();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (const DocumentProto& document : {document1, document2, document3}) {
      ICING_ASSERT_OK(create_result.document_store->Put(
          CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
    }
    ICING_ASSERT_OK(create_result.document_store->PersistToDisk(
        PersistType::FULL));
  }
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/9000));

  // Corrupt the document log's header checksum. Everything is persisted, so
  // there is no unsynced tail to discard: the log resets the last issued
  // timestamp to 0 without reporting data loss, and the derived files are not
  // regenerated.
  using Header = PortableFileBackedProtoLog<DocumentWrapper>::Header;
  const std::string log_file = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());
  Header header;
  ASSERT_TRUE(filesystem_.PRead(log_file.c_str(), &header, sizeof(Header),
                                /*offset=*/0));
  header.SetHeaderChecksum(header.GetHeaderChecksum() + 12345);
  ASSERT_TRUE(filesystem_.PWrite(log_file.c_str(), /*offset=*/0, &header,
                                 sizeof(Header)));

  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
    EXPECT_FALSE(create_result.derived_files_regenerated);
    // The header value (9000) is gone. The value comes from the last non-zero
    // entry of the score cache, skipping the trailing 0.
    EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
                Eq(5678));
  }
  // The header was reset.
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(0));
}

TEST_P(DocumentStoreTest,
       LastIssuedTimestampIsNotRestoredWhenOfflineObserversDisabled) {
  auto feature_flags_disabled =
      std::make_unique<FeatureFlags>(FeatureFlagsBuilder(GetTestFeatureFlags())
                                         .set_enable_offline_observers(false)
                                         .Build());
  auto create_document_store = [&](const std::string& dir,
                                   const FeatureFlags* feature_flags) {
    return DocumentStore::Create(
        &filesystem_, dir, &fake_clock_, schema_store_.get(), feature_flags,
        /*force_recovery_and_revalidate_documents=*/false,
        GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
        PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
        PortableFileBackedProtoLog<
            DocumentWrapper>::kDefaultCompressionThresholdBytes,
        protobuf_ports::kDefaultMemLevel,
        /*initialize_stats=*/nullptr);
  };

  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(1)
                               .SetLastUpdateTimestampMs(1234)
                               .Build();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        create_document_store(document_store_dir_,
                              feature_flags_disabled.get()));
    ICING_ASSERT_OK(create_result.document_store->Put(
        CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
  }
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/9000));

  std::string optimized_dir = document_store_dir_ + "_optimize";
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        create_document_store(document_store_dir_,
                              feature_flags_disabled.get()));
    // The counter is not restored while offline observers are disabled.
    EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
                Eq(0));

    ICING_ASSERT_OK(create_result.document_store->OptimizeInto(
        optimized_dir, lang_segmenter_.get(),
        /*potentially_optimizable_blob_handles=*/
        std::unordered_set<std::string>()));
  }

  // OptimizeInto still carries over the value in the document log header, so
  // it is restored once offline observers are enabled.
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(optimized_dir),
              IsOkAndHolds(9000));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      create_document_store(optimized_dir, feature_flags_.get()));
  EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
              Eq(9000));
}

TEST_P(DocumentStoreTest, OptimizeIntoCarriesOverLastIssuedTimestamp) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(1)
                               .SetLastUpdateTimestampMs(1234)
                               .Build();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    ICING_ASSERT_OK(create_result.document_store->Put(
        CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
  }
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/9000));

  std::string optimized_dir = document_store_dir_ + "_optimize";
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    ICING_ASSERT_OK(create_result.document_store->OptimizeInto(
        optimized_dir, lang_segmenter_.get(),
        /*potentially_optimizable_blob_handles=*/
        std::unordered_set<std::string>()));
  }

  // The kept document only has 1234, so the value must come from the header.
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(optimized_dir),
              IsOkAndHolds(9000));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, optimized_dir, &fake_clock_,
                          schema_store_.get()));
  EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
              Eq(9000));
}

TEST_P(DocumentStoreTest, SetDocumentOperationTimestampsForNewDocument) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    DocumentProto document =
        DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
    fake_clock_.SetSystemTimeMilliseconds(1000);
    ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&document));
    EXPECT_THAT(document.last_update_timestamp_ms(), Eq(1000));
    EXPECT_THAT(document.original_creation_timestamp_ms(), Eq(1000));

    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result,
                               doc_store->Put(CreateDocumentWrapper(
                                   document, /*num_string_tokens=*/1)));
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentAssociatedScoreData score_data,
        doc_store->GetDocumentAssociatedScoreData(put_result.new_document_id));
    EXPECT_THAT(score_data.effective_last_update_timestamp_ms(), Eq(1000));
  }

  // The issued timestamp was persisted in the document log header with the
  // document.
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(1000));
}

TEST_P(DocumentStoreTest,
       SetDocumentOperationTimestampsKeepsOriginalCreationOnUpdate) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  fake_clock_.SetSystemTimeMilliseconds(1000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&document));
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  DocumentProto updated_document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  fake_clock_.SetSystemTimeMilliseconds(2000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&updated_document));
  EXPECT_THAT(updated_document.last_update_timestamp_ms(), Eq(2000));
  EXPECT_THAT(updated_document.original_creation_timestamp_ms(), Eq(1000));
}

TEST_P(
    DocumentStoreTest,
    SetDocumentOperationTimestampsKeepsUnsetOriginalCreationOfExistingDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // A document written without timestamps, e.g. by an older version.
  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  DocumentProto updated_document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  fake_clock_.SetSystemTimeMilliseconds(2000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&updated_document));
  EXPECT_THAT(updated_document.last_update_timestamp_ms(), Eq(2000));
  EXPECT_THAT(updated_document.original_creation_timestamp_ms(), Eq(0));
}

TEST_P(DocumentStoreTest,
       SetDocumentOperationTimestampsTreatsDeletedDocumentAsNew) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  fake_clock_.SetSystemTimeMilliseconds(1000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&document));
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
  ICING_ASSERT_OK(doc_store->Delete("namespace", "1",
                                    fake_clock_.GetSystemTimeMilliseconds()));

  DocumentProto new_document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  fake_clock_.SetSystemTimeMilliseconds(2000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&new_document));
  EXPECT_THAT(new_document.last_update_timestamp_ms(), Eq(2000));
  EXPECT_THAT(new_document.original_creation_timestamp_ms(), Eq(2000));
}

TEST_P(DocumentStoreTest,
       SetDocumentOperationTimestampsTreatsExpiredDocumentAsNew) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Expires at 1500.
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(1000)
                               .SetTtlMs(500)
                               .Build();
  fake_clock_.SetSystemTimeMilliseconds(1000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&document));
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  DocumentProto new_document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  fake_clock_.SetSystemTimeMilliseconds(2000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&new_document));
  EXPECT_THAT(new_document.last_update_timestamp_ms(), Eq(2000));
  EXPECT_THAT(new_document.original_creation_timestamp_ms(), Eq(2000));
}

TEST_P(DocumentStoreTest,
       SetDocumentOperationTimestampsOverwritesIncomingValues) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetLastUpdateTimestampMs(99999)
                               .SetOriginalCreationTimestampMs(88888)
                               .Build();
  fake_clock_.SetSystemTimeMilliseconds(1000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&document));
  EXPECT_THAT(document.last_update_timestamp_ms(), Eq(1000));
  EXPECT_THAT(document.original_creation_timestamp_ms(), Eq(1000));
}

TEST_P(DocumentStoreTest,
       SetDocumentOperationTimestampsIncreasesWhenClockMovesBackwards) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&document1));
  ICING_ASSERT_OK(doc_store->Put(
      CreateDocumentWrapper(document1, /*num_string_tokens=*/1)));

  DocumentProto document2 =
      DocumentBuilder().SetKey("namespace", "2").SetSchema("email").Build();
  fake_clock_.SetSystemTimeMilliseconds(3000);
  ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&document2));
  EXPECT_THAT(document2.last_update_timestamp_ms(), Eq(5001));
  EXPECT_THAT(document2.original_creation_timestamp_ms(), Eq(5001));
}

TEST_P(DocumentStoreTest, OptimizeIntoKeepsDocumentTimestamps) {
  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  std::string optimized_dir = document_store_dir_ + "_optimize";
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    fake_clock_.SetSystemTimeMilliseconds(1000);
    ICING_ASSERT_OK(doc_store->SetDocumentOperationTimestamps(&document));
    // Leave length_in_tokens unset so that OptimizeInto also takes the path
    // that tokenizes the document again.
    ICING_ASSERT_OK(
        doc_store->Put(document_util::CreateDocumentWrapper(document)));

    fake_clock_.SetSystemTimeMilliseconds(2000);
    ICING_ASSERT_OK(
        doc_store->OptimizeInto(optimized_dir, lang_segmenter_.get(),
                                /*potentially_optimizable_blob_handles=*/
                                std::unordered_set<std::string>()));
  }

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, optimized_dir, &fake_clock_,
                          schema_store_.get()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentProto optimized_document,
      create_result.document_store->Get("namespace", "1"));
  EXPECT_THAT(optimized_document.last_update_timestamp_ms(), Eq(1000));
  EXPECT_THAT(optimized_document.original_creation_timestamp_ms(), Eq(1000));
}

TEST_P(DocumentStoreTest, BackfillFillsZerosWithTheNextTimestamp) {
  std::vector<DocumentId> document_ids;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (int64_t last_update_timestamp_ms : {1000, 0, 0, 1010}) {
      DocumentBuilder builder;
      builder.SetKey("namespace", std::to_string(document_ids.size()))
          .SetSchema("email");
      if (last_update_timestamp_ms != 0) {
        builder.SetLastUpdateTimestampMs(last_update_timestamp_ms);
      }
      ICING_ASSERT_OK_AND_ASSIGN(
          DocumentStore::PutResult put_result,
          create_result.document_store->Put(
              CreateDocumentWrapper(builder.Build(), /*num_string_tokens=*/1)));
      document_ids.push_back(put_result.new_document_id);
    }
  }

  // Force the derived files to be regenerated from the document log.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/true,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[0]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1000))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[1]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1010))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[2]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1010))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[3]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1010))));
}

TEST_P(DocumentStoreTest, BackfillKeepsZerosWhenNoTimestampHasBeenIssued) {
  // E.g. offline observers are enabled for the first time: the document log
  // header value is 0 and no document has a timestamp.
  std::vector<DocumentId> document_ids;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (int i = 0; i < 2; ++i) {
      ICING_ASSERT_OK_AND_ASSIGN(
          DocumentStore::PutResult put_result,
          create_result.document_store->Put(
              CreateDocumentWrapper(DocumentBuilder()
                                        .SetKey("namespace", std::to_string(i))
                                        .SetSchema("email")
                                        .Build(),
                                    /*num_string_tokens=*/1)));
      document_ids.push_back(put_result.new_document_id);
    }
  }
  fake_clock_.SetSystemTimeMilliseconds(3000);

  // Force the derived files to be regenerated from the document log.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/true,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_ids[0]),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(0))));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_ids[1]),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(0))));
    EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(0));
  }
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(0));
}

TEST_P(DocumentStoreTest, BackfillFillsLeadingZerosWhenTimestampHasBeenIssued) {
  // Once a timestamp has been issued, entries before the first non-zero entry
  // are filled too, since they can be documents put while offline observers
  // were disabled.
  std::vector<DocumentId> document_ids;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (int64_t last_update_timestamp_ms : {0, 0, 1000}) {
      DocumentBuilder builder;
      builder.SetKey("namespace", std::to_string(document_ids.size()))
          .SetSchema("email");
      if (last_update_timestamp_ms != 0) {
        builder.SetLastUpdateTimestampMs(last_update_timestamp_ms);
      }
      ICING_ASSERT_OK_AND_ASSIGN(
          DocumentStore::PutResult put_result,
          create_result.document_store->Put(
              CreateDocumentWrapper(builder.Build(), /*num_string_tokens=*/1)));
      document_ids.push_back(put_result.new_document_id);
    }
  }

  // Force the derived files to be regenerated from the document log.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/true,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[0]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1000))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[1]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1000))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[2]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1000))));
}

TEST_P(DocumentStoreTest, BackfillFillsAllZerosAboveDocumentLogHeaderValue) {
  // A document is put with a timestamp, and then replaced without one, e.g.
  // while offline observers were disabled. The replaced document is erased
  // from the log, so no entry has a timestamp, but the document log header
  // still has the issued one.
  DocumentProto document_with_timestamp = DocumentBuilder()
                                              .SetKey("namespace", "1")
                                              .SetSchema("email")
                                              .SetLastUpdateTimestampMs(1000)
                                              .Build();
  DocumentProto document_without_timestamp =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  DocumentId old_document_id;
  DocumentId new_document_id;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result1,
        create_result.document_store->Put(CreateDocumentWrapper(
            document_with_timestamp, /*num_string_tokens=*/1)));
    old_document_id = put_result1.new_document_id;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result2,
        create_result.document_store->Put(CreateDocumentWrapper(
            document_without_timestamp, /*num_string_tokens=*/1)));
    new_document_id = put_result2.new_document_id;
  }
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/1000));

  // Force the derived files to be regenerated from the document log.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/true,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    // Both entries are filled with a value above the header value, so the
    // replacement is reported to a client that synced at 1000.
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(old_document_id),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(1001))));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(new_document_id),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(1001))));
    EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(1001));
  }
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(1001));
}

TEST_P(DocumentStoreTest, BackfillFillsTrailingZerosAboveLargestTimestamp) {
  std::vector<DocumentId> document_ids;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (int64_t last_update_timestamp_ms : {1000, 0, 0}) {
      DocumentBuilder builder;
      builder.SetKey("namespace", std::to_string(document_ids.size()))
          .SetSchema("email");
      if (last_update_timestamp_ms != 0) {
        builder.SetLastUpdateTimestampMs(last_update_timestamp_ms);
      }
      ICING_ASSERT_OK_AND_ASSIGN(
          DocumentStore::PutResult put_result,
          create_result.document_store->Put(
              CreateDocumentWrapper(builder.Build(), /*num_string_tokens=*/1)));
      document_ids.push_back(put_result.new_document_id);
    }
  }
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(
      document_store_dir_, /*last_issued_timestamp_ms=*/1500));

  // Force the derived files to be regenerated from the document log.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/true,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_ids[0]),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(1000))));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_ids[1]),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(1501))));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_ids[2]),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(1501))));
    // The restored last issued timestamp covers the filled values, and the
    // value is persisted in the document log header.
    EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(1501));
  }
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(1501));
}

TEST_P(DocumentStoreTest,
       BackfillFillsTrailingZerosWithClockWhenAheadOfLargestTimestamp) {
  std::vector<DocumentId> document_ids;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (int64_t last_update_timestamp_ms : {1000, 0, 0}) {
      DocumentBuilder builder;
      builder.SetKey("namespace", std::to_string(document_ids.size()))
          .SetSchema("email");
      if (last_update_timestamp_ms != 0) {
        builder.SetLastUpdateTimestampMs(last_update_timestamp_ms);
      }
      ICING_ASSERT_OK_AND_ASSIGN(
          DocumentStore::PutResult put_result,
          create_result.document_store->Put(
              CreateDocumentWrapper(builder.Build(), /*num_string_tokens=*/1)));
      document_ids.push_back(put_result.new_document_id);
    }
  }
  fake_clock_.SetSystemTimeMilliseconds(3000);

  // Force the derived files to be regenerated from the document log.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/true,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_ids[0]),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(1000))));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_ids[1]),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(3000))));
    EXPECT_THAT(
        doc_store->GetDocumentAssociatedScoreData(document_ids[2]),
        IsOkAndHolds(Property(
            &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
            Eq(3000))));
    EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(3000));
  }
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(3000));
}

TEST_P(DocumentStoreTest, BackfillFillsErasedDocuments) {
  std::vector<DocumentId> document_ids;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (int64_t last_update_timestamp_ms : {1000, 1005, 1010}) {
      DocumentBuilder builder;
      builder.SetKey("namespace", std::to_string(document_ids.size()))
          .SetSchema("email");
      if (last_update_timestamp_ms != 0) {
        builder.SetLastUpdateTimestampMs(last_update_timestamp_ms);
      }
      ICING_ASSERT_OK_AND_ASSIGN(
          DocumentStore::PutResult put_result,
          create_result.document_store->Put(
              CreateDocumentWrapper(builder.Build(), /*num_string_tokens=*/1)));
      document_ids.push_back(put_result.new_document_id);
    }
    // The deleted document's proto is erased from the log, so its timestamp
    // is not available when the derived files are regenerated.
    ICING_ASSERT_OK(create_result.document_store->Delete(
        "namespace", "1", fake_clock_.GetSystemTimeMilliseconds()));
  }

  // Force the derived files to be regenerated from the document log.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/true,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[0]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1000))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[1]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1010))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[2]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1010))));
}

TEST_P(DocumentStoreTest, BackfillIsSkippedWhenOfflineObserversDisabled) {
  auto feature_flags_disabled =
      std::make_unique<FeatureFlags>(FeatureFlagsBuilder(GetTestFeatureFlags())
                                         .set_enable_offline_observers(false)
                                         .Build());
  std::vector<DocumentId> document_ids;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_disabled.get(),
            /*force_recovery_and_revalidate_documents=*/false,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));
    for (int64_t last_update_timestamp_ms : {1000, 0, 1010}) {
      DocumentBuilder builder;
      builder.SetKey("namespace", std::to_string(document_ids.size()))
          .SetSchema("email");
      if (last_update_timestamp_ms != 0) {
        builder.SetLastUpdateTimestampMs(last_update_timestamp_ms);
      }
      ICING_ASSERT_OK_AND_ASSIGN(
          DocumentStore::PutResult put_result,
          create_result.document_store->Put(
              CreateDocumentWrapper(builder.Build(), /*num_string_tokens=*/1)));
      document_ids.push_back(put_result.new_document_id);
    }
  }

  // Force the derived files to be regenerated from the document log.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_disabled.get(),
          /*force_recovery_and_revalidate_documents=*/true,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[0]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1000))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[1]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(0))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_ids[2]),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1010))));
}

TEST_P(DocumentStoreTest, OptimizeIntoKeepsDerivedTimestamps) {
  std::vector<DocumentId> document_ids;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    for (int64_t last_update_timestamp_ms : {1000, 0, 1010}) {
      DocumentBuilder builder;
      builder.SetKey("namespace", std::to_string(document_ids.size()))
          .SetSchema("email");
      if (last_update_timestamp_ms != 0) {
        builder.SetLastUpdateTimestampMs(last_update_timestamp_ms);
      }
      ICING_ASSERT_OK_AND_ASSIGN(
          DocumentStore::PutResult put_result,
          create_result.document_store->Put(
              CreateDocumentWrapper(builder.Build(), /*num_string_tokens=*/1)));
      document_ids.push_back(put_result.new_document_id);
    }
  }
  std::string optimized_dir = document_store_dir_ + "_optimize";
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  {
    // Regenerating the derived files fills the 0 entry with 1010.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/true,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));
    ICING_ASSERT_OK(create_result.document_store->OptimizeInto(
        optimized_dir, lang_segmenter_.get(),
        /*potentially_optimizable_blob_handles=*/
        std::unordered_set<std::string>()));
  }

  // The optimized store keeps the derived timestamp, although the document
  // itself still has none.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, optimized_dir, &fake_clock_,
                          schema_store_.get()));
  EXPECT_FALSE(create_result.derived_files_regenerated);
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(0),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1000))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(1),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1010))));
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(2),
      IsOkAndHolds(Property(
          &DocumentAssociatedScoreData::effective_last_update_timestamp_ms,
          Eq(1010))));
}

DeletionEvent CreateExpectedDeletionEvent(const std::string& name_space,
                                          const std::string& uri,
                                          int64_t deletion_timestamp_ms,
                                          int64_t last_update_timestamp_ms) {
  DeletionEvent deletion_event;
  deletion_event.set_name_space(name_space);
  deletion_event.set_uri(uri);
  deletion_event.set_schema("email");
  deletion_event.set_deletion_timestamp_ms(deletion_timestamp_ms);
  deletion_event.set_last_update_timestamp_ms(last_update_timestamp_ms);
  return deletion_event;
}

TEST_P(DocumentStoreTest, DeletePutsDeletionEvent) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(1)
                               .SetLastUpdateTimestampMs(1000)
                               .Build();
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(doc_store->Delete("namespace", "1",
                                    fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1000, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(CreateExpectedDeletionEvent(
                  "namespace", "1", /*deletion_timestamp_ms=*/5000,
                  /*last_update_timestamp_ms=*/1000)))));
  EXPECT_THAT(doc_store->last_issued_timestamp_ms(), Eq(5000));
}

TEST_P(DocumentStoreTest, DeleteDoesNotDeleteDocumentIfPutDeletionEventFails) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(1000);
  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  // Put a DeletionEvent in a later minute directly into the DeletionStore, so
  // that the DeletionStore rejects the DeletionEvent of the deletion below.
  DeletionEvent later_deletion_event = CreateExpectedDeletionEvent(
      "namespace", "other", /*deletion_timestamp_ms=*/600000,
      /*last_update_timestamp_ms=*/1);
  ICING_ASSERT_OK(deletion_store->Put(later_deletion_event));

  fake_clock_.SetSystemTimeMilliseconds(5000);
  EXPECT_THAT(doc_store->Delete("namespace", "1",
                                fake_clock_.GetSystemTimeMilliseconds()),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));

  EXPECT_THAT(doc_store->Get("namespace", "1"), IsOk());
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(later_deletion_event))));
}

TEST_P(DocumentStoreTest,
       ForceDeleteDoesNotDeleteDocumentIfPutDeletionEventFails) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(1000);
  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  // Put a DeletionEvent in a later minute directly into the DeletionStore, so
  // that the DeletionStore rejects the DeletionEvent of the deletion below.
  DeletionEvent later_deletion_event = CreateExpectedDeletionEvent(
      "namespace", "other", /*deletion_timestamp_ms=*/600000,
      /*last_update_timestamp_ms=*/1);
  ICING_ASSERT_OK(deletion_store->Put(later_deletion_event));

  fake_clock_.SetSystemTimeMilliseconds(5000);
  EXPECT_THAT(doc_store->ForceDelete(put_result.new_document_id),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));

  EXPECT_THAT(doc_store->Get("namespace", "1"), IsOk());
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(later_deletion_event))));
}

TEST_P(DocumentStoreTest, DeleteIgnoringDeletionEventFailureDeletesDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(1000);
  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  // Put a DeletionEvent in a later minute directly into the DeletionStore, so
  // that the DeletionStore rejects the DeletionEvent of the deletion below.
  DeletionEvent later_deletion_event = CreateExpectedDeletionEvent(
      "namespace", "other", /*deletion_timestamp_ms=*/600000,
      /*last_update_timestamp_ms=*/1);
  ICING_ASSERT_OK(deletion_store->Put(later_deletion_event));

  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_EXPECT_OK(doc_store->Delete(put_result.new_document_id,
                                    fake_clock_.GetSystemTimeMilliseconds(),
                                    /*ignore_deletion_event_failure=*/true));

  EXPECT_THAT(doc_store->Get("namespace", "1"),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(later_deletion_event))));
}

TEST_P(DocumentStoreTest,
       PurgeExpiredDocumentsIgnoringDeletionEventFailurePurgesDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(1000);
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(1000)
                               .SetTtlMs(1000)
                               .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  // Put a DeletionEvent in a later minute directly into the DeletionStore, so
  // that the DeletionStore rejects the DeletionEvent of the purge below.
  DeletionEvent later_deletion_event = CreateExpectedDeletionEvent(
      "namespace", "other", /*deletion_timestamp_ms=*/600000,
      /*last_update_timestamp_ms=*/1);
  ICING_ASSERT_OK(deletion_store->Put(later_deletion_event));

  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentGroupInfo purged_group_info,
      doc_store->PurgeExpiredDocuments(fake_clock_.GetSystemTimeMilliseconds(),
                                       /*ignore_deletion_event_failure=*/true));

  EXPECT_THAT(purged_group_info.GetTotalNumDocs(), Eq(1));
  EXPECT_FALSE(
      doc_store->GetNonDeletedDocumentFilterData(put_result.new_document_id));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(later_deletion_event))));
}

TEST_P(DocumentStoreTest, DeleteWritesDeletionTimestampToDocumentLogHeader) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(1000);
  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(doc_store->Delete("namespace", "1",
                                    fake_clock_.GetSystemTimeMilliseconds()));

  // Copy the files while the document store is still open, without persisting
  // it, as if the process crashed right after the deletion. The deletion
  // timestamp is issued before the document is erased, so erasing it writes
  // the deletion timestamp to the document log header.
  std::string crashed_dir = test_dir_ + "/crashed_document_store";
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(crashed_dir.c_str()));
  ASSERT_TRUE(filesystem_.CopyDirectory(document_store_dir_.c_str(),
                                        crashed_dir.c_str(),
                                        /*recursive=*/true));
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(crashed_dir),
              IsOkAndHolds(5000));
}

TEST_P(DocumentStoreTest,
       ForceDeleteWritesDeletionTimestampToDocumentLogHeader) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(1000);
  DocumentProto document =
      DocumentBuilder().SetKey("namespace", "1").SetSchema("email").Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));

  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(doc_store->ForceDelete(put_result.new_document_id));

  // Copy the files while the document store is still open, without persisting
  // it, as if the process crashed right after the deletion.
  std::string crashed_dir = test_dir_ + "/crashed_document_store";
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(crashed_dir.c_str()));
  ASSERT_TRUE(filesystem_.CopyDirectory(document_store_dir_.c_str(),
                                        crashed_dir.c_str(),
                                        /*recursive=*/true));
  EXPECT_THAT(GetDocumentLogLastIssuedTimestamp(crashed_dir),
              IsOkAndHolds(5000));
}

TEST_P(DocumentStoreTest, DeleteByNamespacePutsDeletionEventsInOrder) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  for (const std::string& uri : {"1", "2"}) {
    ICING_ASSERT_OK(
        doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                                 .SetKey("namespace", uri)
                                                 .SetSchema("email")
                                                 .SetCreationTimestampMs(1)
                                                 .SetLastUpdateTimestampMs(1000)
                                                 .Build(),
                                             /*num_string_tokens=*/1)));
  }

  // The clock doesn't advance between the deletions, so the second one is
  // issued the next timestamp.
  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(doc_store->DeleteByNamespace("namespace").status);

  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1000, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(
                  EqualsProto(CreateExpectedDeletionEvent(
                      "namespace", "1", /*deletion_timestamp_ms=*/5000,
                      /*last_update_timestamp_ms=*/1000)),
                  EqualsProto(CreateExpectedDeletionEvent(
                      "namespace", "2", /*deletion_timestamp_ms=*/5001,
                      /*last_update_timestamp_ms=*/1000)))));
}

TEST_P(DocumentStoreTest, DeleteBySchemaTypePutsDeletionEventsInOrder) {
  // Add a second schema type, whose documents shouldn't be deleted.
  ICING_ASSERT_OK_AND_ASSIGN(SchemaProto schema,
                             schema_store_->GetFullSchemaProto());
  *schema.add_types() = SchemaTypeConfigBuilder().SetType("message").Build();
  ICING_ASSERT_OK(schema_store_->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Put the email documents in different namespaces, since DeleteBySchemaType
  // deletes across namespaces. Put the message document between them, so that
  // it's in the middle of the document ids that DeleteBySchemaType iterates
  // over.
  for (const auto& [name_space, schema_type] :
       std::vector<std::pair<std::string, std::string>>{
           {"namespace1", "email"},
           {"namespace1", "message"},
           {"namespace2", "email"}}) {
    ICING_ASSERT_OK(doc_store->Put(
        CreateDocumentWrapper(DocumentBuilder()
                                  .SetKey(name_space, schema_type)
                                  .SetSchema(schema_type)
                                  .SetCreationTimestampMs(1)
                                  .SetLastUpdateTimestampMs(1000)
                                  .Build(),
                              /*num_string_tokens=*/1)));
  }

  // The clock doesn't advance between the deletions, so the second one is
  // issued the next timestamp.
  fake_clock_.SetSystemTimeMilliseconds(5000);
  DocumentStore::DeleteByGroupResult group_result =
      doc_store->DeleteBySchemaType("email");
  ICING_ASSERT_OK(group_result.status);
  EXPECT_THAT(group_result.num_docs_deleted, Eq(2));

  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1000, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(
                  EqualsProto(CreateExpectedDeletionEvent(
                      "namespace1", "email", /*deletion_timestamp_ms=*/5000,
                      /*last_update_timestamp_ms=*/1000)),
                  EqualsProto(CreateExpectedDeletionEvent(
                      "namespace2", "email", /*deletion_timestamp_ms=*/5001,
                      /*last_update_timestamp_ms=*/1000)))));
  EXPECT_THAT(doc_store->Get("namespace1", "message"), IsOk());
}

TEST_P(DocumentStoreTest, ReplacingDocumentDoesNotPutDeletionEvent) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(1)
                               .SetLastUpdateTimestampMs(1000)
                               .Build();
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(CreateDocumentWrapper(document, /*num_string_tokens=*/1)));
  ASSERT_TRUE(put_result.was_replacement);

  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/1000, /*schemas=*/{}),
              IsOkAndHolds(IsEmpty()));
}

TEST_P(DocumentStoreTest, NoDeletionEventWhenOfflineObserversDisabled) {
  auto feature_flags_disabled =
      std::make_unique<FeatureFlags>(FeatureFlagsBuilder(GetTestFeatureFlags())
                                         .set_enable_offline_observers(false)
                                         .Build());
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::CreateResult create_result,
                             CreateDocumentStoreWithDeletionStore(
                                 document_store_dir_, deletion_store.get(),
                                 feature_flags_disabled.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                               .SetKey("namespace", "1")
                                               .SetSchema("email")
                                               .SetCreationTimestampMs(1)
                                               .Build(),
                                           /*num_string_tokens=*/1)));
  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(doc_store->Delete("namespace", "1",
                                    fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(IsEmpty()));
}

TEST_P(DocumentStoreTest, PurgeExpiredDocumentsPutsDeletionEvent) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(100);
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                               .SetKey("namespace", "1")
                                               .SetSchema("email")
                                               .SetCreationTimestampMs(100)
                                               .SetLastUpdateTimestampMs(100)
                                               .SetTtlMs(1000)
                                               .Build(),
                                           /*num_string_tokens=*/1)));

  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(doc_store->PurgeExpiredDocuments(
      fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/100, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(CreateExpectedDeletionEvent(
                  "namespace", "1", /*deletion_timestamp_ms=*/5000,
                  /*last_update_timestamp_ms=*/100)))));
}

TEST_P(DocumentStoreTest,
       PurgeExpiredDocumentsDoesNotPutDeletionEventForReplacedDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(100);
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                               .SetKey("namespace", "1")
                                               .SetSchema("email")
                                               .SetCreationTimestampMs(100)
                                               .SetTtlMs(1000)
                                               .Build(),
                                           /*num_string_tokens=*/1)));

  // Replace the document after it expired. The expired document isn't deleted
  // by the Put, so it is purged afterwards, but its namespace and uri still
  // exist.
  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                               .SetKey("namespace", "1")
                                               .SetSchema("email")
                                               .SetCreationTimestampMs(5000)
                                               .Build(),
                                           /*num_string_tokens=*/1)));
  ICING_ASSERT_OK_AND_ASSIGN(DocumentGroupInfo purged,
                             doc_store->PurgeExpiredDocuments(
                                 fake_clock_.GetSystemTimeMilliseconds()));
  ASSERT_THAT(purged.GetTotalNumDocs(), Eq(1));

  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/0, /*schemas=*/{}),
              IsOkAndHolds(IsEmpty()));
}

TEST_P(DocumentStoreTest, OptimizeIntoReturnsExpiredDocumentDeletionEvents) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  std::string optimized_dir = document_store_dir_ + "_optimize";
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));

  std::vector<DeletionEvent> expired_document_deletion_events;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStoreWithDeletionStore(deletion_store.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    fake_clock_.SetSystemTimeMilliseconds(100);
    // Expires.
    ICING_ASSERT_OK(
        doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                                 .SetKey("namespace", "1")
                                                 .SetSchema("email")
                                                 .SetCreationTimestampMs(100)
                                                 .SetLastUpdateTimestampMs(100)
                                                 .SetTtlMs(1000)
                                                 .Build(),
                                             /*num_string_tokens=*/1)));
    // Doesn't expire.
    ICING_ASSERT_OK(
        doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                                 .SetKey("namespace", "2")
                                                 .SetSchema("email")
                                                 .SetCreationTimestampMs(100)
                                                 .SetLastUpdateTimestampMs(200)
                                                 .Build(),
                                             /*num_string_tokens=*/1)));

    fake_clock_.SetSystemTimeMilliseconds(5000);
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::OptimizeResult optimize_result,
        doc_store->OptimizeInto(optimized_dir, lang_segmenter_.get(),
                                /*potentially_optimizable_blob_handles=*/
                                std::unordered_set<std::string>()));

    // The deletion timestamp is only issued once the caller switches to the
    // new document store.
    DeletionEvent expected_deletion_event;
    expected_deletion_event.set_name_space("namespace");
    expected_deletion_event.set_uri("1");
    expected_deletion_event.set_schema("email");
    expected_deletion_event.set_last_update_timestamp_ms(100);
    EXPECT_THAT(optimize_result.expired_document_deletion_events,
                ElementsAre(EqualsProto(expected_deletion_event)));
    EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/100, /*schemas=*/{}),
                IsOkAndHolds(IsEmpty()));
    expired_document_deletion_events =
        std::move(optimize_result.expired_document_deletion_events);
  }

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(optimized_dir, deletion_store.get(),
                                           feature_flags_.get()));
  ICING_ASSERT_OK(
      create_result.document_store->PutExpiredDocumentDeletionEvents(
          std::move(expired_document_deletion_events)));
  EXPECT_THAT(deletion_store->Get(/*timestamp_ms=*/100, /*schemas=*/{}),
              IsOkAndHolds(ElementsAre(EqualsProto(CreateExpectedDeletionEvent(
                  "namespace", "1", /*deletion_timestamp_ms=*/5000,
                  /*last_update_timestamp_ms=*/100)))));
}

TEST_P(DocumentStoreTest,
       OptimizeIntoDoesNotReturnDeletionEventForReplacedExpiredDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  std::string optimized_dir = document_store_dir_ + "_optimize";
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));

  fake_clock_.SetSystemTimeMilliseconds(100);
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                               .SetKey("namespace", "1")
                                               .SetSchema("email")
                                               .SetCreationTimestampMs(100)
                                               .SetTtlMs(1000)
                                               .Build(),
                                           /*num_string_tokens=*/1)));

  // Replace the document after it expired. The expired document isn't deleted
  // by the Put, so OptimizeInto drops it, but its namespace and uri still
  // exist.
  fake_clock_.SetSystemTimeMilliseconds(5000);
  ICING_ASSERT_OK(
      doc_store->Put(CreateDocumentWrapper(DocumentBuilder()
                                               .SetKey("namespace", "1")
                                               .SetSchema("email")
                                               .SetCreationTimestampMs(5000)
                                               .Build(),
                                           /*num_string_tokens=*/1)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result,
      doc_store->OptimizeInto(optimized_dir, lang_segmenter_.get(),
                              /*potentially_optimizable_blob_handles=*/
                              std::unordered_set<std::string>()));
  EXPECT_THAT(optimize_result.document_id_old_to_new,
              ElementsAre(kInvalidDocumentId, 0));
  EXPECT_THAT(optimize_result.expired_document_deletion_events, IsEmpty());
}

TEST_P(DocumentStoreTest, LastIssuedTimestampIsRestoredFromDeletionStore) {
  ICING_ASSERT_OK_AND_ASSIGN(std::unique_ptr<DeletionStore> deletion_store,
                             CreateDeletionStore());
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStoreWithDeletionStore(deletion_store.get()));
    ICING_ASSERT_OK(create_result.document_store->Put(CreateDocumentWrapper(
        DocumentBuilder()
            .SetKey("namespace", "1")
            .SetSchema("email")
            .SetCreationTimestampMs(1)
            .SetLastUpdateTimestampMs(1000)
            .Build(),
        /*num_string_tokens=*/1)));
    fake_clock_.SetSystemTimeMilliseconds(9000);
    ICING_ASSERT_OK(create_result.document_store->Delete(
        "namespace", "1", fake_clock_.GetSystemTimeMilliseconds()));
  }

  // The deletion timestamp (9000) is also recorded in the document log header.
  // Reset the header, e.g. as if it wasn't persisted before a crash, so that
  // the deletion timestamp can only be restored from the DeletionStore.
  ASSERT_THAT(GetDocumentLogLastIssuedTimestamp(document_store_dir_),
              IsOkAndHolds(9000));
  ICING_ASSERT_OK(SetDocumentLogLastIssuedTimestamp(document_store_dir_, 0));

  // The clock moved backwards, but the deletion timestamp is still restored.
  fake_clock_.SetSystemTimeMilliseconds(2000);
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStoreWithDeletionStore(deletion_store.get()));
  EXPECT_THAT(create_result.document_store->last_issued_timestamp_ms(),
              Eq(9000));
  EXPECT_THAT(create_result.document_store->IssueTimestampMs(), Eq(9001));
}

TEST_P(DocumentStoreTest, NonexistentDocumentFilterDataNotFound) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_FALSE(doc_store->GetAliveDocumentFilterData(
      /*document_id=*/0, fake_clock_.GetSystemTimeMilliseconds()));
}

TEST_P(DocumentStoreTest, DeleteClearsFilterCache) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData doc_filter_data,
      doc_store->GetAliveDocumentFilterData(
          document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_filter_data,
              Eq(DocumentFilterData(/*namespace_id=*/0, /*schema_type_id=*/0,
                                    document1_expiration_timestamp_)));

  ICING_ASSERT_OK(doc_store->Delete("icing", "email/1",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  // Associated entry of the deleted document is removed.
  EXPECT_FALSE(doc_store->GetAliveDocumentFilterData(
      document_id, fake_clock_.GetSystemTimeMilliseconds()));
}

TEST_P(DocumentStoreTest, DeleteClearsScoreCache) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result,
                             doc_store->Put(CreateDocumentWrapper(
                                 test_document1_, /*num_string_tokens=*/4)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  EXPECT_THAT(doc_store->GetDocumentAssociatedScoreData(document_id),
              IsOkAndHolds(EqualsDocumentAssociatedScoreData(
                  /*corpus_id=*/0,
                  /*document_score=*/document1_score_,
                  /*creation_timestamp_ms=*/document1_creation_timestamp_,
                  /*length_in_tokens=*/4,
                  /*has_valid_scorable_property_cache_index=*/true)));

  ICING_ASSERT_OK(doc_store->Delete("icing", "email/1",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  // Associated entry of the deleted document is removed.
  EXPECT_THAT(doc_store->GetDocumentAssociatedScoreData(document_id),
              IsOkAndHolds(EqualsDocumentAssociatedScoreData(
                  kInvalidCorpusId,
                  /*document_score=*/-1,
                  /*creation_timestamp_ms=*/-1,
                  /*length_in_tokens=*/0,
                  /*has_valid_scorable_property_cache_index=*/false)));
}

TEST_P(DocumentStoreTest, DeleteClearsScorablePropertyCache) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result1,
                             doc_store->Put(CreateDocumentWrapper(
                                 test_document1_, /*num_string_tokens=*/4)));
  DocumentId document_id = put_result1.new_document_id;
  EXPECT_NE(doc_store->GetScorablePropertySet(
                document_id, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);
  ICING_ASSERT_OK(doc_store->Delete("icing", "email/1",
                                    fake_clock_.GetSystemTimeMilliseconds()));
  // Scorable property set is not found for deleted documents.
  EXPECT_EQ(doc_store->GetScorablePropertySet(
                document_id, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);
}

TEST_P(DocumentStoreTest, DeleteShouldPreventUsageScores) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  // Report usage with type 1.
  UsageReport usage_report_type1 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/0,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(doc_store->ReportUsage(usage_report_type1));

  UsageStore::UsageScores expected_scores;
  expected_scores.usage_type1_count = 1;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      doc_store->GetUsageScores(document_id,
                                fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Delete the document.
  ICING_ASSERT_OK(doc_store->Delete("icing", "email/1",
                                    fake_clock_.GetSystemTimeMilliseconds()));

  // Can't report or get usage scores on the deleted document
  ASSERT_THAT(
      doc_store->ReportUsage(usage_report_type1),
      StatusIs(libtextclassifier3::StatusCode::NOT_FOUND,
               HasSubstr("Couldn't report usage on a nonexistent document")));

  EXPECT_FALSE(doc_store->GetUsageScores(
      document_id, fake_clock_.GetSystemTimeMilliseconds()));
}

TEST_P(DocumentStoreTest, ExpirationShouldPreventUsageScores) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document = DocumentBuilder()
                               .SetKey("icing", "email/1")
                               .SetSchema("email")
                               .AddStringProperty("subject", "subject foo")
                               .AddStringProperty("body", "body bar")
                               .SetScore(document1_score_)
                               .SetCreationTimestampMs(10)
                               .SetTtlMs(100)
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  // Some arbitrary time before the document's creation time (10) + ttl (100)
  fake_clock_.SetSystemTimeMilliseconds(109);

  // Report usage with type 1.
  UsageReport usage_report_type1 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/0,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(doc_store->ReportUsage(usage_report_type1));

  UsageStore::UsageScores expected_scores;
  expected_scores.usage_type1_count = 1;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      doc_store->GetUsageScores(document_id,
                                fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Some arbitrary time past the document's creation time (10) + ttl (100)
  fake_clock_.SetSystemTimeMilliseconds(200);

  // Can't report or get usage scores on the expired document
  ASSERT_THAT(
      doc_store->ReportUsage(usage_report_type1),
      StatusIs(libtextclassifier3::StatusCode::NOT_FOUND,
               HasSubstr("Couldn't report usage on a nonexistent document")));

  EXPECT_FALSE(doc_store->GetUsageScores(
      document_id, fake_clock_.GetSystemTimeMilliseconds()));
}

TEST_P(DocumentStoreTest, IsDocumentAlive) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "uri")
                               .SetSchema("email")
                               .SetCreationTimestampMs(0)
                               .SetTtlMs(1000)
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  ASSERT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  ASSERT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  // The expiration timestamp is 1000, so the document is alive at any time
  // before that.
  EXPECT_TRUE(doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/0));
  EXPECT_TRUE(doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/100));
  EXPECT_TRUE(doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/999));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/1000));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/1001));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/2000));

  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/0));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/100));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/999));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/1000));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/1001));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/2000));
}

TEST_P(DocumentStoreTest, IsDocumentAlive_deletedDocument) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "uri")
                               .SetSchema("email")
                               .SetCreationTimestampMs(0)
                               .SetTtlMs(1000)
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  ASSERT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  ASSERT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  // Delete the document.
  ICING_ASSERT_OK(doc_store->Delete("namespace", "uri",
                                    fake_clock_.GetSystemTimeMilliseconds()));

  // Should be non-alive regardless of the current timestamp.
  EXPECT_FALSE(doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/0));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/100));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/1099));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/1100));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/1101));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/2000));

  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/0));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/100));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/1099));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/1100));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/1101));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/2000));
}

TEST_P(DocumentStoreTest, IsDocumentAlive_infiniteTtlDocument) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace", "uri")
                               .SetSchema("email")
                               .SetCreationTimestampMs(0)
                               .SetTtlMs(0)  // infinite TTL
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  ASSERT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  ASSERT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  EXPECT_TRUE(doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/0));
  EXPECT_TRUE(doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/100));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/1099));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/1100));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/1101));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive(document_id, /*current_time_ms=*/2000));
  EXPECT_TRUE(doc_store->IsDocumentAlive(
      document_id,
      /*current_time_ms=*/std::numeric_limits<int64_t>::max() - 1));

  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/0));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/100));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/1099));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/1100));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/1101));
  EXPECT_TRUE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/2000));
  EXPECT_TRUE(doc_store->IsDocumentAlive(
      "namespace", "uri",
      /*current_time_ms=*/std::numeric_limits<int64_t>::max() - 1));
}

TEST_P(DocumentStoreTest, IsDocumentAlive_invalidDocumentId) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ASSERT_THAT(doc_store->last_added_document_id(), Eq(kInvalidDocumentId));

  EXPECT_FALSE(
      doc_store->IsDocumentAlive(/*document_id=*/-1, /*current_time_ms=*/0));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(/*document_id=*/0, /*current_time_ms=*/0));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(/*document_id=*/10000, /*current_time_ms=*/0));
  EXPECT_FALSE(doc_store->IsDocumentAlive(/*document_id=*/100000,
                                          /*current_time_ms=*/0));
  EXPECT_FALSE(
      doc_store->IsDocumentAlive(kInvalidDocumentId, /*current_time_ms=*/0));
}

TEST_P(DocumentStoreTest, IsDocumentAlive_invalidNamespaceUri) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ASSERT_THAT(doc_store->last_added_document_id(), Eq(kInvalidDocumentId));

  EXPECT_FALSE(
      doc_store->IsDocumentAlive("namespace", "uri", /*current_time_ms=*/0));
}

TEST_P(DocumentStoreTest,
       GetAliveDocumentFilterDataShouldCheckExpirationTimestamp) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace1", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(100)
                               .SetTtlMs(1000)
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  // The expiration timestamp is 1100.
  // Case 1: call GetAliveDocumentFilterData with a current ts before the
  //         expiration timestamp.
  EXPECT_THAT(
      doc_store->GetAliveDocumentFilterData(document_id,
                                            /*current_time_ms=*/1000),
      Optional(Eq(DocumentFilterData(/*namespace_id=*/0, /*schema_type_id=*/0,
                                     /*expiration_timestamp_ms=*/1100))));

  // Case 2: call GetAliveDocumentFilterData with a current ts at the
  //         expiration timestamp. Should fail.
  EXPECT_FALSE(doc_store->GetAliveDocumentFilterData(document_id,
                                                     /*current_time_ms=*/1100));

  // Case 3: call GetAliveDocumentFilterData with a current ts after the
  //         expiration timestamp.
  EXPECT_FALSE(doc_store->GetAliveDocumentFilterData(document_id,
                                                     /*current_time_ms=*/1101));
}

TEST_P(DocumentStoreTest,
       ExpirationTimestampIsSumOfNonZeroTtlAndCreationTimestamp) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace1", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(100)
                               .SetTtlMs(1000)
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData doc_filter_data,
      doc_store->GetAliveDocumentFilterData(
          document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_filter_data, Eq(DocumentFilterData(
                                   /*namespace_id=*/0, /*schema_type_id=*/0,
                                   /*expiration_timestamp_ms=*/1100)));
}

TEST_P(DocumentStoreTest, ExpirationTimestampIsInt64MaxIfTtlIsZero) {
  DocumentProto document = DocumentBuilder()
                               .SetKey("namespace1", "1")
                               .SetSchema("email")
                               .SetCreationTimestampMs(100)
                               .SetTtlMs(0)
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData doc_filter_data,
      doc_store->GetAliveDocumentFilterData(
          document_id, fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_THAT(
      doc_filter_data,
      Eq(DocumentFilterData(
          /*namespace_id=*/0, /*schema_type_id=*/0,
          /*expiration_timestamp_ms=*/std::numeric_limits<int64_t>::max())));
}

TEST_P(DocumentStoreTest, ExpirationTimestampIsInt64MaxOnOverflow) {
  DocumentProto document =
      DocumentBuilder()
          .SetKey("namespace1", "1")
          .SetSchema("email")
          .SetCreationTimestampMs(std::numeric_limits<int64_t>::max() - 1)
          .SetTtlMs(std::numeric_limits<int64_t>::max() - 1)
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData doc_filter_data,
      doc_store->GetAliveDocumentFilterData(
          document_id, fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_THAT(
      doc_filter_data,
      Eq(DocumentFilterData(
          /*namespace_id=*/0, /*schema_type_id=*/0,
          /*expiration_timestamp_ms=*/std::numeric_limits<int64_t>::max())));
}

TEST_P(DocumentStoreTest, ShouldWriteAndReadScoresCorrectly) {
  DocumentProto document1 = DocumentBuilder()
                                .SetKey("icing", "email/1")
                                .SetSchema("email")
                                .AddStringProperty("subject", "subject foo")
                                // With default doc score 0
                                .Build();
  DocumentProto document2 = DocumentBuilder()
                                .SetKey("icing", "email/2")
                                .SetSchema("email")
                                .AddStringProperty("subject", "subject foo")
                                .SetScore(5)
                                .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(document2)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId document_id2 = put_result2.new_document_id;

  EXPECT_THAT(doc_store->GetDocumentAssociatedScoreData(document_id1),
              IsOkAndHolds(EqualsDocumentAssociatedScoreData(
                  /*corpus_id=*/0,
                  /*document_score=*/0, /*creation_timestamp_ms=*/0,
                  /*length_in_tokens=*/0,
                  /*has_valid_scorable_property_cache_index=*/true)));

  EXPECT_THAT(doc_store->GetDocumentAssociatedScoreData(document_id2),
              IsOkAndHolds(EqualsDocumentAssociatedScoreData(
                  /*corpus_id=*/0,
                  /*document_score=*/5, /*creation_timestamp_ms=*/0,
                  /*length_in_tokens=*/0,
                  /*has_valid_scorable_property_cache_index=*/true)));
}

TEST_P(DocumentStoreTest, GetChecksumDoesntUpdateStoredChecksum) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));
  // GetChecksum should succeed without updating the checksum.
  ICING_EXPECT_OK(document_store->GetChecksum());

  // Create another instance of DocumentStore
  ICING_ASSERT_OK_AND_ASSIGN(
      create_result, CreateDocumentStore(&filesystem_, document_store_dir_,
                                         &fake_clock_, schema_store_.get()));
  EXPECT_TRUE(create_result.derived_files_regenerated);
}

TEST_P(DocumentStoreTest, UpdateChecksumNextInitializationSucceeds) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));
  ICING_ASSERT_OK_AND_ASSIGN(Crc32 checksum, document_store->GetChecksum());
  EXPECT_THAT(document_store->UpdateChecksum(), IsOkAndHolds(checksum));
  EXPECT_THAT(document_store->GetChecksum(), IsOkAndHolds(checksum));

  // Create another instance of DocumentStore
  ICING_ASSERT_OK_AND_ASSIGN(
      create_result, CreateDocumentStore(&filesystem_, document_store_dir_,
                                         &fake_clock_, schema_store_.get()));
  EXPECT_FALSE(create_result.derived_files_regenerated);

  std::unique_ptr<DocumentStore> document_store_two =
      std::move(create_result.document_store);
  EXPECT_THAT(document_store_two->GetChecksum(), IsOkAndHolds(checksum));
  EXPECT_THAT(document_store_two->UpdateChecksum(), IsOkAndHolds(checksum));
  EXPECT_THAT(document_store_two->GetChecksum(), IsOkAndHolds(checksum));
}

TEST_P(DocumentStoreTest, UpdateChecksumSameBetweenCalls) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));
  // GetChecksum should return the same value as UpdateChecksum
  ICING_ASSERT_OK_AND_ASSIGN(Crc32 checksum, document_store->GetChecksum());
  EXPECT_THAT(document_store->UpdateChecksum(), IsOkAndHolds(checksum));
  EXPECT_THAT(document_store->GetChecksum(), IsOkAndHolds(checksum));

  // Calling UpdateChecksum again shouldn't change anything
  EXPECT_THAT(document_store->UpdateChecksum(), IsOkAndHolds(checksum));
}

TEST_P(DocumentStoreTest, UpdateChecksumChangesOnNewDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));
  ICING_ASSERT_OK_AND_ASSIGN(Crc32 checksum, document_store->GetChecksum());
  EXPECT_THAT(document_store->UpdateChecksum(), IsOkAndHolds(checksum));
  EXPECT_THAT(document_store->GetChecksum(), IsOkAndHolds(checksum));

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document2_)));
  EXPECT_THAT(document_store->GetChecksum(), IsOkAndHolds(Not(Eq(checksum))));
  EXPECT_THAT(document_store->UpdateChecksum(),
              IsOkAndHolds(Not(Eq(checksum))));
}

TEST_P(DocumentStoreTest, UpdateChecksumDoesntChangeOnNewUsage) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));
  ICING_ASSERT_OK_AND_ASSIGN(Crc32 checksum, document_store->GetChecksum());
  EXPECT_THAT(document_store->UpdateChecksum(), IsOkAndHolds(checksum));
  EXPECT_THAT(document_store->GetChecksum(), IsOkAndHolds(checksum));

  UsageReport usage_report =
      CreateUsageReport(test_document1_.namespace_(), test_document1_.uri(),
                        /*timestamp_ms=*/1000, UsageReport::USAGE_TYPE1);
  ICING_EXPECT_OK(document_store->ReportUsage(usage_report));
  EXPECT_THAT(document_store->GetChecksum(), IsOkAndHolds(checksum));
  EXPECT_THAT(document_store->UpdateChecksum(), IsOkAndHolds(Eq(checksum)));
  EXPECT_THAT(document_store->GetChecksum(), IsOkAndHolds(checksum));
}

TEST_P(DocumentStoreTest, StaleHeaderMagicRegeneratesDerivedFiles) {
  constexpr int64_t kLastUpdateTimestampMs = 1234;
  DocumentProto document =
      DocumentBuilder()
          .SetKey("namespace", "1")
          .SetSchema("email")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(document1_creation_timestamp_)
          .SetLastUpdateTimestampMs(kLastUpdateTimestampMs)
          .Build();

  DocumentId document_id;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::PutResult put_result,
                               doc_store->Put(CreateDocumentWrapper(
                                   document, /*num_string_tokens=*/4)));
    document_id = put_result.new_document_id;
    ICING_ASSERT_OK(doc_store->PersistToDisk(PersistType::FULL));
  }

  // Rewrite the header with a magic that this version does not recognize, as
  // if the derived files had been written by a version with a different
  // layout.
  const std::string header_file =
      absl_ports::StrCat(document_store_dir_, "/document_store_header");
  DocumentStore::Header header;
  ASSERT_THAT(filesystem_.Read(header_file.c_str(), &header, sizeof(header)),
              Eq(sizeof(header)));
  header.magic = 0x142f84cd;  // A previously used magic.
  ASSERT_TRUE(filesystem_.Write(header_file.c_str(), &header, sizeof(header)));

  // The derived files are regenerated from the document log and the data is
  // intact.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  EXPECT_TRUE(create_result.derived_files_regenerated);
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(
      doc_store->GetDocumentAssociatedScoreData(document_id),
      IsOkAndHolds(EqualsDocumentAssociatedScoreData(
          /*corpus_id=*/0, document1_score_, document1_creation_timestamp_,
          /*length_in_tokens=*/4,
          /*has_valid_scorable_property_cache_index=*/true,
          /*effective_last_update_timestamp_ms=*/kLastUpdateTimestampMs)));
}

TEST_P(DocumentStoreTest, RegenerateDerivedFilesSkipsUnknownSchemaTypeIds) {
  const std::string schema_store_dir = schema_store_dir_ + "_custom";

  DocumentId email_document_id;
  NamespaceId email_namespace_id;
  int64_t email_expiration_timestamp;
  DocumentProto email_document = DocumentBuilder()
                                     .SetKey("namespace", "email_uri")
                                     .SetSchema("email")
                                     .SetCreationTimestampMs(0)
                                     .Build();

  DocumentId message_document_id;
  NamespaceId message_namespace_id;
  int64_t message_expiration_timestamp;
  DocumentProto message_document = DocumentBuilder()
                                       .SetKey("namespace", "message_uri")
                                       .SetSchema("message")
                                       .SetCreationTimestampMs(0)
                                       .Build();

  {
    // Set a schema with "email" and "message"
    filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
    filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
    ICING_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<SchemaStore> schema_store,
        SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                            feature_flags_.get()));
    SchemaProto schema =
        SchemaBuilder()
            .AddType(SchemaTypeConfigBuilder().SetType("email"))
            .AddType(SchemaTypeConfigBuilder().SetType("message"))
            .Build();
    ICING_EXPECT_OK(schema_store->SetSchema(
        schema, /*ignore_errors_and_delete_documents=*/false));

    ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId email_schema_type_id,
                               schema_store->GetSchemaTypeId("email"));
    ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId message_schema_type_id,
                               schema_store->GetSchemaTypeId("message"));

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> document_store =
        std::move(create_result.document_store);

    // Insert and verify a "email "document
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult email_put_result,
        document_store->Put(
            document_util::CreateDocumentWrapper(email_document)));
    EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(email_put_result.was_replacement);
    email_document_id = email_put_result.new_document_id;
    EXPECT_THAT(document_store->Get(email_document_id),
                IsOkAndHolds(EqualsProto(email_document)));
    ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
        DocumentFilterData email_data,
        document_store->GetAliveDocumentFilterData(
            email_document_id, fake_clock_.GetSystemTimeMilliseconds()));
    EXPECT_THAT(email_data.schema_type_id(), Eq(email_schema_type_id));
    email_namespace_id = email_data.namespace_id();
    email_expiration_timestamp = email_data.expiration_timestamp_ms();

    // Insert and verify a "message" document
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult message_put_result,
        document_store->Put(
            document_util::CreateDocumentWrapper(message_document)));
    EXPECT_THAT(message_put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(message_put_result.was_replacement);
    message_document_id = message_put_result.new_document_id;
    EXPECT_THAT(document_store->Get(message_document_id),
                IsOkAndHolds(EqualsProto(message_document)));
    ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
        DocumentFilterData message_data,
        document_store->GetAliveDocumentFilterData(
            message_document_id, fake_clock_.GetSystemTimeMilliseconds()));
    EXPECT_THAT(message_data.schema_type_id(), Eq(message_schema_type_id));
    message_namespace_id = message_data.namespace_id();
    message_expiration_timestamp = message_data.expiration_timestamp_ms();
  }  // Everything destructs and commits changes to file

  CorruptDocStoreHeaderChecksumFile();

  // Change the schema so that we don't know of the Document's type anymore.
  // Since we can't set backwards incompatible changes, we do some file-level
  // hacks to "reset" the schema. Without a previously existing schema, the new
  // schema isn't considered backwards incompatible
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));

  SchemaProto schema = SchemaBuilder()
                           .AddType(SchemaTypeConfigBuilder().SetType("email"))
                           .Build();
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId email_schema_type_id,
                             schema_store->GetSchemaTypeId("email"));

  // Successfully recover from a corrupt derived file issue. We don't fail just
  // because the "message" schema type is missing
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // "email" document is fine
  EXPECT_THAT(document_store->Get(email_document_id),
              IsOkAndHolds(EqualsProto(email_document)));
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData email_data,
      document_store->GetAliveDocumentFilterData(
          email_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(email_data.schema_type_id(), Eq(email_schema_type_id));
  // Make sure that all the other fields are still valid/the same
  EXPECT_THAT(email_data.namespace_id(), Eq(email_namespace_id));
  EXPECT_THAT(email_data.expiration_timestamp_ms(),
              Eq(email_expiration_timestamp));

  // "message" document has an invalid SchemaTypeId
  EXPECT_THAT(document_store->Get(message_document_id),
              IsOkAndHolds(EqualsProto(message_document)));
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData message_data,
      document_store->GetAliveDocumentFilterData(
          message_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(message_data.schema_type_id(), Eq(-1));
  // Make sure that all the other fields are still valid/the same
  EXPECT_THAT(message_data.namespace_id(), Eq(message_namespace_id));
  EXPECT_THAT(message_data.expiration_timestamp_ms(),
              Eq(message_expiration_timestamp));
}

TEST_P(DocumentStoreTest, UpdateSchemaStoreUpdatesSchemaTypeIds) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  // Set a schema
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("dummy"))
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId old_email_schema_type_id,
                             schema_store->GetSchemaTypeId("email"));
  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId old_message_schema_type_id,
                             schema_store->GetSchemaTypeId("message"));

  DocumentProto email_document = DocumentBuilder()
                                     .SetNamespace("namespace")
                                     .SetUri("email_uri")
                                     .SetSchema("email")
                                     .Build();

  DocumentProto message_document = DocumentBuilder()
                                       .SetNamespace("namespace")
                                       .SetUri("message_uri")
                                       .SetSchema("message")
                                       .Build();

  // Add the documents and check SchemaTypeIds match
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_document)));
  EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_put_result.was_replacement);
  DocumentId email_document_id = email_put_result.new_document_id;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData email_data,
      document_store->GetAliveDocumentFilterData(
          email_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(email_data.schema_type_id(), Eq(old_email_schema_type_id));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult message_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(message_document)));
  EXPECT_THAT(message_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(message_put_result.was_replacement);
  DocumentId message_document_id = message_put_result.new_document_id;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData message_data,
      document_store->GetAliveDocumentFilterData(
          message_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(message_data.schema_type_id(), Eq(old_message_schema_type_id));

  // Delete the first type. With schema type id optimization, this should change
  // the type id of "message" but not "email."
  schema = SchemaBuilder()
               .AddType(SchemaTypeConfigBuilder().SetType("email"))
               .AddType(SchemaTypeConfigBuilder().SetType("message"))
               .Build();

  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/true));

  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId new_email_schema_type_id,
                             schema_store->GetSchemaTypeId("email"));
  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId new_message_schema_type_id,
                             schema_store->GetSchemaTypeId("message"));

  // SchemaTypeId for message should have changed.
  EXPECT_NE(old_message_schema_type_id, new_message_schema_type_id);
  EXPECT_EQ(old_email_schema_type_id, new_email_schema_type_id);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::UpdateSchemaStoreResult update_result,
      document_store->UpdateSchemaStore(schema_store.get()));
  // - No documents should be deleted since 'dummy' type did not have any
  //   documents.
  // - The derived files should be changed.
  EXPECT_THAT(update_result.deleted_doc_group_info, IsEmpty());
  EXPECT_THAT(update_result.derived_files_changed, IsTrue());

  // Check that the FilterCache holds the new SchemaTypeIds
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      email_data,
      document_store->GetAliveDocumentFilterData(
          email_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(email_data.schema_type_id(), Eq(new_email_schema_type_id));

  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      message_data,
      document_store->GetAliveDocumentFilterData(
          message_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(message_data.schema_type_id(), Eq(new_message_schema_type_id));
}

TEST_P(DocumentStoreTest, UpdateSchemaStoreDeletesInvalidDocuments) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  // Set a schema
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email").AddProperty(
              PropertyConfigBuilder()
                  .SetName("subject")
                  .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                  .SetCardinality(CARDINALITY_OPTIONAL)))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  // Add two documents, with and without a subject
  DocumentProto email_without_subject = DocumentBuilder()
                                            .SetNamespace("namespace")
                                            .SetUri("email_uri_without_subject")
                                            .SetSchema("email")
                                            .SetCreationTimestampMs(0)
                                            .Build();

  DocumentProto email_with_subject = DocumentBuilder()
                                         .SetNamespace("namespace")
                                         .SetUri("email_uri_with_subject")
                                         .SetSchema("email")
                                         .AddStringProperty("subject", "foo")
                                         .SetCreationTimestampMs(0)
                                         .Build();

  // Insert documents and check they're ok
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_without_subject_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_without_subject)));
  EXPECT_THAT(email_without_subject_put_result.old_document_id,
              Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_without_subject_put_result.was_replacement);
  DocumentId email_without_subject_document_id =
      email_without_subject_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(email_without_subject_document_id),
              IsOkAndHolds(EqualsProto(email_without_subject)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_with_subject_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_with_subject)));
  EXPECT_THAT(email_with_subject_put_result.old_document_id,
              Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_with_subject_put_result.was_replacement);
  DocumentId email_with_subject_document_id =
      email_with_subject_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(email_with_subject_document_id),
              IsOkAndHolds(EqualsProto(email_with_subject)));

  // Changing an OPTIONAL field to REQUIRED is backwards incompatible, and will
  // invalidate all documents that don't have this property set
  schema.mutable_types(0)->mutable_properties(0)->set_cardinality(
      PropertyConfigProto::Cardinality::REQUIRED);

  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/true));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::UpdateSchemaStoreResult update_result,
      document_store->UpdateSchemaStore(schema_store.get()));
  // - email_without_subject should be deleted since the new required property
  //   is missing.
  // - The derived files should be changed.
  if (feature_flags_->enable_delete_propagation_from()) {
    EXPECT_THAT(update_result.deleted_doc_group_info.Get(),
                UnorderedElementsAre(Pair(
                    EqualsDocumentGroupKey(email_without_subject.schema(),
                                           email_without_subject.namespace_()),
                    ElementsAre(EqualsDocumentUriId(
                        email_without_subject.uri(),
                        email_without_subject_document_id)))));
    EXPECT_THAT(update_result.deleted_doc_group_info.GetTotalNumDocs(), Eq(1));
  } else {
    EXPECT_THAT(update_result.deleted_doc_group_info, IsEmpty());
  }
  EXPECT_THAT(update_result.deleted_document_count, Eq(1));
  EXPECT_THAT(update_result.derived_files_changed, IsTrue());

  // The email without a subject should be marked as deleted
  EXPECT_THAT(document_store->Get(email_without_subject_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  // The email with a subject should be unaffected
  EXPECT_THAT(document_store->Get(email_with_subject_document_id),
              IsOkAndHolds(EqualsProto(email_with_subject)));
}

TEST_P(DocumentStoreTest,
       UpdateSchemaStoreDeletesDocumentsByDeletedSchemaType) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  // Set a schema
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  // Add a "email" and "message" document
  DocumentProto email_document = DocumentBuilder()
                                     .SetNamespace("namespace")
                                     .SetUri("email_uri")
                                     .SetSchema("email")
                                     .SetCreationTimestampMs(0)
                                     .Build();

  DocumentProto message_document = DocumentBuilder()
                                       .SetNamespace("namespace")
                                       .SetUri("message_uri")
                                       .SetSchema("message")
                                       .SetCreationTimestampMs(0)
                                       .Build();

  // Insert documents and check they're ok
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_document)));
  EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_put_result.was_replacement);
  DocumentId email_document_id = email_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(email_document_id),
              IsOkAndHolds(EqualsProto(email_document)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult message_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(message_document)));
  EXPECT_THAT(message_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(message_put_result.was_replacement);
  DocumentId message_document_id = message_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(message_document_id),
              IsOkAndHolds(EqualsProto(message_document)));

  SchemaProto new_schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  ICING_EXPECT_OK(
      schema_store->SetSchema(new_schema,
                              /*ignore_errors_and_delete_documents=*/true));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::UpdateSchemaStoreResult update_result,
      document_store->UpdateSchemaStore(schema_store.get()));
  // - email should be deleted.
  // - The derived files should be changed.
  if (feature_flags_->enable_delete_propagation_from()) {
    EXPECT_THAT(update_result.deleted_doc_group_info.Get(),
                UnorderedElementsAre(
                    Pair(EqualsDocumentGroupKey(email_document.schema(),
                                                email_document.namespace_()),
                         ElementsAre(EqualsDocumentUriId(email_document.uri(),
                                                         email_document_id)))));
    EXPECT_THAT(update_result.deleted_doc_group_info.GetTotalNumDocs(), Eq(1));
  } else {
    EXPECT_THAT(update_result.deleted_doc_group_info, IsEmpty());
  }
  EXPECT_THAT(update_result.deleted_document_count, Eq(1));
  EXPECT_THAT(update_result.derived_files_changed, IsTrue());

  // The "email" type is unknown now, so the "email" document should be deleted
  EXPECT_THAT(document_store->Get(email_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  // The "message" document should be unaffected
  EXPECT_THAT(document_store->Get(message_document_id),
              IsOkAndHolds(EqualsProto(message_document)));
}

TEST_P(DocumentStoreTest, UpdateSchemaStoreWithFullyCompatibleDocumentStore) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  // Set a schema with "email" and "message" types.
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Add "email" document
  DocumentProto email_document = DocumentBuilder()
                                     .SetNamespace("namespace")
                                     .SetUri("email_uri")
                                     .SetSchema("email")
                                     .SetCreationTimestampMs(0)
                                     .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_document)));
  EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_put_result.was_replacement);
  DocumentId email_document_id = email_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(email_document_id),
              IsOkAndHolds(EqualsProto(email_document)));

  // Delete schema type "message".
  // - "email" type should have the same schema type id.
  // - There was no document with "message" schema type, so no document should
  //   be deleted.
  //
  // Therefore, the new schema is fully compatible with the DocumentStore.
  // Derived files should not be changed.
  SchemaProto new_schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      SchemaStore::SetSchemaResult set_schema_result,
      schema_store->SetSchema(new_schema,
                              /*ignore_errors_and_delete_documents=*/true));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::UpdateSchemaStoreResult update_result,
      document_store->UpdateSchemaStore(schema_store.get()));
  // - No document is deleted since there were no documents with "message"
  //   schema type.
  // - The derived files should be UNCHANGED.
  EXPECT_THAT(update_result.deleted_doc_group_info, IsEmpty());
  EXPECT_THAT(update_result.derived_files_changed, IsFalse());

  // The "email" document should be unaffected
  EXPECT_THAT(document_store->Get(email_document_id),
              IsOkAndHolds(EqualsProto(email_document)));
}

TEST_P(DocumentStoreTest, OptimizedUpdateSchemaStoreUpdatesSchemaTypeIds) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  // Set a schema
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("dummy"))
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId old_email_schema_type_id,
                             schema_store->GetSchemaTypeId("email"));
  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId old_message_schema_type_id,
                             schema_store->GetSchemaTypeId("message"));

  DocumentProto email_document = DocumentBuilder()
                                     .SetNamespace("namespace")
                                     .SetUri("email_uri")
                                     .SetSchema("email")
                                     .Build();

  DocumentProto message_document = DocumentBuilder()
                                       .SetNamespace("namespace")
                                       .SetUri("message_uri")
                                       .SetSchema("message")
                                       .Build();

  // Add the documents and check SchemaTypeIds match
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_document)));
  EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_put_result.was_replacement);
  DocumentId email_document_id = email_put_result.new_document_id;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData email_data,
      document_store->GetAliveDocumentFilterData(
          email_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(email_data.schema_type_id(), Eq(old_email_schema_type_id));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult message_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(message_document)));
  EXPECT_THAT(message_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(message_put_result.was_replacement);
  DocumentId message_document_id = message_put_result.new_document_id;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      DocumentFilterData message_data,
      document_store->GetAliveDocumentFilterData(
          message_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(message_data.schema_type_id(), Eq(old_message_schema_type_id));

  // Delete the first type. With schema type id optimization, this should change
  // the type id of "message" but not "email."
  schema = SchemaBuilder()
               .AddType(SchemaTypeConfigBuilder().SetType("email"))
               .AddType(SchemaTypeConfigBuilder().SetType("message"))
               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      SchemaStore::SetSchemaResult set_schema_result,
      schema_store->SetSchema(schema,
                              /*ignore_errors_and_delete_documents=*/true));

  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId new_email_schema_type_id,
                             schema_store->GetSchemaTypeId("email"));
  ICING_ASSERT_OK_AND_ASSIGN(SchemaTypeId new_message_schema_type_id,
                             schema_store->GetSchemaTypeId("message"));

  // SchemaTypeId for 'message' should have changed.
  EXPECT_NE(old_message_schema_type_id, new_message_schema_type_id);
  EXPECT_EQ(old_email_schema_type_id, new_email_schema_type_id);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::UpdateSchemaStoreResult update_result,
      document_store->OptimizedUpdateSchemaStore(schema_store.get(),
                                                 set_schema_result));
  // - No documents should be deleted since 'dummy' type did not have any
  //   documents.
  // - The derived files should be changed.
  EXPECT_THAT(update_result.deleted_doc_group_info, IsEmpty());
  EXPECT_THAT(update_result.derived_files_changed, IsTrue());

  // Check that the FilterCache holds the new SchemaTypeIds
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      email_data,
      document_store->GetAliveDocumentFilterData(
          email_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(email_data.schema_type_id(), Eq(new_email_schema_type_id));

  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      message_data,
      document_store->GetAliveDocumentFilterData(
          message_document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(message_data.schema_type_id(), Eq(new_message_schema_type_id));
}

TEST_P(DocumentStoreTest, OptimizedUpdateSchemaStoreDeletesInvalidDocuments) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  // Set a schema
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email").AddProperty(
              PropertyConfigBuilder()
                  .SetName("subject")
                  .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                  .SetCardinality(CARDINALITY_OPTIONAL)))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  // Add two documents, with and without a subject
  DocumentProto email_without_subject = DocumentBuilder()
                                            .SetNamespace("namespace")
                                            .SetUri("email_uri_without_subject")
                                            .SetSchema("email")
                                            .SetCreationTimestampMs(0)
                                            .Build();

  DocumentProto email_with_subject = DocumentBuilder()
                                         .SetNamespace("namespace")
                                         .SetUri("email_uri_with_subject")
                                         .SetSchema("email")
                                         .AddStringProperty("subject", "foo")
                                         .SetCreationTimestampMs(0)
                                         .Build();

  // Insert documents and check they're ok
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_without_subject_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_without_subject)));
  EXPECT_THAT(email_without_subject_put_result.old_document_id,
              Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_without_subject_put_result.was_replacement);
  DocumentId email_without_subject_document_id =
      email_without_subject_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(email_without_subject_document_id),
              IsOkAndHolds(EqualsProto(email_without_subject)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_with_subject_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_with_subject)));
  EXPECT_THAT(email_with_subject_put_result.old_document_id,
              Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_with_subject_put_result.was_replacement);
  DocumentId email_with_subject_document_id =
      email_with_subject_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(email_with_subject_document_id),
              IsOkAndHolds(EqualsProto(email_with_subject)));

  // Changing an OPTIONAL field to REQUIRED is backwards incompatible, and will
  // invalidate all documents that don't have this property set
  schema.mutable_types(0)->mutable_properties(0)->set_cardinality(
      PropertyConfigProto::Cardinality::REQUIRED);

  ICING_ASSERT_OK_AND_ASSIGN(
      SchemaStore::SetSchemaResult set_schema_result,
      schema_store->SetSchema(schema,
                              /*ignore_errors_and_delete_documents=*/true));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::UpdateSchemaStoreResult update_result,
      document_store->OptimizedUpdateSchemaStore(schema_store.get(),
                                                 set_schema_result));
  // - email_without_subject should be deleted since the new required property
  //   is missing.
  // - The derived files should be changed.
  if (feature_flags_->enable_delete_propagation_from()) {
    EXPECT_THAT(update_result.deleted_doc_group_info.Get(),
                UnorderedElementsAre(Pair(
                    EqualsDocumentGroupKey(email_without_subject.schema(),
                                           email_without_subject.namespace_()),
                    ElementsAre(EqualsDocumentUriId(
                        email_without_subject.uri(),
                        email_without_subject_document_id)))));
    EXPECT_THAT(update_result.deleted_doc_group_info.GetTotalNumDocs(), Eq(1));
  } else {
    EXPECT_THAT(update_result.deleted_doc_group_info, IsEmpty());
  }
  EXPECT_THAT(update_result.deleted_document_count, Eq(1));
  EXPECT_THAT(update_result.derived_files_changed, IsTrue());

  // The email without a subject should be marked as deleted
  EXPECT_THAT(document_store->Get(email_without_subject_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  // The email with a subject should be unaffected
  EXPECT_THAT(document_store->Get(email_with_subject_document_id),
              IsOkAndHolds(EqualsProto(email_with_subject)));
}

TEST_P(DocumentStoreTest,
       OptimizedUpdateSchemaStoreDeletesDocumentsByDeletedSchemaType) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  // Set a schema
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  // Add a "email" and "message" document
  DocumentProto email_document = DocumentBuilder()
                                     .SetNamespace("namespace")
                                     .SetUri("email_uri")
                                     .SetSchema("email")
                                     .SetCreationTimestampMs(0)
                                     .Build();

  DocumentProto message_document = DocumentBuilder()
                                       .SetNamespace("namespace")
                                       .SetUri("message_uri")
                                       .SetSchema("message")
                                       .SetCreationTimestampMs(0)
                                       .Build();

  // Insert documents and check they're ok
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_document)));
  EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_put_result.was_replacement);
  DocumentId email_document_id = email_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(email_document_id),
              IsOkAndHolds(EqualsProto(email_document)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult message_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(message_document)));
  EXPECT_THAT(message_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(message_put_result.was_replacement);
  DocumentId message_document_id = message_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(message_document_id),
              IsOkAndHolds(EqualsProto(message_document)));

  SchemaProto new_schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      SchemaStore::SetSchemaResult set_schema_result,
      schema_store->SetSchema(new_schema,
                              /*ignore_errors_and_delete_documents=*/true));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::UpdateSchemaStoreResult update_result,
      document_store->OptimizedUpdateSchemaStore(schema_store.get(),
                                                 set_schema_result));
  // - email should be deleted.
  // - The derived files should be changed.
  if (feature_flags_->enable_delete_propagation_from()) {
    EXPECT_THAT(update_result.deleted_doc_group_info.Get(),
                UnorderedElementsAre(
                    Pair(EqualsDocumentGroupKey(email_document.schema(),
                                                email_document.namespace_()),
                         ElementsAre(EqualsDocumentUriId(email_document.uri(),
                                                         email_document_id)))));
    EXPECT_THAT(update_result.deleted_doc_group_info.GetTotalNumDocs(), Eq(1));
  } else {
    EXPECT_THAT(update_result.deleted_doc_group_info, IsEmpty());
  }
  EXPECT_THAT(update_result.deleted_document_count, Eq(1));
  EXPECT_THAT(update_result.derived_files_changed, IsTrue());

  // The "email" type is unknown now, so the "email" document should be deleted
  EXPECT_THAT(document_store->Get(email_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  // The "message" document should be unaffected
  EXPECT_THAT(document_store->Get(message_document_id),
              IsOkAndHolds(EqualsProto(message_document)));
}

TEST_P(DocumentStoreTest,
       OptimizedUpdateSchemaStoreWithFullyCompatibleDocumentStore) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  // Set a schema with "email" and "message" types.
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Add "email" document
  DocumentProto email_document = DocumentBuilder()
                                     .SetNamespace("namespace")
                                     .SetUri("email_uri")
                                     .SetSchema("email")
                                     .SetCreationTimestampMs(0)
                                     .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult email_put_result,
      document_store->Put(
          document_util::CreateDocumentWrapper(email_document)));
  EXPECT_THAT(email_put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(email_put_result.was_replacement);
  DocumentId email_document_id = email_put_result.new_document_id;
  EXPECT_THAT(document_store->Get(email_document_id),
              IsOkAndHolds(EqualsProto(email_document)));

  // Delete schema type "message".
  // - "email" type should have the same schema type id.
  // - There was no document with "message" schema type, so no document should
  //   be deleted.
  //
  // Therefore, the new schema is fully compatible with the DocumentStore.
  // Derived files should not be changed.
  SchemaProto new_schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      SchemaStore::SetSchemaResult set_schema_result,
      schema_store->SetSchema(new_schema,
                              /*ignore_errors_and_delete_documents=*/true));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::UpdateSchemaStoreResult update_result,
      document_store->OptimizedUpdateSchemaStore(schema_store.get(),
                                                 set_schema_result));
  // - No document is deleted since there were no documents with "message"
  //   schema type.
  // - The derived files should be UNCHANGED.
  EXPECT_THAT(update_result.deleted_doc_group_info, IsEmpty());
  EXPECT_THAT(update_result.derived_files_changed, IsFalse());

  // The "email" document should be unaffected
  EXPECT_THAT(document_store->Get(email_document_id),
              IsOkAndHolds(EqualsProto(email_document)));
}

TEST_P(DocumentStoreTest, GetOptimizeInfo) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Nothing should be optimizable yet
  ICING_ASSERT_OK_AND_ASSIGN(DocumentStore::OptimizeInfo optimize_info,
                             document_store->GetOptimizeInfo());
  EXPECT_THAT(optimize_info.total_docs, Eq(0));
  EXPECT_THAT(optimize_info.optimizable_docs, Eq(0));
  EXPECT_THAT(optimize_info.estimated_optimizable_bytes, Eq(0));

  ICING_EXPECT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(test_document1_)));

  // Adding a document, still nothing is optimizable
  ICING_ASSERT_OK_AND_ASSIGN(optimize_info, document_store->GetOptimizeInfo());
  EXPECT_THAT(optimize_info.total_docs, Eq(1));
  EXPECT_THAT(optimize_info.optimizable_docs, Eq(0));
  EXPECT_THAT(optimize_info.estimated_optimizable_bytes, Eq(0));

  // Delete a document. Now something is optimizable
  ICING_EXPECT_OK(document_store->Delete(
      test_document1_.namespace_(), test_document1_.uri(),
      fake_clock_.GetSystemTimeMilliseconds()));
  ICING_ASSERT_OK_AND_ASSIGN(optimize_info, document_store->GetOptimizeInfo());
  EXPECT_THAT(optimize_info.total_docs, Eq(1));
  EXPECT_THAT(optimize_info.optimizable_docs, Eq(1));
  EXPECT_THAT(optimize_info.estimated_optimizable_bytes, Gt(0));

  // Optimize it into a different directory, should bring us back to nothing
  // since all documents were optimized away.
  std::string optimized_dir = document_store_dir_ + "_optimize";
  EXPECT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  EXPECT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  ICING_ASSERT_OK(document_store->OptimizeInto(
      optimized_dir, lang_segmenter_.get(),
      /*expired_blob_handles=*/std::unordered_set<std::string>()));
  document_store.reset();
  ICING_ASSERT_OK_AND_ASSIGN(
      create_result, CreateDocumentStore(&filesystem_, optimized_dir,
                                         &fake_clock_, schema_store_.get()));
  std::unique_ptr<DocumentStore> optimized_document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(optimize_info,
                             optimized_document_store->GetOptimizeInfo());
  EXPECT_THAT(optimize_info.total_docs, Eq(0));
  EXPECT_THAT(optimize_info.optimizable_docs, Eq(0));
  EXPECT_THAT(optimize_info.estimated_optimizable_bytes, Eq(0));
}

TEST_P(DocumentStoreTest, GetAllNamespaces) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Empty namespaces to start with
  EXPECT_THAT(document_store->GetAllNamespaces(), IsEmpty());

  DocumentProto namespace1 = DocumentBuilder()
                                 .SetKey("namespace1", "uri")
                                 .SetSchema("email")
                                 .SetCreationTimestampMs(0)
                                 .SetTtlMs(500)
                                 .Build();
  DocumentProto namespace2_uri1 = DocumentBuilder()
                                      .SetKey("namespace2", "uri1")
                                      .SetSchema("email")
                                      .SetCreationTimestampMs(0)
                                      .SetTtlMs(500)
                                      .Build();
  DocumentProto namespace2_uri2 = DocumentBuilder()
                                      .SetKey("namespace2", "uri2")
                                      .SetSchema("email")
                                      .SetCreationTimestampMs(0)
                                      .SetTtlMs(500)
                                      .Build();
  DocumentProto namespace3 = DocumentBuilder()
                                 .SetKey("namespace3", "uri")
                                 .SetSchema("email")
                                 .SetCreationTimestampMs(0)
                                 .SetTtlMs(100)
                                 .Build();

  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(namespace1)));
  ICING_ASSERT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(namespace2_uri1)));
  ICING_ASSERT_OK(document_store->Put(
      document_util::CreateDocumentWrapper(namespace2_uri2)));
  ICING_ASSERT_OK(
      document_store->Put(document_util::CreateDocumentWrapper(namespace3)));

  auto get_result = document_store->Get("namespace1", "uri");
  get_result = document_store->Get("namespace2", "uri1");
  get_result = document_store->Get("namespace2", "uri2");
  get_result = document_store->Get("namespace3", "uri");

  // Have all the namespaces now
  EXPECT_THAT(document_store->GetAllNamespaces(),
              UnorderedElementsAre("namespace1", "namespace2", "namespace3"));

  // After deleting namespace2_uri1, there's still namespace2_uri2, so
  // "namespace2" still shows up in results
  ICING_EXPECT_OK(document_store->Delete(
      "namespace2", "uri1", fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_THAT(document_store->GetAllNamespaces(),
              UnorderedElementsAre("namespace1", "namespace2", "namespace3"));

  // After deleting namespace2_uri2, there's no more documents in "namespace2"
  ICING_EXPECT_OK(document_store->Delete(
      "namespace2", "uri2", fake_clock_.GetSystemTimeMilliseconds()));

  EXPECT_THAT(document_store->GetAllNamespaces(),
              UnorderedElementsAre("namespace1", "namespace3"));

  // Some arbitrary time past namespace3's creation time (0) and ttl (100)
  fake_clock_.SetSystemTimeMilliseconds(110);

  EXPECT_THAT(document_store->GetAllNamespaces(),
              UnorderedElementsAre("namespace1"));
}

TEST_P(DocumentStoreTest, ReportUsageWithDifferentTimestampsAndGetUsageScores) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id = put_result1.new_document_id;

  // Report usage with type 1 and time 1.
  UsageReport usage_report_type1_time1 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/1000,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type1_time1));

  UsageStore::UsageScores expected_scores;
  expected_scores.usage_type1_last_used_timestamp_s = 1;
  ++expected_scores.usage_type1_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      document_store->GetUsageScores(document_id,
                                     fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Report usage with type 1 and time 5, time should be updated.
  UsageReport usage_report_type1_time5 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/5000,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type1_time5));

  expected_scores.usage_type1_last_used_timestamp_s = 5;
  ++expected_scores.usage_type1_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores, document_store->GetUsageScores(
                         document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Report usage with type 2 and time 1.
  UsageReport usage_report_type2_time1 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/1000,
      UsageReport::USAGE_TYPE2);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type2_time1));

  expected_scores.usage_type2_last_used_timestamp_s = 1;
  ++expected_scores.usage_type2_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores, document_store->GetUsageScores(
                         document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Report usage with type 2 and time 5.
  UsageReport usage_report_type2_time5 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/5000,
      UsageReport::USAGE_TYPE2);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type2_time5));

  expected_scores.usage_type2_last_used_timestamp_s = 5;
  ++expected_scores.usage_type2_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores, document_store->GetUsageScores(
                         document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Report usage with type 3 and time 1.
  UsageReport usage_report_type3_time1 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/1000,
      UsageReport::USAGE_TYPE3);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type3_time1));

  expected_scores.usage_type3_last_used_timestamp_s = 1;
  ++expected_scores.usage_type3_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores, document_store->GetUsageScores(
                         document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Report usage with type 3 and time 5.
  UsageReport usage_report_type3_time5 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/5000,
      UsageReport::USAGE_TYPE3);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type3_time5));

  expected_scores.usage_type3_last_used_timestamp_s = 5;
  ++expected_scores.usage_type3_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores, document_store->GetUsageScores(
                         document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));
}

TEST_P(DocumentStoreTest, ReportUsageWithDifferentTypesAndGetUsageScores) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id = put_result1.new_document_id;

  // Report usage with type 1.
  UsageReport usage_report_type1 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/0,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type1));

  UsageStore::UsageScores expected_scores;
  ++expected_scores.usage_type1_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      document_store->GetUsageScores(document_id,
                                     fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Report usage with type 2.
  UsageReport usage_report_type2 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/0,
      UsageReport::USAGE_TYPE2);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type2));

  ++expected_scores.usage_type2_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores, document_store->GetUsageScores(
                         document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Report usage with type 3.
  UsageReport usage_report_type3 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/0,
      UsageReport::USAGE_TYPE3);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type3));

  ++expected_scores.usage_type3_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores, document_store->GetUsageScores(
                         document_id, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));
}

TEST_P(DocumentStoreTest, UsageScoresShouldNotBeClearedOnChecksumMismatch) {
  UsageStore::UsageScores expected_scores;
  DocumentId document_id;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> document_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result1,
        document_store->Put(
            document_util::CreateDocumentWrapper(test_document1_)));
    EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result1.was_replacement);
    document_id = put_result1.new_document_id;

    // Report usage with type 1.
    UsageReport usage_report_type1 = CreateUsageReport(
        /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/0,
        UsageReport::USAGE_TYPE1);
    ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type1));

    ++expected_scores.usage_type1_count;
    ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
        UsageStore::UsageScores actual_scores,
        document_store->GetUsageScores(
            document_id, fake_clock_.GetSystemTimeMilliseconds()));
    EXPECT_THAT(actual_scores, Eq(expected_scores));
  }

  CorruptDocStoreHeaderChecksumFile();
  // Successfully recover from a corrupt derived file issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Usage scores should be the same.
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      document_store->GetUsageScores(document_id,
                                     fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));
}

TEST_P(DocumentStoreTest, UsageScoresShouldBeAvailableAfterDataLoss) {
  UsageStore::UsageScores expected_scores;
  DocumentId document_id;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> document_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result1,
        document_store->Put(
            document_util::CreateDocumentWrapper(test_document1_)));
    EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result1.was_replacement);
    document_id = put_result1.new_document_id;

    // Report usage with type 1.
    UsageReport usage_report_type1 = CreateUsageReport(
        /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/0,
        UsageReport::USAGE_TYPE1);
    ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type1));

    ++expected_scores.usage_type1_count;
    ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
        UsageStore::UsageScores actual_scores,
        document_store->GetUsageScores(
            document_id, fake_clock_.GetSystemTimeMilliseconds()));
    EXPECT_THAT(actual_scores, Eq(expected_scores));
  }

  // "Corrupt" the content written in the log by adding non-checksummed data to
  // it. This will mess up the checksum of the proto log, forcing it to rewind
  // to the last saved point.
  DocumentProto document = DocumentBuilder().SetKey("namespace", "uri").Build();
  const std::string serialized_document = document.SerializeAsString();

  const std::string document_log_file = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());
  int64_t file_size = filesystem_.GetFileSize(document_log_file.c_str());
  filesystem_.PWrite(document_log_file.c_str(), file_size,
                     serialized_document.data(), serialized_document.size());

  // Successfully recover from a data loss issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Usage scores should still be available.
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      document_store->GetUsageScores(document_id,
                                     fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));
}

TEST_P(DocumentStoreTest, UsageScoresShouldBeCopiedOverToUpdatedDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id = put_result1.new_document_id;

  // Report usage with type 1.
  UsageReport usage_report_type1 = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/1", /*timestamp_ms=*/0,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report_type1));

  UsageStore::UsageScores expected_scores;
  ++expected_scores.usage_type1_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      document_store->GetUsageScores(document_id,
                                     fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Update the document.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result2.old_document_id, Eq(document_id));
  EXPECT_TRUE(put_result2.was_replacement);
  DocumentId updated_document_id = put_result2.new_document_id;
  // We should get a different document id.
  ASSERT_THAT(updated_document_id, Not(Eq(document_id)));

  // Usage scores should be the same.
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores,
      document_store->GetUsageScores(updated_document_id,
                                     fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));
}

TEST_P(DocumentStoreTest, UsageScoresShouldPersistOnOptimize) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document2_)));
  EXPECT_THAT(put_result2.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId document_id2 = put_result2.new_document_id;
  ICING_ASSERT_OK(document_store->Delete(
      document_id1, fake_clock_.GetSystemTimeMilliseconds()));

  // Report usage of document 2.
  UsageReport usage_report = CreateUsageReport(
      /*name_space=*/"icing", /*uri=*/"email/2", /*timestamp_ms=*/0,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(document_store->ReportUsage(usage_report));

  UsageStore::UsageScores expected_scores;
  ++expected_scores.usage_type1_count;
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      UsageStore::UsageScores actual_scores,
      document_store->GetUsageScores(document_id2,
                                     fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));

  // Run optimize
  std::string optimized_dir = document_store_dir_ + "/optimize_test";
  filesystem_.CreateDirectoryRecursively(optimized_dir.c_str());
  ICING_ASSERT_OK(document_store->OptimizeInto(
      optimized_dir, lang_segmenter_.get(),
      /*expired_blob_handles=*/std::unordered_set<std::string>()));

  // Get optimized document store
  ICING_ASSERT_OK_AND_ASSIGN(
      create_result, CreateDocumentStore(&filesystem_, optimized_dir,
                                         &fake_clock_, schema_store_.get()));
  std::unique_ptr<DocumentStore> optimized_document_store =
      std::move(create_result.document_store);

  // Usage scores should be the same.
  // The original document_id2 should have become document_id2 - 1.
  ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
      actual_scores,
      optimized_document_store->GetUsageScores(
          document_id2 - 1, fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(actual_scores, Eq(expected_scores));
}

TEST_P(DocumentStoreTest, DeletedDocumentsShouldNotBeReplacements) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Add the document.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id = put_result1.new_document_id;

  // Delete the document.
  ICING_ASSERT_OK(document_store->Delete(
      document_id, fake_clock_.GetSystemTimeMilliseconds()));

  // Re-add the document.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));

  // Because the document was deleted, it should not be a replacement.
  EXPECT_THAT(put_result2.old_document_id, Eq(0));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId updated_document_id = put_result2.new_document_id;
  ASSERT_THAT(updated_document_id, Not(Eq(document_id)));
}

TEST_P(DocumentStoreTest, ExpiredDocumentsShouldNotBeReplacements) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // Add the document.
  DocumentProto doc1 = test_document1_;
  doc1.set_ttl_ms(1);
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      document_store->Put(document_util::CreateDocumentWrapper(doc1)));
  EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result1.was_replacement);
  DocumentId document_id = put_result1.new_document_id;

  // Expire the document by advancing the clock by two milliseconds.
  fake_clock_.SetSystemTimeMilliseconds(
      fake_clock_.GetSystemTimeMilliseconds() + 2);

  // Re-add the document.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      document_store->Put(
          document_util::CreateDocumentWrapper(test_document1_)));

  // Because the document was expired, it should not be a replacement.
  EXPECT_THAT(put_result2.old_document_id, Eq(0));
  EXPECT_FALSE(put_result2.was_replacement);
  DocumentId updated_document_id = put_result2.new_document_id;
  ASSERT_THAT(updated_document_id, Not(Eq(document_id)));
}

TEST_P(DocumentStoreTest, DetectPartialDataLoss) {
  {
    // Can put and delete fine.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
    EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result,
        doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
    EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result.was_replacement);
    DocumentId document_id = put_result.new_document_id;
    EXPECT_THAT(doc_store->Get(document_id),
                IsOkAndHolds(EqualsProto(test_document1_)));
  }

  // "Corrupt" the content written in the log by adding non-checksummed data to
  // it. This will mess up the checksum of the proto log, forcing it to rewind
  // to the last saved point and triggering data loss.
  DocumentProto document = DocumentBuilder().SetKey("namespace", "uri").Build();
  const std::string serialized_document = document.SerializeAsString();

  const std::string document_log_file =
      absl_ports::StrCat(document_store_dir_, "/",
                         DocumentLogCreator::GetDocumentLogFilename())
          .c_str();
  int64_t file_size = filesystem_.GetFileSize(document_log_file.c_str());
  filesystem_.PWrite(document_log_file.c_str(), file_size,
                     serialized_document.data(), serialized_document.size());

  // Successfully recover from a data loss issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(create_result.data_loss, Eq(DataLoss::PARTIAL));
  EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
}

TEST_P(DocumentStoreTest, DetectCompleteDataLoss) {
  int64_t corruptible_offset;
  const std::string document_log_file = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());
  {
    // Can put and delete fine.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
    EXPECT_THAT(create_result.derived_files_regenerated, IsFalse());

    // There's some space at the beginning of the file (e.g. header, kmagic,
    // etc) that is necessary to initialize the FileBackedProtoLog. We can't
    // corrupt that region, so we need to figure out the offset at which
    // documents will be written to - which is the file size after
    // initialization.
    corruptible_offset = filesystem_.GetFileSize(document_log_file.c_str());

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result,
        doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
    EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result.was_replacement);
    DocumentId document_id = put_result.new_document_id;
    EXPECT_THAT(doc_store->Get(document_id),
                IsOkAndHolds(EqualsProto(test_document1_)));
  }

  // "Corrupt" the persisted content written in the log. We can't recover if
  // the persisted data was corrupted.
  std::string corruption = "abc";
  filesystem_.PWrite(document_log_file.c_str(),
                     /*offset=*/corruptible_offset, corruption.data(),
                     corruption.size());

  {
    // "Corrupt" the content written in the log. Make the corrupt document
    // smaller than our original one so we don't accidentally write past our
    // file.
    DocumentProto document =
        DocumentBuilder().SetKey("invalid_namespace", "invalid_uri").Build();
    std::string serialized_document = document.SerializeAsString();
    ASSERT_TRUE(filesystem_.PWrite(
        document_log_file.c_str(), corruptible_offset,
        serialized_document.data(), serialized_document.size()));

    PortableFileBackedProtoLog<DocumentWrapper>::Header header =
        ReadDocumentLogHeader(filesystem_, document_log_file);

    // Set dirty bit to true to reflect that something changed in the log.
    header.SetDirtyFlag(true);
    header.UpdateHeaderChecksums();

    WriteDocumentLogHeader(filesystem_, document_log_file, header);
  }

  // Successfully recover from a data loss issue.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  EXPECT_THAT(create_result.data_loss, Eq(DataLoss::COMPLETE));
  EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
}

TEST_P(DocumentStoreTest, LoadScoreCacheAndInitializeSuccessfully) {
  // The directory testdata/score_cache_without_length_in_tokens/document_store
  // contains only the scoring_cache and the document_store_header (holding the
  // crc for the scoring_cache). If the current code is compatible with the
  // format of the v0 scoring_cache, then an empty document store should be
  // initialized, but the non-empty scoring_cache should be retained. The
  // current document-asscoiated-score-data has a new field with respect to the
  // ones stored in testdata/score_cache_Without_length_in_tokens, hence the
  // document store's initialization requires regenerating its derived files.

  // Create dst directory
  ASSERT_THAT(filesystem_.CreateDirectory(document_store_dir_.c_str()), true);

  // Get src files
  std::string document_store_without_length_in_tokens;
  if (IsAndroidArm() || IsIosPlatform()) {
    document_store_without_length_in_tokens = GetTestFilePath(
        "icing/testdata/score_cache_without_length_in_tokens/"
        "document_store_android_ios_compatible");
  } else if (IsAndroidX86()) {
    document_store_without_length_in_tokens = GetTestFilePath(
        "icing/testdata/score_cache_without_length_in_tokens/"
        "document_store_android_x86");
  } else {
    document_store_without_length_in_tokens = GetTestFilePath(
        "icing/testdata/score_cache_without_length_in_tokens/"
        "document_store");
  }
  Filesystem filesystem;
  ICING_LOG(INFO) << "Copying files "
                  << document_store_without_length_in_tokens;
  ASSERT_THAT(
      filesystem.CopyDirectory(document_store_without_length_in_tokens.c_str(),
                               document_store_dir_.c_str(), /*recursive=*/true),
      true);

  InitializeStatsProto initialize_stats;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel, &initialize_stats));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  // The document log is using the legacy v0 format so that a migration is
  // needed, which will also trigger regeneration.
  EXPECT_THAT(initialize_stats.document_store_recovery_cause(),
              Eq(InitializeStatsProto::LEGACY_DOCUMENT_LOG_FORMAT));
  // There should be no data loss, but we still need to regenerate derived files
  // since we migrated document log from v0 to v1.
  EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
  EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
}

TEST_P(DocumentStoreTest, DocumentStoreStorageInfo) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // Add three documents.
  DocumentProto document1 = test_document1_;
  document1.set_namespace_("namespace.1");
  document1.set_uri("uri1");
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));

  DocumentProto document2 = test_document1_;
  document2.set_namespace_("namespace.1");
  document2.set_uri("uri2");
  document2.set_creation_timestamp_ms(fake_clock_.GetSystemTimeMilliseconds());
  document2.set_ttl_ms(100);
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document2)));

  DocumentProto document3 = test_document1_;
  document3.set_namespace_("namespace.1");
  document3.set_uri("uri3");
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document3)));

  DocumentProto document4 = test_document1_;
  document4.set_namespace_("namespace.2");
  document4.set_uri("uri1");
  ICING_ASSERT_OK(
      doc_store->Put(document_util::CreateDocumentWrapper(document4)));

  // Report usage with type 1 on document1
  UsageReport usage_report_type1 = CreateUsageReport(
      /*name_space=*/"namespace.1", /*uri=*/"uri1", /*timestamp_ms=*/1000,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(doc_store->ReportUsage(usage_report_type1));

  // Report usage with type 2 on document2
  UsageReport usage_report_type2 = CreateUsageReport(
      /*name_space=*/"namespace.1", /*uri=*/"uri2", /*timestamp_ms=*/1000,
      UsageReport::USAGE_TYPE2);
  ICING_ASSERT_OK(doc_store->ReportUsage(usage_report_type2));

  // Report usage with type 3 on document3
  UsageReport usage_report_type3 = CreateUsageReport(
      /*name_space=*/"namespace.1", /*uri=*/"uri3", /*timestamp_ms=*/1000,
      UsageReport::USAGE_TYPE3);
  ICING_ASSERT_OK(doc_store->ReportUsage(usage_report_type3));

  // Report usage with type 1 on document4
  usage_report_type1 = CreateUsageReport(
      /*name_space=*/"namespace.2", /*uri=*/"uri1", /*timestamp_ms=*/1000,
      UsageReport::USAGE_TYPE1);
  ICING_ASSERT_OK(doc_store->ReportUsage(usage_report_type1));

  // Delete the first doc.
  ICING_ASSERT_OK(doc_store->Delete(document1.namespace_(), document1.uri(),
                                    fake_clock_.GetSystemTimeMilliseconds()));

  // Expire the second doc.
  fake_clock_.SetSystemTimeMilliseconds(document2.creation_timestamp_ms() +
                                        document2.ttl_ms() + 1);

  // Check high level info
  DocumentStorageInfoProto storage_info = doc_store->GetStorageInfo();
  EXPECT_THAT(storage_info.num_alive_documents(), Eq(2));
  EXPECT_THAT(storage_info.num_deleted_documents(), Eq(1));
  EXPECT_THAT(storage_info.num_expired_documents(), Eq(1));
  EXPECT_THAT(storage_info.document_store_size(), Ge(0));
  EXPECT_THAT(storage_info.document_log_size(), Ge(0));
  EXPECT_THAT(storage_info.key_mapper_size(), Ge(0));
  EXPECT_THAT(storage_info.document_id_mapper_size(), Ge(0));
  EXPECT_THAT(storage_info.document_id_to_uri_mapper_size(), Ge(0));
  EXPECT_THAT(storage_info.score_cache_size(), Ge(0));
  EXPECT_THAT(storage_info.filter_cache_size(), Ge(0));
  EXPECT_THAT(storage_info.corpus_mapper_size(), Ge(0));
  EXPECT_THAT(storage_info.corpus_score_cache_size(), Ge(0));
  EXPECT_THAT(storage_info.namespace_id_mapper_size(), Ge(0));
  EXPECT_THAT(storage_info.num_namespaces(), Eq(2));

  // Check per-namespace info
  EXPECT_THAT(storage_info.namespace_storage_info_size(), Eq(2));

  NamespaceStorageInfoProto namespace_storage_info =
      GetNamespaceStorageInfo(storage_info, "namespace.1");
  EXPECT_THAT(namespace_storage_info.num_alive_documents(), Eq(1));
  EXPECT_THAT(namespace_storage_info.num_expired_documents(), Eq(1));
  EXPECT_THAT(namespace_storage_info.num_alive_documents_usage_type1(), Eq(0));
  EXPECT_THAT(namespace_storage_info.num_alive_documents_usage_type2(), Eq(0));
  EXPECT_THAT(namespace_storage_info.num_alive_documents_usage_type3(), Eq(1));
  EXPECT_THAT(namespace_storage_info.num_expired_documents_usage_type1(),
              Eq(0));
  EXPECT_THAT(namespace_storage_info.num_expired_documents_usage_type2(),
              Eq(1));
  EXPECT_THAT(namespace_storage_info.num_expired_documents_usage_type3(),
              Eq(0));

  namespace_storage_info = GetNamespaceStorageInfo(storage_info, "namespace.2");
  EXPECT_THAT(namespace_storage_info.num_alive_documents(), Eq(1));
  EXPECT_THAT(namespace_storage_info.num_expired_documents(), Eq(0));
  EXPECT_THAT(namespace_storage_info.num_alive_documents_usage_type1(), Eq(1));
  EXPECT_THAT(namespace_storage_info.num_alive_documents_usage_type2(), Eq(0));
  EXPECT_THAT(namespace_storage_info.num_alive_documents_usage_type3(), Eq(0));
  EXPECT_THAT(namespace_storage_info.num_expired_documents_usage_type1(),
              Eq(0));
  EXPECT_THAT(namespace_storage_info.num_expired_documents_usage_type2(),
              Eq(0));
  EXPECT_THAT(namespace_storage_info.num_expired_documents_usage_type3(),
              Eq(0));
}

TEST_P(DocumentStoreTest, InitializeForceRecoveryUpdatesTypeIds) {
  // Start fresh and set the schema with one type.
  filesystem_.DeleteDirectoryRecursively(test_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(test_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(document_store_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir_.c_str());

  SchemaTypeConfigProto email_type_config =
      SchemaTypeConfigBuilder()
          .SetType("email")
          .AddProperty(PropertyConfigBuilder()
                           .SetName("subject")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .AddProperty(PropertyConfigBuilder()
                           .SetName("body")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .Build();
  SchemaProto schema = SchemaBuilder()
                           .AddType(SchemaTypeConfigBuilder().SetType("dummy"))
                           .AddType(email_type_config)
                           .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir_, &fake_clock_,
                          feature_flags_.get()));
  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/false),
              IsOk());
  // The typeid for "dummy" should be 0 and "email" should be 1.
  ASSERT_THAT(schema_store->GetSchemaTypeId("dummy"), IsOkAndHolds(0));
  ASSERT_THAT(schema_store->GetSchemaTypeId("email"), IsOkAndHolds(1));

  DocumentId docid = kInvalidDocumentId;
  {
    // Create the document store the first time and add an email document.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    DocumentProto doc =
        DocumentBuilder()
            .SetKey("icing", "email/1")
            .SetSchema("email")
            .AddStringProperty("subject", "subject foo")
            .AddStringProperty("body", "body bar")
            .SetScore(document1_score_)
            .SetCreationTimestampMs(
                document1_creation_timestamp_)  // A random timestamp
            .SetTtlMs(document1_ttl_)
            .Build();
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result,
        doc_store->Put(document_util::CreateDocumentWrapper(doc)));
    EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result.was_replacement);
    docid = put_result.new_document_id;
    ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
        DocumentFilterData filter_data,
        doc_store->GetAliveDocumentFilterData(
            docid, fake_clock_.GetSystemTimeMilliseconds()));

    ASSERT_THAT(filter_data.schema_type_id(), Eq(1));
  }

  // Delete the dummy type from the schema.
  schema = SchemaBuilder().AddType(email_type_config).Build();
  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/true),
              IsOk());
  // Deleting the dummy type will cause email's type id to be reassigned to 0.
  ASSERT_THAT(schema_store->GetSchemaTypeId("email"), IsOkAndHolds(0));

  {
    // Create the document store the second time and force recovery
    InitializeStatsProto initialize_stats;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_, schema_store.get(),
            feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/true,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel, &initialize_stats));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    // Ensure that the type id of the email document has been correctly updated.
    ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
        DocumentFilterData filter_data,
        doc_store->GetAliveDocumentFilterData(
            docid, fake_clock_.GetSystemTimeMilliseconds()));
    EXPECT_THAT(filter_data.schema_type_id(), Eq(0));
    EXPECT_THAT(initialize_stats.document_store_recovery_cause(),
                Eq(InitializeStatsProto::SCHEMA_CHANGES_OUT_OF_SYNC));
  }
}

TEST_P(DocumentStoreTest, InitializeDontForceRecoveryDoesntUpdateTypeIds) {
  // Start fresh and set the schema with one type.
  filesystem_.DeleteDirectoryRecursively(test_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(test_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(document_store_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir_.c_str());

  SchemaTypeConfigProto email_type_config =
      SchemaTypeConfigBuilder()
          .SetType("email")
          .AddProperty(PropertyConfigBuilder()
                           .SetName("subject")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .AddProperty(PropertyConfigBuilder()
                           .SetName("body")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .Build();
  SchemaProto schema = SchemaBuilder()
                           .AddType(SchemaTypeConfigBuilder().SetType("dummy"))
                           .AddType(email_type_config)
                           .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir_, &fake_clock_,
                          feature_flags_.get()));
  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/false),
              IsOk());
  // The typeid for "dummy" should be 0 and "email" should be 1.
  ASSERT_THAT(schema_store->GetSchemaTypeId("dummy"), IsOkAndHolds(0));
  ASSERT_THAT(schema_store->GetSchemaTypeId("email"), IsOkAndHolds(1));

  DocumentId docid = kInvalidDocumentId;
  {
    // Create the document store the first time and add an email document.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    DocumentProto doc =
        DocumentBuilder()
            .SetKey("icing", "email/1")
            .SetSchema("email")
            .AddStringProperty("subject", "subject foo")
            .AddStringProperty("body", "body bar")
            .SetScore(document1_score_)
            .SetCreationTimestampMs(
                document1_creation_timestamp_)  // A random timestamp
            .SetTtlMs(document1_ttl_)
            .Build();
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result,
        doc_store->Put(document_util::CreateDocumentWrapper(doc)));
    EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result.was_replacement);
    docid = put_result.new_document_id;
    ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
        DocumentFilterData filter_data,
        doc_store->GetAliveDocumentFilterData(
            docid, fake_clock_.GetSystemTimeMilliseconds()));

    ASSERT_THAT(filter_data.schema_type_id(), Eq(1));
  }

  // Delete the dummy type from the schema.
  schema = SchemaBuilder().AddType(email_type_config).Build();
  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/true),
              IsOk());
  // Deleting the dummy type will cause email's type id to be reassigned to 0.

  ASSERT_THAT(schema_store->GetSchemaTypeId("email"), IsOkAndHolds(0));

  {
    // Create the document store the second time. Don't force recovery.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    // Check that the type id of the email document has not been updated.
    ICING_ASSERT_HAS_VALUE_AND_ASSIGN(
        DocumentFilterData filter_data,
        doc_store->GetAliveDocumentFilterData(
            docid, fake_clock_.GetSystemTimeMilliseconds()));
    ASSERT_THAT(filter_data.schema_type_id(), Eq(1));
  }
}

TEST_P(DocumentStoreTest, InitializeForceRecoveryDeletesInvalidDocument) {
  // Start fresh and set the schema with one type.
  filesystem_.DeleteDirectoryRecursively(test_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(test_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(document_store_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir_.c_str());

  SchemaTypeConfigProto email_type_config =
      SchemaTypeConfigBuilder()
          .SetType("email")
          .AddProperty(PropertyConfigBuilder()
                           .SetName("subject")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .AddProperty(PropertyConfigBuilder()
                           .SetName("body")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .Build();
  SchemaProto schema = SchemaBuilder().AddType(email_type_config).Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir_, &fake_clock_,
                          feature_flags_.get()));
  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/false),
              IsOk());

  DocumentProto doc_with_body =
      DocumentBuilder()
          .SetKey("icing", "email/1")
          .SetSchema("email")
          .AddStringProperty("subject", "subject foo")
          .AddStringProperty("body", "body bar")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(
              document1_creation_timestamp_)  // A random timestamp
          .SetTtlMs(document1_ttl_)
          .Build();
  DocumentProto doc_without_body =
      DocumentBuilder()
          .SetKey("icing", "email/2")
          .SetSchema("email")
          .AddStringProperty("subject", "subject foo")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(
              document1_creation_timestamp_)  // A random timestamp
          .SetTtlMs(document1_ttl_)
          .Build();

  {
    // Create the document store the first time and add two email documents: one
    // that has the 'body' section and one that doesn't.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    DocumentId docid = kInvalidDocumentId;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_with_body_result,
        doc_store->Put(document_util::CreateDocumentWrapper(doc_with_body)));
    EXPECT_THAT(put_with_body_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_with_body_result.was_replacement);
    docid = put_with_body_result.new_document_id;
    ASSERT_NE(docid, kInvalidDocumentId);
    docid = kInvalidDocumentId;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_without_body_result,
        doc_store->Put(document_util::CreateDocumentWrapper(doc_without_body)));
    EXPECT_THAT(put_without_body_result.old_document_id,
                Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_without_body_result.was_replacement);
    docid = put_without_body_result.new_document_id;
    ASSERT_NE(docid, kInvalidDocumentId);

    ASSERT_THAT(doc_store->Get(doc_with_body.namespace_(), doc_with_body.uri()),
                IsOkAndHolds(EqualsProto(doc_with_body)));
    ASSERT_THAT(
        doc_store->Get(doc_without_body.namespace_(), doc_without_body.uri()),
        IsOkAndHolds(EqualsProto(doc_without_body)));
  }

  // Delete the 'body' property from the 'email' type, making all pre-existing
  // documents with the 'body' property invalid.
  email_type_config =
      SchemaTypeConfigBuilder()
          .SetType("email")
          .AddProperty(PropertyConfigBuilder()
                           .SetName("subject")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .Build();
  schema = SchemaBuilder().AddType(email_type_config).Build();
  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/true),
              IsOk());

  {
    // Create the document store the second time and force recovery
    CorruptDocStoreHeaderChecksumFile();
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_, schema_store.get(),
            feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/true,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ASSERT_THAT(doc_store->Get(doc_with_body.namespace_(), doc_with_body.uri()),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    ASSERT_THAT(
        doc_store->Get(doc_without_body.namespace_(), doc_without_body.uri()),
        IsOkAndHolds(EqualsProto(doc_without_body)));
  }
}

TEST_P(DocumentStoreTest, InitializeDontForceRecoveryKeepsInvalidDocument) {
  // Start fresh and set the schema with one type.
  filesystem_.DeleteDirectoryRecursively(test_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(test_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(document_store_dir_.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir_.c_str());

  SchemaTypeConfigProto email_type_config =
      SchemaTypeConfigBuilder()
          .SetType("email")
          .AddProperty(PropertyConfigBuilder()
                           .SetName("subject")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .AddProperty(PropertyConfigBuilder()
                           .SetName("body")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .Build();
  SchemaProto schema = SchemaBuilder().AddType(email_type_config).Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir_, &fake_clock_,
                          feature_flags_.get()));
  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/false),
              IsOk());

  DocumentProto doc_with_body =
      DocumentBuilder()
          .SetKey("icing", "email/1")
          .SetSchema("email")
          .AddStringProperty("subject", "subject foo")
          .AddStringProperty("body", "body bar")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(
              document1_creation_timestamp_)  // A random timestamp
          .SetTtlMs(document1_ttl_)
          .Build();
  DocumentProto doc_without_body =
      DocumentBuilder()
          .SetKey("icing", "email/2")
          .SetSchema("email")
          .AddStringProperty("subject", "subject foo")
          .SetScore(document1_score_)
          .SetCreationTimestampMs(
              document1_creation_timestamp_)  // A random timestamp
          .SetTtlMs(document1_ttl_)
          .Build();

  {
    // Create the document store the first time and add two email documents: one
    // that has the 'body' section and one that doesn't.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    DocumentId docid = kInvalidDocumentId;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_with_body_result,
        doc_store->Put(document_util::CreateDocumentWrapper(doc_with_body)));
    EXPECT_THAT(put_with_body_result.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_with_body_result.was_replacement);
    docid = put_with_body_result.new_document_id;
    ASSERT_NE(docid, kInvalidDocumentId);
    docid = kInvalidDocumentId;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_without_body_result,
        doc_store->Put(document_util::CreateDocumentWrapper(doc_without_body)));
    EXPECT_THAT(put_without_body_result.old_document_id,
                Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_without_body_result.was_replacement);
    docid = put_without_body_result.new_document_id;
    ASSERT_NE(docid, kInvalidDocumentId);

    ASSERT_THAT(doc_store->Get(doc_with_body.namespace_(), doc_with_body.uri()),
                IsOkAndHolds(EqualsProto(doc_with_body)));
    ASSERT_THAT(
        doc_store->Get(doc_without_body.namespace_(), doc_without_body.uri()),
        IsOkAndHolds(EqualsProto(doc_without_body)));
  }

  // Delete the 'body' property from the 'email' type, making all pre-existing
  // documents with the 'body' property invalid.
  email_type_config =
      SchemaTypeConfigBuilder()
          .SetType("email")
          .AddProperty(PropertyConfigBuilder()
                           .SetName("subject")
                           .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                           .SetCardinality(CARDINALITY_OPTIONAL))
          .Build();
  schema = SchemaBuilder().AddType(email_type_config).Build();
  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/true),
              IsOk());

  {
    // Corrupt the document store header checksum so that we will perform
    // recovery, but without revalidation.
    CorruptDocStoreHeaderChecksumFile();
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ASSERT_THAT(doc_store->Get(doc_with_body.namespace_(), doc_with_body.uri()),
                IsOkAndHolds(EqualsProto(doc_with_body)));
    ASSERT_THAT(
        doc_store->Get(doc_without_body.namespace_(), doc_without_body.uri()),
        IsOkAndHolds(EqualsProto(doc_without_body)));
  }
}

TEST_P(DocumentStoreTest, MigrateToPortableFileBackedProtoLog) {
  // Set up schema.
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder()
                       .SetType("email")
                       .AddProperty(PropertyConfigBuilder()
                                        .SetName("subject")
                                        .SetDataTypeString(TERM_MATCH_EXACT,
                                                           TOKENIZER_PLAIN)
                                        .SetCardinality(CARDINALITY_OPTIONAL))
                       .AddProperty(PropertyConfigBuilder()
                                        .SetName("body")
                                        .SetDataTypeString(TERM_MATCH_EXACT,
                                                           TOKENIZER_PLAIN)
                                        .SetCardinality(CARDINALITY_OPTIONAL)))
          .Build();

  std::string schema_store_dir = schema_store_dir_ + "_migrate";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));

  ASSERT_THAT(schema_store->SetSchema(
                  schema, /*ignore_errors_and_delete_documents=*/false),
              IsOk());

  // Create dst directory that we'll initialize the DocumentStore over.
  std::string document_store_dir = document_store_dir_ + "_migrate";
  ASSERT_THAT(
      filesystem_.DeleteDirectoryRecursively(document_store_dir.c_str()), true);
  ASSERT_THAT(
      filesystem_.CreateDirectoryRecursively(document_store_dir.c_str()), true);

  // Copy the testdata files into our DocumentStore directory
  std::string document_store_without_portable_log;
  if (IsAndroidX86()) {
    document_store_without_portable_log = GetTestFilePath(
        "icing/testdata/not_portable_log/"
        "icing_search_engine_android_x86/document_dir");
  } else if (IsAndroidArm()) {
    document_store_without_portable_log = GetTestFilePath(
        "icing/testdata/not_portable_log/"
        "icing_search_engine_android_arm/document_dir");
  } else if (IsIosPlatform()) {
    document_store_without_portable_log = GetTestFilePath(
        "icing/testdata/not_portable_log/"
        "icing_search_engine_ios/document_dir");
  } else {
    document_store_without_portable_log = GetTestFilePath(
        "icing/testdata/not_portable_log/"
        "icing_search_engine_linux/document_dir");
  }

  ASSERT_TRUE(filesystem_.CopyDirectory(
      document_store_without_portable_log.c_str(), document_store_dir.c_str(),
      /*recursive=*/true));

  // Initialize the DocumentStore over our copied files.
  InitializeStatsProto initialize_stats;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir, &fake_clock_, schema_store.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel, &initialize_stats));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  // These are the documents that are stored in the testdata files. Do not
  // change unless you're also updating the testdata files.
  DocumentProto document1 = DocumentBuilder()
                                .SetKey("namespace1", "uri1")
                                .SetSchema("email")
                                .SetCreationTimestampMs(10)
                                .AddStringProperty("subject", "foo")
                                .AddStringProperty("body", "bar")
                                .Build();

  DocumentProto document2 = DocumentBuilder()
                                .SetKey("namespace1", "uri2")
                                .SetSchema("email")
                                .SetCreationTimestampMs(20)
                                .SetScore(321)
                                .AddStringProperty("body", "baz bat")
                                .Build();

  DocumentProto document3 = DocumentBuilder()
                                .SetKey("namespace2", "uri1")
                                .SetSchema("email")
                                .SetCreationTimestampMs(30)
                                .SetScore(123)
                                .AddStringProperty("subject", "phoo")
                                .Build();

  // Check that we didn't lose anything. A migration also doesn't technically
  // count as data loss, but we still have to regenerate derived files after
  // migration.
  EXPECT_THAT(create_result.data_loss, Eq(DataLoss::NONE));
  EXPECT_THAT(create_result.derived_files_regenerated, IsTrue());
  EXPECT_EQ(initialize_stats.document_store_recovery_cause(),
            InitializeStatsProto::LEGACY_DOCUMENT_LOG_FORMAT);

  // Document 1 and 3 were put normally, and document 2 was deleted in our
  // testdata files.
  //
  // Check by namespace, uri
  EXPECT_THAT(document_store->Get(document1.namespace_(), document1.uri()),
              IsOkAndHolds(EqualsProto(document1)));
  EXPECT_THAT(document_store->Get(document2.namespace_(), document2.uri()),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(document3.namespace_(), document3.uri()),
              IsOkAndHolds(EqualsProto(document3)));

  // Check by document_id
  EXPECT_THAT(document_store->Get(/*document_id=*/0),
              IsOkAndHolds(EqualsProto(document1)));
  EXPECT_THAT(document_store->Get(/*document_id=*/1),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(document_store->Get(/*document_id=*/2),
              IsOkAndHolds(EqualsProto(document3)));
}

TEST_P(DocumentStoreTest, GetDebugInfo) {
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder()
                       .SetType("email")
                       .AddProperty(PropertyConfigBuilder()
                                        .SetName("subject")
                                        .SetDataTypeString(TERM_MATCH_EXACT,
                                                           TOKENIZER_PLAIN)
                                        .SetCardinality(CARDINALITY_OPTIONAL))
                       .AddProperty(PropertyConfigBuilder()
                                        .SetName("body")
                                        .SetDataTypeString(TERM_MATCH_EXACT,
                                                           TOKENIZER_PLAIN)
                                        .SetCardinality(CARDINALITY_OPTIONAL)))
          .AddType(SchemaTypeConfigBuilder().SetType("person").AddProperty(
              PropertyConfigBuilder()
                  .SetName("name")
                  .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                  .SetCardinality(CARDINALITY_OPTIONAL)))
          .Build();
  std::string schema_store_dir = schema_store_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));

  ICING_ASSERT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);

  DocumentProto document1 = DocumentBuilder()
                                .SetKey("namespace1", "email/1")
                                .SetSchema("email")
                                .AddStringProperty("subject", "aa bb cc")
                                .AddStringProperty("body", "dd ee")
                                .SetCreationTimestampMs(1)
                                .Build();
  ICING_ASSERT_OK(document_store->Put(
      CreateDocumentWrapper(document1, /*num_string_tokens=*/5)));

  DocumentProto document2 = DocumentBuilder()
                                .SetKey("namespace2", "email/2")
                                .SetSchema("email")
                                .AddStringProperty("subject", "aa bb")
                                .AddStringProperty("body", "cc")
                                .SetCreationTimestampMs(1)
                                .Build();
  ICING_ASSERT_OK(document_store->Put(
      CreateDocumentWrapper(document2, /*num_string_tokens=*/3)));

  DocumentProto document3 = DocumentBuilder()
                                .SetKey("namespace2", "email/3")
                                .SetSchema("email")
                                .AddStringProperty("subject", "aa")
                                .AddStringProperty("body", "")
                                .SetCreationTimestampMs(1)
                                .Build();
  ICING_ASSERT_OK(document_store->Put(
      CreateDocumentWrapper(document3, /*num_string_tokens=*/1)));

  DocumentProto document4 = DocumentBuilder()
                                .SetKey("namespace1", "person/1")
                                .SetSchema("person")
                                .AddStringProperty("name", "test test")
                                .SetCreationTimestampMs(1)
                                .Build();
  ICING_ASSERT_OK(document_store->Put(
      CreateDocumentWrapper(document4, /*num_string_tokens=*/2)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentDebugInfoProto out1,
      document_store->GetDebugInfo(DebugInfoVerbosity::DETAILED));
  EXPECT_THAT(out1.crc(), Gt(0));
  EXPECT_THAT(out1.document_storage_info().num_alive_documents(), Eq(4));
  EXPECT_THAT(out1.document_storage_info().num_deleted_documents(), Eq(0));
  EXPECT_THAT(out1.document_storage_info().num_expired_documents(), Eq(0));

  DocumentDebugInfoProto::CorpusInfo info1, info2, info3;
  info1.set_namespace_("namespace1");
  info1.set_schema("email");
  info1.set_total_documents(1);  // document1
  info1.set_total_token(5);

  info2.set_namespace_("namespace2");
  info2.set_schema("email");
  info2.set_total_documents(2);  // document2 and document3
  info2.set_total_token(4);      // 3 + 1

  info3.set_namespace_("namespace1");
  info3.set_schema("person");
  info3.set_total_documents(1);  // document4
  info3.set_total_token(2);

  EXPECT_THAT(out1.corpus_info(),
              UnorderedElementsAre(EqualsProto(info1), EqualsProto(info2),
                                   EqualsProto(info3)));

  // Delete document3.
  ICING_ASSERT_OK(document_store->Delete(
      "namespace2", "email/3", fake_clock_.GetSystemTimeMilliseconds()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentDebugInfoProto out2,
      document_store->GetDebugInfo(DebugInfoVerbosity::DETAILED));
  EXPECT_THAT(out2.crc(), Gt(0));
  EXPECT_THAT(out2.crc(), Not(Eq(out1.crc())));
  EXPECT_THAT(out2.document_storage_info().num_alive_documents(), Eq(3));
  EXPECT_THAT(out2.document_storage_info().num_deleted_documents(), Eq(1));
  EXPECT_THAT(out2.document_storage_info().num_expired_documents(), Eq(0));
  info2.set_total_documents(1);  // document2
  info2.set_total_token(3);
  EXPECT_THAT(out2.corpus_info(),
              UnorderedElementsAre(EqualsProto(info1), EqualsProto(info2),
                                   EqualsProto(info3)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentDebugInfoProto out3,
      document_store->GetDebugInfo(DebugInfoVerbosity::BASIC));
  EXPECT_THAT(out3.corpus_info(), IsEmpty());
}

TEST_P(DocumentStoreTest, GetDebugInfoWithoutSchema) {
  std::string schema_store_dir = schema_store_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentDebugInfoProto out,
      document_store->GetDebugInfo(DebugInfoVerbosity::DETAILED));
  EXPECT_THAT(out.crc(), Gt(0));
  EXPECT_THAT(out.document_storage_info().num_alive_documents(), Eq(0));
  EXPECT_THAT(out.document_storage_info().num_deleted_documents(), Eq(0));
  EXPECT_THAT(out.document_storage_info().num_expired_documents(), Eq(0));
  EXPECT_THAT(out.corpus_info(), IsEmpty());
}

TEST_P(DocumentStoreTest, GetDebugInfoForEmptyDocumentStore) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> document_store =
      std::move(create_result.document_store);
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentDebugInfoProto out,
      document_store->GetDebugInfo(DebugInfoVerbosity::DETAILED));
  EXPECT_THAT(out.crc(), Gt(0));
  EXPECT_THAT(out.document_storage_info().num_alive_documents(), Eq(0));
  EXPECT_THAT(out.document_storage_info().num_deleted_documents(), Eq(0));
  EXPECT_THAT(out.document_storage_info().num_expired_documents(), Eq(0));
  EXPECT_THAT(out.corpus_info(), IsEmpty());
}

TEST_P(DocumentStoreTest, SwitchKeyMapperTypeShouldRegenerateDerivedFiles) {
  std::string dynamic_trie_uri_mapper_dir =
      document_store_dir_ + "/key_mapper_dir";
  std::string persistent_hash_map_uri_mapper_dir =
      document_store_dir_ + "/uri_mapper";
  DocumentId document_id1;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/false,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));

    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result1,
        doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
    EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result1.was_replacement);
    document_id1 = put_result1.new_document_id;

    if (GetParam().use_persistent_hash_map) {
      EXPECT_THAT(filesystem_.DirectoryExists(
                      persistent_hash_map_uri_mapper_dir.c_str()),
                  IsTrue());
      EXPECT_THAT(
          filesystem_.DirectoryExists(dynamic_trie_uri_mapper_dir.c_str()),
          IsFalse());
    } else {
      EXPECT_THAT(filesystem_.DirectoryExists(
                      persistent_hash_map_uri_mapper_dir.c_str()),
                  IsFalse());
      EXPECT_THAT(
          filesystem_.DirectoryExists(dynamic_trie_uri_mapper_dir.c_str()),
          IsTrue());
    }
  }

  // Switch key mapper. We should get I/O error and derived files should be
  // regenerated.
  {
    bool switch_key_mapper_flag = !GetParam().use_persistent_hash_map;
    InitializeStatsProto initialize_stats;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/false,
            GetParam().pre_mapping_fbv,
            /*use_persistent_hash_map=*/switch_key_mapper_flag,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel, &initialize_stats));
    EXPECT_THAT(initialize_stats.document_store_recovery_cause(),
                Eq(InitializeStatsProto::IO_ERROR));

    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    EXPECT_THAT(doc_store->GetDocumentId(test_document1_.namespace_(),
                                         test_document1_.uri()),
                IsOkAndHolds(document_id1));

    if (switch_key_mapper_flag) {
      EXPECT_THAT(filesystem_.DirectoryExists(
                      persistent_hash_map_uri_mapper_dir.c_str()),
                  IsTrue());
      EXPECT_THAT(
          filesystem_.DirectoryExists(dynamic_trie_uri_mapper_dir.c_str()),
          IsFalse());
    } else {
      EXPECT_THAT(filesystem_.DirectoryExists(
                      persistent_hash_map_uri_mapper_dir.c_str()),
                  IsFalse());
      EXPECT_THAT(
          filesystem_.DirectoryExists(dynamic_trie_uri_mapper_dir.c_str()),
          IsTrue());
    }
  }
}

TEST_P(DocumentStoreTest, SameKeyMapperTypeShouldNotRegenerateDerivedFiles) {
  std::string dynamic_trie_uri_mapper_dir =
      document_store_dir_ + "/key_mapper_dir";
  std::string persistent_hash_map_uri_mapper_dir =
      document_store_dir_ + "/uri_mapper";
  DocumentId document_id1;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/false,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel,
            /*initialize_stats=*/nullptr));

    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put_result1,
        doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
    EXPECT_THAT(put_result1.old_document_id, Eq(kInvalidDocumentId));
    EXPECT_FALSE(put_result1.was_replacement);
    document_id1 = put_result1.new_document_id;

    if (GetParam().use_persistent_hash_map) {
      EXPECT_THAT(filesystem_.DirectoryExists(
                      persistent_hash_map_uri_mapper_dir.c_str()),
                  IsTrue());
      EXPECT_THAT(
          filesystem_.DirectoryExists(dynamic_trie_uri_mapper_dir.c_str()),
          IsFalse());
    } else {
      EXPECT_THAT(filesystem_.DirectoryExists(
                      persistent_hash_map_uri_mapper_dir.c_str()),
                  IsFalse());
      EXPECT_THAT(
          filesystem_.DirectoryExists(dynamic_trie_uri_mapper_dir.c_str()),
          IsTrue());
    }
  }

  // Use the same key mapper type. Derived files should not be regenerated.
  {
    InitializeStatsProto initialize_stats;
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        DocumentStore::Create(
            &filesystem_, document_store_dir_, &fake_clock_,
            schema_store_.get(), feature_flags_.get(),
            /*force_recovery_and_revalidate_documents=*/false,
            GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionLevel,
            PortableFileBackedProtoLog<
                DocumentWrapper>::kDefaultCompressionThresholdBytes,
            protobuf_ports::kDefaultMemLevel, &initialize_stats));
    EXPECT_THAT(initialize_stats.document_store_recovery_cause(),
                Eq(InitializeStatsProto::NONE));

    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    EXPECT_THAT(doc_store->GetDocumentId(test_document1_.namespace_(),
                                         test_document1_.uri()),
                IsOkAndHolds(document_id1));

    if (GetParam().use_persistent_hash_map) {
      EXPECT_THAT(filesystem_.DirectoryExists(
                      persistent_hash_map_uri_mapper_dir.c_str()),
                  IsTrue());
      EXPECT_THAT(
          filesystem_.DirectoryExists(dynamic_trie_uri_mapper_dir.c_str()),
          IsFalse());
    } else {
      EXPECT_THAT(filesystem_.DirectoryExists(
                      persistent_hash_map_uri_mapper_dir.c_str()),
                  IsFalse());
      EXPECT_THAT(
          filesystem_.DirectoryExists(dynamic_trie_uri_mapper_dir.c_str()),
          IsTrue());
    }
  }
}

TEST_P(DocumentStoreTest, GetDocumentId_expiredDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(0);
  DocumentProto foo_document = DocumentBuilder()
                                   .SetCreationTimestampMs(0)
                                   .SetTtlMs(1000)
                                   .SetKey("namespace", "uri")
                                   .SetSchema("email")
                                   .SetCreationTimestampMs(0)
                                   .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(foo_document)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  // Adjust the clock to make the document expired. GetDocumentId should still
  // return the original document id.
  fake_clock_.SetSystemTimeMilliseconds(2000);
  EXPECT_THAT(doc_store->GetDocumentId("namespace", "uri"),
              IsOkAndHolds(document_id));
}

TEST_P(DocumentStoreTest, GetDocumentId_deletedDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto foo_document = DocumentBuilder()
                                   .SetKey("namespace", "uri")
                                   .SetSchema("email")
                                   .SetCreationTimestampMs(0)
                                   .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(foo_document)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  // Delete the document. GetDocumentId should still return the original
  // document id.
  ICING_ASSERT_OK(doc_store->Delete(
      document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_store->GetDocumentId("namespace", "uri"),
              IsOkAndHolds(document_id));
}

TEST_P(DocumentStoreTest, GetDocumentIdByNamespaceIdFingerprint) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));

  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(test_document1_)));
  EXPECT_THAT(put_result.old_document_id, Eq(kInvalidDocumentId));
  EXPECT_FALSE(put_result.was_replacement);
  DocumentId document_id = put_result.new_document_id;

  ICING_ASSERT_OK_AND_ASSIGN(
      NamespaceId namespace_id,
      doc_store->GetNamespaceId(test_document1_.namespace_()));
  NamespaceIdFingerprint nsid_uri_fingerprint(
      namespace_id, /*target_str=*/test_document1_.uri());
  EXPECT_THAT(doc_store->GetDocumentId(nsid_uri_fingerprint),
              IsOkAndHolds(document_id));

  NamespaceIdFingerprint non_existing_nsid_uri_fingerprint(
      namespace_id + 1, /*target_str=*/test_document1_.uri());
  EXPECT_THAT(doc_store->GetDocumentId(non_existing_nsid_uri_fingerprint),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, PutDocumentWithNoScorablePropertiesInSchema) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("message").AddProperty(
              PropertyConfigBuilder()
                  .SetName("subject")
                  .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                  .SetCardinality(CARDINALITY_OPTIONAL)))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document = DocumentBuilder()
                               .SetKey("foo", "1")
                               .SetSchema("message")
                               .AddStringProperty("subject", "subject foo")
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  DocumentId document_id = put_result.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentAssociatedScoreData score_data,
      doc_store->GetDocumentAssociatedScoreData(document_id));
  EXPECT_EQ(score_data.scorable_property_cache_index(), -1);
  EXPECT_EQ(doc_store->GetScorablePropertySet(
                document_id, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);
}

TEST_P(DocumentStoreTest, PutDocumentWithNoScorableProperties) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document = DocumentBuilder()
                               .SetKey("icing", "email/1")
                               .SetSchema("email")
                               .AddStringProperty("subject", "subject foo")
                               .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document)));
  DocumentId document_id = put_result.new_document_id;
  std::unique_ptr<ScorablePropertySet> scorable_property_set =
      doc_store->GetScorablePropertySet(
          document_id, fake_clock_.GetSystemTimeMilliseconds());
  // scorable property data for the document exists but is empty.
  EXPECT_THAT(scorable_property_set->GetScorablePropertyProto("score"),
              Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({}))));
}

TEST_P(DocumentStoreTest, PutDocumentWithScorablePropertyThenRead) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  SchemaProto schema =
      SchemaBuilder()
          .AddType(
              SchemaTypeConfigBuilder()
                  .SetType("email")
                  .AddProperty(
                      PropertyConfigBuilder()
                          .SetName("subject")
                          .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                          .SetCardinality(CARDINALITY_OPTIONAL))
                  .AddProperty(
                      PropertyConfigBuilder()
                          .SetName("importance")
                          .SetDataType(PropertyConfigProto::DataType::BOOLEAN)
                          .SetScorableType(SCORABLE_TYPE_ENABLED)
                          .SetCardinality(CARDINALITY_OPTIONAL))
                  .AddProperty(
                      PropertyConfigBuilder()
                          .SetName("scoreDouble")
                          .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                          .SetScorableType(SCORABLE_TYPE_ENABLED)
                          .SetCardinality(CARDINALITY_REPEATED))
                  .AddProperty(PropertyConfigBuilder()
                                   .SetName("scoreInt64")
                                   .SetScorableType(SCORABLE_TYPE_ENABLED)
                                   .SetDataTypeInt64(NUMERIC_MATCH_RANGE)
                                   .SetCardinality(CARDINALITY_REPEATED)))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 = DocumentBuilder()
                                .SetKey("foo", "1")
                                .SetSchema("email")
                                .AddStringProperty("subject", "subject foo")
                                .AddBooleanProperty("importance", true)
                                .AddInt64Property("scoreInt64", 1)
                                .AddDoubleProperty("scoreDouble", 1.5, 2.5)
                                .SetCreationTimestampMs(0)
                                .Build();
  DocumentProto document2 = DocumentBuilder()
                                .SetKey("bar", "2")
                                .SetSchema("email")
                                .AddStringProperty("subject", "subject bar")
                                .AddBooleanProperty("importance", false)
                                .AddInt64Property("scoreInt64", 5)
                                .SetCreationTimestampMs(0)
                                .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));
  DocumentId document_id1 = put_result1.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(document2)));
  DocumentId document_id2 = put_result2.new_document_id;

  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc1 =
      doc_store->GetScorablePropertySet(
          document_id1, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc1->GetScorablePropertyProto("importance"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromBoolean(true))));
  EXPECT_THAT(
      scorable_property_set_doc1->GetScorablePropertyProto("scoreInt64"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromInt64({1}))));
  EXPECT_THAT(
      scorable_property_set_doc1->GetScorablePropertyProto("scoreDouble"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({1.5, 2.5}))));

  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
      doc_store->GetScorablePropertySet(
          document_id2, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("importance"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromBoolean(false))));
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("scoreInt64"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromInt64({5}))));
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("scoreDouble"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({}))));

  // document3 is a copy of document1 with scorable property scoreDouble
  // updated.
  DocumentProto document3 = DocumentBuilder()
                                .SetKey("foo", "1")
                                .SetSchema("email")
                                .AddStringProperty("subject", "subject foo")
                                .AddBooleanProperty("importance", true)
                                .AddInt64Property("scoreInt64", 1)
                                .AddDoubleProperty("scoreDouble", 0.5, 0.8)
                                .SetCreationTimestampMs(0)
                                .Build();
  // Add document3 to the document store, it will result in document1 being
  // deleted.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result3,
      doc_store->Put(document_util::CreateDocumentWrapper(document3)));
  DocumentId document_id3 = put_result3.new_document_id;
  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc3 =
      doc_store->GetScorablePropertySet(
          document_id3, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc3->GetScorablePropertyProto("importance"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromBoolean(true))));

  EXPECT_THAT(
      scorable_property_set_doc3->GetScorablePropertyProto("scoreInt64"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromInt64({1}))));
  EXPECT_THAT(
      scorable_property_set_doc3->GetScorablePropertyProto("scoreDouble"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({0.5, 0.8}))));

  // document4 is a copy of document3 with scorable property scoreInt64
  // removed.
  DocumentProto document4 = DocumentBuilder()
                                .SetKey("foo", "1")
                                .SetSchema("email")
                                .AddStringProperty("subject", "subject foo")
                                .AddBooleanProperty("importance", true)
                                .AddDoubleProperty("scoreDouble", 0.5, 0.8)
                                .SetCreationTimestampMs(0)
                                .Build();
  // Add document4 to the document store, it will result in document3 being
  // deleted.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result4,
      doc_store->Put(document_util::CreateDocumentWrapper(document4)));
  DocumentId document_id4 = put_result4.new_document_id;
  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc4 =
      doc_store->GetScorablePropertySet(
          document_id4, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc4->GetScorablePropertyProto("importance"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromBoolean(true))));
  EXPECT_THAT(
      scorable_property_set_doc4->GetScorablePropertyProto("scoreInt64"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromInt64({}))));
  EXPECT_THAT(
      scorable_property_set_doc4->GetScorablePropertyProto("scoreDouble"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({0.5, 0.8}))));
}

TEST_P(DocumentStoreTest, ReadScorablePropertyAfterOptimization) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  SchemaProto schema =
      SchemaBuilder()
          .AddType(
              SchemaTypeConfigBuilder()
                  .SetType("email")
                  .AddProperty(
                      PropertyConfigBuilder()
                          .SetName("subject")
                          .SetDataTypeString(TERM_MATCH_EXACT, TOKENIZER_PLAIN)
                          .SetCardinality(CARDINALITY_OPTIONAL))
                  .AddProperty(
                      PropertyConfigBuilder()
                          .SetName("importance")
                          .SetDataType(PropertyConfigProto::DataType::BOOLEAN)
                          .SetScorableType(SCORABLE_TYPE_ENABLED)
                          .SetCardinality(CARDINALITY_OPTIONAL))
                  .AddProperty(
                      PropertyConfigBuilder()
                          .SetName("scoreDouble")
                          .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                          .SetScorableType(SCORABLE_TYPE_ENABLED)
                          .SetCardinality(CARDINALITY_REPEATED))
                  .AddProperty(PropertyConfigBuilder()
                                   .SetName("scoreInt64")
                                   .SetScorableType(SCORABLE_TYPE_ENABLED)
                                   .SetDataTypeInt64(NUMERIC_MATCH_RANGE)
                                   .SetCardinality(CARDINALITY_REPEATED)))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document1 = DocumentBuilder()
                                .SetKey("foo", "1")
                                .SetSchema("email")
                                .AddStringProperty("subject", "subject foo")
                                .AddBooleanProperty("importance", true)
                                .AddInt64Property("scoreInt64", 1)
                                .AddDoubleProperty("scoreDouble", 1.5, 2.5)
                                .SetCreationTimestampMs(0)
                                .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));
  DocumentId document_id1 = put_result1.new_document_id;

  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc1 =
      doc_store->GetScorablePropertySet(
          document_id1, fake_clock_.GetSystemTimeMilliseconds());

  EXPECT_THAT(
      scorable_property_set_doc1->GetScorablePropertyProto("importance"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromBoolean(true))));
  EXPECT_THAT(
      scorable_property_set_doc1->GetScorablePropertyProto("scoreInt64"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromInt64({1}))));
  EXPECT_THAT(
      scorable_property_set_doc1->GetScorablePropertyProto("scoreDouble"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({1.5, 2.5}))));

  // document2 is a copy of document1 with scorable property scoreDouble
  // updated.
  DocumentProto document2 = DocumentBuilder()
                                .SetKey("foo", "1")
                                .SetSchema("email")
                                .AddStringProperty("subject", "subject foo")
                                .AddBooleanProperty("importance", true)
                                .AddInt64Property("scoreInt64", 1)
                                .AddDoubleProperty("scoreDouble", 0.5, 0.8)
                                .SetCreationTimestampMs(0)
                                .Build();

  // Add document2 to the document store, it will result in document1 being
  // deleted.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(document2)));
  DocumentId document_id2 = put_result2.new_document_id;
  std::unique_ptr<ScorablePropertySet> scorable_property_set_doc2 =
      doc_store->GetScorablePropertySet(
          document_id2, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("importance"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromBoolean(true))));
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("scoreInt64"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromInt64({1}))));
  EXPECT_THAT(
      scorable_property_set_doc2->GetScorablePropertyProto("scoreDouble"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({0.5, 0.8}))));

  // Optimize the document store.
  std::string optimized_dir = document_store_dir_ + "_optimize";
  ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
  ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::OptimizeResult optimize_result,
      doc_store->OptimizeInto(
          optimized_dir, lang_segmenter_.get(),
          /*expired_blob_handles=*/std::unordered_set<std::string>()));

  // Verify that the scorable property set is still correct after optimization.
  ICING_ASSERT_OK_AND_ASSIGN(DocumentId doc_id_post_optimization,
                             doc_store->GetDocumentId("foo", "1"));
  std::unique_ptr<ScorablePropertySet> scorable_property_set_post_optimization =
      doc_store->GetScorablePropertySet(
          doc_id_post_optimization, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set_post_optimization->GetScorablePropertyProto(
          "importance"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromBoolean(true))));
  EXPECT_THAT(scorable_property_set_post_optimization->GetScorablePropertyProto(
                  "scoreInt64"),
              Pointee(EqualsProto(BuildScorablePropertyProtoFromInt64({1}))));
  EXPECT_THAT(
      scorable_property_set_post_optimization->GetScorablePropertyProto(
          "scoreDouble"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({0.5, 0.8}))));
}

TEST_P(DocumentStoreTest,
       RegenerateScorablePropertyCacheFlipPropertyToScorableEnabled) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("Person").AddProperty(
              PropertyConfigBuilder()
                  .SetName("income")
                  .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                  .SetCardinality(CARDINALITY_REPEATED)))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document0 = DocumentBuilder()
                                .SetKey("icing", "person0")
                                .SetSchema("Person")
                                .SetScore(10)
                                .SetCreationTimestampMs(1)
                                .AddDoubleProperty("income", 10000, 20000)
                                .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document0)));
  DocumentId document_id = put_result.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentAssociatedScoreData score_data,
      doc_store->GetDocumentAssociatedScoreData(document_id));
  EXPECT_EQ(score_data.scorable_property_cache_index(), -1);
  EXPECT_EQ(doc_store->GetScorablePropertySet(
                document_id, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);

  // Update the schema to make "income" property scorable.
  schema = SchemaBuilder()
               .AddType(SchemaTypeConfigBuilder().SetType("Person").AddProperty(
                   PropertyConfigBuilder()
                       .SetName("income")
                       .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                       .SetScorableType(SCORABLE_TYPE_ENABLED)
                       .SetCardinality(CARDINALITY_REPEATED)))
               .Build();
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));
  ICING_EXPECT_OK(doc_store->UpdateSchemaStore(schema_store.get()));
  ICING_ASSERT_OK_AND_ASSIGN(const SchemaTypeId schema_type_id,
                             schema_store->GetSchemaTypeId("Person"));
  ICING_EXPECT_OK(doc_store->RegenerateScorablePropertyCache({schema_type_id}));

  ICING_ASSERT_OK_AND_ASSIGN(
      score_data, doc_store->GetDocumentAssociatedScoreData(document_id));
  EXPECT_NE(score_data.scorable_property_cache_index(), -1);
  std::unique_ptr<ScorablePropertySet> scorable_property_set =
      doc_store->GetScorablePropertySet(
          document_id, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(scorable_property_set->GetScorablePropertyProto("income"),
              Pointee(EqualsProto(
                  BuildScorablePropertyProtoFromDouble({10000, 20000}))));
}

TEST_P(DocumentStoreTest,
       RegenerateScorablePropertyCacheFlipPropertyToScorableDisabled) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("Person").AddProperty(
              PropertyConfigBuilder()
                  .SetName("income")
                  .SetScorableType(SCORABLE_TYPE_ENABLED)
                  .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                  .SetCardinality(CARDINALITY_REPEATED)))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document0 = DocumentBuilder()
                                .SetKey("icing", "person0")
                                .SetSchema("Person")
                                .SetScore(10)
                                .SetCreationTimestampMs(1)
                                .AddDoubleProperty("income", 10000, 20000)
                                .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document0)));
  DocumentId document_id = put_result.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentAssociatedScoreData score_data,
      doc_store->GetDocumentAssociatedScoreData(document_id));
  EXPECT_NE(score_data.scorable_property_cache_index(), -1);
  std::unique_ptr<ScorablePropertySet> scorable_property_set =
      doc_store->GetScorablePropertySet(
          document_id, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(scorable_property_set->GetScorablePropertyProto("income"),
              Pointee(EqualsProto(
                  BuildScorablePropertyProtoFromDouble({10000, 20000}))));

  // Update the schema to make "income" property non-scorable.
  schema = SchemaBuilder()
               .AddType(SchemaTypeConfigBuilder().SetType("Person").AddProperty(
                   PropertyConfigBuilder()
                       .SetName("income")
                       .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                       .SetCardinality(CARDINALITY_REPEATED)))
               .Build();
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));
  ICING_EXPECT_OK(doc_store->UpdateSchemaStore(schema_store.get()));
  ICING_ASSERT_OK_AND_ASSIGN(const SchemaTypeId schema_type_id,
                             schema_store->GetSchemaTypeId("Person"));
  ICING_EXPECT_OK(doc_store->RegenerateScorablePropertyCache({schema_type_id}));
  EXPECT_EQ(doc_store->GetScorablePropertySet(
                document_id, fake_clock_.GetSystemTimeMilliseconds()),
            nullptr);
  ICING_ASSERT_OK_AND_ASSIGN(
      score_data, doc_store->GetDocumentAssociatedScoreData(document_id));
  EXPECT_EQ(score_data.scorable_property_cache_index(), -1);
}

TEST_P(DocumentStoreTest,
       RegenerateScorablePropertyCacheWithSchemaTypeIdChange) {
  const std::string schema_store_dir = test_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());

  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("Person").AddProperty(
              PropertyConfigBuilder()
                  .SetName("income")
                  .SetScorableType(SCORABLE_TYPE_ENABLED)
                  .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                  .SetCardinality(CARDINALITY_REPEATED)))
          .AddType(SchemaTypeConfigBuilder().SetType("Message").AddProperty(
              PropertyConfigBuilder()
                  .SetName("score")
                  .SetScorableType(SCORABLE_TYPE_ENABLED)
                  .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                  .SetCardinality(CARDINALITY_REPEATED)))
          .Build();

  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  DocumentProto document0 = DocumentBuilder()
                                .SetKey("icing", "person0")
                                .SetSchema("Person")
                                .SetScore(10)
                                .SetCreationTimestampMs(1)
                                .AddDoubleProperty("income", 10000, 20000)
                                .Build();
  DocumentProto document1 = DocumentBuilder()
                                .SetKey("icing", "message0")
                                .SetSchema("Message")
                                .SetScore(10)
                                .SetCreationTimestampMs(1)
                                .AddDoubleProperty("score", 10, 20)
                                .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document0)));
  DocumentId document_id0 = put_result.new_document_id;
  ICING_ASSERT_OK_AND_ASSIGN(
      put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(document1)));
  DocumentId document_id1 = put_result.new_document_id;

  // Update the schema by rearranging the schema types. Since SchemaTypeId is
  // assigned based on order, this should change the SchemaTypeIds.
  schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("Message").AddProperty(
              PropertyConfigBuilder()
                  .SetName("score")
                  .SetScorableType(SCORABLE_TYPE_ENABLED)
                  .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                  .SetCardinality(CARDINALITY_REPEATED)))
          .AddType(SchemaTypeConfigBuilder().SetType("Person").AddProperty(
              PropertyConfigBuilder()
                  .SetName("income")
                  .SetScorableType(SCORABLE_TYPE_ENABLED)
                  .SetDataType(PropertyConfigProto::DataType::DOUBLE)
                  .SetCardinality(CARDINALITY_REPEATED)))
          .Build();

  ICING_EXPECT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));
  ICING_EXPECT_OK(doc_store->UpdateSchemaStore(schema_store.get()));
  ICING_ASSERT_OK_AND_ASSIGN(const SchemaTypeId person_schema_type_id,
                             schema_store->GetSchemaTypeId("Person"));
  ICING_ASSERT_OK_AND_ASSIGN(const SchemaTypeId message_schema_type_id,
                             schema_store->GetSchemaTypeId("Message"));
  ICING_EXPECT_OK(doc_store->RegenerateScorablePropertyCache(
      {person_schema_type_id, message_schema_type_id}));

  std::unique_ptr<ScorablePropertySet> scorable_property_set0 =
      doc_store->GetScorablePropertySet(
          document_id0, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(scorable_property_set0->GetScorablePropertyProto("income"),
              Pointee(EqualsProto(
                  BuildScorablePropertyProtoFromDouble({10000, 20000}))));
  std::unique_ptr<ScorablePropertySet> scorable_property_set1 =
      doc_store->GetScorablePropertySet(
          document_id1, fake_clock_.GetSystemTimeMilliseconds());
  EXPECT_THAT(
      scorable_property_set1->GetScorablePropertyProto("score"),
      Pointee(EqualsProto(BuildScorablePropertyProtoFromDouble({10, 20}))));
}

DocumentProto CreateEmailDocument(std::string name_space, std::string uri) {
  return DocumentBuilder()
      .SetKey(std::move(name_space), std::move(uri))
      .SetSchema("email")
      .SetCreationTimestampMs(0)
      .Build();
}

TEST_P(DocumentStoreTest, PutShouldNotWriteToDocumentLogIfNamespaceMapperFull) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  const std::string document_log_file = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());

  // ~1KB namespaces fill the namespace mapper after ~100 puts.
  const std::string long_suffix(1000, 'a');
  int num_successful_puts = 0;
  int64_t document_log_size_before_put = 0;
  libtextclassifier3::Status put_status;
  for (int i = 0; i < 10000 && put_status.ok(); ++i) {
    DocumentProto document = CreateEmailDocument(
        absl_ports::StrCat(std::to_string(i), long_suffix), "uri");
    document_log_size_before_put =
        filesystem_.GetFileSize(document_log_file.c_str());
    put_status =
        doc_store->Put(document_util::CreateDocumentWrapper(document)).status();
    if (put_status.ok()) {
      ++num_successful_puts;
    }
  }
  ASSERT_THAT(put_status,
              StatusIs(libtextclassifier3::StatusCode::RESOURCE_EXHAUSTED,
                       HasSubstr("namespace mapper")));
  ASSERT_THAT(num_successful_puts, Gt(0));
  // The namespace mapper, not the corpus mapper, is full.
  DocumentStorageInfoProto storage_info = doc_store->GetStorageInfo();
  ASSERT_THAT(storage_info.num_namespaces(), Eq(num_successful_puts));

  // The failed put should not have written the document to the log.
  EXPECT_THAT(filesystem_.GetFileSize(document_log_file.c_str()),
              Eq(document_log_size_before_put));

  // Existing namespaces still work when the namespace mapper is full.
  ICING_EXPECT_OK(doc_store->Put(document_util::CreateDocumentWrapper(
      CreateEmailDocument(absl_ports::StrCat("0", long_suffix), "uri2"))));
}

TEST_P(DocumentStoreTest, PutShouldNotWriteToDocumentLogIfCorpusMapperFull) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  const std::string document_log_file = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());

  // Corpus keys are longer than these short namespaces, so the corpus mapper
  // fills up first.
  int num_successful_puts = 0;
  int64_t document_log_size_before_put = 0;
  libtextclassifier3::Status put_status;
  for (int i = 0; i < 100000 && put_status.ok(); ++i) {
    DocumentProto document = CreateEmailDocument(std::to_string(i), "uri");
    document_log_size_before_put =
        filesystem_.GetFileSize(document_log_file.c_str());
    put_status =
        doc_store->Put(document_util::CreateDocumentWrapper(document)).status();
    if (put_status.ok()) {
      ++num_successful_puts;
    }
  }
  ASSERT_THAT(put_status,
              StatusIs(libtextclassifier3::StatusCode::RESOURCE_EXHAUSTED,
                       HasSubstr("corpus mapper")));
  ASSERT_THAT(num_successful_puts, Gt(0));

  // The failed put added its namespace before the corpus mapper failed.
  DocumentStorageInfoProto storage_info = doc_store->GetStorageInfo();
  ASSERT_THAT(storage_info.num_namespaces(), Eq(num_successful_puts + 1));

  // The failed put should not have written the document to the log.
  EXPECT_THAT(filesystem_.GetFileSize(document_log_file.c_str()),
              Eq(document_log_size_before_put));

  // The unused namespace isn't returned.
  std::vector<std::string> all_namespaces = doc_store->GetAllNamespaces();
  EXPECT_THAT(all_namespaces,
              Not(Contains(std::to_string(num_successful_puts))));
  EXPECT_THAT(all_namespaces, SizeIs(num_successful_puts));
}

TEST_P(DocumentStoreTest,
       RegenerateDerivedFilesSucceedsAfterNamespaceMapperFull) {
  const std::string long_suffix(1000, 'a');
  std::vector<DocumentProto> successful_documents;
  std::vector<DocumentProto> failed_documents;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    // Fill the namespace mapper, then attempt a few more puts that should fail.
    for (int i = 0; i < 10000 && failed_documents.size() < 3; ++i) {
      DocumentProto document = CreateEmailDocument(
          absl_ports::StrCat(std::to_string(i), long_suffix), "uri");
      libtextclassifier3::Status put_status =
          doc_store->Put(document_util::CreateDocumentWrapper(document))
              .status();
      if (put_status.ok()) {
        successful_documents.push_back(std::move(document));
      } else {
        ASSERT_THAT(put_status,
                    StatusIs(libtextclassifier3::StatusCode::RESOURCE_EXHAUSTED,
                             HasSubstr("namespace mapper")));
        failed_documents.push_back(std::move(document));
      }
    }
    ASSERT_THAT(successful_documents, Not(IsEmpty()));
    ASSERT_THAT(failed_documents, SizeIs(3));
  }

  // Force derived files to be regenerated from the document log.
  CorruptDocStoreHeaderChecksumFile();

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  EXPECT_TRUE(create_result.derived_files_regenerated);
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  for (const DocumentProto& document : successful_documents) {
    EXPECT_THAT(doc_store->Get(document.namespace_(), document.uri()),
                IsOkAndHolds(EqualsProto(document)));
  }
  for (const DocumentProto& document : failed_documents) {
    EXPECT_THAT(doc_store->Get(document.namespace_(), document.uri()),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  }
}

TEST_P(DocumentStoreTest, RecoveryWithZeroFilledMagicReturnsInternalError) {
  DocumentProto doc1 =
      DocumentBuilder().SetKey("namespace", "uri1").SetSchema("email").Build();
  DocumentProto doc2 =
      DocumentBuilder().SetKey("namespace", "uri2").SetSchema("email").Build();

  std::string document_log_path = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());
  int64_t doc2_offset = -1;

  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK(doc_store->Put(document_util::CreateDocumentWrapper(doc1)));
    doc2_offset = filesystem_.GetFileSize(document_log_path.c_str());
    ICING_ASSERT_OK(doc_store->Put(document_util::CreateDocumentWrapper(doc2)));
  }

  // Zero-fill the 4-byte metadata of doc2.
  ScopedFd sfd(filesystem_.OpenForWrite(document_log_path.c_str()));
  ASSERT_TRUE(sfd.is_valid());
  uint32_t zero_metadata = 0;
  filesystem_.PWrite(sfd.get(), doc2_offset, &zero_metadata,
                     sizeof(zero_metadata));
  sfd.reset();

  // Corrupt header checksum to trigger RegenerateDerivedFiles recovery.
  CorruptDocStoreHeaderChecksumFile();

  // With flag disabled: should fail with INTERNAL error.
  feature_flags_ = std::make_unique<FeatureFlags>(
      FeatureFlagsBuilder(GetTestFeatureFlags())
          .set_enable_handle_zero_filled_magic_recovery(false)
          .Build());
  EXPECT_THAT(CreateDocumentStore(&filesystem_, document_store_dir_,
                                  &fake_clock_, schema_store_.get()),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL));
}

TEST_P(DocumentStoreTest, RecoveryWithZeroFilledMagicTruncatesWhenEnabled) {
  DocumentProto doc1 =
      DocumentBuilder().SetKey("namespace", "uri1").SetSchema("email").Build();
  DocumentProto doc2 =
      DocumentBuilder().SetKey("namespace", "uri2").SetSchema("email").Build();

  std::string document_log_path = absl_ports::StrCat(
      document_store_dir_, "/", DocumentLogCreator::GetDocumentLogFilename());
  int64_t doc2_offset = -1;

  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK(doc_store->Put(document_util::CreateDocumentWrapper(doc1)));
    doc2_offset = filesystem_.GetFileSize(document_log_path.c_str());
    ICING_ASSERT_OK(doc_store->Put(document_util::CreateDocumentWrapper(doc2)));
  }

  // Zero-fill the 4-byte metadata of doc2.
  ScopedFd sfd(filesystem_.OpenForWrite(document_log_path.c_str()));
  ASSERT_TRUE(sfd.is_valid());
  uint32_t zero_metadata = 0;
  filesystem_.PWrite(sfd.get(), doc2_offset, &zero_metadata,
                     sizeof(zero_metadata));
  sfd.reset();

  // Corrupt header checksum to trigger RegenerateDerivedFiles recovery.
  CorruptDocStoreHeaderChecksumFile();

  // With flag enabled: should recover with PARTIAL data loss and truncate log.
  feature_flags_ = std::make_unique<FeatureFlags>(
      FeatureFlagsBuilder(GetTestFeatureFlags())
          .set_enable_handle_zero_filled_magic_recovery(true)
          .Build());
  InitializeStatsProto initialize_stats;
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          feature_flags_.get(),
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel, &initialize_stats));

  EXPECT_THAT(create_result.data_loss, Eq(DataLoss::PARTIAL));
  EXPECT_TRUE(create_result.derived_files_regenerated);
  EXPECT_THAT(initialize_stats.document_store_data_status(),
              Eq(InitializeStatsProto::PARTIAL_LOSS));

  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // doc1 is preserved.
  EXPECT_THAT(doc_store->Get(doc1.namespace_(), doc1.uri()),
              IsOkAndHolds(EqualsProto(doc1)));
  // doc2 was truncated away.
  EXPECT_THAT(doc_store->Get(doc2.namespace_(), doc2.uri()),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

  // File was truncated to doc2_offset.
  EXPECT_THAT(filesystem_.GetFileSize(document_log_path.c_str()),
              Eq(doc2_offset));

  // New Put operations work normally.
  DocumentProto doc3 =
      DocumentBuilder().SetKey("namespace", "uri3").SetSchema("email").Build();
  ICING_EXPECT_OK(doc_store->Put(document_util::CreateDocumentWrapper(doc3)));
  EXPECT_THAT(doc_store->Get(doc3.namespace_(), doc3.uri()),
              IsOkAndHolds(EqualsProto(doc3)));

  // Re-initialization after clean shutdown should succeed with NONE data loss.
  doc_store.reset();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult reinit_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    EXPECT_THAT(reinit_result.data_loss, Eq(DataLoss::NONE));
    EXPECT_FALSE(reinit_result.derived_files_regenerated);
    std::unique_ptr<DocumentStore> reinit_doc_store =
        std::move(reinit_result.document_store);
    EXPECT_THAT(reinit_doc_store->Get(doc1.namespace_(), doc1.uri()),
                IsOkAndHolds(EqualsProto(doc1)));
  }
}

TEST_P(DocumentStoreTest, GetUri_putUpdateAndDelete) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->GetUri(kInvalidDocumentId),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));
  EXPECT_THAT(doc_store->GetUri(-1),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));
  // kMaxDocumentId is a valid id that was never put, so the mapper returns
  // NOT_FOUND (annotated by GetUri).
  EXPECT_THAT(
      doc_store->GetUri(kMaxDocumentId),
      StatusIs(libtextclassifier3::StatusCode::NOT_FOUND,
               HasSubstr("Failed to get URI for document id: " +
                         std::to_string(kMaxDocumentId))));
  EXPECT_THAT(doc_store->GetUri(0),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND,
                       HasSubstr("Failed to get URI for document id: 0")));

  DocumentProto doc1 = CreateEmailDocument("namespace", "uri1");
  DocumentProto doc2 = CreateEmailDocument("namespace", "uri2");
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(doc1)));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(doc2)));

  EXPECT_THAT(doc_store->GetUri(put_result1.new_document_id),
              IsOkAndHolds("uri1"));
  EXPECT_THAT(doc_store->GetUri(put_result2.new_document_id),
              IsOkAndHolds("uri2"));

  // Replace doc1 with a new version; old_document_id should return NOT_FOUND
  // and new_document_id should return "uri1".
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult replace_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(doc1)));
  EXPECT_TRUE(replace_result1.was_replacement);
  EXPECT_THAT(doc_store->GetUri(put_result1.new_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->GetUri(replace_result1.new_document_id),
              IsOkAndHolds("uri1"));

  // Delete doc2; its DocumentId should now return NOT_FOUND.
  ICING_ASSERT_OK(doc_store->Delete(
      put_result2.new_document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_store->GetUri(put_result2.new_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
}

TEST_P(DocumentStoreTest, GetUri_expiredDocument) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  fake_clock_.SetSystemTimeMilliseconds(0);
  DocumentProto foo_document = DocumentBuilder()
                                   .SetKey("namespace", "uri")
                                   .SetSchema("email")
                                   .SetCreationTimestampMs(0)
                                   .SetTtlMs(1000)
                                   .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(foo_document)));
  DocumentId document_id = put_result.new_document_id;

  // Advance clock past expiration; GetUri should still return the URI because
  // it only checks whether the document is deleted, not expired.
  fake_clock_.SetSystemTimeMilliseconds(2000);
  EXPECT_THAT(doc_store->GetUri(document_id), IsOkAndHolds("uri"));
}

TEST_P(DocumentStoreTest, GetUri_returnedUriOutlivesMutationsAndDestruction) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result1,
      doc_store->Put(document_util::CreateDocumentWrapper(
          CreateEmailDocument("namespace", "uri1"))));
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result2,
      doc_store->Put(document_util::CreateDocumentWrapper(
          CreateEmailDocument("namespace", "uri2"))));

  // Collect the URIs up front, before any further mutations.
  ICING_ASSERT_OK_AND_ASSIGN(std::string uri1,
                             doc_store->GetUri(put_result1.new_document_id));
  ICING_ASSERT_OK_AND_ASSIGN(std::string uri2,
                             doc_store->GetUri(put_result2.new_document_id));
  ASSERT_THAT(uri1, Eq("uri1"));
  ASSERT_THAT(uri2, Eq("uri2"));

  // Put many more documents, which may grow (and remap) the mapper's mmapped
  // storage. The previously returned URIs must be unaffected.
  for (int i = 0; i < 1000; ++i) {
    ICING_ASSERT_OK(doc_store->Put(document_util::CreateDocumentWrapper(
        CreateEmailDocument("namespace", "new_uri" + std::to_string(i)))));
  }
  EXPECT_THAT(uri1, Eq("uri1"));
  EXPECT_THAT(uri2, Eq("uri2"));

  // Replace doc1 and delete doc2, which remove their entries from the mapper.
  // The previously returned URIs must be unaffected.
  ICING_ASSERT_OK(doc_store->Put(document_util::CreateDocumentWrapper(
      CreateEmailDocument("namespace", "uri1"))));
  ICING_ASSERT_OK(doc_store->Delete(
      put_result2.new_document_id,
      /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
  EXPECT_THAT(doc_store->GetUri(put_result1.new_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(doc_store->GetUri(put_result2.new_document_id),
              StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
  EXPECT_THAT(uri1, Eq("uri1"));
  EXPECT_THAT(uri2, Eq("uri2"));

  // Destroy the DocumentStore, which unmaps the mapper's storage. The
  // previously returned URIs must still be unaffected.
  doc_store.reset();
  EXPECT_THAT(uri1, Eq("uri1"));
  EXPECT_THAT(uri2, Eq("uri2"));
}

TEST_P(DocumentStoreTest, GetUri_persistenceAndRegeneration) {
  DocumentId doc1_id;
  DocumentId doc2_id;
  DocumentId doc3_id;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put1,
        doc_store->Put(document_util::CreateDocumentWrapper(
            CreateEmailDocument("namespace", "uri1"))));
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put2,
        doc_store->Put(document_util::CreateDocumentWrapper(
            CreateEmailDocument("namespace", "uri2"))));
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put3,
        doc_store->Put(document_util::CreateDocumentWrapper(
            CreateEmailDocument("namespace", "uri3"))));
    doc1_id = put1.new_document_id;
    doc2_id = put2.new_document_id;
    doc3_id = put3.new_document_id;

    ICING_ASSERT_OK(doc_store->Delete(
        doc2_id, /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));
    ICING_ASSERT_OK(doc_store->PersistToDisk(PersistType::FULL));
  }

  // Re-initialize from persisted files without regenerating derived files.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    EXPECT_FALSE(create_result.derived_files_regenerated);
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    EXPECT_THAT(doc_store->GetUri(doc1_id), IsOkAndHolds("uri1"));
    EXPECT_THAT(doc_store->GetUri(doc2_id),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    EXPECT_THAT(doc_store->GetUri(doc3_id), IsOkAndHolds("uri3"));
  }

  // Corrupt header checksum to force RegenerateDerivedFiles on startup, then
  // verify GetUri still reflects alive and deleted documents.
  CorruptDocStoreHeaderChecksumFile();
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    EXPECT_TRUE(create_result.derived_files_regenerated);
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    EXPECT_THAT(doc_store->GetUri(doc1_id), IsOkAndHolds("uri1"));
    EXPECT_THAT(doc_store->GetUri(doc2_id),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    EXPECT_THAT(doc_store->GetUri(doc3_id), IsOkAndHolds("uri3"));
  }
}

TEST_P(DocumentStoreTest, GetUri_optimize) {
  std::string optimized_dir = document_store_dir_ + "_optimize";
  DocumentId optimized_doc1_id;
  DocumentId optimized_doc3_id;
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put1,
        doc_store->Put(document_util::CreateDocumentWrapper(
            CreateEmailDocument("namespace", "uri1"))));
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put2,
        doc_store->Put(document_util::CreateDocumentWrapper(
            CreateEmailDocument("namespace", "uri2"))));
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put3,
        doc_store->Put(document_util::CreateDocumentWrapper(
            CreateEmailDocument("namespace", "uri3"))));
    DocumentId doc1_id = put1.new_document_id;
    DocumentId doc2_id = put2.new_document_id;
    DocumentId doc3_id = put3.new_document_id;

    ICING_ASSERT_OK(doc_store->Delete(
        doc2_id, /*current_time_ms=*/fake_clock_.GetSystemTimeMilliseconds()));

    // Optimize into a new directory. The deleted doc2 is dropped, so
    // DocumentIds are compacted: doc1 -> 0, doc3 -> 1.
    ASSERT_TRUE(filesystem_.DeleteDirectoryRecursively(optimized_dir.c_str()));
    ASSERT_TRUE(filesystem_.CreateDirectoryRecursively(optimized_dir.c_str()));
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::OptimizeResult optimize_result,
        doc_store->OptimizeInto(
            optimized_dir, lang_segmenter_.get(),
            /*expired_blob_handles=*/std::unordered_set<std::string>()));
    ASSERT_THAT(optimize_result.document_id_old_to_new,
                ElementsAre(0, kInvalidDocumentId, 1));
    optimized_doc1_id = optimize_result.document_id_old_to_new[doc1_id];
    optimized_doc3_id = optimize_result.document_id_old_to_new[doc3_id];

    // OptimizeInto must not modify the original store's mapper.
    EXPECT_THAT(doc_store->GetUri(doc1_id), IsOkAndHolds("uri1"));
    EXPECT_THAT(doc_store->GetUri(doc2_id),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));
    EXPECT_THAT(doc_store->GetUri(doc3_id), IsOkAndHolds("uri3"));
  }

  // Open the optimized store and verify GetUri resolves the compacted
  // DocumentIds to the original URIs.
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, optimized_dir, &fake_clock_,
                            schema_store_.get()));
    EXPECT_FALSE(create_result.derived_files_regenerated);
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);

    EXPECT_THAT(doc_store->GetUri(optimized_doc1_id), IsOkAndHolds("uri1"));
    EXPECT_THAT(doc_store->GetUri(optimized_doc3_id), IsOkAndHolds("uri3"));
    // DocumentId 2 no longer exists after compaction.
    EXPECT_THAT(doc_store->GetUri(2),
                StatusIs(libtextclassifier3::StatusCode::NOT_FOUND));

    // New documents put into the optimized store get the next DocumentId and
    // are correctly mapped.
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::PutResult put4,
        doc_store->Put(document_util::CreateDocumentWrapper(
            CreateEmailDocument("namespace", "uri4"))));
    EXPECT_THAT(put4.new_document_id, Eq(2));
    EXPECT_THAT(doc_store->GetUri(put4.new_document_id), IsOkAndHolds("uri4"));
  }
}

TEST_P(DocumentStoreTest, GetUri_offlineObserversDisabled) {
  // Use a separate FeatureFlags instance rather than replacing feature_flags_,
  // since schema_store_ holds a pointer to the fixture's instance.
  FeatureFlags feature_flags = FeatureFlagsBuilder(*feature_flags_)
                                   .set_enable_offline_observers(false)
                                   .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          &feature_flags,
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::PutResult put_result,
      doc_store->Put(document_util::CreateDocumentWrapper(
          CreateEmailDocument("namespace", "uri"))));

  // Invalid ids are still rejected first.
  EXPECT_THAT(doc_store->GetUri(kInvalidDocumentId),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));
  // Valid ids, including ones that exist in the store, fail because the
  // document id to uri mapper is not enabled.
  EXPECT_THAT(doc_store->GetUri(put_result.new_document_id),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL,
                       HasSubstr("not enabled or initialized")));
  EXPECT_THAT(doc_store->GetUri(kMaxDocumentId),
              StatusIs(libtextclassifier3::StatusCode::INTERNAL,
                       HasSubstr("not enabled or initialized")));

  // The mapper should not have been created on disk.
  EXPECT_FALSE(filesystem_.DirectoryExists(
      absl_ports::StrCat(document_store_dir_, "/document_id_to_uri_mapper")
          .c_str()));
}

DocumentWrapper CreateDocumentWithLastUpdateTimestamp(
    std::string name_space, std::string uri, std::string schema,
    int64_t last_update_timestamp_ms) {
  return document_util::CreateDocumentWrapper(
      DocumentBuilder()
          .SetKey(std::move(name_space), std::move(uri))
          .SetSchema(std::move(schema))
          .SetCreationTimestampMs(last_update_timestamp_ms)
          .SetLastUpdateTimestampMs(last_update_timestamp_ms)
          .Build());
}

DocumentChange MakeDocumentChange(std::string name_space, std::string schema,
                                  std::string uri,
                                  int64_t operation_timestamp_ms) {
  return DocumentChange{.name_space = std::move(name_space),
                        .schema = std::move(schema),
                        .uri = std::move(uri),
                        .operation_timestamp_ms = operation_timestamp_ms};
}

TEST_P(DocumentStoreTest, GetAddedOrUpdatedDocuments_afterTimestamp) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // No documents.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      doc_store->GetAddedOrUpdatedDocuments(
          /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/10,
          /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_FALSE(result.has_more_changes());

  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns1", "uri1", "email", /*last_update_timestamp_ms=*/10)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns2", "uri2", "email", /*last_update_timestamp_ms=*/20)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns1", "uri3", "email", /*last_update_timestamp_ms=*/30)));

  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/10,
                  /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns1", "email", "uri1", 10),
                          MakeDocumentChange("ns2", "email", "uri2", 20),
                          MakeDocumentChange("ns1", "email", "uri3", 30)));
  EXPECT_FALSE(result.has_more_changes());

  // timestamp_ms is exclusive.
  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/10, /*schemas=*/{}, /*max_changes=*/10,
                  /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns2", "email", "uri2", 20),
                          MakeDocumentChange("ns1", "email", "uri3", 30)));
  EXPECT_FALSE(result.has_more_changes());

  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/25, /*schemas=*/{}, /*max_changes=*/10,
                  /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns1", "email", "uri3", 30)));

  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/30, /*schemas=*/{}, /*max_changes=*/10,
                  /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_FALSE(result.has_more_changes());
}

TEST_P(DocumentStoreTest,
       GetAddedOrUpdatedDocuments_updatedDocumentReturnedOnceWithLatestTime) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri1", "email", /*last_update_timestamp_ms=*/10)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri2", "email", /*last_update_timestamp_ms=*/20)));
  // Update uri1.
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri1", "email", /*last_update_timestamp_ms=*/30)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      doc_store->GetAddedOrUpdatedDocuments(
          /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/10,
          /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "uri2", 20),
                          MakeDocumentChange("ns", "email", "uri1", 30)));
}

TEST_P(DocumentStoreTest,
       GetAddedOrUpdatedDocuments_excludesDeletedAndExpiredDocuments) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "deleted", "email", /*last_update_timestamp_ms=*/10)));
  ICING_ASSERT_OK(doc_store->Put(
      document_util::CreateDocumentWrapper(DocumentBuilder()
                                               .SetKey("ns", "expired")
                                               .SetSchema("email")
                                               .SetCreationTimestampMs(20)
                                               .SetTtlMs(100)
                                               .SetLastUpdateTimestampMs(20)
                                               .Build())));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "alive", "email", /*last_update_timestamp_ms=*/30)));
  ICING_ASSERT_OK(doc_store->Delete("ns", "deleted",
                                    /*current_time_ms=*/50));

  // At time 50, "expired" hasn't expired yet.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      doc_store->GetAddedOrUpdatedDocuments(
          /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/10,
          /*current_time_ms=*/50));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "expired", 20),
                          MakeDocumentChange("ns", "email", "alive", 30)));

  // At time 1000, "expired" has expired.
  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/10,
                  /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "alive", 30)));
}

TEST_P(DocumentStoreTest, GetAddedOrUpdatedDocuments_schemaFilter) {
  SchemaProto schema =
      SchemaBuilder()
          .AddType(SchemaTypeConfigBuilder().SetType("email"))
          .AddType(SchemaTypeConfigBuilder().SetType("message"))
          .Build();
  std::string schema_store_dir = schema_store_dir_ + "_custom";
  filesystem_.DeleteDirectoryRecursively(schema_store_dir.c_str());
  filesystem_.CreateDirectoryRecursively(schema_store_dir.c_str());
  ICING_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<SchemaStore> schema_store,
      SchemaStore::Create(&filesystem_, schema_store_dir, &fake_clock_,
                          feature_flags_.get()));
  ICING_ASSERT_OK(schema_store->SetSchema(
      schema, /*ignore_errors_and_delete_documents=*/false));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "email1", "email", /*last_update_timestamp_ms=*/10)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "message1", "message", /*last_update_timestamp_ms=*/20)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "email2", "email", /*last_update_timestamp_ms=*/30)));

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      doc_store->GetAddedOrUpdatedDocuments(
          /*timestamp_ms=*/0, /*schemas=*/{"message"}, /*max_changes=*/10,
          /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "message", "message1", 20)));

  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/0, /*schemas=*/{"email", "nonexistent"},
                  /*max_changes=*/10, /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "email1", 10),
                          MakeDocumentChange("ns", "email", "email2", 30)));

  // A filter of only nonexistent schema types matches nothing.
  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/0, /*schemas=*/{"nonexistent"},
                  /*max_changes=*/10, /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_FALSE(result.has_more_changes());
}

TEST_P(DocumentStoreTest, GetAddedOrUpdatedDocuments_pagination) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri1", "email", /*last_update_timestamp_ms=*/10)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri2", "email", /*last_update_timestamp_ms=*/20)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri3", "email", /*last_update_timestamp_ms=*/20)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri4", "email", /*last_update_timestamp_ms=*/30)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri5", "email", /*last_update_timestamp_ms=*/40)));
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "deleted", "email", /*last_update_timestamp_ms=*/50)));
  ICING_ASSERT_OK(doc_store->Delete("ns", "deleted",
                                    /*current_time_ms=*/1000));

  // The page size is strictly respected, so the first page ends at uri2 even
  // though uri3 shares its timestamp.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      doc_store->GetAddedOrUpdatedDocuments(
          /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/2,
          /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "uri1", 10),
                          MakeDocumentChange("ns", "email", "uri2", 20)));
  EXPECT_THAT(result.next_change_timestamp_ms, Optional(20));

  // Re-fetching timestamp 20 returns uri2 again along with uri3.
  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/19, /*schemas=*/{}, /*max_changes=*/2,
                  /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "uri2", 20),
                          MakeDocumentChange("ns", "email", "uri3", 20)));
  EXPECT_THAT(result.next_change_timestamp_ms, Optional(30));

  // The deleted document after uri5 doesn't count as a remaining change.
  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/20, /*schemas=*/{}, /*max_changes=*/2,
                  /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "uri4", 30),
                          MakeDocumentChange("ns", "email", "uri5", 40)));
  EXPECT_FALSE(result.has_more_changes());
}

TEST_P(DocumentStoreTest, GetAddedOrUpdatedDocuments_persistsAcrossReopen) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
        "ns", "uri1", "email", /*last_update_timestamp_ms=*/10)));
    ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
        "ns", "uri2", "email", /*last_update_timestamp_ms=*/20)));
    ICING_ASSERT_OK(doc_store->PersistToDisk(PersistType::FULL));
  }

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  EXPECT_FALSE(create_result.derived_files_regenerated);
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      doc_store->GetAddedOrUpdatedDocuments(
          /*timestamp_ms=*/10, /*schemas=*/{}, /*max_changes=*/10,
          /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "uri2", 20)));
}

TEST_P(DocumentStoreTest,
       GetAddedOrUpdatedDocuments_afterRegenerateDerivedFiles) {
  {
    ICING_ASSERT_OK_AND_ASSIGN(
        DocumentStore::CreateResult create_result,
        CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                            schema_store_.get()));
    std::unique_ptr<DocumentStore> doc_store =
        std::move(create_result.document_store);
    ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
        "ns", "uri1", "email", /*last_update_timestamp_ms=*/10)));
    ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
        "ns", "uri2", "email", /*last_update_timestamp_ms=*/20)));
    ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
        "ns", "uri3", "email", /*last_update_timestamp_ms=*/30)));
    ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
        "ns", "uri4", "email", /*last_update_timestamp_ms=*/40)));
    ICING_ASSERT_OK(doc_store->Delete("ns", "uri3",
                                      /*current_time_ms=*/1000));
    ICING_ASSERT_OK(doc_store->PersistToDisk(PersistType::FULL));
  }

  // Corrupt the header checksum to force RegenerateDerivedFiles on startup.
  CorruptDocStoreHeaderChecksumFile();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  EXPECT_TRUE(create_result.derived_files_regenerated);
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      doc_store->GetAddedOrUpdatedDocuments(
          /*timestamp_ms=*/15, /*schemas=*/{}, /*max_changes=*/10,
          /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes,
              ElementsAre(MakeDocumentChange("ns", "email", "uri2", 20),
                          MakeDocumentChange("ns", "email", "uri4", 40)));
  EXPECT_FALSE(result.has_more_changes());
}

TEST_P(DocumentStoreTest, GetAddedOrUpdatedDocuments_zeroMaxChanges) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  // No changes at all.
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentChangeResult result,
      doc_store->GetAddedOrUpdatedDocuments(
          /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/0,
          /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_FALSE(result.has_more_changes());

  // No changes are returned, but there are more changes.
  ICING_ASSERT_OK(doc_store->Put(CreateDocumentWithLastUpdateTimestamp(
      "ns", "uri1", "email", /*last_update_timestamp_ms=*/10)));
  ICING_ASSERT_OK_AND_ASSIGN(
      result, doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/0,
                  /*current_time_ms=*/1000));
  EXPECT_THAT(result.changes, IsEmpty());
  EXPECT_THAT(result.next_change_timestamp_ms, Optional(10));
}

TEST_P(DocumentStoreTest, GetAddedOrUpdatedDocuments_negativeMaxChanges) {
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      CreateDocumentStore(&filesystem_, document_store_dir_, &fake_clock_,
                          schema_store_.get()));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/-1,
                  /*current_time_ms=*/1000),
              StatusIs(libtextclassifier3::StatusCode::INVALID_ARGUMENT));
}

TEST_P(DocumentStoreTest, GetAddedOrUpdatedDocuments_offlineObserversDisabled) {
  FeatureFlags feature_flags = FeatureFlagsBuilder(*feature_flags_)
                                   .set_enable_offline_observers(false)
                                   .Build();
  ICING_ASSERT_OK_AND_ASSIGN(
      DocumentStore::CreateResult create_result,
      DocumentStore::Create(
          &filesystem_, document_store_dir_, &fake_clock_, schema_store_.get(),
          &feature_flags,
          /*force_recovery_and_revalidate_documents=*/false,
          GetParam().pre_mapping_fbv, GetParam().use_persistent_hash_map,
          PortableFileBackedProtoLog<DocumentWrapper>::kDefaultCompressionLevel,
          PortableFileBackedProtoLog<
              DocumentWrapper>::kDefaultCompressionThresholdBytes,
          protobuf_ports::kDefaultMemLevel,
          /*initialize_stats=*/nullptr));
  std::unique_ptr<DocumentStore> doc_store =
      std::move(create_result.document_store);

  EXPECT_THAT(doc_store->GetAddedOrUpdatedDocuments(
                  /*timestamp_ms=*/0, /*schemas=*/{}, /*max_changes=*/10,
                  /*current_time_ms=*/1000),
              StatusIs(libtextclassifier3::StatusCode::FAILED_PRECONDITION));
}

INSTANTIATE_TEST_SUITE_P(
    DocumentStoreTest, DocumentStoreTest,
    testing::Values(
        DocumentStoreTestParam(/*pre_mapping_fbv_in=*/false,
                               /*use_persistent_hash_map_in=*/false),
        DocumentStoreTestParam(/*pre_mapping_fbv_in=*/false,
                               /*use_persistent_hash_map_in=*/true),
        DocumentStoreTestParam(/*pre_mapping_fbv_in=*/true,
                               /*use_persistent_hash_map_in=*/false),
        DocumentStoreTestParam(/*pre_mapping_fbv_in=*/true,
                               /*use_persistent_hash_map_in=*/true)));

}  // namespace

}  // namespace lib
}  // namespace icing
