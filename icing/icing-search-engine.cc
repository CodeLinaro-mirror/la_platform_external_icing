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

#include "icing/icing-search-engine.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "icing/absl_ports/annotate.h"
#include "icing/absl_ports/canonical_errors.h"
#include "icing/absl_ports/mutex.h"
#include "icing/absl_ports/str_cat.h"
#include "icing/feature-flags.h"
#include "icing/file/database-stableness-log.h"
#include "icing/file/derived-file-util.h"
#include "icing/file/file-backed-proto.h"
#include "icing/file/filesystem.h"
#include "icing/file/marker-file.h"
#include "icing/file/version-util.h"
#include "icing/index/data-indexing-handler.h"
#include "icing/index/embed/embedding-index.h"
#include "icing/index/embed/embedding-query-results.h"
#include "icing/index/embedding-indexing-handler.h"
#include "icing/index/hit/doc-hit-info.h"
#include "icing/index/index-processor.h"
#include "icing/index/index.h"
#include "icing/index/integer-section-indexing-handler.h"
#include "icing/index/iterator/doc-hit-info-iterator.h"
#include "icing/index/numeric/integer-index.h"
#include "icing/index/term-indexing-handler.h"
#include "icing/index/term-metadata.h"
#include "icing/jni/jni-cache.h"
#include "icing/join/delete-propagation-handler.h"
#include "icing/join/document-dependency-processor.h"
#include "icing/join/join-children-fetcher.h"
#include "icing/join/join-processor.h"
#include "icing/join/qualified-id-join-index-impl-v3.h"
#include "icing/join/qualified-id-join-index.h"
#include "icing/join/qualified-id-join-indexing-handler.h"
#include "icing/legacy/index/icing-filesystem.h"
#include "icing/performance-configuration.h"
#include "icing/portable/endian.h"
#include "icing/proto/ann.pb.h"
#include "icing/proto/blob.pb.h"
#include "icing/proto/change_notification.pb.h"
#include "icing/proto/debug.pb.h"
#include "icing/proto/document.pb.h"
#include "icing/proto/initialize.pb.h"
#include "icing/proto/internal/optimize.pb.h"
#include "icing/proto/logging.pb.h"
#include "icing/proto/optimize.pb.h"
#include "icing/proto/persist.pb.h"
#include "icing/proto/reset.pb.h"
#include "icing/proto/schema.pb.h"
#include "icing/proto/scoring.pb.h"
#include "icing/proto/search.pb.h"
#include "icing/proto/status.pb.h"
#include "icing/proto/storage.pb.h"
#include "icing/proto/term.pb.h"
#include "icing/proto/usage.pb.h"
#include "icing/query/advanced_query_parser/lexer.h"
#include "icing/query/query-features.h"
#include "icing/query/query-processor.h"
#include "icing/query/query-results.h"
#include "icing/query/query-terms.h"
#include "icing/query/suggestion-processor.h"
#include "icing/result/page-result.h"
#include "icing/result/projection-tree.h"
#include "icing/result/projector.h"
#include "icing/result/result-adjustment-info.h"
#include "icing/result/result-retriever-v2.h"
#include "icing/result/result-state-manager.h"
#include "icing/result/result-utils.h"
#include "icing/schema/schema-store.h"
#include "icing/scoring/advanced_scoring/score-expression.h"
#include "icing/scoring/priority-queue-scored-document-hits-ranker.h"
#include "icing/scoring/scored-document-hit.h"
#include "icing/scoring/scored-document-hits-ranker.h"
#include "icing/scoring/scoring-processor.h"
#include "icing/store/blob-store.h"
#include "icing/store/deletion-store.h"
#include "icing/store/document-change.h"
#include "icing/store/document-group-info.h"
#include "icing/store/document-id.h"
#include "icing/store/document-store.h"
#include "icing/tokenization/language-segmenter-factory.h"
#include "icing/tokenization/language-segmenter.h"
#include "icing/transform/normalizer-factory.h"
#include "icing/transform/normalizer-options.h"
#include "icing/transform/normalizer.h"
#include "icing/util/clock.h"
#include "icing/util/data-loss.h"
#include "icing/util/icu-data-file-helper.h"
#include "icing/util/logging.h"
#include "icing/util/simple-task-scheduler.h"
#include "icing/util/status-macros.h"
#include "icing/util/status-util.h"
#include "icing/util/tokenized-document.h"
#include "unicode/uloc.h"
#include <google/protobuf/repeated_field.h>

namespace icing {
namespace lib {

namespace {

using ::icing::lib::status_util::TransformStatus;

// Next task ID: 3
constexpr SimpleTaskScheduler::TaskId kHandleExpiredDocumentsTaskId = 1;
constexpr SimpleTaskScheduler::TaskId kMaintainAnnIndexTaskId = 2;

// Schedule the ANN index maintenance task 10 minutes after a Put or index
// rebuild.
constexpr int64_t kMaintainAnnIndexDelayMs = 600000;
constexpr int kMaxMaintainAnnIndexRetries = 3;

constexpr std::string_view kDocumentSubfolderName = "document_dir";
constexpr std::string_view kDeletionSubfolderName = "deletion_dir";
constexpr std::string_view kBlobSubfolderName = "blob_dir";
constexpr std::string_view kIndexSubfolderName = "index_dir";
constexpr std::string_view kIntegerIndexSubfolderName = "integer_index_dir";
constexpr std::string_view kQualifiedIdJoinIndexSubfolderName =
    "qualified_id_join_index_dir";
constexpr std::string_view kEmbeddingIndexSubfolderName = "embedding_index_dir";
constexpr std::string_view kSchemaSubfolderName = "schema_dir";
constexpr std::string_view kInitMarkerFilename = "init_marker";
constexpr std::string_view kOptimizeStatusFilename = "optimize_status";
constexpr std::string_view kOptimizePrepareResultFilename =
    "optimize_prepare_result";

// - Before we only created a marker file for set schema.
// - Now, we switch to a general marker file for different operations that are
//   sensitive to power loss or crash.
// - In order to make the change compatible with old versions for possible
//   AppSearch mainline rollback, let's keep the old marker file name.
constexpr std::string_view kGeneralMarkerFilename = "set_schema_marker";

constexpr std::string_view kDatabaseStablenessLogFilename =
    "database_stableness_log";

// The maximum number of unsuccessful initialization attempts from the current
// state that we will tolerate before deleting all data and starting from a
// fresh state.
constexpr int kMaxUnsuccessfulInitAttempts = 5;

// The maximum number of document changes returned in a single page by
// GetDocumentChanges, across all sources of changes, to bound the size of the
// response.
constexpr int kMaxDocumentChangesPerPage = 1000;

// How long DeletionEvents are kept in the DeletionStore. DeletionEvents older
// than this are purged on Optimize.
//
// TODO(b/568469091): Consider making this configurable through
//   IcingSearchEngineOptions.
constexpr int64_t kDeletionEventTimeToLiveMs =
    int64_t{30} * 24 * 60 * 60 * 1000;  // 30 days

// Populates OptimizePrepareResultProto with the intermediate optimization
// result state from Stage 1 (Prepare).
void PopulateOptimizePrepareResultProto(
    std::vector<std::string> blob_file_names_to_remove,
    uint32_t doc_store_checksum, uint32_t schema_store_checksum,
    uint32_t blob_store_checksum,
    OptimizePrepareResultProto* prepare_result_proto) {
  prepare_result_proto->set_recorded_document_store_checksum(
      doc_store_checksum);
  prepare_result_proto->set_recorded_schema_store_checksum(
      schema_store_checksum);
  prepare_result_proto->set_recorded_blob_store_checksum(blob_store_checksum);
  for (std::string& file_name : blob_file_names_to_remove) {
    prepare_result_proto->add_blob_file_names_to_remove(std::move(file_name));
  }
}

libtextclassifier3::Status ValidateResultSpec(
    const SchemaStore* schema_store, const DocumentStore* document_store,
    const ResultSpecProto& result_spec) {
  if (result_spec.num_per_page() < 0) {
    return absl_ports::InvalidArgumentError(
        "ResultSpecProto.num_per_page cannot be negative.");
  }
  if (result_spec.num_total_bytes_per_page_threshold() <= 0) {
    return absl_ports::InvalidArgumentError(
        "ResultSpecProto.num_total_bytes_per_page_threshold cannot be "
        "non-positive.");
  }
  if (result_spec.max_joined_children_per_parent_to_return() < 0) {
    return absl_ports::InvalidArgumentError(
        "ResultSpecProto.max_joined_children_per_parent_to_return cannot be "
        "negative.");
  }
  if (result_spec.num_to_score() <= 0) {
    return absl_ports::InvalidArgumentError(
        "ResultSpecProto.num_to_score cannot be non-positive.");
  }
  // Validate ResultGroupings.
  std::unordered_set<result_utils::ResultGroupingEntryId> unique_entry_ids;
  ResultSpecProto::ResultGroupingType result_grouping_type =
      result_spec.result_group_type();
  for (const ResultSpecProto::ResultGrouping& result_grouping :
       result_spec.result_groupings()) {
    if (result_grouping.max_results() <= 0) {
      return absl_ports::InvalidArgumentError(
          "Cannot specify a result grouping with max results <= 0.");
    }
    for (const ResultSpecProto::ResultGrouping::Entry& entry :
         result_grouping.entry_groupings()) {
      const std::string& name_space = entry.namespace_();
      const std::string& schema = entry.schema();
      std::optional<result_utils::ResultGroupingEntryId> entry_id =
          result_utils::EncodeResultGroupingEntryId(
              *schema_store, *document_store, result_grouping_type, name_space,
              schema);
      if (!entry_id.has_value()) {
        continue;
      }
      if (unique_entry_ids.find(*entry_id) != unique_entry_ids.end()) {
        return absl_ports::InvalidArgumentError(
            "Entry Ids must be unique across result groups.");
      }
      unique_entry_ids.insert(*entry_id);
    }
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status ValidateSearchSpec(
    const SearchSpecProto& search_spec,
    const PerformanceConfiguration& configuration) {
  if (search_spec.query().size() > configuration.max_query_length) {
    return absl_ports::InvalidArgumentError(
        absl_ports::StrCat("SearchSpecProto.query is longer than the maximum "
                           "allowed query length: ",
                           std::to_string(configuration.max_query_length)));
  }
  // Check that no unknown features have been enabled in the search spec.
  std::unordered_set<Feature> query_features_set = GetQueryFeaturesSet();
  for (const Feature feature : search_spec.enabled_features()) {
    if (query_features_set.find(feature) == query_features_set.end()) {
      return absl_ports::InvalidArgumentError(
          absl_ports::StrCat("Unknown feature in "
                             "SearchSpecProto.enabled_features: ",
                             feature));
    }
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status ValidateSuggestionSpec(
    const SuggestionSpecProto& suggestion_spec,
    const PerformanceConfiguration& configuration) {
  if (suggestion_spec.prefix().empty()) {
    return absl_ports::InvalidArgumentError(
        absl_ports::StrCat("SuggestionSpecProto.prefix is empty!"));
  }
  if (suggestion_spec.scoring_spec().scoring_match_type() ==
      TermMatchType::UNKNOWN) {
    return absl_ports::InvalidArgumentError(
        absl_ports::StrCat("SuggestionSpecProto.term_match_type is unknown!"));
  }
  if (suggestion_spec.num_to_return() <= 0) {
    return absl_ports::InvalidArgumentError(absl_ports::StrCat(
        "SuggestionSpecProto.num_to_return must be positive."));
  }
  if (suggestion_spec.prefix().size() > configuration.max_query_length) {
    return absl_ports::InvalidArgumentError(
        absl_ports::StrCat("SuggestionSpecProto.prefix is longer than the "
                           "maximum allowed prefix length: ",
                           std::to_string(configuration.max_query_length)));
  }
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status ValidateScoringSpec(
    const ScoringSpecProto& scoring_spec) {
  std::unordered_set<std::string> alias_schema_types;
  for (const SchemaTypeAliasMapProto& alias_map_proto :
       scoring_spec.schema_type_alias_map_protos()) {
    if (alias_map_proto.alias_schema_type().empty()) {
      return absl_ports::InvalidArgumentError(
          "SchemaTypeAliasMapProto contains alias_schema_type with empty "
          "string");
    }
    if (alias_map_proto.schema_types().empty()) {
      return absl_ports::InvalidArgumentError(
          absl_ports::StrCat("SchemaTypeAliasMapProto contains empty "
                             "schema_types for alias_schema_type: ",
                             alias_map_proto.alias_schema_type()));
    }
    if (alias_schema_types.find(alias_map_proto.alias_schema_type()) !=
        alias_schema_types.end()) {
      return absl_ports::InvalidArgumentError(
          absl_ports::StrCat("SchemaTypeAliasMapProto contains multiple "
                             "entries with the same alias_schema_type: ",
                             alias_map_proto.alias_schema_type()));
    }
    alias_schema_types.insert(alias_map_proto.alias_schema_type());
  }
  return libtextclassifier3::Status::OK;
}

ScoringSpecProto CopyParentSchemaTypeAliasMapToChild(
    const ScoringSpecProto& parent_scoring_spec,
    const ScoringSpecProto& child_scoring_spec) {
  ScoringSpecProto new_child_scoring_spec = std::move(child_scoring_spec);
  for (const SchemaTypeAliasMapProto& alias_map_proto :
       parent_scoring_spec.schema_type_alias_map_protos()) {
    *new_child_scoring_spec.add_schema_type_alias_map_protos() =
        alias_map_proto;
  }
  return new_child_scoring_spec;
}

libtextclassifier3::StatusOr<std::unique_ptr<QualifiedIdJoinIndex>>
CreateQualifiedIdJoinIndex(const Filesystem& filesystem,
                           std::string qualified_id_join_index_dir,
                           const IcingSearchEngineOptions& options,
                           const FeatureFlags& feature_flags) {
  return QualifiedIdJoinIndexImplV3::Create(
      filesystem, std::move(qualified_id_join_index_dir), feature_flags);
}

// Document store files are in a standalone subfolder for easier file
// management. We can delete and recreate the subfolder and not touch/affect
// anything else.
std::string MakeDocumentDirectoryPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kDocumentSubfolderName);
}

std::string MakeBlobDirectoryPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kBlobSubfolderName);
}

// DeletionStore files are in a standalone subfolder, separate from the document
// store's, since the document store subfolder is swapped on Optimize.
std::string MakeDeletionDirectoryPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kDeletionSubfolderName);
}

// Makes a temporary folder path for the document store which will be used
// during full optimization.
std::string MakeDocumentTemporaryDirectoryPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kDocumentSubfolderName,
                            "_optimize_tmp");
}

// Makes a temporary base folder path which will be used during 2-stage
// optimization.
std::string MakeTemporaryBaseDirectoryPath(std::string_view base_dir) {
  return absl_ports::StrCat(base_dir, "_optimize_tmp");
}

// Makes the path of the file which stores the result of a completed Stage 1
// (Prepare) under the temporary base folder. This file is written at the very
// end of Stage 1, so its existence indicates that the temporary base folder
// was fully prepared from the state recorded in it.
std::string MakeOptimizePrepareResultFilePath(
    const std::string& temp_base_dir) {
  return absl_ports::StrCat(temp_base_dir, "/", kOptimizePrepareResultFilename);
}

// Persists the intermediate result fields (checksums and blob file names to
// remove) of prepare_result into the temporary base folder.
libtextclassifier3::Status WriteOptimizePrepareResult(
    const Filesystem& filesystem, const std::string& temp_base_dir,
    const OptimizePrepareResultProto& prepare_result) {
  auto proto = std::make_unique<OptimizePrepareResultProto>();
  proto->set_recorded_document_store_checksum(
      prepare_result.recorded_document_store_checksum());
  proto->set_recorded_schema_store_checksum(
      prepare_result.recorded_schema_store_checksum());
  proto->set_recorded_blob_store_checksum(
      prepare_result.recorded_blob_store_checksum());
  *proto->mutable_blob_file_names_to_remove() =
      prepare_result.blob_file_names_to_remove();
  FileBackedProto<OptimizePrepareResultProto> file_backed_proto(
      filesystem, MakeOptimizePrepareResultFilePath(temp_base_dir));
  return file_backed_proto.Write(std::move(proto));
}

// Reads the intermediate result persisted by WriteOptimizePrepareResult.
//
// Returns:
//   - The persisted result on success.
//   - NOT_FOUND if the temporary base folder was not fully prepared.
//   - INTERNAL_ERROR on I/O error or corruption.
libtextclassifier3::StatusOr<OptimizePrepareResultProto>
ReadOptimizePrepareResult(const Filesystem& filesystem,
                          const std::string& temp_base_dir) {
  std::string file_path = MakeOptimizePrepareResultFilePath(temp_base_dir);
  if (!filesystem.FileExists(file_path.c_str())) {
    return absl_ports::NotFoundError(
        "Temporary optimize directory has not been fully prepared.");
  }
  FileBackedProto<OptimizePrepareResultProto> file_backed_proto(filesystem,
                                                                file_path);
  ICING_ASSIGN_OR_RETURN(const OptimizePrepareResultProto* proto,
                         file_backed_proto.Read());
  return *proto;
}

// Index files are in a standalone subfolder because for easier file management.
// We can delete and recreate the subfolder and not touch/affect anything
// else.
std::string MakeIndexDirectoryPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kIndexSubfolderName);
}

// Working path for integer index. Integer index is derived from
// PersistentStorage and it will take full ownership of this working path,
// including creation/deletion. See PersistentStorage for more details about
// working path.
std::string MakeIntegerIndexWorkingPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kIntegerIndexSubfolderName);
}

// Working path for qualified id join index. It is derived from
// PersistentStorage and it will take full ownership of this working path,
// including creation/deletion. See PersistentStorage for more details about
// working path.
std::string MakeQualifiedIdJoinIndexWorkingPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kQualifiedIdJoinIndexSubfolderName);
}

// Working path for embedding index.
std::string MakeEmbeddingIndexWorkingPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kEmbeddingIndexSubfolderName);
}

// SchemaStore files are in a standalone subfolder for easier file management.
// We can delete and recreate the subfolder and not touch/affect anything
// else.
std::string MakeSchemaDirectoryPath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kSchemaSubfolderName);
}

std::string MakeInitMarkerFilePath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kInitMarkerFilename);
}

std::string MakeGeneralMarkerFilePath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kGeneralMarkerFilename);
}

std::string MakeDatabaseStablenessLogFilePath(const std::string& base_dir) {
  return absl_ports::StrCat(base_dir, "/", kDatabaseStablenessLogFilename);
}

InitializeStatsProto::RecoveryCause TranslateMarkerProtoToRecoveryCause(
    const IcingSearchEngineMarkerProto& marker_proto) {
  switch (marker_proto.operation_type()) {
    case IcingSearchEngineMarkerProto::OperationType::UNKNOWN:
      return InitializeStatsProto::UNKNOWN_OUT_OF_SYNC;
    case IcingSearchEngineMarkerProto::OperationType::SET_SCHEMA:
      return InitializeStatsProto::SCHEMA_CHANGES_OUT_OF_SYNC;
    case IcingSearchEngineMarkerProto::OperationType::OPTIMIZE:
      return InitializeStatsProto::OPTIMIZE_OUT_OF_SYNC;
  }
}

libtextclassifier3::Status RetrieveAndAddDocumentInfo(
    const DocumentStore* document_store, DeleteByQueryResultProto& result_proto,
    std::unordered_map<DocumentGroupKey,
                       DeleteByQueryResultProto::DocumentGroupInfo*,
                       DocumentGroupKey::Hasher>& info_map,
    DocumentId document_id) {
  ICING_ASSIGN_OR_RETURN(DocumentProto document,
                         document_store->Get(document_id));
  DocumentGroupKey key = {
      .schema_type_name = std::move(*document.mutable_schema()),
      .name_space = std::move(*document.mutable_namespace_())};
  auto iter = info_map.find(key);
  if (iter == info_map.end()) {
    auto entry = result_proto.add_deleted_documents();
    entry->set_namespace_(key.name_space);
    entry->set_schema(key.schema_type_name);
    entry->add_uris(std::move(*document.mutable_uri()));
    info_map[key] = entry;
  } else {
    iter->second->add_uris(std::move(*document.mutable_uri()));
  }
  return libtextclassifier3::Status::OK;
}

bool ShouldRebuildIndex(const OptimizeStatsProto& optimize_stats,
                        float optimize_rebuild_index_threshold) {
  int num_invalid_documents = optimize_stats.num_deleted_documents() +
                              optimize_stats.num_expired_documents();
  return num_invalid_documents >= optimize_stats.num_original_documents() *
                                      optimize_rebuild_index_threshold;
}

libtextclassifier3::StatusOr<bool> ScoringExpressionHasRelevanceScoreFunction(
    std::string_view scoring_expression) {
  // TODO(b/261474063) The Lexer will be called again when creating the
  // AdvancedScorer instance. Consider refactoring the code to allow the Lexer
  // to be called only once.
  Lexer lexer(scoring_expression, Lexer::Language::SCORING);
  ICING_ASSIGN_OR_RETURN(std::vector<Lexer::LexerToken> lexer_tokens,
                         std::move(lexer).ExtractTokens());
  for (const Lexer::LexerToken& token : lexer_tokens) {
    if (token.type == Lexer::TokenType::FUNCTION_NAME &&
        token.text == RelevanceScoreFunctionScoreExpression::kFunctionName) {
      return true;
    }
  }
  return false;
}

// Useful method to get RankingStrategy if advanced scoring is enabled. When the
// "RelevanceScore" function is used in the advanced scoring expression,
// RankingStrategy will be treated as RELEVANCE_SCORE in order to prepare the
// necessary information needed for calculating relevance score.
libtextclassifier3::StatusOr<ScoringSpecProto::RankingStrategy::Code>
GetRankingStrategyFromScoringSpec(const ScoringSpecProto& scoring_spec) {
  if (scoring_spec.advanced_scoring_expression().empty() &&
      scoring_spec.additional_advanced_scoring_expressions().empty()) {
    return scoring_spec.rank_by();
  }

  ICING_ASSIGN_OR_RETURN(bool has_relevance_score_function,
                         ScoringExpressionHasRelevanceScoreFunction(
                             scoring_spec.advanced_scoring_expression()));
  if (has_relevance_score_function) {
    return ScoringSpecProto::RankingStrategy::RELEVANCE_SCORE;
  }
  for (std::string_view additional_scoring_expression :
       scoring_spec.additional_advanced_scoring_expressions()) {
    ICING_ASSIGN_OR_RETURN(has_relevance_score_function,
                           ScoringExpressionHasRelevanceScoreFunction(
                               additional_scoring_expression));
    if (has_relevance_score_function) {
      return ScoringSpecProto::RankingStrategy::RELEVANCE_SCORE;
    }
  }
  return ScoringSpecProto::RankingStrategy::NONE;
}

// Calculates the time between the new optimize start time and the last optimize
// run based on the times recorded in the OptimizeStatusProto.
int64_t GetTimeSinceLastOptimizeMs(int64_t new_optimize_start_time_ms,
                                   const OptimizeStatusProto& optimize_status) {
  int64_t last_successful_optimize_run_time_ms =
      optimize_status.last_successful_optimize_run_time_ms();
  int64_t last_attemped_optimize_time =
      optimize_status.last_attempted_optimize_run_time_ms();
  return new_optimize_start_time_ms -
         std::max(last_successful_optimize_run_time_ms,
                  last_attemped_optimize_time);
}

PersistType::Code GetLastPersistToDiskType(
    const IcingDatabaseStablenessProto& proto) {
  PersistType::Code last_persist_type = PersistType::UNKNOWN;
  int64_t largest_ts_ms = 0;

  // LITE
  if (proto.last_flush_lite_timestamp_ms() > largest_ts_ms) {
    last_persist_type = PersistType::LITE;
    largest_ts_ms = proto.last_flush_lite_timestamp_ms();
  }

  // FULL
  if (proto.last_flush_full_timestamp_ms() > largest_ts_ms) {
    last_persist_type = PersistType::FULL;
    largest_ts_ms = proto.last_flush_full_timestamp_ms();
  }

  // RECOVERY_PROOF
  if (proto.last_flush_recovery_proof_timestamp_ms() > largest_ts_ms) {
    last_persist_type = PersistType::RECOVERY_PROOF;
    largest_ts_ms = proto.last_flush_recovery_proof_timestamp_ms();
  }

  if (proto.last_flush_shutdown_timestamp_ms() > largest_ts_ms) {
    last_persist_type = PersistType::SHUTDOWN;
    largest_ts_ms = proto.last_flush_shutdown_timestamp_ms();
  }

  if (proto.last_flush_destructor_timestamp_ms() > largest_ts_ms) {
    last_persist_type = PersistType::DESTRUCTOR;
    largest_ts_ms = proto.last_flush_destructor_timestamp_ms();
  }

  return last_persist_type;
}

// Helper method to report database stableness stats to InitializeStatsProto.
//
// REQUIRES: initialize_stats is not nullptr.
void ReportDatabaseStablenessStats(const IcingDatabaseStablenessProto& proto,
                                   InitializeStatsProto* initialize_stats) {
  initialize_stats->set_last_persist_to_disk_type(
      GetLastPersistToDiskType(proto));

  for (const auto& api_history : proto.api_history()) {
    // Levels of flush guarantee (from the strongest to the weakest):
    // - FULL: [FULL, DESTRUCTOR]
    // - RECOVERY_PROOF: [RECOVERY_PROOF, SHUTDOWN]
    // - LITE: [LITE]
    //
    // We need to report this API call for the missing flush level if:
    // - The API call was made after all the last flush of the types in this
    //   flush level.
    // - No flush types with stronger level were made after this flush level.
    int64_t last_full_level_ts_ms =
        std::max(proto.last_flush_full_timestamp_ms(),
                 proto.last_flush_destructor_timestamp_ms());
    int64_t last_recovery_proof_level_ts_ms =
        std::max(proto.last_flush_recovery_proof_timestamp_ms(),
                 proto.last_flush_shutdown_timestamp_ms());
    int64_t last_lite_level_ts_ms = proto.last_flush_lite_timestamp_ms();

    // FULL level
    if (api_history.last_call_timestamp_ms() > last_full_level_ts_ms) {
      initialize_stats->add_after_last_flush_full_call_types(
          api_history.call_type());
    }

    // RECOVERY_PROOF level
    if (api_history.last_call_timestamp_ms() >
            last_recovery_proof_level_ts_ms &&
        last_recovery_proof_level_ts_ms >= last_full_level_ts_ms) {
      initialize_stats->add_after_last_flush_recovery_proof_call_types(
          api_history.call_type());
    }

    // LITE level
    if (api_history.last_call_timestamp_ms() > last_lite_level_ts_ms &&
        last_lite_level_ts_ms >=
            std::max(last_full_level_ts_ms, last_recovery_proof_level_ts_ms)) {
      initialize_stats->add_after_last_flush_lite_call_types(
          api_history.call_type());
    }
  }

  // No need to check SHUTDOWN and DESTRUCTOR because it is impossible to have
  // any API calls after shutting down or Icing destructor.
}

}  // namespace

IcingSearchEngine::IcingSearchEngine(const IcingSearchEngineOptions& options,
                                     std::unique_ptr<const JniCache> jni_cache)
    : IcingSearchEngine(options, std::make_unique<Filesystem>(),
                        std::make_unique<IcingFilesystem>(),
                        std::make_unique<Clock>(), std::move(jni_cache)) {}

IcingSearchEngine::IcingSearchEngine(
    IcingSearchEngineOptions options,
    std::unique_ptr<const Filesystem> filesystem,
    std::unique_ptr<const IcingFilesystem> icing_filesystem,
    std::unique_ptr<Clock> clock, std::unique_ptr<const JniCache> jni_cache)
    : options_(std::move(options)),
      feature_flags_(options_.allow_circular_schema_definitions(),
                     options_.enable_repeated_field_joins(),
                     options_.enable_embedding_backup_generation(),
                     options_.enable_optimize_improvements(),
                     options_.expired_document_purge_threshold_ms(),
                     options_.enable_non_existent_qualified_id_join(),
                     options_.enable_skip_set_schema_type_equality_check(),
                     options_.enable_schema_definition_deduping(),
                     options_.enable_delete_propagation_from(),
                     options_.enable_account_property_incompatibility_check(),
                     options_.schema_store_release_cached_proto_after_use(),
                     options_.remove_schema_store_move_assignment(),
                     options_.enable_fine_grained_index_rebuild(),
                     options_.enable_read_during_ann_maintenance(),
                     options_.enable_quantization_scoring_optimization(),
                     options_.enable_pinyin_transliteration(),
                     options_.enable_term_index_flush_fix(),
                     options_.enable_offline_observers(),
                     options_.enable_handle_zero_filled_magic_recovery(),
                     options_.enable_proto_log_compression_mem_level()),
      filesystem_(std::move(filesystem)),
      icing_filesystem_(std::move(icing_filesystem)),
      clock_(std::move(clock)),
      jni_cache_(std::move(jni_cache)) {
  ICING_VLOG(1) << "Creating IcingSearchEngine in dir: " << options_.base_dir();
}

IcingSearchEngine::~IcingSearchEngine() {
  // Stop all scheduled background tasks before persisting to disk.
  DestroyTaskScheduler();

  if (initialized_ && !options_.enable_manual_persist_to_disk()) {
    if (PersistToDisk(PersistType::DESTRUCTOR).status().code() !=
        StatusProto::OK) {
      ICING_LOG(ERROR)
          << "Error persisting to disk in IcingSearchEngine destructor";
    } else {
      ICING_LOG(INFO)
          << "Done persisting to disk in IcingSearchEngine destructor";
    }
  }
}

InitializeResultProto IcingSearchEngine::Initialize() {
  // This method does both read and write so we need a writer lock. Using two
  // locks (reader and writer) has the chance to be interrupted during
  // switching.
  absl_ports::unique_lock l(&mutex_);

  InitializeResultProto result = InitializeLocked();
  ICING_LOG(INFO)
      << "Initialize result: document store recovery cause = "
      << static_cast<int>(
             result.initialize_stats().document_store_recovery_cause())
      << ", schema store recovery cause = "
      << static_cast<int>(
             result.initialize_stats().schema_store_recovery_cause())
      << ", index restoration cause = "
      << static_cast<int>(result.initialize_stats().index_restoration_cause())
      << ", integer index restoration cause = "
      << static_cast<int>(
             result.initialize_stats().integer_index_restoration_cause())
      << ", qualified id join index restoration cause = "
      << static_cast<int>(result.initialize_stats()
                              .qualified_id_join_index_restoration_cause())
      << ", embedding index restoration cause = "
      << static_cast<int>(
             result.initialize_stats().embedding_index_restoration_cause());
  result.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result;
}

void IcingSearchEngine::ResetMembersLocked() {
  // Reset all members in the reverse order of their initialization to ensure
  // the dependencies are not violated.
  database_stableness_log_.reset();
  embedding_index_.reset();
  qualified_id_join_index_.reset();
  integer_index_.reset();
  index_.reset();
  normalizer_.reset();
  language_segmenter_.reset();
  blob_store_.reset();
  result_state_manager_.reset();
  document_store_.reset();
  deletion_store_.reset();
  schema_store_.reset();
}

libtextclassifier3::Status IcingSearchEngine::CheckInitMarkerFile(
    InitializeStatsProto* initialize_stats) {
  // Check to see if the marker file exists and if we've already passed our max
  // number of init attempts.
  std::string marker_filepath = MakeInitMarkerFilePath(options_.base_dir());
  bool file_exists = filesystem_->FileExists(marker_filepath.c_str());
  int network_init_attempts = 0;
  int host_init_attempts = 0;

  // Read the number of previous failed init attempts from the file. If it
  // fails, then just assume the value is zero (the most likely reason for
  // failure would be non-existence because the last init was successful
  // anyways).
  std::unique_ptr<ScopedFd> marker_file_fd = std::make_unique<ScopedFd>(
      filesystem_->OpenForWrite(marker_filepath.c_str()));
  libtextclassifier3::Status status;
  if (file_exists &&
      filesystem_->PRead(marker_file_fd->get(), &network_init_attempts,
                         sizeof(network_init_attempts),
                         /*offset=*/0) == sizeof(network_init_attempts)) {
    host_init_attempts = GNetworkToHostL(network_init_attempts);
    if (host_init_attempts > kMaxUnsuccessfulInitAttempts) {
      // We're tried and failed to init too many times. We need to throw
      // everything out and start from scratch.
      ResetMembersLocked();
      marker_file_fd.reset();

      // Delete the entire base directory.
      if (!filesystem_->DeleteDirectoryRecursively(
              options_.base_dir().c_str())) {
        return absl_ports::InternalError("Failed to delete icing base dir!");
      }

      // Create the base directory again and reopen marker file.
      if (!filesystem_->CreateDirectoryRecursively(
              options_.base_dir().c_str())) {
        return absl_ports::InternalError("Failed to create icing base dir!");
      }

      marker_file_fd = std::make_unique<ScopedFd>(
          filesystem_->OpenForWrite(marker_filepath.c_str()));

      status = absl_ports::DataLossError(
          "Encountered failed initialization limit. Cleared all data.");
      host_init_attempts = 0;
    }
  }

  // Use network_init_attempts here because we might have set host_init_attempts
  // to 0 if it exceeded the max threshold.
  initialize_stats->set_num_previous_init_failures(
      GNetworkToHostL(network_init_attempts));

  ++host_init_attempts;
  network_init_attempts = GHostToNetworkL(host_init_attempts);
  // Write the updated number of attempts before we get started.
  if (!filesystem_->PWrite(marker_file_fd->get(), /*offset=*/0,
                           &network_init_attempts,
                           sizeof(network_init_attempts)) ||
      !filesystem_->DataSync(marker_file_fd->get())) {
    return absl_ports::InternalError(
        "Failed to write and sync init marker file");
  }

  return status;
}

InitializeResultProto IcingSearchEngine::InitializeLocked() {
  ICING_VLOG(1) << "Initializing IcingSearchEngine in dir: "
                << options_.base_dir();

  // Measure the latency of the initialization process.
  std::unique_ptr<Timer> initialize_timer = clock_->GetNewTimer();

  InitializeResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();
  InitializeStatsProto* initialize_stats =
      result_proto.mutable_initialize_stats();
  if (initialized_) {
    // Already initialized.
    result_status->set_code(StatusProto::OK);
    initialize_stats->set_latency_ms(
        initialize_timer->GetElapsedMilliseconds());
    initialize_stats->set_num_documents(document_store_->num_documents());
    return result_proto;
  }

  // Now go ahead and try to initialize.
  libtextclassifier3::Status status = InitializeMembers(initialize_stats);
  if (status.ok() || absl_ports::IsDataLoss(status)) {
    // We successfully initialized. We should delete the init marker file to
    // indicate a successful init.
    std::string marker_filepath = MakeInitMarkerFilePath(options_.base_dir());
    if (!filesystem_->DeleteFile(marker_filepath.c_str())) {
      status = absl_ports::InternalError("Failed to delete init marker file!");
    } else {
      initialized_ = true;

      // Set needs_persist_type if anything was rebuilt.
      if (initialize_stats->schema_store_recovery_cause() !=
              InitializeStatsProto::NONE ||
          initialize_stats->document_store_data_status() !=
              InitializeStatsProto::NO_DATA_LOSS ||
          initialize_stats->document_store_recovery_cause() !=
              InitializeStatsProto::NONE ||
          initialize_stats->index_restoration_cause() !=
              InitializeStatsProto::NONE ||
          initialize_stats->integer_index_restoration_cause() !=
              InitializeStatsProto::NONE ||
          initialize_stats->qualified_id_join_index_restoration_cause() !=
              InitializeStatsProto::NONE ||
          initialize_stats->embedding_index_restoration_cause() !=
              InitializeStatsProto::NONE) {
        result_proto.set_needs_persist_type(PersistType::RECOVERY_PROOF);
      }
    }
  }

  // TODO(b/439850795): write database stableness log for INITIALIZE only if
  //   the database has been changed.
  WriteDatabaseStablenessLog(IcingApiCallType::INITIALIZE);

  TransformStatus(status, result_status);
  if (initialize_stats->document_store_data_status() ==
          InitializeStatsProto::COMPLETE_LOSS ||
      initialize_stats->num_previous_init_failures() >
          kMaxUnsuccessfulInitAttempts) {
    result_proto.set_has_reset(true);
  }
  initialize_stats->set_latency_ms(initialize_timer->GetElapsedMilliseconds());
  return result_proto;
}

libtextclassifier3::Status IcingSearchEngine::InitializeMembers(
    InitializeStatsProto* initialize_stats) {
  ICING_RETURN_ERROR_IF_NULL(initialize_stats);
  // Make sure the base directory exists
  if (!filesystem_->CreateDirectoryRecursively(options_.base_dir().c_str())) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::BASE_DIRECTORY_CREATION);
    return absl_ports::InternalError(absl_ports::StrCat(
        "Could not create directory: ", options_.base_dir()));
  }

  if (options_.enable_database_stableness_log()) {
    // Initialize and inspect database stableness log. Log and skip the error.
    auto database_stableness_log_or = DatabaseStablenessLog::Create(
        filesystem_.get(),
        MakeDatabaseStablenessLogFilePath(options_.base_dir()));
    if (!database_stableness_log_or.ok()) {
      ICING_LOG(WARNING)
          << "Failed to initialize database stableness log. Error: "
          << database_stableness_log_or.status().error_code() << ", message: "
          << database_stableness_log_or.status().error_message();
    } else {
      database_stableness_log_ =
          std::move(database_stableness_log_or).ValueOrDie();
      if (initialize_stats != nullptr) {
        ReportDatabaseStablenessStats(
            database_stableness_log_->GetCachedProto(), initialize_stats);
      }

      // Reset the log after reporting.
      auto reset_status = database_stableness_log_->Reset();
      if (!reset_status.ok()) {
        ICING_LOG(WARNING) << "Failed to reset database stableness log. Error: "
                           << reset_status.error_code()
                           << ", message: " << reset_status.error_message();
      }
    }
  }

  // Check to see if the init marker file exists and if we've already passed our
  // max number of init attempts.
  libtextclassifier3::Status status = CheckInitMarkerFile(initialize_stats);
  if (!status.ok() && !absl_ports::IsDataLoss(status)) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::INIT_MARKER_FILE);
    return status;
  }

  // Check to see if the general marker file exists and read its content.
  std::string general_marker_filepath =
      MakeGeneralMarkerFilePath(options_.base_dir());
  std::unique_ptr<IcingSearchEngineMarkerProto> existing_marker_proto =
      MarkerFile::Postmortem(*filesystem_, general_marker_filepath);

  // Do version and flags compatibility check
  // Read version file, determine the state change and rebuild derived files if
  // needed.
  const std::string index_dir = MakeIndexDirectoryPath(options_.base_dir());
  auto stored_version_proto_or = version_util::ReadVersion(
      *filesystem_, /*version_file_dir=*/options_.base_dir(), index_dir);
  if (!stored_version_proto_or.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::READ_VERSION_FILE);
    ICING_LOG(ERROR) << "Failed to read version file. Error: "
                     << stored_version_proto_or.status().error_code()
                     << ", message: "
                     << stored_version_proto_or.status().error_message();
    return std::move(stored_version_proto_or).status();
  }
  IcingSearchEngineVersionProto stored_version_proto =
      std::move(stored_version_proto_or).ValueOrDie();
  ICING_LOG(INFO)
      << "Successfully read version proto from existing dataset. Version: "
      << stored_version_proto.version()
      << ", max_version: " << stored_version_proto.max_version();

  version_util::VersionInfo stored_version_info =
      version_util::GetVersionInfoFromProto(stored_version_proto);
  version_util::StateChange version_state_change =
      version_util::GetVersionStateChange(stored_version_info);

  // Construct icing's current version proto based on the current code version
  IcingSearchEngineVersionProto current_version_proto;
  current_version_proto.set_version(version_util::kVersion);
  current_version_proto.set_max_version(
      std::max(stored_version_info.max_version, version_util::kVersion));
  version_util::AddEnabledFeatures(options_, &current_version_proto);

  // Step 1: Perform schema migration if needed. This is a no-op if the schema
  // is fully compatible with the current version.
  bool perform_schema_database_migration =
      version_util::SchemaDatabaseMigrationRequired(stored_version_proto);
  bool recalculate_schema_properties_digests =
      !version_util::IsSchemaDedupingEnabled(stored_version_proto) &&
      options_.enable_schema_definition_deduping();
  bool schema_deduping_flag_rollback =
      version_util::IsSchemaDedupingEnabled(stored_version_proto) &&
      !options_.enable_schema_definition_deduping();
  auto migrate_status = SchemaStore::MigrateSchema(
      filesystem_.get(), MakeSchemaDirectoryPath(options_.base_dir()),
      version_state_change, version_util::kVersion,
      perform_schema_database_migration, recalculate_schema_properties_digests,
      schema_deduping_flag_rollback);
  if (!migrate_status.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::MIGRATE_SCHEMA);
    return migrate_status;
  }

  // Step 2: Discard derived files that need to be rebuilt
  derived_file_util::DerivedFilesRebuildInfo required_derived_files_rebuild =
      version_util::CalculateRequiredDerivedFilesRebuild(stored_version_proto,
                                                         current_version_proto);
  if (existing_marker_proto != nullptr) {
    required_derived_files_rebuild.RebuildAll();
  }
  auto discard_status = DiscardDerivedFiles(required_derived_files_rebuild);
  if (!discard_status.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::DISCARD_DERIVED_FILES);
    return discard_status;
  }

  // Step 3: update version files. We need to update both the V1 and V2
  // version files.
  auto write_version_status = version_util::WriteV1Version(
      *filesystem_, /*version_file_dir=*/options_.base_dir(),
      version_util::GetVersionInfoFromProto(current_version_proto));
  if (!write_version_status.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::WRITE_VERSION_FILE);
    return write_version_status;
  }
  write_version_status = version_util::WriteV2Version(
      *filesystem_, /*version_file_dir=*/options_.base_dir(),
      std::make_unique<IcingSearchEngineVersionProto>(
          std::move(current_version_proto)));
  if (!write_version_status.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::WRITE_VERSION_FILE);
    return write_version_status;
  }

  ICING_RETURN_IF_ERROR(InitializeSchemaStore(initialize_stats));

  // Initialize ICU if the data file has been provided.
  libtextclassifier3::Status icu_status =
      absl_ports::InvalidArgumentError("ICU data file path is empty.");
  if (!options_.icu_data_file_absolute_path().empty()) {
    icu_status = icu_data_file_helper::SetUpIcuDataFile(
        options_.icu_data_file_absolute_path());
  }

  bool enable_icu = icu_status.ok();
  TransformStatus(icu_status,
                  initialize_stats->mutable_initialize_icu_data_status());

  // TODO(b/156383798) : Resolve how to specify the locale.
  language_segmenter_factory::SegmenterOptions segmenter_options(
      ULOC_US, jni_cache_.get(), enable_icu);
  StatusProto* icu_segmenter_creation_status = nullptr;
  if (enable_icu) {
    icu_segmenter_creation_status =
        initialize_stats->mutable_icu_segmenter_creation_status();
  }
  auto language_segmenter_or = language_segmenter_factory::Create(
      std::move(segmenter_options), icu_segmenter_creation_status);
  if (!language_segmenter_or.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::LANGUAGE_SEGMENTER_CREATION);
    return std::move(language_segmenter_or).status();
  }
  language_segmenter_ = std::move(language_segmenter_or).ValueOrDie();

  NormalizerRulesConfig normalizer_rules_config;
  normalizer_rules_config.enable_pinyin_normalization =
      feature_flags_.enable_pinyin_transliteration();
  NormalizerOptions normalizer_options(
      /*max_term_byte_size=*/options_.max_token_length(), enable_icu,
      normalizer_rules_config);
  StatusProto* icu_normalizer_creation_status = nullptr;
  if (enable_icu) {
    icu_normalizer_creation_status =
        initialize_stats->mutable_icu_normalizer_creation_status();
  }
  auto normalizer_or = normalizer_factory::Create(
      normalizer_options, icu_normalizer_creation_status);
  if (!normalizer_or.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::NORMALIZER_CREATION);
    return std::move(normalizer_or).status();
  }
  normalizer_ = std::move(normalizer_or).ValueOrDie();

  libtextclassifier3::Status index_init_status;
  bool no_schema_found;
  if (feature_flags_.schema_store_release_cached_proto_after_use()) {
    no_schema_found = !schema_store_->HasSchemaSuccessfullySet();
  } else {
    no_schema_found = absl_ports::IsNotFound(
        schema_store_->GetFileBackedSchemaProto().status());
  }
  if (no_schema_found) {
    // Case 1: schema not found.
    //
    // - The schema was either lost or never set before.
    // - Wipe out the doc store and index directories and initialize them from
    //   scratch.
    const std::string doc_store_dir =
        MakeDocumentDirectoryPath(options_.base_dir());
    const std::string integer_index_dir =
        MakeIntegerIndexWorkingPath(options_.base_dir());
    const std::string qualified_id_join_index_dir =
        MakeQualifiedIdJoinIndexWorkingPath(options_.base_dir());
    const std::string embedding_index_dir =
        MakeEmbeddingIndexWorkingPath(options_.base_dir());
    const std::string blob_store_dir =
        MakeBlobDirectoryPath(options_.base_dir());
    const std::string deletion_store_dir =
        MakeDeletionDirectoryPath(options_.base_dir());

    if (!filesystem_->DeleteDirectoryRecursively(doc_store_dir.c_str()) ||
        !filesystem_->DeleteDirectoryRecursively(index_dir.c_str()) ||
        !IntegerIndex::Discard(*filesystem_, integer_index_dir).ok() ||
        !QualifiedIdJoinIndex::Discard(*filesystem_,
                                       qualified_id_join_index_dir)
             .ok() ||
        !EmbeddingIndex::Discard(*filesystem_, embedding_index_dir).ok() ||
        !filesystem_->DeleteDirectoryRecursively(blob_store_dir.c_str()) ||
        !filesystem_->DeleteDirectoryRecursively(deletion_store_dir.c_str())) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::DISCARD_COMPONENTS);
      return absl_ports::InternalError(absl_ports::StrCat(
          "Could not delete directories: ", index_dir, ", ", integer_index_dir,
          ", ", qualified_id_join_index_dir, ", ", embedding_index_dir, ", ",
          blob_store_dir, ", ", deletion_store_dir, " and ", doc_store_dir));
    }

    // Initialize (empty) blob store.
    auto blob_store_init_status =
        InitializeBlobStore(options_.orphan_blob_time_to_live_ms(),
                            options_.blob_store_compression_level(),
                            options_.blob_store_compression_mem_level());
    if (!blob_store_init_status.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::BLOB_STORE_INSTANTIATION);
      return blob_store_init_status;
    }

    // Initialize (empty) deletion store.
    ICING_RETURN_IF_ERROR(InitializeDeletionStore());

    // Initialize (empty) document store.
    ICING_ASSIGN_OR_RETURN(
        bool document_store_derived_files_regenerated,
        InitializeDocumentStore(
            /*force_recovery_and_revalidate_documents=*/false,
            initialize_stats));

    // Initialize (empty) index.
    index_init_status = InitializeIndex(
        document_store_derived_files_regenerated, initialize_stats);
    if (!index_init_status.ok() && !absl_ports::IsDataLoss(index_init_status)) {
      return index_init_status;
    }

    // Delete the marker file regardless of its existence. Normally when the
    // schema is not found, the marker file should not exist. But in case it
    // does, we should delete it indicating that everything is now in sync.
    filesystem_->DeleteFile(general_marker_filepath.c_str());
  } else if (existing_marker_proto != nullptr ||
             version_state_change != version_util::StateChange::kCompatible) {
    // Case 2: any of the following conditions is true:
    // - Marker file presence: indicates inconsistent state, possibly due to
    //   crash or power loss when we last tried to do some complex operations
    //   (e.g. SetSchema, Optimize).
    // - Incompatible version change: requires some derived files to be rebuilt.
    //
    // In either case, related derived files have already been discarded above.
    // We just need to re-initialize each component here.

    auto blob_store_init_status =
        InitializeBlobStore(options_.orphan_blob_time_to_live_ms(),
                            options_.blob_store_compression_level(),
                            options_.blob_store_compression_mem_level());
    if (!blob_store_init_status.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::BLOB_STORE_INSTANTIATION);
      return blob_store_init_status;
    }

    ICING_RETURN_IF_ERROR(InitializeDeletionStore());

    // Initialize document store. This also rebuilds all derived files in the
    // document store.
    ICING_ASSIGN_OR_RETURN(bool document_store_derived_files_regenerated,
                           InitializeDocumentStore(
                               /*force_recovery_and_revalidate_documents=*/true,
                               initialize_stats));

    index_init_status = InitializeIndex(
        document_store_derived_files_regenerated, initialize_stats);
    if (!index_init_status.ok() && !absl_ports::IsDataLoss(index_init_status)) {
      return index_init_status;
    }

    // Delete the marker file to indicate that everything is now in sync.
    filesystem_->DeleteFile(general_marker_filepath.c_str());

    // Set recovery cause according to the condition.
    InitializeStatsProto::RecoveryCause recovery_cause =
        existing_marker_proto != nullptr
            ? TranslateMarkerProtoToRecoveryCause(*existing_marker_proto)
            : InitializeStatsProto::VERSION_CHANGED;
    initialize_stats->set_schema_store_recovery_cause(recovery_cause);
    initialize_stats->set_document_store_recovery_cause(recovery_cause);
    initialize_stats->set_index_restoration_cause(recovery_cause);
    initialize_stats->set_integer_index_restoration_cause(recovery_cause);
    initialize_stats->set_qualified_id_join_index_restoration_cause(
        recovery_cause);
    initialize_stats->set_embedding_index_restoration_cause(recovery_cause);
  } else {
    // Case 3: normal initialization without version change, but it is still
    //         possible that the feature flags have changed and some derived
    //         files need to be rebuilt.
    //
    // - Incompatible derived files have already been discarded above. We just
    //   need to re-initialize each component here.

    // Initialize blob store.
    auto blob_store_init_status =
        InitializeBlobStore(options_.orphan_blob_time_to_live_ms(),
                            options_.blob_store_compression_level(),
                            options_.blob_store_compression_mem_level());
    if (!blob_store_init_status.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::BLOB_STORE_INSTANTIATION);
      return blob_store_init_status;
    }

    ICING_RETURN_IF_ERROR(InitializeDeletionStore());

    // Initialize document store. This also rebuilds all derived files in the
    // document store.
    ICING_ASSIGN_OR_RETURN(
        bool document_store_derived_files_regenerated,
        InitializeDocumentStore(
            /*force_recovery_and_revalidate_documents=*/false,
            initialize_stats));

    // Initialize index. This also rebuilds all indices.
    index_init_status = InitializeIndex(
        document_store_derived_files_regenerated, initialize_stats);
    if (!index_init_status.ok() && !absl_ports::IsDataLoss(index_init_status)) {
      return index_init_status;
    }

    // Set recovery cause to FEATURE_FLAG_CHANGED according to the calculated
    // required_derived_files_rebuild
    if (required_derived_files_rebuild
            .needs_document_store_derived_files_rebuild) {
      initialize_stats->set_document_store_recovery_cause(
          InitializeStatsProto::FEATURE_FLAG_CHANGED);
    }
    if (required_derived_files_rebuild
            .needs_schema_store_derived_files_rebuild) {
      initialize_stats->set_schema_store_recovery_cause(
          InitializeStatsProto::FEATURE_FLAG_CHANGED);
    }
    if (required_derived_files_rebuild.needs_term_index_rebuild) {
      initialize_stats->set_index_restoration_cause(
          InitializeStatsProto::FEATURE_FLAG_CHANGED);
    }
    if (required_derived_files_rebuild.needs_integer_index_rebuild) {
      initialize_stats->set_integer_index_restoration_cause(
          InitializeStatsProto::FEATURE_FLAG_CHANGED);
    }
    if (required_derived_files_rebuild.needs_qualified_id_join_index_rebuild) {
      initialize_stats->set_qualified_id_join_index_restoration_cause(
          InitializeStatsProto::FEATURE_FLAG_CHANGED);
    }
    if (required_derived_files_rebuild.needs_embedding_index_rebuild) {
      initialize_stats->set_embedding_index_restoration_cause(
          InitializeStatsProto::FEATURE_FLAG_CHANGED);
    }
  }

  if (options_.enable_background_task_scheduler() &&
      task_scheduler_ == nullptr) {
    // Initialize the task scheduler.
    //
    // Note: InitializeMembers may be called by ResetLocked() when put API
    //   fails. In that case, we can still use the existing task_scheduler_
    //   and no need to re-initialize it.
    task_scheduler_ = SimpleTaskScheduler::Create(*clock_);
  }

  if (status.ok()) {
    status = index_init_status;
  }

  // Call HandleExpiredDocumentsLocked() to handle documents that expire during
  // Icing was off. This function will reschedule another task with the next
  // expiration timestamp if task_scheduler_ is not null (i.e.
  // options_.enable_background_task_scheduler() is true).
  if ((status.ok() || absl_ports::IsDataLoss(status)) &&
      options_.enable_delete_propagation_from()) {
    // Call HandleExpiredDocumentsLocked() to handle documents that expire
    // during Icing was off. This function will reschedule another task with the
    // next expiration timestamp and activate the task.
    //
    // Failing to put a DeletionEvent only logs, since failing here fails
    // initialization, which makes the client reset all data.
    HandleExpiredDocumentsResultProto result = HandleExpiredDocumentsLocked(
        /*ignore_deletion_event_failure=*/true);
    if (result.status().code() != StatusProto::OK) {
      ICING_LOG(ERROR) << "Failed to handle expired documents during "
                          "initialization: "
                       << result.status().message();
      return absl_ports::InternalError(result.status().message());
    }
    initialize_stats->set_next_expiration_timestamp_ms(
        result.next_expiration_timestamp_ms());
  }

  result_state_manager_ = std::make_unique<ResultStateManager>(
      performance_configuration_.max_num_total_hits);

  return status;
}

libtextclassifier3::Status IcingSearchEngine::InitializeSchemaStore(
    InitializeStatsProto* initialize_stats) {
  ICING_RETURN_ERROR_IF_NULL(initialize_stats);

  const std::string schema_store_dir =
      MakeSchemaDirectoryPath(options_.base_dir());
  // Make sure the sub-directory exists
  if (!filesystem_->CreateDirectoryRecursively(schema_store_dir.c_str())) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::SCHEMA_STORE_DIRECTORY_CREATION);
    return absl_ports::InternalError(
        absl_ports::StrCat("Could not create directory: ", schema_store_dir));
  }

  auto schema_store_or =
      SchemaStore::Create(filesystem_.get(), schema_store_dir, clock_.get(),
                          &feature_flags_, initialize_stats);
  if (!schema_store_or.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::SCHEMA_STORE_INSTANTIATION);
    return schema_store_or.status();
  }
  schema_store_ = std::move(schema_store_or).ValueOrDie();

  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status IcingSearchEngine::InitializeDeletionStore() {
  // document_store_ holds a raw pointer to deletion_store_, so it must not
  // outlive the current deletion_store_. It may still exist if a previous
  // initialization failed partway, and is recreated by InitializeDocumentStore
  // right after this anyway. result_state_manager_ depends on document_store_.
  result_state_manager_.reset();
  document_store_.reset();
  deletion_store_.reset();

  const std::string deletion_dir =
      MakeDeletionDirectoryPath(options_.base_dir());
  if (!feature_flags_.enable_offline_observers()) {
    // DeletionEvents may contain user data (namespaces and uris), and Optimize
    // won't purge them while offline observers are disabled, so they must be
    // wiped for privacy (b/592718036). A failure here is retried on the next
    // Initialize(), so don't fail Initialize() over it.
    // On flag reenablement, the deletion history will be missing deletions from
    // when observers were disabled.
    libtextclassifier3::Status discard_status =
        DeletionStore::Discard(*filesystem_, deletion_dir);
    if (!discard_status.ok()) {
      ICING_LOG(WARNING) << "Failed to discard DeletionStore: "
                         << discard_status.error_message();
    }
    return libtextclassifier3::Status::OK;
  }

  // Make sure the sub-directory exists
  if (!filesystem_->CreateDirectoryRecursively(deletion_dir.c_str())) {
    return absl_ports::InternalError(
        absl_ports::StrCat("Could not create directory: ", deletion_dir));
  }

  auto create_result_or = DeletionStore::Create(
      filesystem_.get(), deletion_dir, options_.compression_level(),
      options_.compression_threshold_bytes(), options_.compression_mem_level(),
      feature_flags_.enable_proto_log_compression_mem_level());
  if (!create_result_or.ok()) {
    // The DeletionStore only holds DeletionEvents for offline observers, so
    // rather than failing Initialize() (which causes clients to reset all
    // data), discard the stored DeletionEvents and start with an empty
    // DeletionStore. Note that a DATA_LOSS status must not be propagated
    // either, since callers treat DATA_LOSS as a successful initialization and
    // would skip initializing the rest of Icing.
    ICING_LOG(WARNING) << create_result_or.status().error_message()
                       << "\nFailed to create DeletionStore, discarding all "
                          "DeletionEvents and recreating it.";
    if (!filesystem_->DeleteDirectoryRecursively(deletion_dir.c_str()) ||
        !filesystem_->CreateDirectoryRecursively(deletion_dir.c_str())) {
      return absl_ports::InternalError(
          absl_ports::StrCat("Could not recreate directory: ", deletion_dir));
    }
    create_result_or = DeletionStore::Create(
        filesystem_.get(), deletion_dir, options_.compression_level(),
        options_.compression_threshold_bytes(),
        options_.compression_mem_level(),
        feature_flags_.enable_proto_log_compression_mem_level());
    if (!create_result_or.ok()) {
      // Never propagate DATA_LOSS here, for the reason above.
      return absl_ports::InternalError(absl_ports::StrCat(
          "Failed to recreate DeletionStore: ",
          create_result_or.status().error_message()));
    }
  }
  DeletionStore::CreateResult create_result =
      std::move(create_result_or).ValueOrDie();
  if (create_result.data_loss != DataLoss::NONE) {
    ICING_LOG(WARNING) << "DeletionStore had data loss on initialization.";
  }
  deletion_store_ = std::move(create_result.deletion_store);
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status IcingSearchEngine::OptimizeDeletionStore() {
  if (deletion_store_ == nullptr) {
    return libtextclassifier3::Status::OK;
  }
  int64_t cutoff_timestamp_ms =
      clock_->GetSystemTimeMilliseconds() - kDeletionEventTimeToLiveMs;
  libtextclassifier3::Status status =
      deletion_store_->Optimize(cutoff_timestamp_ms);
  if (deletion_store_->is_initialized()) {
    // Optimize re-initializes deletion_store_, which may require its cutoff to
    // be reset, e.g. if the swapped-in DeletionStoreInfo can't be read.
    ResetDeletionStoreCutoffIfNeeded();
  }
  if (status.ok()) {
    return libtextclassifier3::Status::OK;
  }
  if (deletion_store_->is_initialized()) {
    // deletion_store_ is still usable, so the rest of Icing is unaffected.
    ICING_LOG(WARNING) << "Failed to optimize DeletionStore: "
                       << status.error_message();
    return libtextclassifier3::Status::OK;
  }
  // deletion_store_ can't be used, and it can't be reset here since
  // document_store_ holds a raw pointer to it. Mark Icing as uninitialized, so
  // that no requests are served until Initialize() recreates it.
  ICING_LOG(ERROR) << "Failed to optimize DeletionStore, and it couldn't be "
                      "re-initialized: "
                   << status.error_message();
  initialized_ = false;
  return absl_ports::Annotate(
      absl_ports::InternalError(
          "Failed to optimize DeletionStore, and it couldn't be "
          "re-initialized"),
      status.error_message());
}

libtextclassifier3::StatusOr<bool> IcingSearchEngine::InitializeDocumentStore(
    bool force_recovery_and_revalidate_documents,
    InitializeStatsProto* initialize_stats) {
  ICING_RETURN_ERROR_IF_NULL(initialize_stats);

  const std::string document_dir =
      MakeDocumentDirectoryPath(options_.base_dir());
  // Make sure the sub-directory exists
  if (!filesystem_->CreateDirectoryRecursively(document_dir.c_str())) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::DOCUMENT_STORE_DIRECTORY_CREATION);
    return absl_ports::InternalError(
        absl_ports::StrCat("Could not create directory: ", document_dir));
  }

  auto create_result_or = DocumentStore::Create(
      filesystem_.get(), document_dir, clock_.get(), schema_store_.get(),
      &feature_flags_, force_recovery_and_revalidate_documents,
      /*pre_mapping_fbv=*/false, /*use_persistent_hash_map=*/true,
      options_.compression_level(), options_.compression_threshold_bytes(),
      options_.compression_mem_level(), initialize_stats,
      deletion_store_.get());
  if (!create_result_or.ok()) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::DOCUMENT_STORE_INSTANTIATION);
    return std::move(create_result_or).status();
  }
  DocumentStore::CreateResult create_result =
      std::move(create_result_or).ValueOrDie();

  document_store_ = std::move(create_result.document_store);
  ResetDeletionStoreCutoffIfNeeded();
  return create_result.derived_files_regenerated;
}

void IcingSearchEngine::ResetDeletionStoreCutoffIfNeeded() {
  if (deletion_store_ == nullptr || document_store_ == nullptr ||
      !deletion_store_->cutoff_needs_reset()) {
    return;
  }
  // The DeletionStore is new or lost DeletionEvents without knowing their
  // deletion timestamps. The last issued timestamp is at or after every
  // timestamp that was persisted, including deletion timestamps.
  //
  // TODO(b/592717561): This isn't an upper bound in every case, so callers may
  // not be told that deletions are missing:
  //   - After a crash, timestamps issued since the last persist may be newer
  //     than the restored last issued timestamp.
  //   - After Reset(), the schema-lost wipe in Initialize(), or the
  //     failed-init wipe in CheckInitMarkerFile(), the DocumentStore is new,
  //     so the last issued timestamp is 0, but callers may still hold tokens
  //     from before the wipe.
  //   - Deletions made while offline observers were disabled are never
  //     recorded (see also b/592718036).
  libtextclassifier3::Status reset_status =
      deletion_store_->ResetCutoff(document_store_->last_issued_timestamp_ms());
  if (!reset_status.ok()) {
    // The new cutoff is still used, so the rest of Icing is unaffected.
    ICING_LOG(WARNING) << "Failed to persist the DeletionStore cutoff: "
                       << reset_status.error_message();
  }
}

libtextclassifier3::Status IcingSearchEngine::InitializeBlobStore(
    int64_t orphan_blob_time_to_live_ms, int32_t blob_store_compression_level,
    int32_t blob_store_compression_mem_level) {
  std::string blob_dir = MakeBlobDirectoryPath(options_.base_dir());
  // Make sure the sub-directory exists
  if (!filesystem_->CreateDirectoryRecursively(blob_dir.c_str())) {
    return absl_ports::InternalError(
        absl_ports::StrCat("Could not create directory: ", blob_dir));
  }

  ICING_ASSIGN_OR_RETURN(
      auto blob_store_or,
      BlobStore::Create(filesystem_.get(), blob_dir, clock_.get(),
                        orphan_blob_time_to_live_ms,
                        blob_store_compression_level,
                        blob_store_compression_mem_level,
                        options_.manage_blob_files(), &feature_flags_));
  blob_store_ = std::make_unique<BlobStore>(std::move(blob_store_or));
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status IcingSearchEngine::InitializeIndex(
    bool document_store_derived_files_regenerated,
    InitializeStatsProto* initialize_stats) {
  ICING_RETURN_ERROR_IF_NULL(initialize_stats);

  const std::string index_dir = MakeIndexDirectoryPath(options_.base_dir());
  // Make sure the sub-directory exists
  if (!filesystem_->CreateDirectoryRecursively(index_dir.c_str())) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::TERM_INDEX_DIRECTORY);
    return absl_ports::InternalError(
        absl_ports::StrCat("Could not create directory: ", index_dir));
  }
  Index::Options index_options(index_dir, options_.index_merge_size(),
                               options_.lite_index_sort_size());

  // Term index
  InitializeStatsProto::RecoveryCause index_recovery_cause;
  auto index_or = Index::Create(index_options, filesystem_.get(),
                                icing_filesystem_.get(), &feature_flags_);
  if (!index_or.ok()) {
    if (!filesystem_->DeleteDirectoryRecursively(index_dir.c_str()) ||
        !filesystem_->CreateDirectoryRecursively(index_dir.c_str())) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::TERM_INDEX_DIRECTORY);
      return absl_ports::InternalError(
          absl_ports::StrCat("Could not recreate directory: ", index_dir));
    }

    index_recovery_cause = InitializeStatsProto::IO_ERROR;

    // Try recreating it from scratch and re-indexing everything.
    index_or = Index::Create(index_options, filesystem_.get(),
                             icing_filesystem_.get(), &feature_flags_);
    if (!index_or.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::TERM_INDEX_INSTANTIATION);
      return std::move(index_or).status();
    }
    index_ = std::move(index_or).ValueOrDie();
  } else {
    // Index was created fine.
    index_ = std::move(index_or).ValueOrDie();
    // If a recover does have to happen, then it must be because the index is
    // out of sync with the document store.
    index_recovery_cause = InitializeStatsProto::INCONSISTENT_WITH_GROUND_TRUTH;
  }

  // Integer index
  std::string integer_index_dir =
      MakeIntegerIndexWorkingPath(options_.base_dir());
  InitializeStatsProto::RecoveryCause integer_index_recovery_cause;
  auto integer_index_or =
      IntegerIndex::Create(*filesystem_, integer_index_dir,
                           options_.integer_index_bucket_split_threshold(),
                           options_.pre_mapping_fbv());
  if (!integer_index_or.ok()) {
    auto discard_status =
        IntegerIndex::Discard(*filesystem_, integer_index_dir);
    if (!discard_status.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::INTEGER_INDEX_DIRECTORY);
      return discard_status;
    }

    integer_index_recovery_cause = InitializeStatsProto::IO_ERROR;

    // Try recreating it from scratch and re-indexing everything.
    integer_index_or =
        IntegerIndex::Create(*filesystem_, std::move(integer_index_dir),
                             options_.integer_index_bucket_split_threshold(),
                             options_.pre_mapping_fbv());
    if (!integer_index_or.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::INTEGER_INDEX_INSTANTIATION);
      return std::move(integer_index_or).status();
    }
    integer_index_ = std::move(integer_index_or).ValueOrDie();
  } else {
    // Integer index was created fine.
    integer_index_ = std::move(integer_index_or).ValueOrDie();
    // If a recover does have to happen, then it must be because the index is
    // out of sync with the document store.
    integer_index_recovery_cause =
        InitializeStatsProto::INCONSISTENT_WITH_GROUND_TRUTH;
  }

  // Qualified id join index
  std::string qualified_id_join_index_dir =
      MakeQualifiedIdJoinIndexWorkingPath(options_.base_dir());
  InitializeStatsProto::RecoveryCause qualified_id_join_index_recovery_cause;
  auto qualified_id_join_index_or = CreateQualifiedIdJoinIndex(
      *filesystem_, qualified_id_join_index_dir, options_, feature_flags_);
  if (!qualified_id_join_index_or.ok()) {
    auto discard_status = QualifiedIdJoinIndex::Discard(
        *filesystem_, qualified_id_join_index_dir);
    if (!discard_status.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::
              QUALIFIED_ID_JOIN_INDEX_DIRECTORY);
      return discard_status;
    }

    qualified_id_join_index_recovery_cause = InitializeStatsProto::IO_ERROR;

    // Try recreating it from scratch and rebuild everything.
    qualified_id_join_index_or = CreateQualifiedIdJoinIndex(
        *filesystem_, std::move(qualified_id_join_index_dir), options_,
        feature_flags_);
    if (!qualified_id_join_index_or.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::
              QUALIFIED_ID_JOIN_INDEX_INSTANTIATION);
      return std::move(qualified_id_join_index_or).status();
    }
    qualified_id_join_index_ =
        std::move(qualified_id_join_index_or).ValueOrDie();
  } else {
    // Qualified id join index was created fine.
    qualified_id_join_index_ =
        std::move(qualified_id_join_index_or).ValueOrDie();
    // If a recover does have to happen, then it must be because the index is
    // out of sync with the document store.
    qualified_id_join_index_recovery_cause =
        InitializeStatsProto::INCONSISTENT_WITH_GROUND_TRUTH;
  }

  // Embedding index
  const std::string embedding_dir =
      MakeEmbeddingIndexWorkingPath(options_.base_dir());
  InitializeStatsProto::RecoveryCause embedding_index_recovery_cause;
  auto embedding_index_or = EmbeddingIndex::Create(
      filesystem_.get(), embedding_dir, clock_.get(), &feature_flags_,
      options_.embedding_index_num_shards());
  if (!embedding_index_or.ok()) {
    auto discard_status = EmbeddingIndex::Discard(*filesystem_, embedding_dir);
    if (!discard_status.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::EMBEDDING_INDEX_DIRECTORY);
      return discard_status;
    }

    embedding_index_recovery_cause = InitializeStatsProto::IO_ERROR;

    // Try recreating it from scratch and re-indexing everything.
    embedding_index_or = EmbeddingIndex::Create(
        filesystem_.get(), embedding_dir, clock_.get(), &feature_flags_,
        options_.embedding_index_num_shards());
    if (!embedding_index_or.ok()) {
      initialize_stats->set_failure_stage(
          InitializeStatsProto::FailureStage::EMBEDDING_INDEX_INSTANTIATION);
      return std::move(embedding_index_or).status();
    }
    embedding_index_ = std::move(embedding_index_or).ValueOrDie();
  } else {
    // Embedding index was created fine.
    embedding_index_ = std::move(embedding_index_or).ValueOrDie();
    // If a recover does have to happen, then it must be because the index is
    // out of sync with the document store.
    embedding_index_recovery_cause =
        InitializeStatsProto::INCONSISTENT_WITH_GROUND_TRUTH;
  }

  std::unique_ptr<Timer> restore_timer = clock_->GetNewTimer();
  IndexRestorationResult restore_result = RestoreIndexIfNeeded();
  if (restore_result.has_index_restored ||
      restore_result.has_integer_index_restored ||
      restore_result.has_qualified_id_join_index_restored ||
      restore_result.has_embedding_index_restored) {
    initialize_stats->set_index_restoration_latency_ms(
        restore_timer->GetElapsedMilliseconds());
    initialize_stats->set_num_failed_reindexed_documents(
        restore_result.num_failed_reindexed_documents);

    if (restore_result.has_index_restored) {
      initialize_stats->set_index_restoration_cause(index_recovery_cause);
    }
    if (restore_result.has_integer_index_restored) {
      initialize_stats->set_integer_index_restoration_cause(
          integer_index_recovery_cause);
    }
    if (restore_result.has_qualified_id_join_index_restored) {
      initialize_stats->set_qualified_id_join_index_restoration_cause(
          qualified_id_join_index_recovery_cause);
    }
    if (restore_result.has_embedding_index_restored) {
      initialize_stats->set_embedding_index_restoration_cause(
          embedding_index_recovery_cause);
    }
  }
  if (!restore_result.status.ok() &&
      !absl_ports::IsDataLoss(restore_result.status)) {
    initialize_stats->set_failure_stage(
        InitializeStatsProto::FailureStage::RESTORE_INDEX);
  }
  return restore_result.status;
}

SetSchemaResultProto IcingSearchEngine::SetSchema(
    const SchemaProto& new_schema, bool ignore_errors_and_delete_documents) {
  return SetSchema(SchemaProto(new_schema), ignore_errors_and_delete_documents);
}

SetSchemaResultProto IcingSearchEngine::SetSchema(
    SchemaProto&& new_schema, bool ignore_errors_and_delete_documents) {
  SetSchemaRequestProto set_schema_request;
  *set_schema_request.mutable_schema() = std::move(new_schema);
  set_schema_request.set_ignore_errors_and_delete_documents(
      ignore_errors_and_delete_documents);
  SetSchemaResultProto result_proto = SetSchema(std::move(set_schema_request));
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

SetSchemaResultProto IcingSearchEngine::SetSchema(
    SetSchemaRequestProto&& set_schema_request) {
  ICING_VLOG(1) << "Setting new Schema";

  SetSchemaResultProto result_proto;
  SetSchemaStatsProto* set_schema_stats =
      result_proto.mutable_set_schema_stats();
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::unique_lock l(&mutex_);
  ScopedTimer overall_timer(clock_->GetNewTimer(),
                            [&set_schema_stats](int64_t t) {
                              set_schema_stats->set_overall_latency_ms(t);
                            });
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();

  auto lost_previous_schema_or = LostPreviousSchema();
  if (!lost_previous_schema_or.ok()) {
    TransformStatus(lost_previous_schema_or.status(), result_status);
    return result_proto;
  }
  bool lost_previous_schema = lost_previous_schema_or.ValueOrDie();

  // Create the marker file indicating that we are going to apply a schema
  // change.
  // Normally it will be deleted when we return from this function, but if Icing
  // crashes or loses power while updating the schema and other files, then the
  // marker file will remain. During initialization when restarting, we will
  // detect the marker file and rebuild all derived files to recover from any
  // inconsistent state that may have been caused by the incomplete SetSchema.
  std::string marker_filepath = MakeGeneralMarkerFilePath(options_.base_dir());
  libtextclassifier3::StatusOr<std::unique_ptr<MarkerFile>> marker_file_or =
      MarkerFile::Create(
          filesystem_.get(), std::move(marker_filepath),
          IcingSearchEngineMarkerProto::OperationType::SET_SCHEMA);
  if (!marker_file_or.ok()) {
    TransformStatus(marker_file_or.status(), result_status);
    return result_proto;
  }
  std::unique_ptr<MarkerFile> marker_file =
      std::move(marker_file_or).ValueOrDie();

  auto set_schema_result_or =
      schema_store_->SetSchema(std::move(set_schema_request));
  if (!set_schema_result_or.ok()) {
    TransformStatus(set_schema_result_or.status(), result_status);
    return result_proto;
  }
  SchemaStore::SetSchemaResult set_schema_result =
      std::move(set_schema_result_or).ValueOrDie();

  for (const std::string& deleted_type :
       set_schema_result.schema_types_deleted_by_name) {
    result_proto.add_deleted_schema_types(deleted_type);
  }

  for (const std::string& incompatible_type :
       set_schema_result.schema_types_incompatible_by_name) {
    result_proto.add_incompatible_schema_types(incompatible_type);
  }

  for (const std::string& new_type :
       set_schema_result.schema_types_new_by_name) {
    result_proto.add_new_schema_types(std::move(new_type));
  }

  for (const std::string& compatible_type :
       set_schema_result.schema_types_changed_fully_compatible_by_name) {
    result_proto.add_fully_compatible_changed_schema_types(
        std::move(compatible_type));
  }

  bool term_index_incompatible =
      !set_schema_result.schema_types_term_index_incompatible_by_name.empty();
  bool integer_index_incompatible =
      !set_schema_result.schema_types_integer_index_incompatible_by_name
           .empty();
  bool embedding_index_incompatible =
      !set_schema_result.schema_types_embedding_index_incompatible_by_name
           .empty();
  bool any_index_incompatible = term_index_incompatible ||
                                integer_index_incompatible ||
                                embedding_index_incompatible;
  if (any_index_incompatible) {
    std::unordered_set<std::string> index_incompatible_types;
    for (const auto* incompatible_types :
         {&set_schema_result.schema_types_term_index_incompatible_by_name,
          &set_schema_result.schema_types_integer_index_incompatible_by_name,
          &set_schema_result
               .schema_types_embedding_index_incompatible_by_name}) {
      index_incompatible_types.insert(incompatible_types->begin(),
                                      incompatible_types->end());
    }
    for (const std::string& type : index_incompatible_types) {
      result_proto.add_index_incompatible_changed_schema_types(type);
    }
  }

  // Join index is incompatible and needs rebuild if:
  // - Any schema type is join incompatible.
  // - OR existing schema type id assignment has changed, since join index
  //   stores schema type id (+ joinable property path) as a key to group join
  //   data.
  bool join_incompatible =
      !set_schema_result.schema_types_join_incompatible_by_name.empty();

  for (const std::string& join_incompatible_type :
       set_schema_result.schema_types_join_incompatible_by_name) {
    result_proto.add_join_incompatible_changed_schema_types(
        std::move(join_incompatible_type));
  }

  set_schema_stats->set_schema_store_set_schema_latency_ms(
      overall_timer.timer().GetElapsedMilliseconds());
  set_schema_stats->set_schema_proto_byte_size(
      set_schema_result.set_schema_stats.schema_proto_byte_size);
  set_schema_stats->set_schema_store_reinitialization_latency_ms(
      set_schema_result.set_schema_stats
          .schema_reinitialization_latency_ms);

  libtextclassifier3::Status status;
  if (set_schema_result.success) {
    // - No need to manually persist the schema file since
    //   SchemaStore::SetSchema already handles schema store file persistence
    //   internally.
    // - We just need to detect ground truth and derived files changes from the
    //   document store and indices.
    bool needs_flush = false;

    // Update document store if necessary.
    std::optional<DocumentStore::UpdateSchemaStoreResult> update_result;
    if (lost_previous_schema) {
      ScopedTimer update_schema_store_timer(
          clock_->GetNewTimer(), [&set_schema_stats](int64_t t) {
            set_schema_stats->set_document_store_update_schema_latency_ms(t);
          });
      // No previous schema to calculate a diff against. We have to go through
      // and revalidate all the Documents in the DocumentStore
      auto update_result_or =
          document_store_->UpdateSchemaStore(schema_store_.get());
      if (!update_result_or.ok()) {
        TransformStatus(update_result_or.status(), result_status);
        return result_proto;
      }
      update_result =
          std::make_optional(std::move(update_result_or).ValueOrDie());
    } else if (!set_schema_result.old_schema_type_ids_changed.empty() ||
               !set_schema_result.schema_types_incompatible_by_id.empty() ||
               !set_schema_result.schema_types_deleted_by_id.empty()) {
      ScopedTimer optimized_update_schema_store_timer(
          clock_->GetNewTimer(), [&set_schema_stats](int64_t t) {
            set_schema_stats
                ->set_document_store_optimized_update_schema_latency_ms(t);
          });
      auto update_result_or = document_store_->OptimizedUpdateSchemaStore(
          schema_store_.get(), set_schema_result);
      if (!update_result_or.ok()) {
        TransformStatus(update_result_or.status(), result_status);
        return result_proto;
      }
      update_result =
          std::make_optional(std::move(update_result_or).ValueOrDie());
    }

    int total_deleted_docs = 0;
    {
      // Restore indices if needed.
      ScopedTimer index_restoration_timer(
          clock_->GetNewTimer(), [&set_schema_stats](int64_t t) {
            set_schema_stats->set_index_restoration_latency_ms(t);
          });

      if (lost_previous_schema ||
          (!options_.enable_fine_grained_index_rebuild() &&
           any_index_incompatible)) {
        // Unconditionally clear all search indices (term, integer, embedding)
        // when either:
        // 1. We lost the previous schema (no baseline to diff against), or
        // 2. Fine-grained rebuild is disabled and any index is incompatible.
        status = ClearSearchIndices();
        if (!status.ok()) {
          TransformStatus(status, result_status);
          return result_proto;
        }
      } else if (options_.enable_fine_grained_index_rebuild()) {
        if (term_index_incompatible) {
          status = index_->Reset();
          if (!status.ok()) {
            TransformStatus(status, result_status);
            return result_proto;
          }
        }
        if (integer_index_incompatible) {
          status = integer_index_->Clear();
          if (!status.ok()) {
            TransformStatus(status, result_status);
            return result_proto;
          }
        }
        if (embedding_index_incompatible) {
          status = embedding_index_->Clear();
          if (!status.ok()) {
            TransformStatus(status, result_status);
            return result_proto;
          }
        }
      }

      if (lost_previous_schema || join_incompatible) {
        // Clears join indices
        status = ClearJoinIndices();
        if (!status.ok()) {
          TransformStatus(status, result_status);
          return result_proto;
        }
      }

      if (lost_previous_schema || any_index_incompatible || join_incompatible) {
        needs_flush = true;

        IndexRestorationResult restore_result = RestoreIndexIfNeeded();
        result_proto.set_has_term_index_restored(
            restore_result.has_index_restored);
        result_proto.set_has_integer_index_restored(
            restore_result.has_integer_index_restored);
        result_proto.set_has_qualified_id_join_index_restored(
            restore_result.has_qualified_id_join_index_restored);
        result_proto.set_has_embedding_index_restored(
            restore_result.has_embedding_index_restored);
        // DATA_LOSS means that we have successfully re-added content to the
        // index. Some indexed content was lost, but otherwise the index is in a
        // valid state and can be queried.
        if (!restore_result.status.ok() &&
            !absl_ports::IsDataLoss(restore_result.status)) {
          TransformStatus(restore_result.status, result_status);
          return result_proto;
        }

        total_deleted_docs += restore_result.num_deleted_documents;
      }
    }

    // Update schema store may trigger document revalidation and deletion for
    // incompatible documents. Propagate deletion if necessary, AFTER rebuilding
    // the join index.
    if (update_result.has_value()) {
      if (options_.enable_delete_propagation_from()) {
        std::unordered_set<DocumentId> deleted_doc_ids =
            update_result->deleted_doc_group_info.GetAllDocumentIds();

        // Evaluate delete propagation.
        auto child_deleted_group_info_or = PropagateDelete(
            /*deleted_document_ids=*/deleted_doc_ids, current_time_ms);
        if (!child_deleted_group_info_or.ok()) {
          TransformStatus(child_deleted_group_info_or.status(), result_status);
          return result_proto;
        }
        DocumentGroupInfo child_deleted_group_info =
            std::move(child_deleted_group_info_or).ValueOrDie();

        total_deleted_docs += static_cast<int>(
            update_result->deleted_doc_group_info.GetTotalNumDocs() +
            child_deleted_group_info.GetTotalNumDocs());
      } else {
        // If the flag is off, then update_result->deleted_doc_group_info is
        // unset, so fall back to use deleted_document_count.
        total_deleted_docs += update_result->deleted_document_count;
      }

      needs_flush |= update_result->derived_files_changed;
    }

    // TODO(b/384947619): report all metadata of deleted documents to
    //   SetSchemaResultProto for observer.
    result_proto.set_deleted_document_count(total_deleted_docs);
    // Deleting documents always mutates DocumentStore derived files (in
    // addition to the ground truth), so RECOVERY_PROOF is required rather than
    // LITE.
    needs_flush |= (total_deleted_docs > 0);

    if (!set_schema_result.schema_types_scorable_property_inconsistent_by_id
             .empty()) {
      needs_flush = true;

      ScopedTimer scorable_property_cache_regeneration_timer(
          clock_->GetNewTimer(), [&set_schema_stats](int64_t t) {
            set_schema_stats
                ->set_scorable_property_cache_regeneration_latency_ms(t);
          });
      for (const std::string& scorable_property_incompatible_type :
           set_schema_result
               .schema_types_scorable_property_inconsistent_by_name) {
        result_proto.add_scorable_property_incompatible_changed_schema_types(
            scorable_property_incompatible_type);
      }
      status = document_store_->RegenerateScorablePropertyCache(
          set_schema_result.schema_types_scorable_property_inconsistent_by_id);
      if (!status.ok()) {
        TransformStatus(status, result_status);
        return result_proto;
      }
    }

    result_status->set_code(StatusProto::OK);
    if (needs_flush) {
      result_proto.set_needs_persist_type(PersistType::RECOVERY_PROOF);
    } else {
      result_proto.set_needs_persist_type(PersistType::UNKNOWN);
    }
  } else {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("Schema is incompatible.");
  }

  // TODO(b/439850795): write database stableness log for SET_SCHEMA only if
  //   the database has been changed.
  WriteDatabaseStablenessLog(IcingApiCallType::SET_SCHEMA);

  return result_proto;
}

GetSchemaResultProto IcingSearchEngine::GetSchema() {
  GetSchemaResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  if (!feature_flags_.enable_schema_definition_deduping() &&
      !feature_flags_.schema_store_release_cached_proto_after_use()) {
    // When schema definition deduping is disabled, GetFileBackedSchemaProto
    // returns the full schema proto with all the properties.
    auto schema_or = schema_store_->GetFileBackedSchemaProto();
    if (!schema_or.ok()) {
      TransformStatus(schema_or.status(), result_status);
      return result_proto;
    }

    result_status->set_code(StatusProto::OK);
    *result_proto.mutable_schema() = *std::move(schema_or).ValueOrDie();
    return result_proto;
  } else {
    auto schema_or = schema_store_->GetFullSchemaProto();
    if (!schema_or.ok()) {
      TransformStatus(schema_or.status(), result_status);
      return result_proto;
    }

    result_status->set_code(StatusProto::OK);
    *result_proto.mutable_schema() = std::move(schema_or).ValueOrDie();
    return result_proto;
  }
}

GetSchemaResultProto IcingSearchEngine::GetSchema(std::string_view database) {
  GetSchemaResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  libtextclassifier3::StatusOr<SchemaProto> schema =
      schema_store_->GetSchema(std::string(database));
  if (!schema.ok()) {
    TransformStatus(schema.status(), result_status);
    return result_proto;
  }

  result_status->set_code(StatusProto::OK);
  *result_proto.mutable_schema() = std::move(schema).ValueOrDie();
  return result_proto;
}

GetSchemaTypeResultProto IcingSearchEngine::GetSchemaType(
    std::string_view schema_type) {
  GetSchemaTypeResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  if (!feature_flags_.enable_schema_definition_deduping()) {
    auto type_config_or =
        schema_store_->GetSchemaTypeConfigPointer(schema_type);
    if (!type_config_or.ok()) {
      TransformStatus(type_config_or.status(), result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    result_status->set_code(StatusProto::OK);
    *result_proto.mutable_schema_type_config() = *(type_config_or.ValueOrDie());
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  } else {
    auto type_config_or = schema_store_->GetSchemaTypeConfigHolder(schema_type);
    if (!type_config_or.ok()) {
      TransformStatus(type_config_or.status(), result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }
    result_status->set_code(StatusProto::OK);
    *result_proto.mutable_schema_type_config() =
        type_config_or.ValueOrDie().ToSchemaTypeConfigProto();
    result_proto.mutable_schema_type_config()->clear_properties_digest();
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }
}

BatchPutResultProto IcingSearchEngine::BatchPut(
    PutDocumentRequest&& put_document_request) {
  BatchPutResultProto batch_put_result_proto;

  absl_ports::unique_lock l(&mutex_);  // Acquire lock once for the batch

  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();

  for (DocumentProto& document_proto :
       *(put_document_request.mutable_documents())) {
    // Check `initialized_` inside the loop because a previous iteration's
    // PutLocked() can invalidate the Icing search engine. For example, a
    // catastrophic error (e.g. out of storage space) can trigger a Database
    // Wipeout via ResetLocked().
    if (!initialized_) {
      PutResultProto* put_result =
          batch_put_result_proto.mutable_put_result_protos()->Add();
      put_result->set_uri(document_proto.uri());
      put_result->mutable_status()->set_code(StatusProto::FAILED_PRECONDITION);
    } else {
      batch_put_result_proto.mutable_put_result_protos()->Add(
          PutLocked(std::move(document_proto),
                    current_time_ms));  // Call the locked version
    }
  }

  if (!initialized_) {
    batch_put_result_proto.mutable_status()->set_message(
        "IcingSearchEngine has not been initialized!");
    batch_put_result_proto.mutable_status()->set_code(
        StatusProto::FAILED_PRECONDITION);
    batch_put_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return batch_put_result_proto;
  }

  WriteDatabaseStablenessLog(IcingApiCallType::BATCH_PUT);

  if (options_.auto_flush() &&
      put_document_request.persist_type() == PersistType::UNKNOWN) {
    // If auto_flush is enabled, override the persist type to RECOVERY_PROOF
    // when type is not set
    put_document_request.set_persist_type(PersistType::RECOVERY_PROOF);
  }

  if (put_document_request.persist_type() != PersistType::UNKNOWN) {
    PersistToDiskAndTransformStatusLocked(
        put_document_request.persist_type(),
        batch_put_result_proto.mutable_persist_to_disk_result_proto());
  }

  batch_put_result_proto.mutable_status()->set_code(StatusProto::OK);
  batch_put_result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return batch_put_result_proto;
}

PutResultProto IcingSearchEngine::Put(const DocumentProto& document) {
  return Put(DocumentProto(document));
}

PutResultProto IcingSearchEngine::Put(DocumentProto&& document) {
  absl_ports::unique_lock l(&mutex_);
  ICING_VLOG(1) << "Writing document to document store";

  if (!initialized_) {
    PutResultProto result_proto;
    result_proto.set_uri(document.uri());
    StatusProto* result_status = result_proto.mutable_status();
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();

  PutResultProto result_proto = PutLocked(std::move(document), current_time_ms);

  WriteDatabaseStablenessLog(IcingApiCallType::PUT);
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

// PutLocked to be called when mutex_ is already held.
PutResultProto IcingSearchEngine::PutLocked(DocumentProto&& document,
                                            int64_t current_time_ms) {
  PutResultProto result_proto;
  result_proto.set_uri(document.uri());

  StatusProto* result_status = result_proto.mutable_status();
  PutDocumentStatsProto* put_document_stats =
      result_proto.mutable_put_document_stats();
  ScopedTimer put_timer(clock_->GetNewTimer(), [put_document_stats](int64_t t) {
    put_document_stats->set_latency_ms(t);
  });

  // Lock must be acquired before validation because the DocumentStore uses
  // the schema file to validate, and the schema could be changed in
  // SetSchema() which is protected by the same mutex.
  // NO LOCK ACQUISITION HERE - mutex_ is already held.

  // Set the timestamps before tokenizing, since the tokenized document refers
  // to the document proto and is still used for indexing after the put.
  if (feature_flags_.enable_offline_observers()) {
    libtextclassifier3::Status set_timestamps_status =
        document_store_->SetDocumentOperationTimestamps(&document);
    if (!set_timestamps_status.ok()) {
      TransformStatus(set_timestamps_status, result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }
  } else {
    document.clear_last_update_timestamp_ms();
    document.clear_original_creation_timestamp_ms();
  }

  auto tokenized_document_or =
      PrepareDocumentsForIndexing(std::move(document), current_time_ms);
  if (!tokenized_document_or.ok()) {
    TransformStatus(tokenized_document_or.status(), result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }
  TokenizedDocument tokenized_document(
      std::move(tokenized_document_or).ValueOrDie());

  auto put_result_or = document_store_->Put(
      tokenized_document.document_wrapper(), put_document_stats);
  if (!put_result_or.ok()) {
    // TODO(b/384947619): revisit here if it is document replacement. Determine
    //   which stage of DocumentStore::Put failed and decide whether to delete
    //   the document and run delete propagation.
    TransformStatus(put_result_or.status(), result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }
  DocumentId old_document_id = put_result_or.ValueOrDie().old_document_id;
  DocumentId document_id = put_result_or.ValueOrDie().new_document_id;
  int64_t expiration_timestamp_ms =
      put_result_or.ValueOrDie().expiration_timestamp_ms;
  result_proto.set_was_replacement(put_result_or.ValueOrDie().was_replacement);

  auto data_indexing_handlers_or = CreateDataIndexingHandlers();
  if (!data_indexing_handlers_or.ok()) {
    TransformStatus(data_indexing_handlers_or.status(), result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }
  IndexProcessor index_processor(
      std::move(data_indexing_handlers_or).ValueOrDie(), clock_.get());

  // TODO(b/397769319): Currently, we may do a merge in the middle of a
  // PutBatch. It might be better behavior to instead:
  // - only merge before the last document if the LiteIndex is actually full
  // - merge on the last document if the LiteIndex is full or wants_merge (lower
  //   threshold)
  auto index_status = index_processor.IndexDocument(
      tokenized_document, document_id, old_document_id, put_document_stats);
  if (index_status.ok()) {
    result_proto.set_document_expiration_timestamp_ms(expiration_timestamp_ms);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    if (options_.enable_delete_propagation_from() &&
        task_scheduler_ != nullptr) {
      // Reschedule purging expired document task if:
      // - expiration_timestamp_ms is not INT64_MAX (i.e. the new document never
      //   expires). Note: it is fine to schedule a task with at t = INT64_MAX
      //   since it will never be executed, but let's avoid this edge case.
      // - AND one of the following is true:
      //   - existing_scheduled_time_ms < 0: there was no task scheduled, so we
      //     need to schedule one.
      //   - expiration_timestamp_ms < existing_scheduled_time_ms: the new
      //     document has an expiration time that is earlier than the existing
      //     scheduled.
      int64_t existing_scheduled_time_ms =
          task_scheduler_->GetScheduledTimeMs(kHandleExpiredDocumentsTaskId);
      if (expiration_timestamp_ms < std::numeric_limits<int64_t>::max() &&
          (existing_scheduled_time_ms < 0 ||
           expiration_timestamp_ms < existing_scheduled_time_ms)) {
        task_scheduler_->ScheduleAt(kHandleExpiredDocumentsTaskId,
                                    CreateHandleExpiredDocumentsTask(),
                                    expiration_timestamp_ms);
      }
    }
    if (task_scheduler_ != nullptr &&
        task_scheduler_->GetScheduledTimeMs(kMaintainAnnIndexTaskId) < 0) {
      task_scheduler_->ScheduleAt(kMaintainAnnIndexTaskId,
                                  CreateMaintainAnnIndexTask(),
                                  current_time_ms + kMaintainAnnIndexDelayMs);
    }
  } else if (absl_ports::IsInternal(index_status)) {
    // Getting an internal error from the index could possibly mean that the
    // index is broken. Try to rebuild them to recover.
    ICING_LOG(ERROR) << "Got an internal error from the index. Trying to "
                        "rebuild the index!\n"
                     << index_status.error_message();
    index_status = ClearAllIndices();
    if (index_status.ok()) {
      index_status = RestoreIndexIfNeeded().status;
      if (!index_status.ok()) {
        ICING_LOG(ERROR) << "Failed to reindex documents after a failure of "
                            "indexing a document.";
      }
    } else {
      ICING_LOG(ERROR)
          << "Failed to clear indices after a failure of indexing a document.";
    }
  }

  if (!index_status.ok()) {
    // If we encountered a failure or cannot resolve an internal error while
    // indexing this document, then mark it as deleted. Failing to put a
    // DeletionEvent only logs, since failing to delete wipes out all data.
    libtextclassifier3::Status delete_status =
        document_store_->Delete(document_id, current_time_ms,
                                /*ignore_deletion_event_failure=*/true);
    if (!delete_status.ok()) {
      // This is pretty dire (and, hopefully, unlikely). We can't roll back the
      // document that we just added. Wipeout the whole database.
      ICING_LOG(ERROR) << "Cannot delete the document that is failed to index. "
                          "Wiping out the whole Icing search engine.";
      ResetLocked();
    }
    // TODO(b/384947619): revisit here and decide whether to propagate delete to
    //   all dependents if it is a replacement. We might not be able to rely on
    //   normal delete propagation to remove the dependents here, since the join
    //   index may be broken at this point.
  }

  TransformStatus(index_status, result_status);
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

GetResultProto IcingSearchEngine::Get(const std::string_view name_space,
                                      const std::string_view uri,
                                      const GetResultSpecProto& result_spec) {
  absl_ports::shared_lock l(&mutex_);
  return GetLocked(name_space, uri, result_spec);
}

// GetLocked to be called when mutex_ is already held.
GetResultProto IcingSearchEngine::GetLocked(
    const std::string_view name_space, const std::string_view uri,
    const GetResultSpecProto& result_spec) {
  GetResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  auto document_or = document_store_->Get(name_space, uri);
  if (!document_or.ok()) {
    TransformStatus(document_or.status(), result_status);
    return result_proto;
  }

  DocumentProto document = std::move(document_or).ValueOrDie();
  std::unique_ptr<ProjectionTree> type_projection_tree;
  std::unique_ptr<ProjectionTree> wildcard_projection_tree;
  for (const SchemaStore::ExpandedTypePropertyMask& type_field_mask :
       schema_store_->ExpandTypePropertyMasks(
           result_spec.type_property_masks())) {
    if (type_field_mask.schema_type == document.schema()) {
      type_projection_tree = std::make_unique<ProjectionTree>(type_field_mask);
    } else if (type_field_mask.schema_type ==
               SchemaStore::kSchemaTypeWildcard) {
      wildcard_projection_tree =
          std::make_unique<ProjectionTree>(type_field_mask);
    }
  }

  // Apply projection
  if (type_projection_tree != nullptr) {
    projector::Project(type_projection_tree->root().children, &document);
  } else if (wildcard_projection_tree != nullptr) {
    projector::Project(wildcard_projection_tree->root().children, &document);
  }

  result_status->set_code(StatusProto::OK);
  *result_proto.mutable_document() = std::move(document);
  return result_proto;
}

BatchGetResultProto IcingSearchEngine::BatchGet(
    GetResultSpecProto&& get_result_spec) {
  const std::string& name_space = get_result_spec.namespace_requested();
  BatchGetResultProto batch_get_result_proto;

  if (get_result_spec.num_total_document_bytes_to_return() <= 0) {
    StatusProto* result_status = batch_get_result_proto.mutable_status();
    result_status->set_code(StatusProto::INVALID_ARGUMENT);
    result_status->set_message(
        "num_total_document_bytes_to_return must be greater than 0.");
    return batch_get_result_proto;
  }

  absl_ports::shared_lock l(&mutex_);  // Acquire lock once for the batch

  if (!initialized_) {
    // Handle not initialized case for all documents
    for (const std::string& id : get_result_spec.ids()) {
      GetResultProto* result_proto =
          batch_get_result_proto.mutable_get_result_protos()->Add();
      result_proto->set_uri(id);
      result_proto->mutable_status()->set_code(
          StatusProto::FAILED_PRECONDITION);
    }
    batch_get_result_proto.mutable_status()->set_message(
        "IcingSearchEngine has not been initialized!");
    batch_get_result_proto.mutable_status()->set_code(
        StatusProto::FAILED_PRECONDITION);
    return batch_get_result_proto;
  }

  int32_t total_docs_bytes_so_far = 0;
  bool skip_remaining_docs = false;
  int32_t num_doc_returned = 0;
  for (std::string& id : *get_result_spec.mutable_ids()) {
    if (skip_remaining_docs) {
      // We simply set the status to OUT_OF_SPACE for the remaining docs, even
      // if some docs might be small enough to fit in the result. We are doing
      // this to avoid the worst case that all remaining docs are too big, and
      // we read all of them out but fail to put them in the result.
      GetResultProto result_proto;
      // Id is redundant for a single Get call, so we only set it in BatchGet.
      result_proto.set_uri(std::move(id));
      StatusProto* result_status = result_proto.mutable_status();
      result_status->set_code(StatusProto::ABORTED);
      batch_get_result_proto.mutable_get_result_protos()->Add(
          std::move(result_proto));
      continue;
    }

    // We try to check each doc so smaller docs at the end of the list can
    // still be put into the result.
    GetResultProto result_proto =
        GetLocked(name_space, id, get_result_spec);  // Call locked version
    // Id is redundant for a single Get call, so we only set it in BatchGet.
    result_proto.set_uri(std::move(id));
    if (result_proto.status().code() == StatusProto::OK) {
      // We get the doc successfully. Check if we can add it to the result.
      size_t document_bytes = result_proto.document().ByteSizeLong();
      if (num_doc_returned == 0 ||
          document_bytes <=
              get_result_spec.num_total_document_bytes_to_return() -
                  total_docs_bytes_so_far) {
        total_docs_bytes_so_far += document_bytes;
        ++num_doc_returned;
        // We skip the remaining docs if this 1st doc is already too big.
        // But we always return 1st one no matter how big it is.
        if (document_bytes >
            get_result_spec.num_total_document_bytes_to_return()) {
          skip_remaining_docs = true;
        }
      } else {
        ICING_LOG(INFO) << "Skipping document due to byte size threshold. "
                           "Current num docs: "
                        << num_doc_returned
                        << ", total byte size: " << total_docs_bytes_so_far
                        << ", next doc byte size: " << document_bytes
                        << ", threshold: "
                        << get_result_spec.num_total_document_bytes_to_return();

        result_proto.clear_document();
        StatusProto* result_status = result_proto.mutable_status();
        result_status->set_code(StatusProto::ABORTED);
        // We skip the remaining docs even if there might be smaller docs
        // afterwards. This is to avoid the worst case that all remaining docs
        // are too big, and we read all of them out but fail to put them in the
        // result.
        skip_remaining_docs = true;
      }
    }
    batch_get_result_proto.mutable_get_result_protos()->Add(
        std::move(result_proto));
  }
  batch_get_result_proto.mutable_status()->set_code(
      icing::lib::StatusProto::OK);

  return batch_get_result_proto;
}

ReportUsageResultProto IcingSearchEngine::ReportUsage(
    const UsageReport& usage_report) {
  ReportUsageResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::unique_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  libtextclassifier3::Status status =
      document_store_->ReportUsage(usage_report);

  WriteDatabaseStablenessLog(IcingApiCallType::REPORT_USAGE);

  TransformStatus(status, result_status);
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

GetAllNamespacesResultProto IcingSearchEngine::GetAllNamespaces() {
  GetAllNamespacesResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  std::vector<std::string> namespaces = document_store_->GetAllNamespaces();

  for (const std::string& namespace_ : namespaces) {
    result_proto.add_namespaces(namespace_);
  }

  result_status->set_code(StatusProto::OK);
  return result_proto;
}

DocumentChangeResponseProto IcingSearchEngine::GetDocumentChanges(
    const std::unordered_set<std::string>& schemas,
    const DocumentChangeResponseProto::PaginationToken& page_token) {
  DocumentChangeResponseProto result_proto;

  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    StatusProto* result_status = result_proto.mutable_status();
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }
  if (!feature_flags_.enable_offline_observers()) {
    StatusProto* result_status = result_proto.mutable_status();
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("Offline observers are not enabled.");
    return result_proto;
  }

  int64_t timestamp_ms = page_token.last_sync_timestamp_ms();

  // Each source of changes returns its own page of changes, which are then
  // merged into a single page.
  std::vector<DocumentChangeResult> results;
  // Get added or updated documents.
  libtextclassifier3::StatusOr<DocumentChangeResult> added_or_updated_or =
      document_store_->GetAddedOrUpdatedDocuments(
          timestamp_ms, schemas, kMaxDocumentChangesPerPage,
          clock_->GetSystemTimeMilliseconds());
  if (!added_or_updated_or.ok()) {
    TransformStatus(added_or_updated_or.status(),
                    result_proto.mutable_status());
    return result_proto;
  }
  results.push_back(std::move(added_or_updated_or).ValueOrDie());

  // Get deleted documents.
  if (deletion_store_ == nullptr) {
    // The DeletionStore is always created when offline observers are enabled.
    StatusProto* result_status = result_proto.mutable_status();
    result_status->set_code(StatusProto::INTERNAL);
    result_status->set_message("DeletionStore is not initialized.");
    return result_proto;
  }
  libtextclassifier3::StatusOr<DocumentChangeResult> deleted_or =
      deletion_store_->GetDocumentChanges(timestamp_ms, schemas,
                                          kMaxDocumentChangesPerPage);
  if (!deleted_or.ok()) {
    TransformStatus(deleted_or.status(), result_proto.mutable_status());
    return result_proto;
  }
  results.push_back(std::move(deleted_or).ValueOrDie());
  // Merge the results from the document store and deletion store so that only
  // the first kMaxDocumentChangesPerPage changes by operation timestamp are
  // returned.
  libtextclassifier3::StatusOr<DocumentChangeResult> merged_or =
      MergeDocumentChangeResults(std::move(results),
                                 kMaxDocumentChangesPerPage);
  if (!merged_or.ok()) {
    TransformStatus(merged_or.status(), result_proto.mutable_status());
    return result_proto;
  }
  result_proto =
      BuildDocumentChangeResponse(merged_or.ValueOrDie(), timestamp_ms);
  // Deletions after the cutoff are all in the DeletionStore, so deletions after
  // timestamp_ms can only be missing if timestamp_ms is before the cutoff.
  int64_t deletion_cutoff_timestamp_ms = deletion_store_->cutoff_timestamp_ms();
  if (timestamp_ms < deletion_cutoff_timestamp_ms) {
    result_proto.set_deletion_cutoff_timestamp_ms(deletion_cutoff_timestamp_ms);
  }
  result_proto.mutable_status()->set_code(StatusProto::OK);
  return result_proto;
}

DeleteResultProto IcingSearchEngine::Delete(const std::string_view name_space,
                                            const std::string_view uri) {
  ICING_VLOG(1) << "Deleting document from doc store";

  DeleteResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::unique_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  DeleteStatsProto* delete_stats = result_proto.mutable_delete_stats();
  delete_stats->set_delete_type(DeleteStatsProto::DeleteType::SINGLE);

  libtextclassifier3::Status status;
  libtextclassifier3::Status propagate_delete_status;
  int num_documents_deleted = 0;
  std::unique_ptr<Timer> delete_timer = clock_->GetNewTimer();

  libtextclassifier3::StatusOr<DocumentId> document_id_or =
      document_store_->GetDocumentId(name_space, uri);
  if (!document_id_or.ok()) {
    status = std::move(document_id_or).status();
  } else {
    DocumentId document_id = document_id_or.ValueOrDie();

    // TODO(b/216487496): Implement a more robust version of TC_RETURN_IF_ERROR
    // that can support error logging.
    int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();
    status = document_store_->Delete(document_id, current_time_ms);
    if (status.ok()) {
      ++num_documents_deleted;
    }

    // It is possible that the document has expired and the delete operation
    // fails with NOT_FOUND_ERROR. In this case, we should still propagate the
    // delete operation, regardless of the outcome of the delete operation.
    // TODO(b/384947619): add metadata of propagated documents to
    //   DeleteResultProto for observer.
    libtextclassifier3::StatusOr<DocumentGroupInfo>
        propagated_child_docs_deleted_group_info_or = PropagateDelete(
            /*deleted_document_ids=*/{document_id}, current_time_ms);
    if (propagated_child_docs_deleted_group_info_or.ok()) {
      num_documents_deleted += static_cast<int>(
          propagated_child_docs_deleted_group_info_or.ValueOrDie()
              .GetTotalNumDocs());
    } else {
      propagate_delete_status =
          std::move(propagated_child_docs_deleted_group_info_or).status();
    }
  }
  delete_stats->set_num_documents_deleted(num_documents_deleted);
  delete_stats->set_latency_ms(delete_timer->GetElapsedMilliseconds());

  if (num_documents_deleted > 0) {
    WriteDatabaseStablenessLog(IcingApiCallType::DELETE);
  }

  if (!status.ok()) {
    LogSeverity::Code severity = ERROR;
    if (absl_ports::IsNotFound(status)) {
      severity = DBG;
    }
    ICING_LOG(severity) << status.error_message()
                        << ". Failed to delete Document. namespace: "
                        << name_space << ", uri: " << uri;
    TransformStatus(status, result_status);
    return result_proto;
  }

  if (!propagate_delete_status.ok()) {
    ICING_LOG(ERROR) << propagate_delete_status.error_message()
                     << ". Failed to propagate delete for document. namespace: "
                     << name_space << ", uri: " << uri;
    TransformStatus(propagate_delete_status, result_status);
    return result_proto;
  }

  if (options_.auto_flush()) {
    PersistToDiskAndTransformStatusLocked(
        PersistType::RECOVERY_PROOF,
        result_proto.mutable_persist_to_disk_result_proto());
  }

  result_status->set_code(StatusProto::OK);
  return result_proto;
}

DeleteByNamespaceResultProto IcingSearchEngine::DeleteByNamespace(
    const std::string_view name_space) {
  ICING_VLOG(1) << "Deleting namespace from doc store";

  DeleteByNamespaceResultProto delete_result;
  StatusProto* result_status = delete_result.mutable_status();
  absl_ports::unique_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return delete_result;
  }

  DeleteStatsProto* delete_stats = delete_result.mutable_delete_stats();
  delete_stats->set_delete_type(DeleteStatsProto::DeleteType::NAMESPACE);

  std::unique_ptr<Timer> delete_timer = clock_->GetNewTimer();
  // TODO(b/216487496): Implement a more robust version of TC_RETURN_IF_ERROR
  // that can support error logging.
  DocumentStore::DeleteByGroupResult doc_store_result =
      document_store_->DeleteByNamespace(name_space);
  if (!doc_store_result.status.ok()) {
    ICING_LOG(ERROR) << doc_store_result.status.error_message()
                     << "Failed to delete Namespace: " << name_space;
    TransformStatus(doc_store_result.status, result_status);
    return delete_result;
  }

  WriteDatabaseStablenessLog(IcingApiCallType::DELETE_BY_NAMESPACE);

  if (options_.auto_flush()) {
    PersistToDiskAndTransformStatusLocked(
        PersistType::RECOVERY_PROOF,
        delete_result.mutable_persist_to_disk_result_proto());
  }

  result_status->set_code(StatusProto::OK);
  delete_stats->set_latency_ms(delete_timer->GetElapsedMilliseconds());
  delete_stats->set_num_documents_deleted(doc_store_result.num_docs_deleted);
  return delete_result;
}

DeleteBySchemaTypeResultProto IcingSearchEngine::DeleteBySchemaType(
    const std::string_view schema_type) {
  ICING_VLOG(1) << "Deleting type from doc store";

  DeleteBySchemaTypeResultProto delete_result;
  StatusProto* result_status = delete_result.mutable_status();
  absl_ports::unique_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return delete_result;
  }

  DeleteStatsProto* delete_stats = delete_result.mutable_delete_stats();
  delete_stats->set_delete_type(DeleteStatsProto::DeleteType::SCHEMA_TYPE);

  std::unique_ptr<Timer> delete_timer = clock_->GetNewTimer();
  // TODO(b/216487496): Implement a more robust version of TC_RETURN_IF_ERROR
  // that can support error logging.
  DocumentStore::DeleteByGroupResult doc_store_result =
      document_store_->DeleteBySchemaType(schema_type);
  if (!doc_store_result.status.ok()) {
    ICING_LOG(ERROR) << doc_store_result.status.error_message()
                     << "Failed to delete SchemaType: " << schema_type;
    TransformStatus(doc_store_result.status, result_status);
    return delete_result;
  }

  WriteDatabaseStablenessLog(IcingApiCallType::DELETE_BY_SCHEMA_TYPE);

  if (options_.auto_flush()) {
    PersistToDiskAndTransformStatusLocked(
        PersistType::RECOVERY_PROOF,
        delete_result.mutable_persist_to_disk_result_proto());
  }

  result_status->set_code(StatusProto::OK);
  delete_stats->set_latency_ms(delete_timer->GetElapsedMilliseconds());
  delete_stats->set_num_documents_deleted(doc_store_result.num_docs_deleted);
  return delete_result;
}

DeleteByQueryResultProto IcingSearchEngine::DeleteByQuery(
    const SearchSpecProto& search_spec, bool return_deleted_document_info) {
  ICING_VLOG(1) << "Deleting documents for query " << search_spec.query()
                << " from doc store";

  DeleteByQueryResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::unique_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  DeleteByQueryStatsProto* delete_stats =
      result_proto.mutable_delete_by_query_stats();
  delete_stats->set_query_length(search_spec.query().length());
  delete_stats->set_num_namespaces_filtered(
      search_spec.namespace_filters_size());
  delete_stats->set_num_schema_types_filtered(
      search_spec.schema_type_filters_size());

  ScopedTimer delete_timer(clock_->GetNewTimer(), [delete_stats](int64_t t) {
    delete_stats->set_latency_ms(t);
  });
  libtextclassifier3::Status status =
      ValidateSearchSpec(search_spec, performance_configuration_);
  if (!status.ok()) {
    TransformStatus(status, result_status);
    return result_proto;
  }

  std::unique_ptr<Timer> component_timer = clock_->GetNewTimer();
  // Gets unordered results from query processor
  auto query_processor_or = QueryProcessor::Create(
      index_.get(), integer_index_.get(), embedding_index_.get(),
      language_segmenter_.get(), normalizer_.get(), document_store_.get(),
      schema_store_.get(), /*join_children_fetcher=*/nullptr, clock_.get(),
      &feature_flags_);
  if (!query_processor_or.ok()) {
    TransformStatus(query_processor_or.status(), result_status);
    delete_stats->set_parse_query_latency_ms(
        component_timer->GetElapsedMilliseconds());
    return result_proto;
  }
  std::unique_ptr<QueryProcessor> query_processor =
      std::move(query_processor_or).ValueOrDie();

  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();
  auto query_results_or = query_processor->ParseSearch(
      search_spec, ScoringSpecProto::RankingStrategy::NONE,
      /*get_embedding_match_info=*/false, current_time_ms);
  if (!query_results_or.ok()) {
    TransformStatus(query_results_or.status(), result_status);
    delete_stats->set_parse_query_latency_ms(
        component_timer->GetElapsedMilliseconds());
    return result_proto;
  }
  QueryResults query_results = std::move(query_results_or).ValueOrDie();
  delete_stats->set_parse_query_latency_ms(
      component_timer->GetElapsedMilliseconds());

  ICING_VLOG(2) << "Deleting the docs that matched the query.";
  int num_deleted = 0;
  // A map used to group deleted documents.
  // From the (namespace, type) pair to a list of uris.
  // TODO(b/512989426): migrate to use DocumentGroupInfoProto.
  std::unordered_map<DocumentGroupKey,
                     DeleteByQueryResultProto::DocumentGroupInfo*,
                     DocumentGroupKey::Hasher>
      deleted_info_map;

  component_timer = clock_->GetNewTimer();
  std::unordered_set<DocumentId> deleted_document_ids;
  while (query_results.root_iterator->Advance().ok()) {
    ICING_VLOG(3) << "Deleting doc "
                  << query_results.root_iterator->doc_hit_info().document_id();
    ++num_deleted;
    if (return_deleted_document_info) {
      status = RetrieveAndAddDocumentInfo(
          document_store_.get(), result_proto, deleted_info_map,
          query_results.root_iterator->doc_hit_info().document_id());
      if (!status.ok()) {
        TransformStatus(status, result_status);
        delete_stats->set_document_removal_latency_ms(
            component_timer->GetElapsedMilliseconds());
        // TODO(b/439850795): handle WriteDatabaseStablenessLog for early
        //   return.
        return result_proto;
      }
    }

    // Insert the deleted document id into the set, regardless of whether it has
    // been deleted or expired. This is to ensure that we propagate the delete
    // operation for the document. If the document has already been deleted,
    // then the delete propagation was completed in the previous delete request,
    // and even though we still add the document id to the set, it will not
    // affect the delete propagation.
    //
    // TODO(b/376913014): handle expiry propagation.
    deleted_document_ids.insert(
        query_results.root_iterator->doc_hit_info().document_id());

    status = document_store_->Delete(
        query_results.root_iterator->doc_hit_info().document_id(),
        current_time_ms);
    if (!status.ok()) {
      TransformStatus(status, result_status);
      delete_stats->set_document_removal_latency_ms(
          component_timer->GetElapsedMilliseconds());
      // TODO(b/439850795): handle WriteDatabaseStablenessLog for early return.
      return result_proto;
    }
  }

  // Propagate deletion.
  // TODO(b/384947619): add metadata of propagated documents to
  //   DeleteResultProto for observer.
  libtextclassifier3::StatusOr<DocumentGroupInfo>
      propagated_child_docs_deleted_group_info_or =
          PropagateDelete(deleted_document_ids, current_time_ms);
  if (!propagated_child_docs_deleted_group_info_or.ok()) {
    TransformStatus(propagated_child_docs_deleted_group_info_or.status(),
                    result_status);
    delete_stats->set_document_removal_latency_ms(
        component_timer->GetElapsedMilliseconds());
    // TODO(b/439850795): handle WriteDatabaseStablenessLog for early return.
    return result_proto;
  }
  num_deleted +=
      static_cast<int>(propagated_child_docs_deleted_group_info_or.ValueOrDie()
                           .GetTotalNumDocs());

  if (num_deleted > 0) {
    WriteDatabaseStablenessLog(IcingApiCallType::DELETE_BY_QUERY);
  }

  delete_stats->set_document_removal_latency_ms(
      component_timer->GetElapsedMilliseconds());
  int term_count = 0;
  for (const auto& section_and_terms : query_results.query_terms) {
    term_count += section_and_terms.second.size();
  }
  delete_stats->set_num_terms(term_count);

  if (options_.auto_flush()) {
    PersistToDiskAndTransformStatusLocked(
        PersistType::RECOVERY_PROOF,
        result_proto.mutable_persist_to_disk_result_proto());
  }

  if (num_deleted > 0) {
    result_proto.mutable_status()->set_code(StatusProto::OK);
  } else {
    result_proto.mutable_status()->set_code(StatusProto::NOT_FOUND);
    result_proto.mutable_status()->set_message(
        "No documents matched the query to delete by!");
  }
  delete_stats->set_num_documents_deleted(num_deleted);
  return result_proto;
}

// TODO(b/384947619): remove this function once we fully ramp
// enable_delete_propagation_from.
/*static*/ libtextclassifier3::StatusOr<DocumentGroupInfo>
IcingSearchEngine::PropagateDelete(
    const SchemaStore* schema_store,
    const QualifiedIdJoinIndex* qualified_id_join_index,
    DocumentStore* document_store,
    const std::unordered_set<DocumentId>& deleted_document_ids,
    int64_t current_time_ms, bool enable_delete_propagation_from,
    bool ignore_deletion_event_failure) {
  if (!enable_delete_propagation_from || deleted_document_ids.empty()) {
    // No-op if delete propagation is disabled or no deleted document ids, so
    // return an empty map.
    return DocumentGroupInfo();
  }

  ICING_ASSIGN_OR_RETURN(
      DeletePropagationHandler delete_propagation_handler,
      DeletePropagationHandler::Create(schema_store, qualified_id_join_index,
                                       document_store, current_time_ms));
  return delete_propagation_handler.Handle(deleted_document_ids,
                                           ignore_deletion_event_failure);
}

libtextclassifier3::StatusOr<DocumentGroupInfo>
IcingSearchEngine::PropagateDelete(
    const std::unordered_set<DocumentId>& deleted_document_ids,
    int64_t current_time_ms, bool ignore_deletion_event_failure) {
  return PropagateDelete(
      schema_store_.get(), qualified_id_join_index_.get(),
      document_store_.get(), deleted_document_ids, current_time_ms,
      options_.enable_delete_propagation_from(), ignore_deletion_event_failure);
}

PersistToDiskResultProto IcingSearchEngine::PersistToDisk(
    PersistType::Code persist_type) {
  // Measure the latency of the persist process.
  std::unique_ptr<Timer> persist_timer = clock_->GetNewTimer();

  PersistToDiskResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();
  PersistToDiskStatsProto* persist_stats = result_proto.mutable_persist_stats();

  absl_ports::unique_lock l(&mutex_);

  ICING_LOG(INFO) << "Persisting data to disk with mode "
                  << static_cast<int>(persist_type);

  if (!initialized_) {
    ICING_LOG(WARNING) << "Attempt to persist data to disk for an "
                          "uninitialized IcingSearchEngine.";
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  auto status = PersistToDiskLocked(persist_type, persist_stats);
  if (status.ok()) {
    ICING_LOG(INFO) << "PersistToDisk completed.";
  } else {
    ICING_LOG(ERROR) << "PersistToDisk failed. Error code: "
                     << status.error_code()
                     << ", message: " << status.error_message();
  }
  TransformStatus(status, result_status);
  persist_stats->set_latency_ms(persist_timer->GetElapsedMilliseconds());
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

MaintainAnnIndexResultProto IcingSearchEngine::MaintainAnnIndex(
    const MaintainAnnIndexOptions& options) {
  ICING_LOG(INFO) << "Maintaining ANN index";

  MaintainAnnIndexResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();
  std::unique_ptr<Timer> maintain_timer = clock_->GetNewTimer();

  if (options_.enable_read_during_ann_maintenance()) {
    absl_ports::shared_lock l(&mutex_);
    MaintainAnnIndexLocked(options, maintain_timer.get(), result_status,
                           result_proto);
  } else {
    absl_ports::unique_lock l(&mutex_);
    MaintainAnnIndexLocked(options, maintain_timer.get(), result_status,
                           result_proto);
  }

  // Write database stableness log. This mutates shared state and therefore
  // requires holding the mutex exclusively. The maintenance above may run under
  // a shared lock (when read-during-maintenance is enabled), so we acquire a
  // dedicated exclusive lock here.
  {
    absl_ports::unique_lock l(&mutex_);
    WriteDatabaseStablenessLog(IcingApiCallType::MAINTAIN_ANN_INDEX);
  }
  return result_proto;
}

void IcingSearchEngine::MaintainAnnIndexLocked(
    const MaintainAnnIndexOptions& options, Timer* maintain_timer,
    StatusProto* result_status, MaintainAnnIndexResultProto& result_proto) {
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return;
  }
  if (embedding_index_ == nullptr) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("Embedding search is not enabled!");
    return;
  }
  auto iterations_or = embedding_index_->MaintainAllIvf(
      *document_store_, *schema_store_, options);
  if (iterations_or.ok()) {
    result_proto.set_actual_iterations(iterations_or.ValueOrDie());
  }

  TransformStatus(iterations_or.status(), result_status);
  result_proto.set_latency_ms(maintain_timer->GetElapsedMilliseconds());
}

// Optimizes Icing's storage
//
// Steps:
// 1. Flush data to disk.
// 2. Copy data needed to a tmp directory.
// 3. Swap current directory and tmp directory.
OptimizeResultProto IcingSearchEngine::Optimize() {
  ICING_LOG(INFO) << "Optimizing icing storage";

  OptimizeResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::unique_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  int64_t optimize_start_time_ms = clock_->GetSystemTimeMilliseconds();
  OptimizeStatsProto* optimize_stats = result_proto.mutable_optimize_stats();
  ScopedTimer optimize_timer(
      clock_->GetNewTimer(),
      [optimize_stats](int64_t t) { optimize_stats->set_latency_ms(t); });
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());

  // Read the optimize status and assign previous_optimize_status. This is the
  // time that we last ran optimize.
  // previous_optimize_status will remain as nullptr if we have trouble reading
  // the status or this is the first time that we've ever run.
  std::unique_ptr<OptimizeStatusProto> previous_optimize_status;
  std::string optimize_status_filename =
      absl_ports::StrCat(options_.base_dir(), "/", kOptimizeStatusFilename);
  FileBackedProto<OptimizeStatusProto> optimize_status_file(
      *filesystem_, optimize_status_filename);
  auto optimize_status_or = optimize_status_file.Read();
  if (optimize_status_or.ok()) {
    previous_optimize_status =
        std::make_unique<OptimizeStatusProto>(*optimize_status_or.ValueOrDie());
  }

  // This is only initialized if we successfully read the status file. Skip
  // this step if uninitialized.
  if (previous_optimize_status != nullptr) {
    int64_t time_since_last_optimize_ms = GetTimeSinceLastOptimizeMs(
        optimize_start_time_ms, *previous_optimize_status);
    optimize_stats->set_time_since_last_optimize_ms(
        time_since_last_optimize_ms);
    int64_t last_successful_optimize_run_time_ms =
        previous_optimize_status->last_successful_optimize_run_time_ms();
    optimize_stats->set_time_since_last_successful_optimize_ms(
        optimize_start_time_ms - last_successful_optimize_run_time_ms);
  }

  // Copy the previous optimize status or initialize a default one if we
  // failed to read it.
  std::unique_ptr<OptimizeStatusProto> next_optimize_status =
      previous_optimize_status != nullptr
          ? std::make_unique<OptimizeStatusProto>(*previous_optimize_status)
          : std::make_unique<OptimizeStatusProto>();

  // Write the new optimize start time.
  next_optimize_status->set_last_attempted_optimize_run_time_ms(
      optimize_start_time_ms);
  libtextclassifier3::Status write_status =
      optimize_status_file.Write(std::move(next_optimize_status));
  if (!write_status.ok()) {
    ICING_LOG(ERROR) << "Failed to write optimize status:\n"
                     << write_status.error_message();
  }

  libtextclassifier3::Status status;
  std::unique_ptr<Timer> persist_timer;
  if (!feature_flags_.enable_optimize_improvements()) {
    // Flushes data to disk before doing optimization.
    // This really is not necessary. Therefore, if the improvements flag is
    // enabled, just skip this step.
    PersistToDiskStatsProto* before_optimize_persist_stats =
        optimize_stats->mutable_before_optimize_persist_stats();

    persist_timer = clock_->GetNewTimer();
    status =
        PersistToDiskLocked(PersistType::FULL, before_optimize_persist_stats);
    before_optimize_persist_stats->set_latency_ms(
        persist_timer->GetElapsedMilliseconds());
    if (!status.ok()) {
      TransformStatus(status, result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }
  }

  // Get all expired blob handles. This can be done before the marker file since
  // it is a const function for computing "potentially optimizable blob handles"
  // and won't change any underlying data.
  std::unordered_set<std::string> potentially_optimizable_blob_handles;
  if (blob_store_ != nullptr) {
    potentially_optimizable_blob_handles =
        blob_store_->GetPotentiallyOptimizableBlobHandles();
  }

  // Create the marker file indicating that we are going to optimize.
  // Normally it will be deleted when we return from this function, but if
  // Icing crashes or loses power while optimizing, then the marker file will
  // remain. During initialization when restarting, we will detect the marker
  // file and rebuild all derived files to recover from any inconsistent state
  // that may have been caused by the incomplete optimization.
  std::string marker_filepath = MakeGeneralMarkerFilePath(options_.base_dir());
  libtextclassifier3::StatusOr<std::unique_ptr<MarkerFile>> marker_file_or =
      MarkerFile::Create(filesystem_.get(), marker_filepath,
                         IcingSearchEngineMarkerProto::OperationType::OPTIMIZE);
  if (!marker_file_or.ok()) {
    TransformStatus(marker_file_or.status(), result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }
  std::unique_ptr<MarkerFile> marker_file =
      std::move(marker_file_or).ValueOrDie();

  int64_t before_size = filesystem_->GetDiskUsage(options_.base_dir().c_str());
  optimize_stats->set_storage_size_before(
      Filesystem::SanitizeFileSize(before_size));

  // TODO(b/143646633): figure out if we need to optimize index and doc store
  // at the same time.
  std::unique_ptr<Timer> optimize_doc_store_timer = clock_->GetNewTimer();
  libtextclassifier3::StatusOr<DocumentStore::OptimizeResult>
      optimize_result_or = OptimizeDocumentStore(
          std::move(potentially_optimizable_blob_handles), optimize_stats);
  optimize_stats->set_document_store_optimize_latency_ms(
      optimize_doc_store_timer->GetElapsedMilliseconds());

  if (!optimize_result_or.ok() &&
      !absl_ports::IsDataLoss(optimize_result_or.status())) {
    // The status now is either ABORTED_ERROR or INTERNAL_ERROR.
    // If ABORTED_ERROR, Icing should still be working.
    // If INTERNAL_ERROR, we're having IO errors or other errors that we can't
    // recover from.
    TransformStatus(optimize_result_or.status(), result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  libtextclassifier3::Status doc_store_optimize_result_status =
      optimize_result_or.status();
  if (blob_store_ != nullptr && doc_store_optimize_result_status.ok()) {
    // optimize blob store
    libtextclassifier3::StatusOr<std::vector<std::string>>
        blob_file_names_to_remove_or = blob_store_->Optimize(
            optimize_result_or.ValueOrDie().dead_blob_handles, &feature_flags_);
    if (!blob_file_names_to_remove_or.ok()) {
      TransformStatus(blob_file_names_to_remove_or.status(), result_status);
      return result_proto;
    }
    result_proto.mutable_blob_file_names_to_remove()->Reserve(
        blob_file_names_to_remove_or.ValueOrDie().size());
    for (std::string& blob_file_name_to_remove :
         blob_file_names_to_remove_or.ValueOrDie()) {
      result_proto.add_blob_file_names_to_remove(
          std::move(blob_file_name_to_remove));
    }
  }

  // The status is either OK or DATA_LOSS. The optimized document store is
  // guaranteed to work, so we update index according to the new document store.
  std::unique_ptr<Timer> optimize_index_timer = clock_->GetNewTimer();
  bool should_rebuild_index =
      !optimize_result_or.ok() ||
      optimize_result_or.ValueOrDie().should_rebuild_index ||
      ShouldRebuildIndex(*optimize_stats,
                         options_.optimize_rebuild_index_threshold());
  if (!should_rebuild_index) {
    // At this point should_rebuild_index is false, so it means
    // optimize_result_or.ok() is true and therefore it is safe to call
    // ValueOrDie.
    DocumentStore::OptimizeResult optimize_result =
        std::move(optimize_result_or).ValueOrDie();

    optimize_stats->set_index_restoration_mode(
        OptimizeStatsProto::INDEX_TRANSLATION);
    libtextclassifier3::Status index_optimize_status =
        index_->Optimize(optimize_result.document_id_old_to_new,
                         document_store_->last_added_document_id());
    if (!index_optimize_status.ok()) {
      ICING_LOG(WARNING) << "Failed to optimize index. Error: "
                         << index_optimize_status.error_message();
      should_rebuild_index = true;
    }

    libtextclassifier3::Status integer_index_optimize_status =
        integer_index_->Optimize(optimize_result.document_id_old_to_new,
                                 document_store_->last_added_document_id());
    if (!integer_index_optimize_status.ok()) {
      ICING_LOG(WARNING) << "Failed to optimize integer index. Error: "
                         << integer_index_optimize_status.error_message();
      should_rebuild_index = true;
    }

    libtextclassifier3::Status qualified_id_join_index_optimize_status =
        qualified_id_join_index_->Optimize(
            document_store_.get(), optimize_result.document_id_old_to_new,
            optimize_result.namespace_id_old_to_new,
            document_store_->last_added_document_id());
    if (!qualified_id_join_index_optimize_status.ok()) {
      ICING_LOG(WARNING)
          << "Failed to optimize qualified id join index. Error: "
          << qualified_id_join_index_optimize_status.error_message();
      should_rebuild_index = true;
    }

    libtextclassifier3::Status embedding_index_optimize_status =
        embedding_index_->Optimize(document_store_.get(), schema_store_.get(),
                                   optimize_result.document_id_old_to_new,
                                   document_store_->last_added_document_id());
    if (!embedding_index_optimize_status.ok()) {
      ICING_LOG(WARNING) << "Failed to optimize embedding index. Error: "
                         << embedding_index_optimize_status.error_message();
      should_rebuild_index = true;
    }
  }
  // If we received a DATA_LOSS error from OptimizeDocumentStore, we have a
  // valid document store, but it might be the old one or the new one. So throw
  // out the index data and rebuild from scratch.
  // Also rebuild index if DocumentStore::OptimizeInto hints to do so.
  // Likewise, if Index::Optimize failed, then attempt to recover the index by
  // rebuilding from scratch.
  // If ShouldRebuildIndex() returns true, we will also rebuild the index for
  // better performance.
  if (should_rebuild_index) {
    optimize_stats->set_index_restoration_mode(
        OptimizeStatsProto::FULL_INDEX_REBUILD);
    ICING_LOG(WARNING) << "Clearing the entire index!";

    libtextclassifier3::Status index_clear_status = ClearAllIndices();
    if (!index_clear_status.ok()) {
      status = absl_ports::Annotate(
          absl_ports::InternalError("Failed to clear index."),
          index_clear_status.error_message());
      TransformStatus(status, result_status);
      optimize_stats->set_index_restoration_latency_ms(
          optimize_index_timer->GetElapsedMilliseconds());
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    IndexRestorationResult index_restoration_status = RestoreIndexIfNeeded();
    // DATA_LOSS means that we have successfully re-added content to the index.
    // Some indexed content was lost, but otherwise the index is in a valid
    // state and can be queried.
    if (!index_restoration_status.status.ok() &&
        !absl_ports::IsDataLoss(index_restoration_status.status)) {
      status = absl_ports::Annotate(
          absl_ports::InternalError(
              "Failed to reindex documents after optimization."),
          index_restoration_status.status.error_message());

      TransformStatus(status, result_status);
      optimize_stats->set_index_restoration_latency_ms(
          optimize_index_timer->GetElapsedMilliseconds());
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }
  }
  optimize_stats->set_index_restoration_latency_ms(
      optimize_index_timer->GetElapsedMilliseconds());

  // Update the status for this run and write it.
  auto new_optimize_status = std::make_unique<OptimizeStatusProto>();
  new_optimize_status->set_last_successful_optimize_run_time_ms(
      optimize_start_time_ms);
  write_status = optimize_status_file.Write(std::move(new_optimize_status));
  if (!write_status.ok()) {
    ICING_LOG(ERROR) << "Failed to write optimize status:\n"
                     << write_status.error_message();
  }

  // TODO(b/439850795): handle WriteDatabaseStablenessLog for early return.
  WriteDatabaseStablenessLog(IcingApiCallType::OPTIMIZE);

  // Flushes data to disk after doing optimization
  PersistToDiskStatsProto* after_optimize_persist_stats =
      optimize_stats->mutable_after_optimize_persist_stats();
  persist_timer = clock_->GetNewTimer();
  status = PersistToDiskLocked(PersistType::FULL, after_optimize_persist_stats);
  after_optimize_persist_stats->set_latency_ms(
      persist_timer->GetElapsedMilliseconds());
  if (!status.ok()) {
    TransformStatus(status, result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  // Purge DeletionEvents that are past their time to live. This is independent
  // of the document store and the indices, and DeletionStore::Optimize()
  // persists its own data. It runs only after the indices have been updated to
  // match the optimized document store and everything has been persisted, so
  // that a failure here (which sets initialized_ to false) can't leave the
  // indices out of sync with the document store on the next Initialize().
  libtextclassifier3::Status deletion_store_optimize_status =
      OptimizeDeletionStore();

  int64_t after_size = filesystem_->GetDiskUsage(options_.base_dir().c_str());
  optimize_stats->set_storage_size_after(
      Filesystem::SanitizeFileSize(after_size));

  if (!deletion_store_optimize_status.ok()) {
    TransformStatus(deletion_store_optimize_status, result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  TransformStatus(doc_store_optimize_result_status, result_status);
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  ICING_LOG(INFO) << "Finished optimizing icing storage";
  return result_proto;
}

// Rebuilds all 4 indices in the temporary directory during Stage 1 (Prepare)
// under shared_lock if index translation optimization fails or index rebuild is
// requested.
/*static*/ libtextclassifier3::Status
IcingSearchEngine::RebuildTemporaryIndices(
    const Filesystem* filesystem, const IcingFilesystem* icing_filesystem,
    const Clock* clock, const Normalizer* normalizer,
    const SchemaStore* schema_store,
    const LanguageSegmenter* language_segmenter,
    const FeatureFlags& feature_flags, const IcingSearchEngineOptions& options,
    const std::string& temp_base_dir, DocumentStore* temp_doc_store,
    OptimizeStatsProto* optimize_stats) {
  std::string dst_index_dir = MakeIndexDirectoryPath(temp_base_dir);
  std::string dst_integer_index_dir =
      MakeIntegerIndexWorkingPath(temp_base_dir);
  std::string dst_join_index_dir =
      MakeQualifiedIdJoinIndexWorkingPath(temp_base_dir);
  std::string dst_embedding_index_dir =
      MakeEmbeddingIndexWorkingPath(temp_base_dir);

  // 1. Delete and clean any existing temporary index directories.
  filesystem->DeleteDirectoryRecursively(dst_index_dir.c_str());
  filesystem->DeleteDirectoryRecursively(dst_integer_index_dir.c_str());
  filesystem->DeleteDirectoryRecursively(dst_join_index_dir.c_str());
  filesystem->DeleteDirectoryRecursively(dst_embedding_index_dir.c_str());

  if (!filesystem->CreateDirectoryRecursively(dst_index_dir.c_str()) ||
      !filesystem->CreateDirectoryRecursively(dst_integer_index_dir.c_str()) ||
      !filesystem->CreateDirectoryRecursively(dst_join_index_dir.c_str()) ||
      !filesystem->CreateDirectoryRecursively(
          dst_embedding_index_dir.c_str())) {
    return absl_ports::InternalError(
        "Failed to create temporary index directories for rebuild.");
  }

  // 2. Instantiate all 4 indices in temp dir.
  Index::Options temp_index_options(dst_index_dir, options.index_merge_size(),
                                    options.lite_index_sort_size());
  ICING_ASSIGN_OR_RETURN(std::unique_ptr<Index> temp_index,
                         Index::Create(temp_index_options, filesystem,
                                       icing_filesystem, &feature_flags));

  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<IntegerIndex> temp_integer_index,
      IntegerIndex::Create(*filesystem, dst_integer_index_dir,
                           options.integer_index_bucket_split_threshold(),
                           options.pre_mapping_fbv()));

  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<QualifiedIdJoinIndex> temp_join_index,
      CreateQualifiedIdJoinIndex(*filesystem, dst_join_index_dir, options,
                                 feature_flags));

  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<EmbeddingIndex> temp_embedding_index,
      EmbeddingIndex::Create(filesystem, dst_embedding_index_dir, clock,
                             &feature_flags,
                             options.embedding_index_num_shards()));

  // 3. Create handlers.
  std::vector<std::unique_ptr<DataIndexingHandler>> handlers;
  ICING_ASSIGN_OR_RETURN(std::unique_ptr<TermIndexingHandler> term_handler,
                         TermIndexingHandler::Create(
                             clock, normalizer, temp_index.get(),
                             options.build_property_existence_metadata_hits()));
  handlers.push_back(std::move(term_handler));

  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<IntegerSectionIndexingHandler> integer_handler,
      IntegerSectionIndexingHandler::Create(clock, temp_integer_index.get()));
  handlers.push_back(std::move(integer_handler));

  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<QualifiedIdJoinIndexingHandler> join_handler,
      QualifiedIdJoinIndexingHandler::Create(
          clock, temp_doc_store, temp_join_index.get(), &feature_flags));
  handlers.push_back(std::move(join_handler));

  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<EmbeddingIndexingHandler> embedding_handler,
      EmbeddingIndexingHandler::Create(clock, temp_embedding_index.get()));
  handlers.push_back(std::move(embedding_handler));

  // 4. Index all documents from temp_doc_store.
  IndexProcessor index_processor(std::move(handlers), clock,
                                 /*recovery_mode=*/true);

  int64_t current_time_ms = clock->GetSystemTimeMilliseconds();
  DocumentId last_stored_doc_id = temp_doc_store->last_added_document_id();
  ICING_ASSIGN_OR_RETURN(
      IcingSearchEngine::ReplayDocumentsResult replay_result,
      IcingSearchEngine::ReplayDocumentsForIndexRestoration(
          options, temp_doc_store, schema_store, language_segmenter,
          temp_join_index.get(), &index_processor,
          /*start_document_id=*/0, last_stored_doc_id, current_time_ms));
  if (!replay_result.overall_status.ok() &&
      !absl_ports::IsDataLoss(replay_result.overall_status)) {
    return replay_result.overall_status;
  }

  // 5. Persist all rebuilt indices.
  ICING_RETURN_IF_ERROR(temp_index->PersistToDisk());
  ICING_RETURN_IF_ERROR(temp_integer_index->PersistToDisk());
  ICING_RETURN_IF_ERROR(temp_join_index->PersistToDisk());
  ICING_RETURN_IF_ERROR(temp_embedding_index->PersistToDisk());

  optimize_stats->set_index_restoration_mode(
      OptimizeStatsProto::FULL_INDEX_REBUILD);
  return libtextclassifier3::Status::OK;
}

OptimizePrepareResultProto IcingSearchEngine::OptimizePrepareDestDirectory() {
  ICING_LOG(INFO) << "Preparing optimization (Stage 1)";

  OptimizePrepareResultProto prepare_result_proto;
  StatusProto* result_status = prepare_result_proto.mutable_status();

  // Serialize with other 2-stage optimize calls since they share the same
  // temporary directory. Always acquire optimize_mutex_ before mutex_.
  absl_ports::unique_lock optimize_lock(&optimize_mutex_);
  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }

  OptimizeStatsProto* optimize_stats =
      prepare_result_proto.mutable_optimize_stats();
  std::unique_ptr<Timer> stage1_timer = clock_->GetNewTimer();

  // 1. Get current checksum of document store, schema store, and blob store.
  auto doc_store_checksum_or = document_store_->GetChecksum();
  if (!doc_store_checksum_or.ok()) {
    TransformStatus(doc_store_checksum_or.status(), result_status);
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }
  uint32_t doc_store_checksum = doc_store_checksum_or.ValueOrDie().Get();

  auto schema_store_checksum_or = schema_store_->GetChecksum();
  if (!schema_store_checksum_or.ok()) {
    TransformStatus(schema_store_checksum_or.status(), result_status);
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }
  uint32_t schema_store_checksum = schema_store_checksum_or.ValueOrDie().Get();

  // The blob store checksum is 0 if there is no blob store.
  uint32_t blob_store_checksum = 0;
  if (blob_store_ != nullptr) {
    auto blob_store_checksum_or = blob_store_->GetChecksum();
    if (!blob_store_checksum_or.ok()) {
      TransformStatus(blob_store_checksum_or.status(), result_status);
      prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return prepare_result_proto;
    }
    blob_store_checksum = blob_store_checksum_or.ValueOrDie().Get();
  }

  // 2. Reuse the existing temp dir if it has already been fully prepared from
  // the current state (e.g. by a previous call without any writes since then).
  std::string temp_base_dir =
      MakeTemporaryBaseDirectoryPath(options_.base_dir());
  auto existing_prepare_result_or =
      ReadOptimizePrepareResult(*filesystem_, temp_base_dir);
  if (existing_prepare_result_or.ok() &&
      existing_prepare_result_or.ValueOrDie()
              .recorded_document_store_checksum() == doc_store_checksum &&
      existing_prepare_result_or.ValueOrDie()
              .recorded_schema_store_checksum() == schema_store_checksum &&
      existing_prepare_result_or.ValueOrDie()
              .recorded_blob_store_checksum() == blob_store_checksum) {
    ICING_LOG(INFO) << "Reusing the already prepared optimize directory.";
    OptimizePrepareResultProto existing_prepare_result =
        std::move(existing_prepare_result_or).ValueOrDie();
    prepare_result_proto.set_recorded_document_store_checksum(
        doc_store_checksum);
    prepare_result_proto.set_recorded_schema_store_checksum(
        schema_store_checksum);
    prepare_result_proto.set_recorded_blob_store_checksum(blob_store_checksum);
    *prepare_result_proto.mutable_blob_file_names_to_remove() =
        std::move(*existing_prepare_result.mutable_blob_file_names_to_remove());
    optimize_stats->set_latency_ms(
        static_cast<int32_t>(stage1_timer->GetElapsedMilliseconds()));
    result_status->set_code(StatusProto::OK);
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }

  // 3. Create temp base dir.
  if (!filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str()) ||
      !filesystem_->CreateDirectoryRecursively(temp_base_dir.c_str())) {
    result_status->set_code(StatusProto::INTERNAL);
    result_status->set_message("Failed to create temporary directory.");
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }

  // 4. Optimize Document Store into temp dir.
  std::string temp_doc_dir = MakeDocumentDirectoryPath(temp_base_dir);
  if (!filesystem_->CreateDirectoryRecursively(temp_doc_dir.c_str())) {
    filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str());
    result_status->set_code(StatusProto::INTERNAL);
    result_status->set_message(
        "Failed to create temporary document directory.");
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }

  std::unordered_set<std::string> potentially_optimizable_blob_handles;
  if (blob_store_ != nullptr) {
    potentially_optimizable_blob_handles =
        blob_store_->GetPotentiallyOptimizableBlobHandles();
  }

  auto optimize_result_or = document_store_->OptimizeInto(
      temp_doc_dir, language_segmenter_.get(),
      std::move(potentially_optimizable_blob_handles), optimize_stats);

  if (!optimize_result_or.ok()) {
    filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str());
    TransformStatus(optimize_result_or.status(), result_status);
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }
  DocumentStore::OptimizeResult optimize_result =
      std::move(optimize_result_or).ValueOrDie();

  // 5. Initialize temporary document store for optimizing or rebuilding
  // indexes.
  std::unique_ptr<DocumentStore> temp_doc_store;
  auto temp_doc_store_create_result_or = DocumentStore::Create(
      filesystem_.get(), temp_doc_dir, clock_.get(), schema_store_.get(),
      &feature_flags_,
      /*force_recovery_and_revalidate_documents=*/false,
      /*pre_mapping_fbv=*/false,
      /*use_persistent_hash_map=*/true, options_.compression_level(),
      options_.compression_threshold_bytes(), options_.compression_mem_level(),
      /*initialize_stats=*/nullptr);
  if (!temp_doc_store_create_result_or.ok()) {
    filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str());
    TransformStatus(temp_doc_store_create_result_or.status(), result_status);
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }
  temp_doc_store =
      std::move(temp_doc_store_create_result_or.ValueOrDie().document_store);

  // 6. Optimize or rebuild indexes in temp dir.
  bool should_rebuild_index =
      optimize_result.should_rebuild_index ||
      ShouldRebuildIndex(*optimize_stats,
                         options_.optimize_rebuild_index_threshold());

  std::string dst_index_dir = MakeIndexDirectoryPath(temp_base_dir);
  std::string dst_integer_index_dir =
      MakeIntegerIndexWorkingPath(temp_base_dir);
  std::string dst_join_index_dir =
      MakeQualifiedIdJoinIndexWorkingPath(temp_base_dir);
  std::string dst_embedding_index_dir =
      MakeEmbeddingIndexWorkingPath(temp_base_dir);

  if (!should_rebuild_index) {
    optimize_stats->set_index_restoration_mode(
        OptimizeStatsProto::INDEX_TRANSLATION);

    // 1. Term Index
    libtextclassifier3::Status index_status = index_->OptimizeInto(
        dst_index_dir, optimize_result.document_id_old_to_new,
        temp_doc_store->last_added_document_id());
    if (!index_status.ok()) {
      ICING_LOG(WARNING) << "Failed to optimize term index into temp dir: "
                         << index_status.error_message();
      should_rebuild_index = true;
    }

    // 2. Integer Index
    if (!should_rebuild_index) {
      libtextclassifier3::Status integer_index_status =
          integer_index_->OptimizeInto(
              dst_integer_index_dir, optimize_result.document_id_old_to_new,
              temp_doc_store->last_added_document_id());
      if (!integer_index_status.ok()) {
        ICING_LOG(WARNING) << "Failed to optimize integer index into temp dir: "
                           << integer_index_status.error_message();
        should_rebuild_index = true;
      }
    }

    // 3. Join Index
    if (!should_rebuild_index) {
      libtextclassifier3::Status join_index_status =
          qualified_id_join_index_->OptimizeInto(
              temp_doc_store.get(), dst_join_index_dir,
              optimize_result.document_id_old_to_new,
              optimize_result.namespace_id_old_to_new,
              temp_doc_store->last_added_document_id());
      if (!join_index_status.ok()) {
        ICING_LOG(WARNING) << "Failed to optimize join index into temp dir: "
                           << join_index_status.error_message();
        should_rebuild_index = true;
      }
    }

    // 4. Embedding Index
    if (!should_rebuild_index) {
      libtextclassifier3::Status embedding_index_status =
          embedding_index_->OptimizeInto(
              temp_doc_store.get(), schema_store_.get(),
              dst_embedding_index_dir, optimize_result.document_id_old_to_new,
              temp_doc_store->last_added_document_id());
      if (!embedding_index_status.ok()) {
        ICING_LOG(WARNING)
            << "Failed to optimize embedding index into temp dir: "
            << embedding_index_status.error_message();
        should_rebuild_index = true;
      }
    }
  }

  // If translation failed or rebuild was required, rebuild all indices in temp
  // dir.
  if (should_rebuild_index) {
    auto rebuild_status = RebuildTemporaryIndices(
        filesystem_.get(), icing_filesystem_.get(), clock_.get(),
        normalizer_.get(), schema_store_.get(), language_segmenter_.get(),
        feature_flags_, options_, temp_base_dir, temp_doc_store.get(),
        optimize_stats);
    if (!rebuild_status.ok()) {
      temp_doc_store.reset();
      filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str());
      TransformStatus(rebuild_status, result_status);
      prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return prepare_result_proto;
    }
  }

  // The temporary document store is no longer needed after indexes are
  // optimized or rebuilt. Release it so that its files are closed before any
  // subsequent early return deletes the temp directory.
  temp_doc_store.reset();

  // 7. Optimize Blob Store into temp dir.
  std::vector<std::string> blob_file_names_to_remove;
  if (blob_store_ != nullptr) {
    std::string temp_blob_dir = MakeBlobDirectoryPath(temp_base_dir);
    if (!filesystem_->CreateDirectoryRecursively(temp_blob_dir.c_str())) {
      filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str());
      result_status->set_code(StatusProto::INTERNAL);
      result_status->set_message("Failed to create temporary blob directory.");
      prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return prepare_result_proto;
    }

    std::string temp_blob_info_proto_filename =
        BlobStore::MakeBlobInfoProtoLogFileName(temp_blob_dir);
    auto optimize_blob_info_result_or = blob_store_->OptimizeBlobInfoInto(
        temp_blob_info_proto_filename, optimize_result.dead_blob_handles);
    if (!optimize_blob_info_result_or.ok()) {
      filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str());
      TransformStatus(optimize_blob_info_result_or.status(), result_status);
      prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return prepare_result_proto;
    }
    blob_file_names_to_remove = std::move(
        optimize_blob_info_result_or.ValueOrDie().blob_file_names_to_remove);
  }

  // 8. Populate intermediate optimize fields in prepare_result_proto.
  PopulateOptimizePrepareResultProto(std::move(blob_file_names_to_remove),
                                     doc_store_checksum, schema_store_checksum,
                                     blob_store_checksum,
                                     &prepare_result_proto);

  // 9. Persist the intermediate result into the temp dir. This must be the
  // last step, so that the file only exists if the temp dir is fully prepared.
  libtextclassifier3::Status write_status = WriteOptimizePrepareResult(
      *filesystem_, temp_base_dir, prepare_result_proto);
  if (!write_status.ok()) {
    filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str());
    TransformStatus(write_status, result_status);
    prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return prepare_result_proto;
  }

  optimize_stats->set_latency_ms(
      static_cast<int32_t>(stage1_timer->GetElapsedMilliseconds()));
  result_status->set_code(StatusProto::OK);
  prepare_result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return prepare_result_proto;
}

OptimizeResultProto IcingSearchEngine::OptimizeSwapToDestDirectory(
    const OptimizePrepareResultProto& prepare_result) {
  ICING_LOG(INFO) << "Swapping to optimized directory (Stage 2)";

  OptimizeResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  OptimizeStatsProto* optimize_stats = result_proto.mutable_optimize_stats();
  std::unique_ptr<Timer> stage2_timer = clock_->GetNewTimer();

  std::string temp_base_dir =
      MakeTemporaryBaseDirectoryPath(options_.base_dir());

  // OK, or DATA_LOSS if swapping failed but the engine was recovered.
  libtextclassifier3::Status final_status = libtextclassifier3::Status::OK;

  // Serialize with other 2-stage optimize calls since they share the same
  // temporary directory. Hold it for the whole call (including the temp dir
  // cleanup outside of mutex_ below), so that the cleanup doesn't race with a
  // subsequent Stage 1. Always acquire optimize_mutex_ before mutex_.
  absl_ports::unique_lock optimize_lock(&optimize_mutex_);
  {
    absl_ports::unique_lock l(&mutex_);
    if (!initialized_) {
      result_status->set_code(StatusProto::FAILED_PRECONDITION);
      result_status->set_message("IcingSearchEngine has not been initialized!");
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    // 1. Verify checksums of document store, schema store, and blob store, and
    // verify that the temp dir was prepared together with prepare_result.
    //
    // The blob store checksum is needed because blob store writes (OpenWrite,
    // CommitBlob, RemoveBlob) don't change the document store or schema store
    // checksums. Without it, swapping would overwrite the current blob info
    // proto file with the stale one generated in Stage 1 and lose those blob
    // metadata changes.
    //
    // On failure, don't delete the temp dir since it may have been prepared by
    // another Stage 1 call. The next Stage 1 call will clean it up anyway.
    auto doc_store_checksum_or = document_store_->GetChecksum();
    if (!doc_store_checksum_or.ok()) {
      TransformStatus(doc_store_checksum_or.status(), result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    auto schema_store_checksum_or = schema_store_->GetChecksum();
    if (!schema_store_checksum_or.ok()) {
      TransformStatus(schema_store_checksum_or.status(), result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    // The blob store checksum is 0 if there is no blob store.
    uint32_t blob_store_checksum = 0;
    if (blob_store_ != nullptr) {
      auto blob_store_checksum_or = blob_store_->GetChecksum();
      if (!blob_store_checksum_or.ok()) {
        TransformStatus(blob_store_checksum_or.status(), result_status);
        result_proto.set_vm_binder_transaction_latency_start_time_ms(
            clock_->GetSystemTimeMilliseconds());
        return result_proto;
      }
      blob_store_checksum = blob_store_checksum_or.ValueOrDie().Get();
    }

    if (doc_store_checksum_or.ValueOrDie().Get() !=
            prepare_result.recorded_document_store_checksum() ||
        schema_store_checksum_or.ValueOrDie().Get() !=
            prepare_result.recorded_schema_store_checksum() ||
        blob_store_checksum != prepare_result.recorded_blob_store_checksum()) {
      // Checksum mismatch -> write occurred after prepare stage. Abort.
      result_status->set_code(StatusProto::ABORTED);
      result_status->set_message(
          "Concurrent document write, blob write, or schema change detected "
          "after prepare stage. Aborted.");
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    auto persisted_prepare_result_or =
        ReadOptimizePrepareResult(*filesystem_, temp_base_dir);
    if (!persisted_prepare_result_or.ok() ||
        persisted_prepare_result_or.ValueOrDie()
                .recorded_document_store_checksum() !=
            prepare_result.recorded_document_store_checksum() ||
        persisted_prepare_result_or.ValueOrDie()
                .recorded_schema_store_checksum() !=
            prepare_result.recorded_schema_store_checksum() ||
        persisted_prepare_result_or.ValueOrDie()
                .recorded_blob_store_checksum() !=
            prepare_result.recorded_blob_store_checksum()) {
      // The temp dir is missing, incomplete, or was prepared from a different
      // state. Abort without touching the current engine state.
      result_status->set_code(StatusProto::ABORTED);
      result_status->set_message(
          "Temporary optimize directory doesn't match the prepare result. "
          "Aborted.");
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    // 2. Create the marker file indicating that we are swapping directories for
    // optimize. If Icing crashes or loses power while swapping, the marker file
    // will remain and trigger recovery on restart.
    std::string marker_filepath =
        MakeGeneralMarkerFilePath(options_.base_dir());
    auto marker_file_or = MarkerFile::Create(
        filesystem_.get(), marker_filepath,
        IcingSearchEngineMarkerProto::OperationType::OPTIMIZE);
    if (!marker_file_or.ok()) {
      TransformStatus(marker_file_or.status(), result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }
    std::unique_ptr<MarkerFile> marker_file =
        std::move(marker_file_or).ValueOrDie();

    // Invalidate the persisted prepare result before swapping. After swapping,
    // the temp dir holds the old data, so it must never be reused by a
    // subsequent Stage 1 call, even if we crash in the middle.
    std::string prepare_result_filepath =
        MakeOptimizePrepareResultFilePath(temp_base_dir);
    if (!filesystem_->DeleteFile(prepare_result_filepath.c_str())) {
      result_status->set_code(StatusProto::INTERNAL);
      result_status->set_message(
          "Failed to invalidate the persisted optimize prepare result.");
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    // 3. Reset active components (excluding schema_store_ which is unchanged).
    // TODO(b/446719537): Update result states with document_id_old_to_new and
    // namespace_id_old_to_new instead of evicting them to avoid interrupting
    // active pagination journeys.
    result_state_manager_.reset();
    document_store_.reset();
    index_.reset();
    integer_index_.reset();
    qualified_id_join_index_.reset();
    embedding_index_.reset();
    blob_store_.reset();

    // From now on, initialized_ stays false until the engine is fully
    // reinitialized, so that no requests are served on any early return below.
    //
    // TODO(b/448657720): Define an error code to tell the caller that Icing is
    //   in an invalid state and must be re-instantiated and re-initialized. This
    //   applies to all Icing APIs, not only 2-stage optimize.
    initialized_ = false;

    // Swap failures in steps 4-6 are handled as follows:
    // - On document directory swap failure, ensure that the current document
    //   directory exists, reinitialize the document store from it, rebuild all
    //   indices from scratch, and return DATA_LOSS.
    // - On any index directory swap failure, discard all index directories and
    //   rebuild all indices from the document store.
    // - If the recovery fails, keep the marker file so that the next
    //   Initialize() detects it and rebuilds all derived files, and return
    //   INTERNAL.
    bool should_rebuild_index = false;
    bool doc_swap_failed = false;
    bool blob_info_swap_failed = false;

    // 4. Swap document directory.
    std::string current_doc_dir =
        MakeDocumentDirectoryPath(options_.base_dir());
    std::string temp_doc_dir = MakeDocumentDirectoryPath(temp_base_dir);
    if (!filesystem_->SwapFiles(temp_doc_dir.c_str(),
                                current_doc_dir.c_str())) {
      ICING_LOG(ERROR) << "Failed to swap document directory.";
      doc_swap_failed = true;
      // The indices in the temp dir were generated for the new document store,
      // so rebuild all indices from whatever document store is in the current
      // directory.
      should_rebuild_index = true;

      // SwapFiles is not atomic, so ensure that the current document directory
      // still exists.
      if (!filesystem_->CreateDirectoryRecursively(current_doc_dir.c_str())) {
        marker_file->Retain();
        result_status->set_code(StatusProto::INTERNAL);
        result_status->set_message(
            "Failed to create file directory for document store after failing "
            "to swap document directory.");
        result_proto.set_vm_binder_transaction_latency_start_time_ms(
            clock_->GetSystemTimeMilliseconds());
        return result_proto;
      }
    }

    // 5. Swap index directories. If any of them fails, rebuild all indices
    // after reinitialization. Once a rebuild is needed, skip the remaining
    // swaps since all index directories will be discarded anyway.
    std::string current_index_dir = MakeIndexDirectoryPath(options_.base_dir());
    std::string temp_index_dir = MakeIndexDirectoryPath(temp_base_dir);
    if (!should_rebuild_index &&
        !filesystem_->SwapFiles(temp_index_dir.c_str(),
                                current_index_dir.c_str())) {
      should_rebuild_index = true;
    }

    std::string current_integer_index_dir =
        MakeIntegerIndexWorkingPath(options_.base_dir());
    std::string temp_integer_index_dir =
        MakeIntegerIndexWorkingPath(temp_base_dir);
    if (!should_rebuild_index &&
        !filesystem_->SwapFiles(temp_integer_index_dir.c_str(),
                                current_integer_index_dir.c_str())) {
      should_rebuild_index = true;
    }

    std::string current_join_index_dir =
        MakeQualifiedIdJoinIndexWorkingPath(options_.base_dir());
    std::string temp_join_index_dir =
        MakeQualifiedIdJoinIndexWorkingPath(temp_base_dir);
    if (!should_rebuild_index &&
        !filesystem_->SwapFiles(temp_join_index_dir.c_str(),
                                current_join_index_dir.c_str())) {
      should_rebuild_index = true;
    }

    std::string current_embedding_index_dir =
        MakeEmbeddingIndexWorkingPath(options_.base_dir());
    std::string temp_embedding_index_dir =
        MakeEmbeddingIndexWorkingPath(temp_base_dir);
    if (!should_rebuild_index &&
        !filesystem_->SwapFiles(temp_embedding_index_dir.c_str(),
                                current_embedding_index_dir.c_str())) {
      should_rebuild_index = true;
    }

    // 6. Swap only the blob info proto metadata file instead of the whole blob
    // directory, preserving physical payload files under blob_files/.
    //
    // Skip it if the document directory swap failed, since the blob info in the
    // temp dir was generated for the new document store.
    std::string current_blob_info_proto_filename =
        BlobStore::MakeBlobInfoProtoLogFileName(
            MakeBlobDirectoryPath(options_.base_dir()));
    std::string temp_blob_info_proto_filename =
        BlobStore::MakeBlobInfoProtoLogFileName(
            MakeBlobDirectoryPath(temp_base_dir));
    if (!doc_swap_failed &&
        filesystem_->FileExists(temp_blob_info_proto_filename.c_str()) &&
        !filesystem_->SwapFiles(temp_blob_info_proto_filename.c_str(),
                                current_blob_info_proto_filename.c_str())) {
      ICING_LOG(ERROR) << "Failed to swap blob info proto file.";
      blob_info_swap_failed = true;
    }

    // 7. If any swap failed, the index directories may be in an unknown state
    // (e.g. only part of the files were swapped), so discard all of them
    // instead of opening them. InitializeIndex() will then recreate the indices
    // and rebuild them from the document store.
    if (should_rebuild_index) {
      optimize_stats->set_index_restoration_mode(
          OptimizeStatsProto::FULL_INDEX_REBUILD);
      ICING_LOG(WARNING) << "Discarding all index directories for rebuild.";
      if (!filesystem_->DeleteDirectoryRecursively(current_index_dir.c_str()) ||
          !IntegerIndex::Discard(*filesystem_, current_integer_index_dir)
               .ok() ||
          !QualifiedIdJoinIndex::Discard(*filesystem_, current_join_index_dir)
               .ok() ||
          !EmbeddingIndex::Discard(*filesystem_, current_embedding_index_dir)
               .ok()) {
        marker_file->Retain();
        result_status->set_code(StatusProto::INTERNAL);
        result_status->set_message(
            "Failed to discard index directories after failing to swap.");
        result_proto.set_vm_binder_transaction_latency_start_time_ms(
            clock_->GetSystemTimeMilliseconds());
        return result_proto;
      }
    }

    // 8. Re-initialize document store, indices, blob store, and result state
    // manager. If the index directories were discarded in step 7,
    // InitializeIndex() rebuilds all indices from the document store.
    InitializeStatsProto initialize_stats;
    auto document_store_derived_files_regenerated_or = InitializeDocumentStore(
        /*force_recovery_and_revalidate_documents=*/false, &initialize_stats);
    if (!document_store_derived_files_regenerated_or.ok()) {
      marker_file->Retain();
      TransformStatus(document_store_derived_files_regenerated_or.status(),
                      result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }
    bool document_store_derived_files_regenerated =
        document_store_derived_files_regenerated_or.ValueOrDie();

    libtextclassifier3::Status init_index_status = InitializeIndex(
        document_store_derived_files_regenerated, &initialize_stats);
    if (!init_index_status.ok() && !absl_ports::IsDataLoss(init_index_status)) {
      marker_file->Retain();
      TransformStatus(init_index_status, result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    auto blob_store_init_status =
        InitializeBlobStore(options_.orphan_blob_time_to_live_ms(),
                            options_.blob_store_compression_level(),
                            options_.blob_store_compression_mem_level());
    if (!blob_store_init_status.ok()) {
      marker_file->Retain();
      TransformStatus(blob_store_init_status, result_status);
      result_proto.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result_proto;
    }

    result_state_manager_ = std::make_unique<ResultStateManager>(
        performance_configuration_.max_num_total_hits);

    initialized_ = true;

    // 9. Delete marker file now that the engine is in a consistent state.
    marker_file.reset();

    // Purge DeletionEvents that are past their time to live. The DeletionStore
    // isn't part of the temp dir, so it is optimized in place here.
    //
    // TODO(b/568469091): Put DeletionEvents for the expired documents that
    //   Stage 1 didn't copy. Stage 1 only holds a shared lock, so it can't put
    //   them itself, and they would have to be carried over to Stage 2.
    // If this fails, initialized_ is now false, and the error is returned below.
    // The rest of the optimized data is still valid, so keep going.
    libtextclassifier3::Status deletion_store_optimize_status =
        OptimizeDeletionStore();

    // 10. Delete dead blob files or populate blob file names to remove.
    //
    // Skip it if any ground truth swap failed, since the dead blobs may still
    // be referenced by the current document store or blob info.
    if (doc_swap_failed || blob_info_swap_failed) {
      ICING_LOG(WARNING) << "Skip removing dead blob files since swapping "
                            "failed.";
    } else if (options_.manage_blob_files()) {
      for (const std::string& file_name :
           prepare_result.blob_file_names_to_remove()) {
        std::string file_path =
            absl_ports::StrCat(MakeBlobDirectoryPath(options_.base_dir()),
                               "/blob_files/", file_name);
        if (!filesystem_->DeleteFile(file_path.c_str())) {
          ICING_LOG(WARNING) << "Failed to delete blob file: " << file_path;
        }
      }
    } else {
      *result_proto.mutable_blob_file_names_to_remove() =
          prepare_result.blob_file_names_to_remove();
    }

    if (!deletion_store_optimize_status.ok()) {
      // Icing is uninitialized, which takes precedence over any data loss.
      final_status = std::move(deletion_store_optimize_status);
    } else if (doc_swap_failed) {
      final_status = absl_ports::DataLossError(
          "Failed to swap document directory, there might be data loss");
    } else if (blob_info_swap_failed) {
      final_status = absl_ports::DataLossError(
          "Failed to swap blob info proto file, there might be blob metadata "
          "loss");
    }
  }

  // 11. Cleanup temp dir outside of the write lock.
  filesystem_->DeleteDirectoryRecursively(temp_base_dir.c_str());

  optimize_stats->set_latency_ms(
      static_cast<int32_t>(stage2_timer->GetElapsedMilliseconds()));
  TransformStatus(final_status, result_status);
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

GetOptimizeInfoResultProto IcingSearchEngine::GetOptimizeInfo() {
  ICING_VLOG(1) << "Getting optimize info from IcingSearchEngine";

  GetOptimizeInfoResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();

  // Read the optimize status to get the time that we last ran.
  std::string optimize_status_filename =
      absl_ports::StrCat(options_.base_dir(), "/", kOptimizeStatusFilename);
  FileBackedProto<OptimizeStatusProto> optimize_status_file(
      *filesystem_, optimize_status_filename);
  auto optimize_status_or = optimize_status_file.Read();

  if (!optimize_status_or.ok()) {
    // We have trouble reading the status; or we've never run optimize before.
    result_proto.set_no_previous_optimize_info(true);
  } else {
    int64_t time_since_last_optimize_ms;
    time_since_last_optimize_ms = GetTimeSinceLastOptimizeMs(
        current_time_ms, *optimize_status_or.ValueOrDie());
    if (time_since_last_optimize_ms < 0) {
      ICING_LOG(WARNING) << "Time since last optimize is negative: "
                         << time_since_last_optimize_ms
                         << ". Setting no_previous_optimize_info to true.";
      result_proto.set_no_previous_optimize_info(true);
    }
    result_proto.set_time_since_last_optimize_ms(time_since_last_optimize_ms);
  }

  // Get stats from ResultStateManager.
  result_proto.set_num_active_result_states(
      result_state_manager_->GetNumActiveResultStates(current_time_ms));

  // Get stats from DocumentStore
  auto doc_store_optimize_info_or = document_store_->GetOptimizeInfo();
  if (!doc_store_optimize_info_or.ok()) {
    TransformStatus(doc_store_optimize_info_or.status(), result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }
  DocumentStore::OptimizeInfo doc_store_optimize_info =
      doc_store_optimize_info_or.ValueOrDie();
  result_proto.set_optimizable_docs(doc_store_optimize_info.optimizable_docs);

  if (doc_store_optimize_info.optimizable_docs == 0) {
    // Can return early since there's nothing to calculate on the index side
    result_proto.set_estimated_optimizable_bytes(0);
    result_status->set_code(StatusProto::OK);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }

  // Get stats from Index.
  auto index_elements_size_or = index_->GetElementsSize();
  if (!index_elements_size_or.ok()) {
    TransformStatus(index_elements_size_or.status(), result_status);
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }
  int64_t index_elements_size = index_elements_size_or.ValueOrDie();
  // TODO(b/273591938): add stats for blob store
  // TODO(b/259744228): add stats for integer index

  // Sum up the optimizable sizes from DocumentStore and Index
  result_proto.set_estimated_optimizable_bytes(
      index_elements_size * doc_store_optimize_info.optimizable_docs /
          doc_store_optimize_info.total_docs +
      doc_store_optimize_info.estimated_optimizable_bytes);

  result_status->set_code(StatusProto::OK);
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

StorageInfoResultProto IcingSearchEngine::GetStorageInfo() {
  StorageInfoResultProto result;
  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    result.mutable_status()->set_code(StatusProto::FAILED_PRECONDITION);
    result.mutable_status()->set_message(
        "IcingSearchEngine has not been initialized!");
    return result;
  }

  int64_t index_size = filesystem_->GetDiskUsage(options_.base_dir().c_str());
  result.mutable_storage_info()->set_total_storage_size(
      Filesystem::SanitizeFileSize(index_size));
  *result.mutable_storage_info()->mutable_document_storage_info() =
      document_store_->GetStorageInfo();
  *result.mutable_storage_info()->mutable_schema_store_storage_info() =
      schema_store_->GetStorageInfo();
  *result.mutable_storage_info()->mutable_index_storage_info() =
      index_->GetStorageInfo();
  if (blob_store_ != nullptr) {
    auto namespace_blob_storage_infos_or = blob_store_->GetStorageInfo();
    if (!namespace_blob_storage_infos_or.ok()) {
      result.mutable_status()->set_code(StatusProto::INTERNAL);
      result.mutable_status()->set_message(
          namespace_blob_storage_infos_or.status().error_message());
      result.set_vm_binder_transaction_latency_start_time_ms(
          clock_->GetSystemTimeMilliseconds());
      return result;
    }
    std::vector<NamespaceBlobStorageInfoProto> namespace_blob_storage_infos =
        std::move(namespace_blob_storage_infos_or).ValueOrDie();

    for (NamespaceBlobStorageInfoProto& namespace_blob_storage_info :
         namespace_blob_storage_infos) {
      *result.mutable_storage_info()
           ->mutable_namespace_blob_storage_info()
           ->Add() = std::move(namespace_blob_storage_info);
    }
  }
  // TODO(b/259744228): add stats for integer index
  result.mutable_status()->set_code(StatusProto::OK);
  result.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result;
}

DebugInfoResultProto IcingSearchEngine::GetDebugInfo(
    DebugInfoVerbosity::Code verbosity) {
  DebugInfoResultProto debug_info;
  StatusProto* result_status = debug_info.mutable_status();
  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    debug_info.mutable_status()->set_code(StatusProto::FAILED_PRECONDITION);
    debug_info.mutable_status()->set_message(
        "IcingSearchEngine has not been initialized!");
    return debug_info;
  }

  // Index
  *debug_info.mutable_debug_info()->mutable_index_info() =
      index_->GetDebugInfo(verbosity);

  // TODO(b/259744228): add debug info for integer index

  // Document Store
  libtextclassifier3::StatusOr<DocumentDebugInfoProto> document_debug_info =
      document_store_->GetDebugInfo(verbosity);
  if (!document_debug_info.ok()) {
    TransformStatus(document_debug_info.status(), result_status);
    return debug_info;
  }
  *debug_info.mutable_debug_info()->mutable_document_info() =
      std::move(document_debug_info).ValueOrDie();

  // Schema Store
  libtextclassifier3::StatusOr<SchemaDebugInfoProto> schema_debug_info =
      schema_store_->GetDebugInfo();
  if (!schema_debug_info.ok()) {
    TransformStatus(schema_debug_info.status(), result_status);
    return debug_info;
  }
  *debug_info.mutable_debug_info()->mutable_schema_info() =
      std::move(schema_debug_info).ValueOrDie();

  result_status->set_code(StatusProto::OK);
  return debug_info;
}

libtextclassifier3::Status IcingSearchEngine::PersistToDiskLocked(
    PersistType::Code persist_type, PersistToDiskStatsProto* persist_stats) {
  std::unique_ptr<Timer> overall_timer = clock_->GetNewTimer();
  persist_stats->set_persist_type(persist_type);

  if (blob_store_ != nullptr) {
    // For all valid PersistTypes, we persist the ground truth. The ground truth
    // in the blob_store is a proto log file, which is need to be called when
    // persist_type is LITE.
    ICING_RETURN_IF_ERROR(blob_store_->PersistToDisk());
    persist_stats->set_blob_store_persist_latency_ms(
        overall_timer->GetElapsedMilliseconds());
  }

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(
      document_store_->PersistToDisk(persist_type, persist_stats));
  persist_stats->set_document_store_total_persist_latency_ms(
      overall_timer->GetElapsedMilliseconds());

  if (deletion_store_ != nullptr) {
    // The DeletionLog is ground truth, so persist it for all valid
    // PersistTypes, like the document log.
    ICING_RETURN_IF_ERROR(deletion_store_->PersistToDisk());
  }

  switch (persist_type) {
    case PersistType::RECOVERY_PROOF:
      [[fallthrough]];
    case PersistType::SHUTDOWN: {
      ICING_RETURN_IF_ERROR(
          PersistDerivedDataRecoveryProofLocked(persist_stats));
      break;
    }
    case PersistType::FULL:
      [[fallthrough]];
    case PersistType::DESTRUCTOR: {
      ICING_RETURN_IF_ERROR(PersistDerivedDataFullLocked(persist_stats));
      break;
    }
    case PersistType::LITE: {
      // No-op for derived files.
      break;
    }
    case PersistType::UNKNOWN: {
      ICING_LOG(WARNING) << "PersistToDisk with UNKNOWN persist type. This "
                            "should not happen. Please check the call site to "
                            "ensure the persist type is set correctly.";
      break;
    }
  }

  if (options_.enable_database_stableness_log() &&
      database_stableness_log_ != nullptr) {
    auto log_status = database_stableness_log_->UpdatePersistToDiskHistory(
        persist_type, clock_->GetSystemTimeMilliseconds());
    if (!log_status.ok()) {
      ICING_LOG(WARNING)
          << "Failed to update database stableness log for PersistToDisk: "
          << log_status.error_message();
    }
  }

  return libtextclassifier3::Status::OK;
}

void IcingSearchEngine::PersistToDiskAndTransformStatusLocked(
    PersistType::Code persist_type,
    PersistToDiskResultProto* persist_to_disk_result) {
  // Measure the latency of the persist process.
  std::unique_ptr<Timer> persist_timer = clock_->GetNewTimer();
  PersistToDiskStatsProto* persist_stats =
      persist_to_disk_result->mutable_persist_stats();
  auto status = PersistToDiskLocked(persist_type, persist_stats);
  TransformStatus(status, persist_to_disk_result->mutable_status());
  persist_stats->set_latency_ms(persist_timer->GetElapsedMilliseconds());
}

libtextclassifier3::Status
IcingSearchEngine::PersistDerivedDataRecoveryProofLocked(
    PersistToDiskStatsProto* persist_stats) {
  // Persist RECOVERY_PROOF will persist the ground truth and then update
  // all checksums. There is no need to call document_store_->UpdateChecksum()
  // because PersistToDisk(RECOVERY_PROOF) will update the checksum anyways.

  std::unique_ptr<Timer> overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(schema_store_->UpdateChecksum());
  persist_stats->set_schema_store_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(index_->UpdateChecksum());
  persist_stats->set_index_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(integer_index_->UpdateChecksums());
  persist_stats->set_integer_index_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(qualified_id_join_index_->UpdateChecksums());
  persist_stats->set_qualified_id_join_index_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(embedding_index_->UpdateChecksums());
  persist_stats->set_embedding_index_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status IcingSearchEngine::PersistDerivedDataFullLocked(
    PersistToDiskStatsProto* persist_stats) {
  std::unique_ptr<Timer> overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(schema_store_->PersistToDisk());
  persist_stats->set_schema_store_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(index_->PersistToDisk());
  persist_stats->set_index_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(integer_index_->PersistToDisk());
  persist_stats->set_integer_index_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(qualified_id_join_index_->PersistToDisk());
  persist_stats->set_qualified_id_join_index_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  overall_timer = clock_->GetNewTimer();
  ICING_RETURN_IF_ERROR(embedding_index_->PersistToDisk());
  persist_stats->set_embedding_index_persist_latency_ms(
      static_cast<int32_t>(overall_timer->GetElapsedMilliseconds()));

  return libtextclassifier3::Status::OK;
}

SearchResultProto IcingSearchEngine::Search(
    const SearchSpecProto& search_spec, const ScoringSpecProto& scoring_spec,
    const ResultSpecProto& result_spec) {
  if (search_spec.use_read_only_search()) {
    return SearchLockedShared(search_spec, scoring_spec, result_spec);
  } else {
    return SearchLockedExclusive(search_spec, scoring_spec, result_spec);
  }
}

SearchResultProto IcingSearchEngine::SearchLockedShared(
    const SearchSpecProto& search_spec, const ScoringSpecProto& scoring_spec,
    const ResultSpecProto& result_spec) {
  std::unique_ptr<Timer> overall_timer = clock_->GetNewTimer();

  // Only acquire an overall read-lock for this implementation. Finer-grained
  // locks are implemented around code paths that write changes to Icing's data
  // members.
  absl_ports::shared_lock l(&mutex_);
  int64_t lock_acquisition_latency = overall_timer->GetElapsedMilliseconds();

  SearchResultProto result_proto =
      SearchLocked(search_spec, scoring_spec, result_spec);

  result_proto.mutable_query_stats()->set_lock_acquisition_latency_ms(
      lock_acquisition_latency);
  result_proto.mutable_query_stats()->set_latency_ms(
      overall_timer->GetElapsedMilliseconds());
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

SearchResultProto IcingSearchEngine::SearchLockedExclusive(
    const SearchSpecProto& search_spec, const ScoringSpecProto& scoring_spec,
    const ResultSpecProto& result_spec) {
  std::unique_ptr<Timer> overall_timer = clock_->GetNewTimer();

  // Acquire the overall write-lock for this locked implementation.
  absl_ports::unique_lock l(&mutex_);
  int64_t lock_acquisition_latency = overall_timer->GetElapsedMilliseconds();

  SearchResultProto result_proto =
      SearchLocked(search_spec, scoring_spec, result_spec);

  result_proto.mutable_query_stats()->set_lock_acquisition_latency_ms(
      lock_acquisition_latency);
  result_proto.mutable_query_stats()->set_latency_ms(
      overall_timer->GetElapsedMilliseconds());
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

SearchResultProto IcingSearchEngine::SearchLocked(
    const SearchSpecProto& search_spec, const ScoringSpecProto& scoring_spec,
    const ResultSpecProto& result_spec) {
  SearchResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  QueryStatsProto* query_stats = result_proto.mutable_query_stats();
  query_stats->set_is_first_page(true);
  query_stats->set_requested_page_size(result_spec.num_per_page());

  // TODO(b/305098009): deprecate search-related flat fields in query_stats.
  query_stats->set_num_namespaces_filtered(
      search_spec.namespace_filters_size());
  query_stats->set_num_schema_types_filtered(
      search_spec.schema_type_filters_size());
  query_stats->set_query_length(search_spec.query().length());
  query_stats->set_ranking_strategy(scoring_spec.rank_by());

  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }
  index_->PublishQueryStats(query_stats);

  libtextclassifier3::Status status = ValidateResultSpec(
      schema_store_.get(), document_store_.get(), result_spec);
  if (!status.ok()) {
    TransformStatus(status, result_status);
    return result_proto;
  }
  status = ValidateSearchSpec(search_spec, performance_configuration_);
  if (!status.ok()) {
    TransformStatus(status, result_status);
    return result_proto;
  }
  status = ValidateScoringSpec(scoring_spec);
  if (!status.ok()) {
    TransformStatus(status, result_status);
    return result_proto;
  }

  const JoinSpecProto& join_spec = search_spec.join_spec();
  std::unique_ptr<JoinChildrenFetcher> join_children_fetcher;
  ScoringSpecProto child_scoring_spec;
  EmbeddingQueryResults child_embedding_query_results;
  SectionRestrictQueryTermsMap child_query_terms;
  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();
  if (!join_spec.parent_property_expression().empty() &&
      !join_spec.child_property_expression().empty()) {
    query_stats->set_is_join_query(true);
    QueryStatsProto::SearchStats* child_search_stats =
        query_stats->mutable_child_search_stats();

    // Build a child scoring spec by copying the parent schema type alias map.
    // Note that this function will transfer the ownership of data from
    // search_spec.join_spec().nested_spec().scoring_spec() to the
    // child_scoring_spec.
    // Hence, that following functions should NOT access
    // search_spec.join_spec().nested_spec().scoring_spec() after this function
    // call, but using child_scoring_spec instead.
    //
    // TODO(b/379288742): Avoid making the copy of the parent schema type alias
    // map.
    child_scoring_spec = CopyParentSchemaTypeAliasMapToChild(
        scoring_spec, search_spec.join_spec().nested_spec().scoring_spec());

    // Process child query
    // TODO(b/372541905): Validate the child search spec.
    QueryScoringResults nested_query_scoring_results = ProcessQueryAndScore(
        join_spec.nested_spec().search_spec(), child_scoring_spec,
        join_spec.nested_spec().result_spec(),
        /*join_children_fetcher=*/nullptr, current_time_ms, child_search_stats);
    if (!nested_query_scoring_results.status.ok()) {
      TransformStatus(nested_query_scoring_results.status, result_status);
      return result_proto;
    }

    JoinProcessor join_processor(document_store_.get(), schema_store_.get(),
                                 qualified_id_join_index_.get(),
                                 current_time_ms);
    // Building a JoinChildrenFetcher for looking up child documents by parent
    // document id.
    libtextclassifier3::StatusOr<std::unique_ptr<JoinChildrenFetcher>>
        join_children_fetcher_or = join_processor.GetChildrenFetcher(
            search_spec.join_spec(),
            std::move(nested_query_scoring_results.scored_document_hits));
    if (!join_children_fetcher_or.ok()) {
      TransformStatus(join_children_fetcher_or.status(), result_status);
      return result_proto;
    }
    join_children_fetcher = std::move(join_children_fetcher_or).ValueOrDie();
    child_embedding_query_results =
        std::move(nested_query_scoring_results.embedding_query_results);
    child_query_terms = std::move(nested_query_scoring_results.query_terms);
  }

  // Process parent query
  QueryStatsProto::SearchStats* parent_search_stats =
      query_stats->mutable_parent_search_stats();
  QueryScoringResults query_scoring_results = ProcessQueryAndScore(
      search_spec, scoring_spec, result_spec, join_children_fetcher.get(),
      current_time_ms, parent_search_stats);
  // TODO(b/305098009): deprecate search-related flat fields in query_stats.
  query_stats->set_num_terms(parent_search_stats->num_terms());
  query_stats->set_parse_query_latency_ms(
      parent_search_stats->parse_query_latency_ms());
  query_stats->set_scoring_latency_ms(
      parent_search_stats->scoring_latency_ms());
  query_stats->set_num_documents_scored(
      parent_search_stats->num_documents_scored());
  if (!query_scoring_results.status.ok()) {
    TransformStatus(query_scoring_results.status, result_status);
    return result_proto;
  }

  // Returns early for empty result
  if (query_scoring_results.scored_document_hits.empty()) {
    result_status->set_code(StatusProto::OK);
    return result_proto;
  }

  std::unique_ptr<ResultAdjustmentInfo> child_result_adjustment_info;
  std::unique_ptr<ScoredDocumentHitsRanker> ranker;
  if (join_children_fetcher != nullptr) {
    std::unique_ptr<Timer> join_timer = clock_->GetNewTimer();
    // Join 2 scored document hits
    JoinProcessor join_processor(document_store_.get(), schema_store_.get(),
                                 qualified_id_join_index_.get(),
                                 current_time_ms);
    libtextclassifier3::StatusOr<std::vector<JoinedScoredDocumentHit>>
        joined_result_document_hits_or = join_processor.Join(
            join_spec, std::move(query_scoring_results.scored_document_hits),
            *join_children_fetcher);
    if (!joined_result_document_hits_or.ok()) {
      TransformStatus(joined_result_document_hits_or.status(), result_status);
      return result_proto;
    }
    std::vector<JoinedScoredDocumentHit> joined_result_document_hits =
        std::move(joined_result_document_hits_or).ValueOrDie();

    query_stats->set_join_latency_ms(join_timer->GetElapsedMilliseconds());

    std::unique_ptr<Timer> component_timer = clock_->GetNewTimer();
    // Ranks results
    ranker = std::make_unique<
        PriorityQueueScoredDocumentHitsRanker<JoinedScoredDocumentHit>>(
        std::move(joined_result_document_hits),
        /*is_descending=*/scoring_spec.order_by() ==
            ScoringSpecProto::Order::DESC);
    query_stats->set_ranking_latency_ms(
        component_timer->GetElapsedMilliseconds());

    // Construct the child's result adjustment info.
    bool get_child_embedding_match_info = join_spec.nested_spec()
                                              .result_spec()
                                              .snippet_spec()
                                              .get_embedding_match_info();
    std::unordered_set<DocumentId> documents_to_snippet_hint =
        get_child_embedding_match_info
            ? ranker->GetTopKChildDocumentIds(join_spec.nested_spec()
                                                  .result_spec()
                                                  .snippet_spec()
                                                  .num_to_snippet())
            : std::unordered_set<DocumentId>();
    child_result_adjustment_info = std::make_unique<ResultAdjustmentInfo>(
        join_spec.nested_spec().search_spec(), child_scoring_spec,
        join_spec.nested_spec().result_spec(), schema_store_.get(),
        child_embedding_query_results, std::move(documents_to_snippet_hint),
        std::move(child_query_terms));
  } else {
    // Non-join query
    std::unique_ptr<Timer> component_timer = clock_->GetNewTimer();
    // Ranks results
    ranker = std::make_unique<
        PriorityQueueScoredDocumentHitsRanker<ScoredDocumentHit>>(
        std::move(query_scoring_results.scored_document_hits),
        /*is_descending=*/scoring_spec.order_by() ==
            ScoringSpecProto::Order::DESC);
    query_stats->set_ranking_latency_ms(
        component_timer->GetElapsedMilliseconds());
  }

  // Construct the parent's result adjustment info.
  bool get_embedding_match_info =
      result_spec.snippet_spec().get_embedding_match_info();
  std::unordered_set<DocumentId> documents_to_snippet_hint =
      get_embedding_match_info
          ? ranker->GetTopKDocumentIds(
                result_spec.snippet_spec().num_to_snippet())
          : std::unordered_set<DocumentId>();
  auto parent_result_adjustment_info = std::make_unique<ResultAdjustmentInfo>(
      search_spec, scoring_spec, result_spec, schema_store_.get(),
      query_scoring_results.embedding_query_results,
      std::move(documents_to_snippet_hint),
      std::move(query_scoring_results.query_terms));

  std::unique_ptr<Timer> component_timer = clock_->GetNewTimer();
  // CacheAndRetrieveFirstPage and retrieves the document protos and snippets if
  // requested
  auto result_retriever_or = ResultRetrieverV2::Create(
      document_store_.get(), schema_store_.get(), language_segmenter_.get(),
      normalizer_.get(), &feature_flags_);
  if (!result_retriever_or.ok()) {
    TransformStatus(result_retriever_or.status(), result_status);
    query_stats->set_document_retrieval_latency_ms(
        component_timer->GetElapsedMilliseconds());
    return result_proto;
  }
  std::unique_ptr<ResultRetrieverV2> result_retriever =
      std::move(result_retriever_or).ValueOrDie();

  libtextclassifier3::StatusOr<std::pair<uint64_t, PageResult>>
      page_result_info_or = result_state_manager_->CacheAndRetrieveFirstPage(
          std::move(ranker), std::move(parent_result_adjustment_info),
          std::move(child_result_adjustment_info), result_spec, *schema_store_,
          *document_store_, *result_retriever, current_time_ms, query_stats);
  if (!page_result_info_or.ok()) {
    TransformStatus(page_result_info_or.status(), result_status);
    query_stats->set_document_retrieval_latency_ms(
        component_timer->GetElapsedMilliseconds());
    return result_proto;
  }
  std::pair<uint64_t, PageResult> page_result_info =
      std::move(page_result_info_or).ValueOrDie();

  // Assembles the final search result proto
  result_proto.mutable_results()->Reserve(
      page_result_info.second.results.size());

  int32_t child_count = 0;
  for (SearchResultProto::ResultProto& result :
       page_result_info.second.results) {
    child_count += result.joined_results_size();
    result_proto.mutable_results()->Add(std::move(result));
  }

  result_status->set_code(StatusProto::OK);
  if (page_result_info.first != kInvalidNextPageToken) {
    result_proto.set_next_page_token(page_result_info.first);
  }

  query_stats->set_document_retrieval_latency_ms(
      component_timer->GetElapsedMilliseconds());
  query_stats->set_num_results_returned_current_page(
      result_proto.results_size());

  query_stats->set_num_joined_results_returned_current_page(child_count);

  query_stats->set_num_results_with_snippets(
      page_result_info.second.num_results_with_snippets);
  return result_proto;
}

/*static*/ libtextclassifier3::StatusOr<TokenizedDocument>
IcingSearchEngine::PrepareDocumentsForIndexing(
    const DocumentStore* document_store, const SchemaStore* schema_store,
    const LanguageSegmenter* language_segmenter,
    bool enable_delete_propagation_from, DocumentProto&& document,
    int64_t current_time_ms) {
  ICING_ASSIGN_OR_RETURN(
      TokenizedDocument tokenized_document,
      TokenizedDocument::Create(schema_store, language_segmenter,
                                current_time_ms, std::move(document)));

  if (!enable_delete_propagation_from) {
    return tokenized_document;
  }

  // Make a temporary vector to hold the single tokenized document for
  // DocumentDependencyProcessor.
  std::vector<TokenizedDocument> tmp_tokenized_documents;
  tmp_tokenized_documents.push_back(std::move(tokenized_document));

  ICING_ASSIGN_OR_RETURN(
      DocumentDependencyProcessor dependency_processor,
      DocumentDependencyProcessor::Create(
          document_store, tmp_tokenized_documents, current_time_ms));
  ICING_RETURN_IF_ERROR(dependency_processor.Evaluate());

  return std::move(tmp_tokenized_documents[0]);
}

libtextclassifier3::StatusOr<TokenizedDocument>
IcingSearchEngine::PrepareDocumentsForIndexing(DocumentProto&& document,
                                               int64_t current_time_ms) {
  return PrepareDocumentsForIndexing(document_store_.get(), schema_store_.get(),
                                     language_segmenter_.get(),
                                     options_.enable_delete_propagation_from(),
                                     std::move(document), current_time_ms);
}

IcingSearchEngine::QueryScoringResults IcingSearchEngine::ProcessQueryAndScore(
    const SearchSpecProto& search_spec, const ScoringSpecProto& scoring_spec,
    const ResultSpecProto& result_spec,
    const JoinChildrenFetcher* join_children_fetcher, int64_t current_time_ms,
    QueryStatsProto::SearchStats* search_stats) {
  search_stats->set_num_namespaces_filtered(
      search_spec.namespace_filters_size());
  search_stats->set_num_schema_types_filtered(
      search_spec.schema_type_filters_size());
  search_stats->set_query_length(search_spec.query().length());
  search_stats->set_ranking_strategy(scoring_spec.rank_by());

  std::unique_ptr<Timer> component_timer = clock_->GetNewTimer();

  // Gets unordered results from query processor
  auto query_processor_or = QueryProcessor::Create(
      index_.get(), integer_index_.get(), embedding_index_.get(),
      language_segmenter_.get(), normalizer_.get(), document_store_.get(),
      schema_store_.get(), join_children_fetcher, clock_.get(),
      &feature_flags_);
  if (!query_processor_or.ok()) {
    search_stats->set_parse_query_latency_ms(
        component_timer->GetElapsedMilliseconds());
    return QueryScoringResults(std::move(query_processor_or).status(),
                               /*query_terms_in=*/{},
                               /*embedding_query_results_in=*/{},
                               /*scored_document_hits_in=*/{});
  }
  std::unique_ptr<QueryProcessor> query_processor =
      std::move(query_processor_or).ValueOrDie();

  auto ranking_strategy_or = GetRankingStrategyFromScoringSpec(scoring_spec);
  libtextclassifier3::StatusOr<QueryResults> query_results_or;
  if (ranking_strategy_or.ok()) {
    query_results_or = query_processor->ParseSearch(
        search_spec, ranking_strategy_or.ValueOrDie(),
        result_spec.snippet_spec().get_embedding_match_info(), current_time_ms,
        search_stats);
  } else {
    query_results_or = ranking_strategy_or.status();
  }
  search_stats->set_parse_query_latency_ms(
      component_timer->GetElapsedMilliseconds());
  if (!query_results_or.ok()) {
    return QueryScoringResults(std::move(query_results_or).status(),
                               /*query_terms_in=*/{},
                               /*embedding_query_results_in=*/{},
                               /*scored_document_hits_in=*/{});
  }
  QueryResults query_results = std::move(query_results_or).ValueOrDie();

  // Set SearchStats related to QueryResults.
  int term_count = 0;
  for (const auto& section_and_terms : query_results.query_terms) {
    term_count += section_and_terms.second.size();
  }
  search_stats->set_num_terms(term_count);

  if (query_results.features_in_use.count(kNumericSearchFeature)) {
    search_stats->set_is_numeric_query(true);
  }

  component_timer = clock_->GetNewTimer();
  // Scores but does not rank the results.
  libtextclassifier3::StatusOr<std::unique_ptr<ScoringProcessor>>
      scoring_processor_or = ScoringProcessor::Create(
          scoring_spec, /*default_semantic_metric_type=*/
          search_spec.embedding_query_metric_type(), document_store_.get(),
          schema_store_.get(), current_time_ms, join_children_fetcher,
          &query_results.embedding_query_results, &feature_flags_);
  if (!scoring_processor_or.ok()) {
    return QueryScoringResults(std::move(scoring_processor_or).status(),
                               std::move(query_results.query_terms),
                               std::move(query_results.embedding_query_results),
                               /*scored_document_hits_in=*/{});
  }
  std::unique_ptr<ScoringProcessor> scoring_processor =
      std::move(scoring_processor_or).ValueOrDie();
  std::vector<ScoredDocumentHit> scored_document_hits =
      scoring_processor->Score(
          std::move(query_results.root_iterator), result_spec.num_to_score(),
          &query_results.query_term_iterators, search_stats);
  search_stats->set_scoring_latency_ms(
      component_timer->GetElapsedMilliseconds());

  return QueryScoringResults(libtextclassifier3::Status::OK,
                             std::move(query_results.query_terms),
                             std::move(query_results.embedding_query_results),
                             std::move(scored_document_hits));
}

SearchResultProto IcingSearchEngine::GetNextPage(uint64_t next_page_token) {
  GetNextPageRequestProto request_proto;
  request_proto.set_next_page_token(next_page_token);

  return GetNextPage(std::move(request_proto));
}

SearchResultProto IcingSearchEngine::GetNextPage(
    GetNextPageRequestProto&& get_next_page_request) {
  SearchResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  QueryStatsProto* query_stats = result_proto.mutable_query_stats();
  query_stats->set_is_first_page(false);
  std::unique_ptr<Timer> overall_timer = clock_->GetNewTimer();
  // ResultStateManager has its own writer lock, so here we only need a reader
  // lock for other components.
  absl_ports::shared_lock l(&mutex_);
  query_stats->set_lock_acquisition_latency_ms(
      overall_timer->GetElapsedMilliseconds());
  if (!initialized_) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  auto result_retriever_or = ResultRetrieverV2::Create(
      document_store_.get(), schema_store_.get(), language_segmenter_.get(),
      normalizer_.get(), &feature_flags_);
  if (!result_retriever_or.ok()) {
    TransformStatus(result_retriever_or.status(), result_status);
    return result_proto;
  }
  std::unique_ptr<ResultRetrieverV2> result_retriever =
      std::move(result_retriever_or).ValueOrDie();

  uint64_t next_page_token = get_next_page_request.next_page_token();
  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();
  libtextclassifier3::StatusOr<std::pair<uint64_t, PageResult>>
      page_result_info_or = result_state_manager_->GetNextPage(
          next_page_token,
          get_next_page_request.max_results_to_retrieve_from_page(),
          *result_retriever, current_time_ms);
  if (!page_result_info_or.ok()) {
    if (absl_ports::IsNotFound(page_result_info_or.status())) {
      // - If calling GetNextPage with an invalid page token, return OK with an
      //   empty result.
      // - If the token is valid but getting NOT_FOUND error, then it is likely
      //   that the corresponding ResultState has been removed due to cache
      //   eviction (caused by cache budget limit exceeded or
      //   SetSchema/Optimize). In this case, we should return an additional
      //   (warning) field to the client indicating that the pagination is
      //   incomplete.
      result_status->set_code(StatusProto::OK);

      if (next_page_token != kInvalidNextPageToken) {
        result_proto.set_page_token_not_found(true);
        query_stats->set_page_token_type(
            QueryStatsProto::PageTokenType::NOT_FOUND);
      } else {
        query_stats->set_page_token_type(QueryStatsProto::PageTokenType::EMPTY);
      }
    } else {
      // Real error, pass up.
      TransformStatus(page_result_info_or.status(), result_status);
    }
    return result_proto;
  }

  std::pair<uint64_t, PageResult> page_result_info =
      std::move(page_result_info_or).ValueOrDie();
  query_stats->set_requested_page_size(
      page_result_info.second.requested_page_size);

  // Assembles the final search result proto
  result_proto.mutable_results()->Reserve(
      page_result_info.second.results.size());

  int32_t child_count = 0;
  for (SearchResultProto::ResultProto& result :
       page_result_info.second.results) {
    child_count += result.joined_results_size();
    result_proto.mutable_results()->Add(std::move(result));
  }

  result_status->set_code(StatusProto::OK);
  if (page_result_info.first != kInvalidNextPageToken) {
    result_proto.set_next_page_token(page_result_info.first);
  }

  // The only thing that we're doing is document retrieval. So document
  // retrieval latency and overall latency are the same and can use the same
  // timer.
  query_stats->set_document_retrieval_latency_ms(
      overall_timer->GetElapsedMilliseconds());
  query_stats->set_latency_ms(overall_timer->GetElapsedMilliseconds());
  query_stats->set_num_results_returned_current_page(
      result_proto.results_size());
  query_stats->set_num_results_with_snippets(
      page_result_info.second.num_results_with_snippets);
  query_stats->set_num_joined_results_returned_current_page(child_count);
  query_stats->set_page_token_type(QueryStatsProto::PageTokenType::VALID);

  return result_proto;
}

void IcingSearchEngine::InvalidateNextPageToken(uint64_t next_page_token) {
  absl_ports::shared_lock l(&mutex_);
  if (!initialized_) {
    ICING_LOG(ERROR) << "IcingSearchEngine has not been initialized!";
    return;
  }
  result_state_manager_->InvalidateResultState(next_page_token);
}

HandleExpiredDocumentsResultProto IcingSearchEngine::HandleExpiredDocuments() {
  absl_ports::unique_lock l(&mutex_);

  if (!initialized_) {
    HandleExpiredDocumentsResultProto result_proto;
    StatusProto* result_status = result_proto.mutable_status();
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message("IcingSearchEngine has not been initialized!");
    return result_proto;
  }

  return HandleExpiredDocumentsLocked();
}

HandleExpiredDocumentsResultProto
IcingSearchEngine::HandleExpiredDocumentsLocked(
    bool ignore_deletion_event_failure) {
  HandleExpiredDocumentsResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  // We don't need to purge expired documents before delete propagation is
  // supported, since in search API it will automatically filter out expired
  // documents. However, when delete propagation is enabled, we need to purge
  // expired documents explicitly in order to propagate deletion to their
  // children. Therefore, this API is implemented and can be released together
  // with the delete propagation feature.
  if (!options_.enable_delete_propagation_from()) {
    result_status->set_code(StatusProto::FAILED_PRECONDITION);
    result_status->set_message(
        "Delete propagation is not enabled in this Icing instance!");
    return result_proto;
  }

  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();
  // Step 1: purge expired documents.
  auto expired_docs_group_info_or = document_store_->PurgeExpiredDocuments(
      current_time_ms, ignore_deletion_event_failure);
  if (!expired_docs_group_info_or.ok()) {
    TransformStatus(expired_docs_group_info_or.status(), result_status);
    return result_proto;
  }
  DocumentGroupInfo expired_docs_group_info =
      std::move(expired_docs_group_info_or).ValueOrDie();

  // Step 2: propagate deletion to their children.
  std::unordered_set<DocumentId> expired_doc_ids =
      expired_docs_group_info.GetAllDocumentIds();

  auto propagated_deleted_docs_group_info_or = PropagateDelete(
      expired_doc_ids, current_time_ms, ignore_deletion_event_failure);
  if (!propagated_deleted_docs_group_info_or.ok()) {
    TransformStatus(propagated_deleted_docs_group_info_or.status(),
                    result_status);
    return result_proto;
  }
  DocumentGroupInfo propagated_deleted_docs_group_info =
      std::move(propagated_deleted_docs_group_info_or).ValueOrDie();

  // Get the next expiration timestamp.
  int64_t next_expired_doc_ts_ms =
      document_store_->GetNextExpiredDocumentTimestampMs(current_time_ms);
  result_proto.set_next_expiration_timestamp_ms(next_expired_doc_ts_ms);

  // Step 3: reschedule the task to handle next expired document(s).
  if (task_scheduler_ != nullptr) {
    if (next_expired_doc_ts_ms < 0) {
      // No more expired documents. Cancel the scheduled task.
      task_scheduler_->Cancel(kHandleExpiredDocumentsTaskId);
    } else {
      task_scheduler_->ScheduleAt(kHandleExpiredDocumentsTaskId,
                                  CreateHandleExpiredDocumentsTask(),
                                  next_expired_doc_ts_ms);
    }
  }

  result_proto.set_num_expired_documents(
      static_cast<int32_t>(expired_docs_group_info.GetTotalNumDocs()));
  result_proto.set_num_propagated_deleted_documents(static_cast<int32_t>(
      propagated_deleted_docs_group_info.GetTotalNumDocs()));

  // Add all deleted documents to the result proto, grouped by DocumentGroupKey
  // (schema, namespace).
  expired_docs_group_info.Merge(std::move(propagated_deleted_docs_group_info));
  *result_proto.mutable_deleted_document_group_info() =
      std::move(expired_docs_group_info).SerializeToProto();

  // Write database stableness log if needed.
  if (result_proto.num_expired_documents() > 0 ||
      result_proto.num_propagated_deleted_documents() > 0) {
    WriteDatabaseStablenessLog(IcingApiCallType::HANDLE_EXPIRED_DOCUMENTS);
  }

  result_status->set_code(StatusProto::OK);
  return result_proto;
}

BlobProto IcingSearchEngine::OpenWriteBlob(
    const PropertyProto::BlobHandleProto& blob_handle) {
  BlobProto blob_proto;
  StatusProto* status = blob_proto.mutable_status();

  absl_ports::unique_lock l(&mutex_);
  if (blob_store_ == nullptr) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message(
        "Open write blob is not supported in this Icing instance!");
    return blob_proto;
  }

  if (!initialized_) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("IcingSearchEngine has not been initialized!");
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }

  blob_proto = blob_store_->OpenWrite(blob_handle);
  WriteDatabaseStablenessLog(IcingApiCallType::OPEN_WRITE_BLOB);
  blob_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return blob_proto;
}

BlobProto IcingSearchEngine::RemoveBlob(
    const PropertyProto::BlobHandleProto& blob_handle) {
  BlobProto blob_proto;
  StatusProto* status = blob_proto.mutable_status();

  absl_ports::unique_lock l(&mutex_);
  if (blob_store_ == nullptr) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("Remove blob is not supported in this Icing instance!");
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }

  if (!initialized_) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("IcingSearchEngine has not been initialized!");
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }
  blob_proto = blob_store_->RemoveBlob(blob_handle);
  WriteDatabaseStablenessLog(IcingApiCallType::REMOVE_BLOB);
  blob_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return blob_proto;
}

BlobProto IcingSearchEngine::OpenReadBlob(
    const PropertyProto::BlobHandleProto& blob_handle) {
  BlobProto blob_proto;
  StatusProto* status = blob_proto.mutable_status();
  absl_ports::shared_lock l(&mutex_);
  if (blob_store_ == nullptr) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message(
        "Open read blob is not supported in this Icing instance!");
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }

  if (!initialized_) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("IcingSearchEngine has not been initialized!");
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    ICING_LOG(ERROR) << status->message();
    return blob_proto;
  }
  blob_proto = blob_store_->OpenRead(blob_handle);
  blob_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return blob_proto;
}

BlobProto IcingSearchEngine::CommitBlob(
    const PropertyProto::BlobHandleProto& blob_handle,
    std::optional<BlobKeyProto> blob_key) {
  BlobProto blob_proto;
  StatusProto* status = blob_proto.mutable_status();
  absl_ports::unique_lock l(&mutex_);
  if (blob_store_ == nullptr) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("Commit blob is not supported in this Icing instance!");
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }

  if (!initialized_) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("IcingSearchEngine has not been initialized!");
    ICING_LOG(ERROR) << status->message();
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }
  blob_proto =
      blob_store_->CommitBlob(blob_handle, std::move(blob_key));
  WriteDatabaseStablenessLog(IcingApiCallType::COMMIT_BLOB);
  blob_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return blob_proto;
}

BlobProto IcingSearchEngine::GetBlobKey(
    const PropertyProto::BlobHandleProto& blob_handle) {
  BlobProto blob_proto;
  StatusProto* status = blob_proto.mutable_status();
  absl_ports::shared_lock l(&mutex_);
  if (blob_store_ == nullptr) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message(
        "Get blob key is not supported in this Icing instance!");
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }

  if (!initialized_) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("IcingSearchEngine has not been initialized!");
    ICING_LOG(ERROR) << status->message();
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }
  blob_proto = blob_store_->GetBlobKey(blob_handle);
  blob_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return blob_proto;
}

BlobProto IcingSearchEngine::GetAllBlobInfos() {
  BlobProto blob_proto;
  StatusProto* status = blob_proto.mutable_status();
  absl_ports::shared_lock l(&mutex_);

  if (blob_store_ == nullptr) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message(
        "Get all blob info is not supported in this Icing instance!");
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }

  if (!initialized_) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("IcingSearchEngine has not been initialized!");
    ICING_LOG(ERROR) << status->message();
    blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return blob_proto;
  }
  blob_proto = blob_store_->GetAllBlobInfos();
  blob_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return blob_proto;
}

BlobProto IcingSearchEngine::PutBlobInfos(const BlobProto& blob_info_protos) {
  BlobProto result_blob_proto;
  StatusProto* status = result_blob_proto.mutable_status();
  absl_ports::unique_lock l(&mutex_);
  if (blob_store_ == nullptr) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message(
        "Put blob info is not supported in this Icing instance!");
    result_blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_blob_proto;
  }

  if (!initialized_) {
    status->set_code(StatusProto::FAILED_PRECONDITION);
    status->set_message("IcingSearchEngine has not been initialized!");
    ICING_LOG(ERROR) << status->message();
    result_blob_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_blob_proto;
  }

  result_blob_proto = blob_store_->PutBlobInfos(blob_info_protos);
  WriteDatabaseStablenessLog(IcingApiCallType::PUT_BLOB_INFOS);
  result_blob_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_blob_proto;
}

libtextclassifier3::StatusOr<DocumentStore::OptimizeResult>
IcingSearchEngine::OptimizeDocumentStore(
    std::unordered_set<std::string>&& potentially_optimizable_blob_handles,
    OptimizeStatsProto* optimize_stats) {
  // Gets the current directory path and an empty tmp directory path for
  // document store optimization.
  const std::string current_document_dir =
      MakeDocumentDirectoryPath(options_.base_dir());
  const std::string temporary_document_dir =
      MakeDocumentTemporaryDirectoryPath(options_.base_dir());
  if (!filesystem_->DeleteDirectoryRecursively(
          temporary_document_dir.c_str()) ||
      !filesystem_->CreateDirectoryRecursively(
          temporary_document_dir.c_str())) {
    return absl_ports::AbortedError(absl_ports::StrCat(
        "Failed to create a tmp directory: ", temporary_document_dir));
  }

  // Copies valid document data to tmp directory
  libtextclassifier3::StatusOr<DocumentStore::OptimizeResult>
      optimize_result_or = document_store_->OptimizeInto(
          temporary_document_dir, language_segmenter_.get(),
          std::move(potentially_optimizable_blob_handles), optimize_stats);

  // Handles error if any
  if (!optimize_result_or.ok()) {
    filesystem_->DeleteDirectoryRecursively(temporary_document_dir.c_str());
    return absl_ports::Annotate(
        absl_ports::AbortedError("Failed to optimize document store"),
        optimize_result_or.status().error_message());
  }
  const DocumentStore::OptimizeResult& optimize_result =
      optimize_result_or.ValueOrDie();

  std::unique_ptr<ResultStateManager> temp_result_state_manager;
  if (options_.enable_optimize_result_states()) {
    // New workflow:
    // - Keep the existing ResultStateManager and ResultStateV2 instances.
    // - Convert the internal ids to the new ones after optimization.
    //
    // For convenience, let's move out the existing result state manager pointer
    // to a local temp variable and reset result_state_manager_ to nullptr.
    // - This will always keep result_state_manager_ invalid during optimization
    //   regardless of whether enable_optimize_result_states is true or false.
    // - Then, we don't need to add additional result_state_manager_ reset for
    //   error handling on the new workflow.
    // - Finally we will move the temp result state manager back to
    //   result_state_manager_ after optimization succeeds.
    ICING_LOG(INFO)
        << "Transferring result states from the old result state manager due "
           "to optimize. All existing result states will be converted to new "
           "result states after initializing the new document store.";
    temp_result_state_manager = std::move(result_state_manager_);
  } else {
    // result_state_manager_ depends on document_store_. So we need to reset it
    // at the same time that we reset the document_store_.
    ICING_LOG(INFO) << "Resetting result state manager due to optimize. All "
                       "existing result states will be invalidated.";
  }
  result_state_manager_.reset();
  document_store_.reset();

  // When swapping files, always put the current working directory at the
  // second place because it is renamed at the latter position so we're less
  // vulnerable to errors.
  if (!filesystem_->SwapFiles(temporary_document_dir.c_str(),
                              current_document_dir.c_str())) {
    ICING_LOG(ERROR) << "Failed to swap files";

    // Ensures that current directory is still present.
    if (!filesystem_->CreateDirectoryRecursively(
            current_document_dir.c_str())) {
      // Can't even create the old directory. Mark as uninitialized and return
      // INTERNAL.
      initialized_ = false;
      return absl_ports::InternalError(
          "Failed to create file directory for document store");
    }

    // Tries to rebuild document store if swapping fails, to avoid leaving the
    // system in the broken state for future operations.
    auto create_result_or = DocumentStore::Create(
        filesystem_.get(), current_document_dir, clock_.get(),
        schema_store_.get(), &feature_flags_,
        /*force_recovery_and_revalidate_documents=*/false,
        /*pre_mapping_fbv=*/false, /*use_persistent_hash_map=*/true,
        options_.compression_level(), options_.compression_threshold_bytes(),
        options_.compression_mem_level(),
        /*initialize_stats=*/nullptr, deletion_store_.get());
    // TODO(b/144458732): Implement a more robust version of
    // TC_ASSIGN_OR_RETURN that can support error logging.
    if (!create_result_or.ok()) {
      // Unable to create DocumentStore from the old file. Mark as uninitialized
      // and return INTERNAL.
      initialized_ = false;
      ICING_LOG(ERROR) << "Failed to create document store instance";
      return absl_ports::Annotate(
          absl_ports::InternalError("Failed to create document store instance"),
          create_result_or.status().error_message());
    }
    document_store_ = std::move(create_result_or.ValueOrDie().document_store);
    result_state_manager_ = std::make_unique<ResultStateManager>(
        performance_configuration_.max_num_total_hits);

    // Potential data loss
    // TODO(b/147373249): Find a way to detect true data loss error
    return absl_ports::DataLossError(
        "Failed to optimize document store, there might be data loss");
  }

  // Recreates the doc store instance
  auto create_result_or = DocumentStore::Create(
      filesystem_.get(), current_document_dir, clock_.get(),
      schema_store_.get(), &feature_flags_,
      /*force_recovery_and_revalidate_documents=*/false,
      /*pre_mapping_fbv=*/false, /*use_persistent_hash_map=*/true,
      options_.compression_level(), options_.compression_threshold_bytes(),
      options_.compression_mem_level(),
      /*initialize_stats=*/nullptr, deletion_store_.get());
  if (!create_result_or.ok()) {
    // Unable to create DocumentStore from the new file. Mark as uninitialized
    // and return INTERNAL.
    initialized_ = false;
    return absl_ports::InternalError(
        "Document store has been optimized, but a valid document store "
        "instance can't be created");
  }
  DocumentStore::CreateResult create_result =
      std::move(create_result_or).ValueOrDie();
  document_store_ = std::move(create_result.document_store);

  // The expired documents that weren't copied are now deleted. This is done
  // after switching to the new document store, so that they aren't reported
  // as deleted if switching fails and they stay in the old one.
  libtextclassifier3::Status put_deletion_events_status =
      document_store_->PutExpiredDocumentDeletionEvents(
          optimize_result.expired_document_deletion_events);
  if (!put_deletion_events_status.ok()) {
    ICING_LOG(ERROR) << "Failed to put DeletionEvents for expired documents: "
                     << put_deletion_events_status.error_message();
  }

  // Recreate the result state manager instance.
  if (!options_.enable_optimize_result_states()) {
    // Old workflow: reset the result state manager with a new instance. All
    // existing result states will be invalidated.
    result_state_manager_ = std::make_unique<ResultStateManager>(
        performance_configuration_.max_num_total_hits);
  } else if (temp_result_state_manager == nullptr) {
    // Safe check for temp_result_state_manager being nullptr. This should never
    // happen, but if it does, then reset the result state manager with a new
    // instance.
    ICING_LOG(ERROR) << "Temp result state manager is nullptr with "
                        "enable_optimize_result_states enabled. This should "
                        "never happen. Resetting result state manager.";
    result_state_manager_ = std::make_unique<ResultStateManager>(
        performance_configuration_.max_num_total_hits);
  } else {
    // Optimize ResultStateManager (by converting ids) and move back the
    // pointer to result_state_manager_.
    temp_result_state_manager->Optimize(optimize_result);
    result_state_manager_ = std::move(temp_result_state_manager);
  }

  // Deletes tmp directory
  if (!filesystem_->DeleteDirectoryRecursively(
          temporary_document_dir.c_str())) {
    ICING_LOG(ERROR) << "Document store has been optimized, but it failed to "
                        "delete temporary file directory";
  }

  // Since we created new (optimized) document store with correct PersistToDisk
  // call, we shouldn't have data loss or regenerate derived files. Therefore,
  // if we really encounter any of these situations, then return DataLossError
  // to let the caller rebuild index.
  if (create_result.data_loss != DataLoss::NONE ||
      create_result.derived_files_regenerated) {
    return absl_ports::DataLossError(
        "Unexpected data loss or derived files regenerated for new document "
        "store");
  }

  return optimize_result_or;
}

IcingSearchEngine::IndexRestorationResult
IcingSearchEngine::RestoreIndexIfNeeded() {
  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();

  DocumentId last_stored_document_id =
      document_store_->last_added_document_id();
  if (last_stored_document_id == index_->last_added_document_id() &&
      last_stored_document_id == integer_index_->last_added_document_id() &&
      last_stored_document_id ==
          qualified_id_join_index_->last_added_document_id() &&
      last_stored_document_id == embedding_index_->last_added_document_id()) {
    // No need to recover.
    return IndexRestorationResult(libtextclassifier3::Status::OK);
  }

  if (last_stored_document_id == kInvalidDocumentId) {
    // Document store is empty but index is not. Clear the index.
    return IndexRestorationResult(ClearAllIndices());
  }

  // Truncate indices first.
  auto truncate_result_or = TruncateIndicesTo(last_stored_document_id);
  if (!truncate_result_or.ok()) {
    return IndexRestorationResult(std::move(truncate_result_or).status());
  }
  TruncateIndexResult truncate_result =
      std::move(truncate_result_or).ValueOrDie();

  if (truncate_result.first_document_to_reindex > last_stored_document_id) {
    // Nothing to restore. Just return.
    return IndexRestorationResult(libtextclassifier3::Status::OK);
  }

  auto data_indexing_handlers_or = CreateDataIndexingHandlers();
  if (!data_indexing_handlers_or.ok()) {
    return IndexRestorationResult(std::move(data_indexing_handlers_or).status(),
                                  /*num_failed_reindexed_documents_in=*/0,
                                  /*num_deleted_documents_in=*/0,
                                  truncate_result);
  }
  // By using recovery_mode for IndexProcessor, we're able to replay documents
  // from smaller document id and it will skip documents that are already been
  // indexed.
  IndexProcessor index_processor(
      std::move(data_indexing_handlers_or).ValueOrDie(), clock_.get(),
      /*recovery_mode=*/true);

  ICING_VLOG(1) << "Restoring index by replaying documents from document id "
                << truncate_result.first_document_to_reindex
                << " to document id " << last_stored_document_id;
  auto replay_result_or = ReplayDocumentsForIndexRestoration(
      options_, document_store_.get(), schema_store_.get(),
      language_segmenter_.get(), qualified_id_join_index_.get(),
      &index_processor, truncate_result.first_document_to_reindex,
      last_stored_document_id, current_time_ms);
  if (!replay_result_or.ok()) {
    return IndexRestorationResult(std::move(replay_result_or).status(),
                                  /*num_failed_reindexed_documents_in=*/0,
                                  /*num_deleted_documents_in=*/0,
                                  truncate_result);
  }
  ReplayDocumentsResult replay_result =
      std::move(replay_result_or).ValueOrDie();

  if (truncate_result.embedding_index_needed_restoration &&
      task_scheduler_ != nullptr &&
      task_scheduler_->GetScheduledTimeMs(kMaintainAnnIndexTaskId) < 0) {
    task_scheduler_->ScheduleAt(
        kMaintainAnnIndexTaskId, CreateMaintainAnnIndexTask(),
        clock_->GetSystemTimeMilliseconds() + kMaintainAnnIndexDelayMs);
  }

  return IndexRestorationResult(std::move(replay_result.overall_status),
                                replay_result.num_failed_reindexed_documents,
                                replay_result.num_deleted_documents,
                                truncate_result);
}

/*static*/ libtextclassifier3::StatusOr<
    IcingSearchEngine::ReplayDocumentsResult>
IcingSearchEngine::ReplayDocumentsForIndexRestoration(
    const IcingSearchEngineOptions& options, DocumentStore* document_store,
    const SchemaStore* schema_store,
    const LanguageSegmenter* language_segmenter,
    const QualifiedIdJoinIndex* qualified_id_join_index,
    IndexProcessor* index_processor, DocumentId start_document_id,
    DocumentId end_document_id, int64_t current_time_ms) {
  std::unordered_set<DocumentId> failed_document_ids;
  libtextclassifier3::Status overall_status;

  for (DocumentId document_id = start_document_id;
       document_id <= end_document_id; ++document_id) {
    libtextclassifier3::StatusOr<DocumentProto> document_or =
        document_store->Get(document_id);

    if (!document_or.ok()) {
      if (absl_ports::IsInvalidArgument(document_or.status()) ||
          absl_ports::IsNotFound(document_or.status())) {
        // Skips invalid and non-existing documents.
        continue;
      } else {
        // Returns other errors
        return std::move(document_or).status();
      }
    }
    DocumentProto document(std::move(document_or).ValueOrDie());

    libtextclassifier3::Status status;
    libtextclassifier3::StatusOr<TokenizedDocument> tokenized_document_or =
        PrepareDocumentsForIndexing(document_store, schema_store,
                                    language_segmenter,
                                    options.enable_delete_propagation_from(),
                                    std::move(document), current_time_ms);
    if (!tokenized_document_or.ok()) {
      status = std::move(tokenized_document_or).status();
    } else {
      // No valid old_document_id should be used here since we're in recovery
      // mode and there is no "existing document replacement/update".
      status = index_processor->IndexDocument(
          tokenized_document_or.ValueOrDie(), document_id,
          /*old_document_id=*/kInvalidDocumentId);
    }

    if (options.enable_index_restoration_critical_error_handling_fix() &&
        absl_ports::IsInternal(status)) {
      // Real error, probably due to critical I/O failures. We cannot continue
      // index restoration, so return the error.
      ICING_LOG(ERROR) << "Index restoration internal error: "
                       << status.error_message();
      return status;
    }
    if (!status.ok()) {
      // We encountered some non-fatal error (failing to tokenize, enforce
      // dependency or index the document). Then log the error, add the document
      // id into failed_document_ids (so we can delete it later), and continue
      // restoration.
      ICING_LOG(WARNING) << "Failed to restore index for document "
                         << document_id << ": " << status.error_message();
      failed_document_ids.insert(document_id);

      // Set the overall status to data loss error.
      overall_status = absl_ports::DataLossError(status.error_message());
    }
  }

  // Delete all failed documents and propagate deletion to their child
  // documents. If there is any error, log it without failing index restoration.
  // TODO(b/384947619): add metadata of deleted documents into
  //   InitializeResultProto.
  int num_propagated_deleted_docs = 0;
  for (DocumentId document_id : failed_document_ids) {
    libtextclassifier3::StatusOr<DocumentMetadata> deleted_metadata_or =
        document_store->ForceDelete(document_id);
    if (!deleted_metadata_or.ok()) {
      // This is pretty dire (and, hopefully, unlikely). Log the error and
      // skip it.
      ICING_LOG(WARNING) << "Cannot delete document " << document_id
                         << " that which failed to index: "
                         << deleted_metadata_or.status().error_message();
    }
  }

  // Propagate deletion to child documents. Call PropagateDelete directly here
  // since the delete propagation flag will be checked there.
  auto propagated_deleted_child_docs_group_info_map_or =
      PropagateDelete(schema_store, qualified_id_join_index, document_store,
                      failed_document_ids, current_time_ms,
                      options.enable_delete_propagation_from());
  if (!propagated_deleted_child_docs_group_info_map_or.ok()) {
    ICING_LOG(WARNING)
        << "Cannot propagate deletion for child documents of failed "
           "documents during index restoration: "
        << propagated_deleted_child_docs_group_info_map_or.status()
               .error_message();
  } else {
    num_propagated_deleted_docs =
        propagated_deleted_child_docs_group_info_map_or.ValueOrDie()
            .GetTotalNumDocs();
    ICING_LOG(INFO)
        << "Successfully deleted " << failed_document_ids.size()
        << " documents that failed to index, and propagated deletion to "
        << num_propagated_deleted_docs
        << " child documents during index restoration.";
  }

  return ReplayDocumentsResult{
      .overall_status = std::move(overall_status),
      .num_failed_reindexed_documents =
          static_cast<int>(failed_document_ids.size()),
      .num_deleted_documents = static_cast<int>(failed_document_ids.size()) +
                               num_propagated_deleted_docs};
}

libtextclassifier3::StatusOr<bool> IcingSearchEngine::LostPreviousSchema() {
  if (feature_flags_.schema_store_release_cached_proto_after_use()) {
    if (schema_store_->HasSchemaSuccessfullySet()) {
      return false;
    }
  } else {
    auto status_or = schema_store_->GetFileBackedSchemaProto();
    if (status_or.ok()) {
      // Found a schema.
      return false;
    }

    if (!absl_ports::IsNotFound(status_or.status())) {
      // Any other type of error
      return status_or.status();
    }
  }

  // We know: We don't have a schema now.
  //
  // We know: If no documents have been added, then the last_added_document_id
  // will be invalid.
  //
  // So: If documents have been added before and we don't have a schema now,
  // then that means we must have had a schema at some point. Since we wouldn't
  // accept documents without a schema to validate them against.
  return document_store_->last_added_document_id() != kInvalidDocumentId;
}

libtextclassifier3::StatusOr<std::vector<std::unique_ptr<DataIndexingHandler>>>
IcingSearchEngine::CreateDataIndexingHandlers() {
  std::vector<std::unique_ptr<DataIndexingHandler>> handlers;

  // Term index handler
  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<TermIndexingHandler> term_indexing_handler,
      TermIndexingHandler::Create(
          clock_.get(), normalizer_.get(), index_.get(),
          options_.build_property_existence_metadata_hits()));
  handlers.push_back(std::move(term_indexing_handler));

  // Integer index handler
  ICING_ASSIGN_OR_RETURN(std::unique_ptr<IntegerSectionIndexingHandler>
                             integer_section_indexing_handler,
                         IntegerSectionIndexingHandler::Create(
                             clock_.get(), integer_index_.get()));
  handlers.push_back(std::move(integer_section_indexing_handler));

  // Qualified id join index handler
  ICING_ASSIGN_OR_RETURN(std::unique_ptr<QualifiedIdJoinIndexingHandler>
                             qualified_id_join_indexing_handler,
                         QualifiedIdJoinIndexingHandler::Create(
                             clock_.get(), document_store_.get(),
                             qualified_id_join_index_.get(), &feature_flags_));
  handlers.push_back(std::move(qualified_id_join_indexing_handler));

  // Embedding index handler
  ICING_ASSIGN_OR_RETURN(
      std::unique_ptr<EmbeddingIndexingHandler> embedding_indexing_handler,
      EmbeddingIndexingHandler::Create(clock_.get(), embedding_index_.get()));
  handlers.push_back(std::move(embedding_indexing_handler));
  return handlers;
}

void IcingSearchEngine::WriteDatabaseStablenessLog(
    IcingApiCallType::Code call_type) {
  if (!options_.enable_database_stableness_log() ||
      database_stableness_log_ == nullptr) {
    return;
  }

  auto status = database_stableness_log_->UpdateApiHistory(
      call_type, clock_->GetSystemTimeMilliseconds());
  if (!status.ok()) {
    ICING_LOG(WARNING) << "Failed to update database stableness log: "
                       << status.error_message();
  }
}

libtextclassifier3::StatusOr<IcingSearchEngine::TruncateIndexResult>
IcingSearchEngine::TruncateIndicesTo(DocumentId last_stored_document_id) {
  // Attempt to truncate term index.
  // TruncateTo ensures that the index does not hold any data that is not
  // present in the ground truth. If the document store lost some documents,
  // TruncateTo will ensure that the index does not contain any hits from those
  // lost documents. If the index does not contain any hits for documents with
  // document id greater than last_stored_document_id, then TruncateTo will have
  // no effect.
  ICING_RETURN_IF_ERROR(index_->TruncateTo(last_stored_document_id));

  // Get last indexed document id for term index after truncating.
  DocumentId term_index_last_added_document_id =
      index_->last_added_document_id();
  DocumentId first_document_to_reindex =
      (term_index_last_added_document_id != kInvalidDocumentId)
          ? term_index_last_added_document_id + 1
          : kMinDocumentId;
  bool index_needed_restoration =
      (last_stored_document_id != term_index_last_added_document_id);

  // Attempt to truncate integer index.
  bool integer_index_needed_restoration = false;
  DocumentId integer_index_last_added_document_id =
      integer_index_->last_added_document_id();
  if (integer_index_last_added_document_id == kInvalidDocumentId ||
      last_stored_document_id > integer_index_last_added_document_id) {
    // If last_stored_document_id is greater than
    // integer_index_last_added_document_id, then we only have to replay docs
    // starting from integer_index_last_added_document_id + 1. Also use std::min
    // since we might need to replay even smaller doc ids for term index.
    integer_index_needed_restoration = true;
    if (integer_index_last_added_document_id != kInvalidDocumentId) {
      first_document_to_reindex = std::min(
          first_document_to_reindex, integer_index_last_added_document_id + 1);
    } else {
      first_document_to_reindex = kMinDocumentId;
    }
  } else if (last_stored_document_id < integer_index_last_added_document_id) {
    // Clear the entire integer index if last_stored_document_id is smaller than
    // integer_index_last_added_document_id, because there is no way to remove
    // data with doc_id > last_stored_document_id from integer index and we have
    // to rebuild.
    ICING_RETURN_IF_ERROR(integer_index_->Clear());

    // Since the entire integer index is discarded, we start to rebuild it by
    // setting first_document_to_reindex to kMinDocumentId.
    integer_index_needed_restoration = true;
    first_document_to_reindex = kMinDocumentId;
  }

  // Attempt to truncate qualified id join index
  bool qualified_id_join_index_needed_restoration = false;
  DocumentId qualified_id_join_index_last_added_document_id =
      qualified_id_join_index_->last_added_document_id();
  if (qualified_id_join_index_last_added_document_id == kInvalidDocumentId ||
      last_stored_document_id >
          qualified_id_join_index_last_added_document_id) {
    // If last_stored_document_id is greater than
    // qualified_id_join_index_last_added_document_id, then we only have to
    // replay docs starting from (qualified_id_join_index_last_added_document_id
    // + 1). Also use std::min since we might need to replay even smaller doc
    // ids for other components.
    qualified_id_join_index_needed_restoration = true;
    if (qualified_id_join_index_last_added_document_id != kInvalidDocumentId) {
      first_document_to_reindex =
          std::min(first_document_to_reindex,
                   qualified_id_join_index_last_added_document_id + 1);
    } else {
      first_document_to_reindex = kMinDocumentId;
    }
  } else if (last_stored_document_id <
             qualified_id_join_index_last_added_document_id) {
    // Clear the entire qualified id join index if last_stored_document_id is
    // smaller than qualified_id_join_index_last_added_document_id, because
    // there is no way to remove data with doc_id > last_stored_document_id from
    // join index efficiently and we have to rebuild.
    ICING_RETURN_IF_ERROR(qualified_id_join_index_->Clear());

    // Since the entire qualified id join index is discarded, we start to
    // rebuild it by setting first_document_to_reindex to kMinDocumentId.
    qualified_id_join_index_needed_restoration = true;
    first_document_to_reindex = kMinDocumentId;
  }

  // Attempt to truncate embedding index
  bool embedding_index_needed_restoration = false;
  DocumentId embedding_index_last_added_document_id =
      embedding_index_->last_added_document_id();
  if (embedding_index_last_added_document_id == kInvalidDocumentId ||
      last_stored_document_id > embedding_index_last_added_document_id) {
    // If last_stored_document_id is greater than
    // embedding_index_last_added_document_id, then we only have to replay docs
    // starting from (embedding_index_last_added_document_id + 1). Also use
    // std::min since we might need to replay even smaller doc ids for other
    // components.
    embedding_index_needed_restoration = true;
    if (embedding_index_last_added_document_id != kInvalidDocumentId) {
      first_document_to_reindex =
          std::min(first_document_to_reindex,
                   embedding_index_last_added_document_id + 1);
    } else {
      first_document_to_reindex = kMinDocumentId;
    }
  } else if (last_stored_document_id < embedding_index_last_added_document_id) {
    // Clear the entire embedding index if last_stored_document_id is
    // smaller than embedding_index_last_added_document_id, because
    // there is no way to remove data with doc_id > last_stored_document_id from
    // embedding index efficiently and we have to rebuild.
    ICING_RETURN_IF_ERROR(embedding_index_->Clear());

    // Since the entire embedding index is discarded, we start to
    // rebuild it by setting first_document_to_reindex to kMinDocumentId.
    embedding_index_needed_restoration = true;
    first_document_to_reindex = kMinDocumentId;
  }

  return TruncateIndexResult(first_document_to_reindex,
                             index_needed_restoration,
                             integer_index_needed_restoration,
                             qualified_id_join_index_needed_restoration,
                             embedding_index_needed_restoration);
}

libtextclassifier3::Status IcingSearchEngine::DiscardDerivedFiles(
    const derived_file_util::DerivedFilesRebuildInfo& rebuild_info) {
  if (!rebuild_info.IsRebuildNeeded()) {
    return libtextclassifier3::Status::OK;
  }

  if (schema_store_ != nullptr || document_store_ != nullptr ||
      index_ != nullptr || integer_index_ != nullptr ||
      qualified_id_join_index_ != nullptr || embedding_index_ != nullptr) {
    return absl_ports::FailedPreconditionError(
        "Cannot discard derived files while having valid instances");
  }

  // Schema store
  if (rebuild_info.needs_schema_store_derived_files_rebuild) {
    ICING_RETURN_IF_ERROR(SchemaStore::DiscardDerivedFiles(
        filesystem_.get(), MakeSchemaDirectoryPath(options_.base_dir())));
  }

  // Document store
  if (rebuild_info.needs_document_store_derived_files_rebuild) {
    ICING_RETURN_IF_ERROR(DocumentStore::DiscardDerivedFiles(
        filesystem_.get(), MakeDocumentDirectoryPath(options_.base_dir())));
  }

  // Term index
  if (rebuild_info.needs_term_index_rebuild) {
    if (!filesystem_->DeleteDirectoryRecursively(
            MakeIndexDirectoryPath(options_.base_dir()).c_str())) {
      return absl_ports::InternalError("Failed to discard index");
    }
  }

  // Integer index
  if (rebuild_info.needs_integer_index_rebuild) {
    if (!filesystem_->DeleteDirectoryRecursively(
            MakeIntegerIndexWorkingPath(options_.base_dir()).c_str())) {
      return absl_ports::InternalError("Failed to discard integer index");
    }
  }

  // Qualified id join index
  if (rebuild_info.needs_qualified_id_join_index_rebuild) {
    if (!filesystem_->DeleteDirectoryRecursively(
            MakeQualifiedIdJoinIndexWorkingPath(options_.base_dir()).c_str())) {
      return absl_ports::InternalError(
          "Failed to discard qualified id join index");
    }
  }

  // Embedding index.
  if (rebuild_info.needs_embedding_index_rebuild) {
    ICING_RETURN_IF_ERROR(EmbeddingIndex::Discard(
        *filesystem_, MakeEmbeddingIndexWorkingPath(options_.base_dir())));
  }

  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status IcingSearchEngine::ClearSearchIndices() {
  ICING_RETURN_IF_ERROR(index_->Reset());
  ICING_RETURN_IF_ERROR(integer_index_->Clear());
  ICING_RETURN_IF_ERROR(embedding_index_->Clear());
  return libtextclassifier3::Status::OK;
}

libtextclassifier3::Status IcingSearchEngine::ClearJoinIndices() {
  return qualified_id_join_index_->Clear();
}

libtextclassifier3::Status IcingSearchEngine::ClearAllIndices() {
  ICING_RETURN_IF_ERROR(ClearSearchIndices());
  ICING_RETURN_IF_ERROR(ClearJoinIndices());
  return libtextclassifier3::Status::OK;
}

ResetResultProto IcingSearchEngine::ClearAndDestroy() {
  // Destroy the task scheduler first to make sure the background tasks finish
  // before we delete the IcingSearchEngine object.
  //
  // Note: it is fine to not destroy the task scheduler since all the tasks will
  //   fail silently due to initialized_ being false, but let's do it for
  //   cleanup.
  DestroyTaskScheduler();

  {
    absl_ports::unique_lock l(&mutex_);
    ResetResultProto result_proto = ClearAndDestroyLocked();
    result_proto.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return result_proto;
  }
}

ResetResultProto IcingSearchEngine::ClearAndDestroyLocked() {
  ICING_LOG(INFO) << "Removing Icing Search Engine directory: "
                  << options_.base_dir() << ".";

  ResetResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  initialized_ = false;
  ResetMembersLocked();
  if (!filesystem_->DeleteDirectoryRecursively(options_.base_dir().c_str())) {
    result_status->set_code(StatusProto::INTERNAL);
    return result_proto;
  }

  result_status->set_code(StatusProto::OK);
  return result_proto;
}

ResetResultProto IcingSearchEngine::Reset() {
  absl_ports::unique_lock l(&mutex_);
  ResetResultProto result_proto = ResetLocked();
  result_proto.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return result_proto;
}

ResetResultProto IcingSearchEngine::ResetLocked() {
  ICING_VLOG(1) << "Resetting IcingSearchEngine";

  ResetResultProto result_proto;
  StatusProto* result_status = result_proto.mutable_status();

  if (ClearAndDestroyLocked().status().code() != StatusProto::OK) {
    result_status->set_code(StatusProto::INTERNAL);
    return result_proto;
  }

  if (InitializeLocked().status().code() != StatusProto::OK) {
    // We shouldn't hit the following Initialize errors:
    //   NOT_FOUND: all data was cleared, we aren't expecting anything
    //   DATA_LOSS: all data was cleared, we aren't expecting anything
    //   RESOURCE_EXHAUSTED: just deleted files, shouldn't run out of space
    //
    // We can't tell if Initialize failed and left Icing in an inconsistent
    // state or if it was a temporary I/O error. Group everything under INTERNAL
    // to be safe.
    //
    // TODO(b/147699081): Once Initialize returns the proper ABORTED/INTERNAL
    // status code, we can just propagate it up from here.
    result_status->set_code(StatusProto::INTERNAL);
    return result_proto;
  }

  result_status->set_code(StatusProto::OK);
  return result_proto;
}

SuggestionResponse IcingSearchEngine::SearchSuggestions(
    const SuggestionSpecProto& suggestion_spec) {
  // TODO(b/146008613) Explore ideas to make this function read-only.
  absl_ports::unique_lock l(&mutex_);
  SuggestionResponse response;
  StatusProto* response_status = response.mutable_status();
  if (!initialized_) {
    response_status->set_code(StatusProto::FAILED_PRECONDITION);
    response_status->set_message("IcingSearchEngine has not been initialized!");
    response.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return response;
  }

  libtextclassifier3::Status status =
      ValidateSuggestionSpec(suggestion_spec, performance_configuration_);
  if (!status.ok()) {
    TransformStatus(status, response_status);
    response.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return response;
  }

  // Create the suggestion processor.
  auto suggestion_processor_or = SuggestionProcessor::Create(
      index_.get(), integer_index_.get(), embedding_index_.get(),
      language_segmenter_.get(), normalizer_.get(), document_store_.get(),
      schema_store_.get(), clock_.get(), &feature_flags_);
  if (!suggestion_processor_or.ok()) {
    TransformStatus(suggestion_processor_or.status(), response_status);
    response.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return response;
  }
  std::unique_ptr<SuggestionProcessor> suggestion_processor =
      std::move(suggestion_processor_or).ValueOrDie();

  // Run suggestion based on given SuggestionSpec.
  int64_t current_time_ms = clock_->GetSystemTimeMilliseconds();
  libtextclassifier3::StatusOr<std::vector<TermMetadata>> terms_or =
      suggestion_processor->QuerySuggestions(suggestion_spec, current_time_ms);
  if (!terms_or.ok()) {
    TransformStatus(terms_or.status(), response_status);
    response.set_vm_binder_transaction_latency_start_time_ms(
        clock_->GetSystemTimeMilliseconds());
    return response;
  }

  // Convert vector<TermMetaData> into final SuggestionResponse proto.
  for (TermMetadata& term : terms_or.ValueOrDie()) {
    SuggestionResponse::Suggestion suggestion;
    suggestion.set_query(std::move(term.content));
    response.mutable_suggestions()->Add(std::move(suggestion));
  }
  response_status->set_code(StatusProto::OK);
  response.set_vm_binder_transaction_latency_start_time_ms(
      clock_->GetSystemTimeMilliseconds());
  return response;
}

void IcingSearchEngine::DestroyTaskScheduler() {
  // We have to acquire the lock before accessing and resetting task_scheduler_.
  // Otherwise, if the background task is still running in the critical section
  // and accessing task_scheduler_, then it will cause data race issues on the
  // pointer.
  SimpleTaskScheduler* task_scheduler_local = nullptr;
  {
    absl_ports::unique_lock l(&mutex_);

    if (task_scheduler_ != nullptr) {
      task_scheduler_local = task_scheduler_.release();
    }
  }

  // Delete the task scheduler OUTSIDE of the critical section. Otherwise, it is
  // possible that a background task starts to run and blocks at acquiring the
  // global lock, which causes deadlock.
  if (task_scheduler_local != nullptr) {
    delete task_scheduler_local;
  }
}

std::function<void()> IcingSearchEngine::CreateHandleExpiredDocumentsTask() {
  return [this]() -> void {
    HandleExpiredDocumentsResultProto result = HandleExpiredDocuments();
    if (result.status().code() != StatusProto::OK) {
      ICING_LOG(ERROR)
          << "Failed to handle expired documents in the background: "
          << result.status().message();
    }
  };
}

std::function<void()> IcingSearchEngine::CreateMaintainAnnIndexTask(
    int retry_count) {
  return [this, retry_count]() -> void {
    MaintainAnnIndexResultProto result =
        MaintainAnnIndex(MaintainAnnIndexOptions::default_instance());
    if (result.status().code() == StatusProto::OK) {
      return;
    }
    ICING_LOG(ERROR) << "Failed to maintain ANN index in the background: "
                     << result.status().message();
    // Retry
    if (retry_count < kMaxMaintainAnnIndexRetries) {
      absl_ports::unique_lock l(&mutex_);
      if (task_scheduler_ != nullptr) {
        task_scheduler_->ScheduleAt(
            kMaintainAnnIndexTaskId,
            CreateMaintainAnnIndexTask(retry_count + 1),
            clock_->GetSystemTimeMilliseconds() + kMaintainAnnIndexDelayMs);
      }
    }
  };
}

}  // namespace lib
}  // namespace icing
