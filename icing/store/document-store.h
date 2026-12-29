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

#ifndef ICING_STORE_DOCUMENT_STORE_H_
#define ICING_STORE_DOCUMENT_STORE_H_

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "icing/feature-flags.h"
#include "icing/file/file-backed-vector.h"
#include "icing/file/filesystem.h"
#include "icing/file/memory-mapped-file-backed-proto-log.h"
#include "icing/file/persistent-id-to-string-mapper.h"
#include "icing/file/portable-file-backed-proto-log.h"
#include "icing/proto/debug.pb.h"
#include "icing/proto/deletion.pb.h"
#include "icing/proto/document.pb.h"
#include "icing/proto/document_wrapper.pb.h"
#include "icing/proto/internal/scorable_property_set.pb.h"
#include "icing/proto/logging.pb.h"
#include "icing/proto/optimize.pb.h"
#include "icing/proto/persist.pb.h"
#include "icing/proto/search.pb.h"
#include "icing/proto/storage.pb.h"
#include "icing/proto/usage.pb.h"
#include "icing/schema/schema-store.h"
#include "icing/store/corpus-associated-scoring-data.h"
#include "icing/store/corpus-id.h"
#include "icing/store/deletion-store.h"
#include "icing/store/document-associated-score-data.h"
#include "icing/store/document-change.h"
#include "icing/store/document-filter-data.h"
#include "icing/store/document-group-info.h"
#include "icing/store/document-id.h"
#include "icing/store/key-mapper.h"
#include "icing/store/namespace-id-fingerprint.h"
#include "icing/store/namespace-id.h"
#include "icing/store/usage-store.h"
#include "icing/tokenization/language-segmenter.h"
#include "icing/util/clock.h"
#include "icing/util/crc32.h"
#include "icing/util/data-loss.h"
#include "icing/util/document-validator.h"
#include "icing/util/fingerprint-util.h"
#include "icing/util/scorable_property_set.h"

namespace icing {
namespace lib {

// Provides storage interfaces for documents.
class DocumentStore {
 public:
  struct Header {
    // Previously used magic numbers, please avoid reusing those:
    // [0x1b99c8b0, 0x3e005b5e, 0x8a32cd1f, 0x2eea71de, 0x142f84cd]
    static constexpr int32_t kMagic = 0x59178048;

    // Holds the magic as a quick sanity check against file corruption.
    int32_t magic;

    // Checksum of the DocumentStore's sub-component's checksums.
    uint32_t checksum;
  };

  struct OptimizeInfo {
    // The estimated size in bytes of the optimizable docs. We don't track the
    // size of each document, so we estimate by taking the size of the entire
    // DocumentStore and dividing that by the total number of documents we have.
    // So we end up with an average document size.
    int64_t estimated_optimizable_bytes = 0;

    // Number of total documents the DocumentStore tracks.
    int32_t total_docs = 0;

    // Number of optimizable (deleted + expired) docs the DocumentStore tracks.
    int32_t optimizable_docs = 0;
  };

  struct DeleteByGroupResult {
    // Status representing whether or not the operation succeeded. See the
    // comments above the function that returns this result to determine what
    // possible statuses could be returned.
    libtextclassifier3::Status status;

    int num_docs_deleted = 0;
  };

  struct CreateResult {
    // A successfully initialized document store.
    std::unique_ptr<DocumentStore> document_store;

    // The data status after initializing from a previous state. Data loss can
    // happen if the file is corrupted or some previously added data was
    // unpersisted. This may be used to signal that any derived data off of the
    // document store may need to be regenerated.
    DataLoss data_loss;

    // A boolean flag indicating if derived files of the document store have
    // been regenerated or not. This is usually a signal for callers to detect
    // if any id assignment has changed (e.g. NamespaceId).
    bool derived_files_regenerated;
  };

  // Not copyable
  DocumentStore(const DocumentStore&) = delete;
  DocumentStore& operator=(const DocumentStore&) = delete;

  // Persists and updates checksum of subcomponents.
  ~DocumentStore();

  // Factory method to create, initialize, and return a DocumentStore. The base
  // directory is used to persist document store files. If document store was
  // previously initialized with this directory, it will reload the files saved
  // by the last instance.
  //
  // force_recovery_and_revalidate_documents=true will pre-emptively throw out
  // the derived files and validate each document while recreating them. This
  // can be used to indicate that the schema (and type ids) may have changed and
  // those changes might not have been applied to the document store.
  //
  // If initialize_stats is present, the fields related to DocumentStore will be
  // populated.
  //
  // If deletion_store is non-null and offline observers are enabled, a
  // DeletionEvent is put into deletion_store whenever a document is deleted
  // (see Delete() and ForceDelete()), and the last issued timestamp is restored
  // to at least the largest deletion timestamp in deletion_store. Deleting the
  // old version of a document when it is replaced by Put() is not a deletion.
  //
  // Does not take any ownership, and all pointers except initialize_stats and
  // deletion_store must refer to valid objects that outlive the one
  // constructed. If non-null, deletion_store must also outlive it.
  //
  // TODO(cassiewang): Consider returning a status indicating that derived files
  // were regenerated. This may be helpful in logs.
  //
  // Returns:
  //   A DocumentStore::CreateResult on success
  //   FAILED_PRECONDITION on any null pointer input
  //   INTERNAL_ERROR on IO error
  static libtextclassifier3::StatusOr<DocumentStore::CreateResult> Create(
      const Filesystem* filesystem, const std::string& base_dir,
      const Clock* clock, const SchemaStore* schema_store,
      const FeatureFlags* feature_flags,
      bool force_recovery_and_revalidate_documents, bool pre_mapping_fbv,
      bool use_persistent_hash_map, int32_t compression_level,
      uint32_t compression_threshold_bytes, int32_t compression_mem_level,
      InitializeStatsProto* initialize_stats,
      DeletionStore* deletion_store = nullptr);

  // Discards all derived data in the document store.
  //
  // Returns:
  //   OK on success or nothing to discard
  //   INTERNAL_ERROR on any I/O errors
  static libtextclassifier3::Status DiscardDerivedFiles(
      const Filesystem* filesystem, const std::string& base_dir);

  // Returns the maximum DocumentId that the DocumentStore has assigned. If
  // there has not been any DocumentIds assigned, i.e. the DocumentStore is
  // empty, then kInvalidDocumentId is returned. This does not filter out
  // DocumentIds of deleted or expired documents.
  DocumentId last_added_document_id() const {
    if (document_id_mapper_->num_elements() == 0) {
      return kInvalidDocumentId;
    }
    return document_id_mapper_->num_elements() - 1;
  }

  // Returns the number of documents. The result does not filter out DocumentIds
  // of deleted or expired documents.
  int num_documents() const { return document_id_mapper_->num_elements(); }

  // Issues the next timestamp for an event in this document store (e.g. a
  // document being put). Issued timestamps are strictly increasing: the result
  // is max(current system time, last_issued_timestamp_ms() + 1), so it follows
  // the system clock while the clock advances, and advances by 1 per call if
  // the clock stalls or moves backwards.
  //
  // The returned value is recorded as the new last issued timestamp, both in
  // memory and in the document log header, which is persisted with the next
  // write to the document log or PersistToDisk().
  int64_t IssueTimestampMs();

  // Returns the largest timestamp issued so far by IssueTimestampMs(), or 0 if
  // none has been issued.
  int64_t last_issued_timestamp_ms() const { return last_issued_timestamp_ms_; }

  // Sets the timestamps that DocumentStore owns on a document that is about to
  // be put:
  //   - last_update_timestamp_ms is set to a newly issued timestamp.
  //   - original_creation_timestamp_ms is copied from the existing document
  //     with the same namespace and uri if it is alive, and set to the newly
  //     issued timestamp otherwise.
  // The issued timestamp is also set in the document log header, so it is
  // persisted together with the document by the next Put().
  //
  // Must be called before the document is put, and only for documents put by
  // clients (e.g. not for documents copied by OptimizeInto()).
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::Status SetDocumentOperationTimestamps(
      DocumentProto* document);

  // Puts a single document into document store.
  //
  // If put_document_stats is present, the fields related to DocumentStore will
  // be populated.
  //
  //  Returns:
  //   - On success, a PutResult with the DocumentId of the newly added document
  //     and the old DocumentId before replacement. If this is a new document,
  //     then old DocumentId will be kInvalidDocumentId.
  //   - RESOURCE_EXHAUSTED if exceeds maximum number of allowed documents
  //   - FAILED_PRECONDITION if schema hasn't been set yet
  //   - NOT_FOUND if the schema_type or a property config of the document
  //     doesn't exist in schema
  //   - INTERNAL_ERROR on IO error
  struct PutResult {
    DocumentId old_document_id = kInvalidDocumentId;
    DocumentId new_document_id = kInvalidDocumentId;
    int64_t expiration_timestamp_ms = std::numeric_limits<int64_t>::max();
    bool was_replacement = false;
  };
  libtextclassifier3::StatusOr<PutResult> Put(
      const DocumentWrapper& document_wrapper,
      PutDocumentStatsProto* put_document_stats = nullptr);

  // Finds and returns the document identified by the given key (namespace +
  // uri). If 'clear_internal_fields' is true, document level data that's
  // generated internally by DocumentStore is cleared.
  //
  // Returns:
  //   The document found on success
  //   NOT_FOUND if the key doesn't exist or document has been deleted
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<DocumentProto> Get(
      std::string_view name_space, std::string_view uri,
      bool clear_internal_fields = true) const;

  // Finds and returns the document identified by the given document id. If
  // 'clear_internal_fields' is true, document level data that's generated
  // internally by DocumentStore is cleared.
  //
  // Returns:
  //   The document found on success
  //   INVALID_ARGUMENT if document_id is less than 0 or greater than the
  //                    maximum value
  //   NOT_FOUND if the document doesn't exist or has been deleted
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<DocumentProto> Get(
      DocumentId document_id, bool clear_internal_fields = true) const;

  // Returns the ScorablePropertySet of the document specified by the
  // DocumentId.
  //
  // Returns:
  //   - ScorablePropertySet on success
  //   - nullptr when the ScorablePropertySet fails to be created, it could be
  //     due to that:
  //     - |document_id| is invalid, or
  //     - no ScorablePropertySetProto is found for the document in the cache
  //     - internal IO error
  std::unique_ptr<ScorablePropertySet> GetScorablePropertySet(
      DocumentId document_id, int64_t current_time_ms) const;

  // Returns all namespaces which have at least 1 active document (not deleted
  // or expired). Order of namespaces is undefined.
  std::vector<std::string> GetAllNamespaces() const;

  // TODO(b/384947619): migrate Delete APIs to return DocumentGroupInfo or
  // DocumentMetadata.

  // Deletes the document identified by the given namespace and uri, only if it
  // is still alive. The document proto will be erased immediately.
  //
  // NOTE:
  //    Space is not reclaimed for deleted documents until Optimize() is
  //    called.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if no document exists with namespace, uri
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::Status Delete(std::string_view name_space,
                                    std::string_view uri,
                                    int64_t current_time_ms);

  // Deletes the document identified by the given document_id, only if it is
  // still alive. The document proto will be erased immediately.
  //
  // If deletion events are enabled (see Create()), also puts a DeletionEvent
  // for the document into the DeletionStore. If putting it fails and
  // ignore_deletion_event_failure is true, logs the error and deletes the
  // document without it, so offline observers miss the deletion. Only set it
  // for deletions whose failure is worse, e.g. would fail initialization or
  // wipe out all data.
  //
  // NOTE:
  //    Space is not reclaimed for deleted documents until Optimize() is
  //    called.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if the document doesn't exist (i.e. deleted or expired)
  //   INTERNAL_ERROR on IO error. If putting the DeletionEvent fails, the
  //     document isn't deleted, unless ignore_deletion_event_failure is true.
  //     The DeletionEvent is put before the document is erased, so if erasing
  //     fails, the DeletionEvent is kept even though the document isn't
  //     deleted.
  //   INVALID_ARGUMENT if document_id is invalid.
  libtextclassifier3::Status Delete(DocumentId document_id,
                                    int64_t current_time_ms,
                                    bool ignore_deletion_event_failure = false);

  // Deletes the document identified by the given document_id. The document
  // proto will be erased immediately.
  //
  // Different from Delete(), this method promises that the document proto will
  // be erased even if the document is expired.
  //
  // If deletion events are enabled (see Create()), also puts a DeletionEvent
  // for the document into the DeletionStore, unless the document has already
  // been replaced by a newer document with the same namespace and uri. See
  // Delete() for ignore_deletion_event_failure.
  //
  // NOTE:
  //    Space is not reclaimed for deleted documents until Optimize() is
  //    called.
  //
  // Returns:
  //   DocumentMetadata of the deleted document on success
  //   NOT_FOUND_ERROR if the document doesn't exist or has been deleted
  //   INTERNAL_ERROR on IO error. If putting the DeletionEvent fails, the
  //     document isn't deleted, unless ignore_deletion_event_failure is true.
  //     The DeletionEvent is put before the document is erased, so if erasing
  //     fails, the DeletionEvent is kept even though the document isn't
  //     deleted.
  //   INVALID_ARGUMENT_ERROR if document_id is invalid.
  libtextclassifier3::StatusOr<DocumentMetadata> ForceDelete(
      DocumentId document_id, bool ignore_deletion_event_failure = false);

  // Puts the DeletionEvents of the expired documents that OptimizeInto() didn't
  // copy (see OptimizeResult::expired_document_deletion_events) into the
  // DeletionStore, in order, issuing a deletion timestamp for each. Should be
  // called on the new document store once the caller has switched to it.
  //
  // No-op if deletion events are not enabled (see Create()).
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::Status PutExpiredDocumentDeletionEvents(
      std::vector<DeletionEvent> expired_document_deletion_events);

  // Returns the NamespaceId of the string namespace
  //
  // Returns:
  //   NamespaceId on success
  //   NOT_FOUND if the namespace doesn't exist
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<NamespaceId> GetNamespaceId(
      std::string_view name_space) const;

  // Helper method to find a DocumentId that is associated with the given
  // namespace and uri.
  //
  // NOTE: if succeeded, it always returns a valid DocumentId, but this
  // DocumentId may refer to a invalid document (deleted or expired). Callers
  // can call GetAliveDocumentFilterData(document_id, current_time_ms) and check
  // the return value to ensure it refers to an alive Document.
  //
  // Returns:
  //   A DocumentId on success
  //   NOT_FOUND if the key doesn't exist
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<DocumentId> GetDocumentId(
      std::string_view name_space, std::string_view uri) const;

  // Helper method to find a DocumentId that is associated with the given
  // NamespaceIdFingerprint.
  //
  // NOTE: if succeeded, it always returns a valid DocumentId, but this
  // DocumentId may refer to a invalid document (deleted or expired). Callers
  // can call GetAliveDocumentFilterData(document_id, current_time_ms) and check
  // the return value to ensure it refers to an alive Document.
  //
  // Returns:
  //   A DocumentId on success
  //   NOT_FOUND if the key doesn't exist
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<DocumentId> GetDocumentId(
      const NamespaceIdFingerprint& doc_namespace_id_uri_fingerprint) const;

  // Helper method to find the URI that is associated with the given DocumentId.
  //
  // NOTE: This does not check if the document has expired and will return the
  // URI of the document even if it has expired. Callers can call
  // GetAliveDocumentFilterData(document_id, current_time_ms) to ensure it
  // refers to an alive Document.
  //
  // NOTE: The URI is returned as an owned std::string copied out of the
  // underlying mmapped storage, so it remains valid after subsequent Put /
  // Delete calls on this DocumentStore, and after the DocumentStore is
  // destroyed.
  //
  // Returns:
  //   The URI on success
  //   INVALID_ARGUMENT if document_id is less than 0 or greater than the
  //                    maximum value
  //   NOT_FOUND if the document doesn't exist or has been deleted
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<std::string> GetUri(
      DocumentId document_id) const;

  // Returns the alive (not deleted and not expired) documents that were added
  // or updated after timestamp_ms, i.e. whose effective last update timestamp
  // is strictly greater than timestamp_ms, as DocumentChanges sorted by
  // operation timestamp. A document that was updated multiple times after
  // timestamp_ms is only returned once, for its latest version. Deleted
  // documents are not returned, including documents that were added and then
  // deleted after timestamp_ms.
  //
  // If schemas is non-empty, only documents whose schema type is in schemas
  // are returned. Schema types in schemas that don't exist are ignored. If
  // schemas is empty, documents of all schema types are returned.
  //
  // At most max_changes changes are returned, so none are returned if
  // max_changes is 0. If there are more changes after the returned ones,
  // next_change_timestamp_ms is set to the operation timestamp of the first
  // one. See DocumentChangeResult for how to fetch the next page.
  //
  // REQUIRES: effective last update timestamps in the score cache are
  //   non-decreasing in document id order. This is used to binary search for
  //   the first document updated after timestamp_ms.
  //
  // Returns:
  //   A DocumentChangeResult on success
  //   INVALID_ARGUMENT if max_changes is negative
  //   FAILED_PRECONDITION if offline observers are not enabled
  //   INTERNAL_ERROR on IO error or inconsistent derived data
  libtextclassifier3::StatusOr<DocumentChangeResult> GetAddedOrUpdatedDocuments(
      int64_t timestamp_ms, const std::unordered_set<std::string>& schemas,
      int max_changes, int64_t current_time_ms) const;

  // Returns the CorpusId associated with the given namespace and schema.
  //
  // Returns:
  //   A CorpusId on success
  //   NOT_FOUND if the key doesn't exist
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<CorpusId> GetCorpusId(
      const std::string_view name_space, const std::string_view schema) const;

  // Returns the DocumentAssociatedScoreData of the document specified by the
  // DocumentId.
  //
  // Returns:
  //   DocumentAssociatedScoreData on success
  //   NOT_FOUND if the document or the score data is not found
  libtextclassifier3::StatusOr<DocumentAssociatedScoreData>
  GetDocumentAssociatedScoreData(DocumentId document_id) const;

  // Returns the CorpusAssociatedScoreData of the corpus specified by the
  // corpus_id.
  //
  // NOTE: This does not check if the corpus exists and will return the
  // CorpusAssociatedScoreData of the corpus even if all documents belonging to
  // that corpus have been deleted.
  //
  // Returns:
  //   CorpusAssociatedScoreData on success
  //   OUT_OF_RANGE if corpus_id is negative or exceeds previously seen
  //                CorpusIds
  libtextclassifier3::StatusOr<CorpusAssociatedScoreData>
  GetCorpusAssociatedScoreData(CorpusId corpus_id) const;

  // Gets the document filter data if a document exists and is not expired.
  // Otherwise, will get a false optional.
  //
  // Existence means it hasn't been deleted and it hasn't expired yet.
  //
  // Returns:
  //   True:DocumentFilterData  if the given document exists.
  //   False                    if the given document doesn't exist.
  std::optional<DocumentFilterData> GetAliveDocumentFilterData(
      DocumentId document_id, int64_t current_time_ms) const;

  // Gets the document filter data if a document has not been deleted. If the
  // document is expired but not deleted, will still return a valid document
  // filter data. Otherwise, will get a false optional.
  //
  // Returns:
  //   True:DocumentFilterData  if the given document exists.
  //   False                    if the given document has been deleted.
  std::optional<DocumentFilterData> GetNonDeletedDocumentFilterData(
      DocumentId document_id) const;

  // Checks if the document (given document_id) is alive or not.
  bool IsDocumentAlive(DocumentId document_id, int64_t current_time_ms) const;

  // Checks if the document (given namespace, uri) is alive or not.
  bool IsDocumentAlive(std::string_view name_space, std::string_view uri,
                       int64_t current_time_ms) const;

  // Purges all expired documents given the current time.
  //
  // Note: documents that expire before
  //   current_time_ms + feature_flags_.expired_document_purge_threshold_ms()
  //   will also be purged.
  //
  // Each document is purged with ForceDelete(), with
  // ignore_deletion_event_failure.
  //
  // Returns:
  //   A DocumentGroupInfo that contains the information about the purged
  //     expired document metadata on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<DocumentGroupInfo> PurgeExpiredDocuments(
      int64_t current_time_ms, bool ignore_deletion_event_failure = false);

  // Returns the expiration timestamp (in milliseconds) of the document that
  // will expire next, relative to current_time_ms. If there are no more expired
  // documents, returns -1.
  int64_t GetNextExpiredDocumentTimestampMs(int64_t current_time_ms);

  // Gets the SchemaTypeId of a document.
  //
  // Returns:
  //   SchemaTypeId on success
  //   kInvalidSchemaTypeId if the document is deleted or expired.
  SchemaTypeId GetSchemaTypeId(DocumentId document_id,
                               int64_t current_time_ms) const {
    std::optional<DocumentFilterData> document_filter_data_optional =
        GetAliveDocumentFilterData(document_id, current_time_ms);
    if (document_filter_data_optional) {
      return document_filter_data_optional.value().schema_type_id();
    } else {
      return kInvalidSchemaTypeId;
    }
  }

  // Gets the usage scores of a document.
  //
  // Returns:
  //   UsageScores on success
  //   nullopt if there are no usage scores stored for the requested docid.
  std::optional<UsageStore::UsageScores> GetUsageScores(
      DocumentId document_id, int64_t current_time_ms) const;

  // Reports usage. The corresponding usage scores of the specified document in
  // the report will be updated.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if the [namesapce + uri] key in the report doesn't exist
  //   INTERNAL_ERROR on I/O errors.
  libtextclassifier3::Status ReportUsage(const UsageReport& usage_report);

  // Deletes all documents belonging to the given namespace. The documents will
  // be erased immediately.
  //
  // NOTE:
  //    Space is not reclaimed for deleted documents until Optimize() is
  //    called.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if namespace doesn't exist
  //   INTERNAL_ERROR on IO error
  DeleteByGroupResult DeleteByNamespace(std::string_view name_space);

  // Deletes all documents belonging to the given schema type. The documents
  // will be erased immediately.
  //
  // NOTE:
  //    Space is not reclaimed for deleted documents until Optimize() is
  //    called.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if schema_type doesn't exist
  //   INTERNAL_ERROR on IO error
  DeleteByGroupResult DeleteBySchemaType(std::string_view schema_type);

  // Syncs all the data and metadata changes to disk.
  //
  // Returns:
  //   OK on success
  //   INTERNAL on I/O error
  libtextclassifier3::Status PersistToDisk(
      PersistType::Code persist_type,
      PersistToDiskStatsProto* persist_stats = nullptr);

  // Calculates the StorageInfo for the Document Store.
  //
  // If an IO error occurs while trying to calculate the value for a field, then
  // that field will be set to -1.
  DocumentStorageInfoProto GetStorageInfo() const;

  struct UpdateSchemaStoreResult {
    // Grouped metadata of deleted documents due to (force) schema changes.
    //
    // Note: this field is only populated if
    //   feature_flags_.enable_delete_propagation_from() is true. If populated,
    //   deleted_doc_group_info.GetTotalNumDocs() will be equal to
    //   deleted_document_count.
    DocumentGroupInfo deleted_doc_group_info;

    // # of deleted documents due to (force) schema changes.
    // TODO(b/446719537): remove this field once deleted_doc_group_info is fully
    // released.
    int deleted_document_count = 0;

    // Whether any document store derived files have been changed.
    bool derived_files_changed = false;
  };
  // Update any derived data off of the SchemaStore with the new SchemaStore.
  // This may include pointers, SchemaTypeIds, etc.
  //
  // NOTE: This function may delete documents. A document may be invalidated by
  // the new SchemaStore, such as failing validation or having its schema type
  // deleted from the schema.
  //
  // This is best used if the caller is unsure about what's changed in the
  // SchemaStore, and wants to update all information no matter what. If the
  // caller does know what has changed, then it's recommended to call
  // OptimizedUpdateSchemaStore.
  //
  // Returns;
  //   UpdateSchemaStoreResult on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<UpdateSchemaStoreResult> UpdateSchemaStore(
      const SchemaStore* schema_store);

  // Performs the same functionality as UpdateSchemaStore, but this can be more
  // optimized in terms of less disk reads and less work if we know exactly
  // what's changed between the old and new SchemaStore.
  //
  // NOTE: This function may delete documents. A document may be invalidated by
  // the new SchemaStore, such as failing validation or having its schema type
  // deleted from the schema.
  //
  // Returns;
  //   UpdateSchemaStoreResult on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<UpdateSchemaStoreResult>
  OptimizedUpdateSchemaStore(
      const SchemaStore* schema_store,
      const SchemaStore::SetSchemaResult& set_schema_result);

  // Re-generates the scorable property cache for documents with the given
  // schema types.
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::Status RegenerateScorablePropertyCache(
      const std::unordered_set<SchemaTypeId>& schema_type_ids);

  // Reduces internal file sizes by reclaiming space of deleted documents and
  // regenerating derived files.
  //
  // NOTE: The tasks in this method are too expensive to be executed in
  // real-time. The caller should decide how frequently and when to call this
  // method based on device usage.
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::Status Optimize();

  struct OptimizeResult {
    // A vector that maps old document id to new document id.
    std::vector<DocumentId> document_id_old_to_new;

    // A vector that maps old namespace id to new namespace id. Will be empty if
    // should_rebuild_index is set to true.
    std::vector<NamespaceId> namespace_id_old_to_new;

    // A boolean flag that hints the caller (usually IcingSearchEngine) if it
    // should rebuild index instead of adopting the id changes via the 2 vectors
    // above. It will be set to true if finding any id inconsistency.
    bool should_rebuild_index = false;

    // A set of blob handles that are dead and need to be removed.
    std::unordered_set<std::string> dead_blob_handles;

    // DeletionEvents for the expired documents that weren't copied into the
    // new directory, in order of document id. Their deletion timestamps are
    // not set, since the deletion only happens once the caller switches to the
    // new document store; see PutExpiredDocumentDeletionEvents(). Expired
    // documents that have been replaced by a newer document with the same
    // namespace and uri are skipped (see IsReplaced()).
    //
    // Only populated if deletion events are enabled (see Create()).
    std::vector<DeletionEvent> expired_document_deletion_events;
  };
  // Copy data from current base directory into a new directory. Any outdated or
  // deleted data won't be copied. During the process, document/namespace ids
  // will be reassigned so any files / classes that are based on old
  // document/namespace ids may be outdated.
  //
  // stats will be set if non-null.
  //
  // NOTE: The tasks in this method are too expensive to be executed in
  // real-time. The caller should decide how frequently and when to call this
  // method based on device usage.
  //
  // Returns:
  //   OptimizeResult which contains a vector mapping from old document id to
  //   new document id and another vector mapping from old namespace id to new
  //   namespace id, on success
  //   INVALID_ARGUMENT if new_directory is same as current base directory
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<OptimizeResult> OptimizeInto(
      const std::string& new_directory, const LanguageSegmenter* lang_segmenter,
      std::unordered_set<std::string>&& expired_blob_handles,
      OptimizeStatsProto* stats = nullptr) const;

  // Calculates status for a potential Optimize call. Includes how many docs
  // there are vs how many would be optimized away. And also includes an
  // estimated size gains, in bytes, if Optimize were called.
  //
  // Returns:
  //   OptimizeInfo on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<OptimizeInfo> GetOptimizeInfo() const;

  // Update, replace and persist the header file. Creates the header file if it
  // doesn't exist.
  //
  // Returns:
  //   OK on success
  //   INTERNAL on I/O error
  libtextclassifier3::StatusOr<Crc32> UpdateChecksum();

  // Calculates and returns the checksum of the document store.
  //
  // Returns:
  //   OK on success
  //   INTERNAL on I/O error
  libtextclassifier3::StatusOr<Crc32> GetChecksum() const;

  // Get debug information for the document store.
  // verbosity <= 0, simplest debug information
  // verbosity > 0, also return the total number of documents and tokens in each
  // (namespace, schema type) pair.
  //
  // Returns:
  //   DocumentDebugInfoProto on success
  //   INTERNAL_ERROR on IO errors, crc compute error
  libtextclassifier3::StatusOr<DocumentDebugInfoProto> GetDebugInfo(
      int verbosity) const;

 private:
  // Use DocumentStore::Create() to instantiate.
  explicit DocumentStore(const Filesystem* filesystem,
                         std::string_view base_dir, const Clock* clock,
                         const SchemaStore* schema_store,
                         const FeatureFlags* feature_flags,
                         bool pre_mapping_fbv, bool use_persistent_hash_map,
                         int32_t compression_level,
                         uint32_t compression_threshold_bytes,
                         int32_t compression_mem_level,
                         DeletionStore* deletion_store);

  const Filesystem* const filesystem_;
  const std::string base_dir_;
  const Clock& clock_;
  const FeatureFlags& feature_flags_;  // Does not own.

  // Stores a DeletionEvent for every deleted document. Does not own. May be
  // null, in which case (or if offline observers are disabled) no
  // DeletionEvents are put.
  DeletionStore* const deletion_store_;

  // Handles the ground truth schema and all of the derived data off of the
  // schema
  const SchemaStore* schema_store_;

  // Used to validate incoming documents
  DocumentValidator document_validator_;

  // Flag indicating whether memory map max possible file size for underlying
  // FileBackedVector before growing the actual file size.
  bool pre_mapping_fbv_;

  // Flag indicating whether use persistent hash map as the key mapper (if
  // false, then fall back to dynamic trie key mapper). Note: we only use
  // persistent hash map for uri mapper if it is true.
  bool use_persistent_hash_map_;

  const int32_t compression_level_;
  const uint32_t compression_threshold_bytes_;

  // Level of memory usage for compression.
  const int32_t compression_mem_level_;

  // A log used to store all documents, it serves as a ground truth of doc
  // store. key_mapper_ and document_id_mapper_ can be regenerated from it.
  std::unique_ptr<PortableFileBackedProtoLog<DocumentWrapper>> document_log_;

  // Key (namespace + uri) to DocumentId mapping
  std::unique_ptr<
      KeyMapper<DocumentId, fingerprint_util::FingerprintStringFormatter>>
      document_key_mapper_;

  // DocumentId to file offset mapping
  std::unique_ptr<FileBackedVector<int64_t>> document_id_mapper_;

  // DocumentId to URI mapping
  std::unique_ptr<PersistentIdToStringMapper<DocumentId>>
      document_id_to_uri_mapper_;

  // A cache of document associated scores. The ground truth of the scores is
  // DocumentProto stored in document_log_. This cache contains:
  //   - CorpusId
  //   - Document score
  //   - Document creation timestamp in seconds
  //   - Document length in number of tokens
  //   - Index of the ScorablePropertySetProto at the scorable_property_cache_
  std::unique_ptr<FileBackedVector<DocumentAssociatedScoreData>> score_cache_;

  // A cache of document scorable properties. The ground truth of the data is
  // DocumentProto stored in document_log_.
  std::unique_ptr<MemoryMappedFileBackedProtoLog<ScorablePropertySetProto>>
      scorable_property_cache_;

  // A cache of data, indexed by DocumentId, used to filter documents. Currently
  // contains:
  //   - NamespaceId
  //   - SchemaTypeId
  //   - Expiration timestamp in seconds
  std::unique_ptr<FileBackedVector<DocumentFilterData>> filter_cache_;

  // A cache of corpus associated scores. The ground truth of the scores is
  // DocumentProto stored in document_log_. This cache contains:
  //   - Number of documents belonging to the corpus score
  //   - The sum of the documents' lengths, in number of tokens.
  std::unique_ptr<FileBackedVector<CorpusAssociatedScoreData>>
      corpus_score_cache_;

  // Maps namespaces to a densely-assigned unique id. Namespaces are assigned an
  // id when the first document belonging to that namespace is added to the
  // DocumentStore. Namespaces may be removed from the mapper during compaction.
  std::unique_ptr<KeyMapper<NamespaceId>> namespace_mapper_;

  // Maps a corpus, i.e. a (namespace, schema type) pair, to a densely-assigned
  // unique id. A corpus is assigned an
  // id when the first document belonging to that corpus is added to the
  // DocumentStore. Corpus ids may be removed from the mapper during compaction.
  std::unique_ptr<
      KeyMapper<CorpusId, fingerprint_util::FingerprintStringFormatter>>
      corpus_mapper_;

  // A storage class that caches all usage scores. Usage scores are not
  // considered as ground truth. Usage scores are associated with document ids
  // so they need to be updated when document ids change.
  std::unique_ptr<UsageStore> usage_store_;

  // The largest timestamp issued by IssueTimestampMs() so far. Used to keep
  // issued timestamps strictly increasing even if the system clock moves
  // backwards. 0 if none has been issued.
  int64_t last_issued_timestamp_ms_ = 0;

  // Used internally to indicate whether the class has been initialized. This is
  // to guard against cases where the object has been created, but Initialize
  // fails in the constructor. If we have successfully exited the constructor,
  // then this field can be ignored. Clients of DocumentStore should not need to
  // worry about this field.
  bool initialized_ = false;

  struct InitializeResult {
    DataLoss data_loss;

    // A boolean flag indicating if derived files of the document store have
    // been regenerated or not. This is usually a signal for callers to detect
    // if any id assignment has changed (e.g. NamespaceId).
    bool derived_files_regenerated;
  };
  libtextclassifier3::StatusOr<InitializeResult> Initialize(
      bool force_recovery_and_revalidate_documents,
      InitializeStatsProto* initialize_stats);

  // Creates sub-components and verifies the integrity of each sub-component.
  // This assumes that the the underlying files already exist, and will return
  // an error if it doesn't find what it's expecting.
  //
  // Returns an error if subcomponents failed to initialize successfully.
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::Status InitializeExistingDerivedFiles();

  // Re-generates all files derived from the ground truth: the document log.
  //
  // revalidate_documents=true will also cause each document to be revalidated
  // the schema as it is read out of the document log.
  //
  // NOTE: if this function fails, the only thing we can do is to retry it until
  // it succeeds or prevent the initialization of a DocumentStore. The
  // DocumentStore object wouldn't work reliably if this fails.
  //
  // Steps:
  //   1. Delete all derived files.
  //   2. Iterate through document log, put data into new key mapper and
  //   document_id
  //      mapper.
  //   3. Create header and store the updated combined checksum
  //
  // Returns:
  //   OK on success.
  //   DATA_LOSS if data was lost during regeneration (e.g. due to truncating
  //             zero-filled entries).
  //   Error on failure.
  libtextclassifier3::Status RegenerateDerivedFiles(bool revalidate_documents);

  // Fills the effective_last_update_timestamp_ms of score cache entries that
  // are 0 (documents put without a timestamp, and erased documents), so that
  // the score cache is non-decreasing by document id.
  //
  // Does nothing if no timestamp has been issued yet, i.e. the document log
  // header value is 0 and every entry is 0. Otherwise every 0 entry is filled:
  //   - Entries followed by a non-zero entry get the timestamp of the next
  //     non-zero entry.
  //   - Trailing entries get max(current system time, largest + 1), where
  //     largest is the max of the last non-zero entry and the document log
  //     header value, and the value is recorded in the document log header.
  // No document entries in the document log are modified.
  libtextclassifier3::Status FillMissingEffectiveLastUpdateTimestamps();

  // Sets last_issued_timestamp_ms_ to the largest of:
  //   - The value stored in the document log header. It can be behind or
  //     reset, e.g. after a header checksum mismatch or by an older version of
  //     the code.
  //   - The largest effective_last_update_timestamp_ms in the score cache,
  //     which covers every document that is still in the log.
  //   - The largest deletion timestamp ever put into deletion_store_ (if
  //     non-null), which covers timestamps issued for deletions.
  void RestoreLastIssuedTimestamp();

  // Returns whether DeletionEvents should be put into deletion_store_.
  bool ShouldPutDeletionEvents() const {
    return feature_flags_.enable_offline_observers() &&
           deletion_store_ != nullptr;
  }

  // Returns whether document, which has document_id, has been replaced by a
  // newer document with the same namespace and uri.
  //
  // An expired document isn't deleted when a newer document with the same
  // namespace and uri is put, so it can still be removed (e.g. force deleted or
  // purged by optimize) afterwards. Its namespace and uri then refer to the
  // newer document, which still exists, so the removal isn't a deletion from
  // the client's perspective and shouldn't get a DeletionEvent.
  //
  // Returns:
  //   Whether the document has been replaced on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<bool> IsReplaced(
      DocumentId document_id, const DocumentProto& document) const;

  // Creates a DeletionEvent, without a deletion timestamp, for document, which
  // has document_id. The last update timestamp is read from the score cache, so
  // this must be called before the document's derived data is cleared.
  //
  // Returns:
  //   The DeletionEvent on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<DeletionEvent> CreateDeletionEvent(
      DocumentId document_id, const DocumentProto& document) const;

  // Reads the expired document with document_id from the DocumentLog, creates
  // its DeletionEvent with CreateDeletionEvent, and appends it to
  // deletion_events. Nothing is appended if the document has been replaced
  // (see IsReplaced()).
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::Status AppendDeletionEvent(
      DocumentId document_id,
      std::vector<DeletionEvent>* deletion_events) const;

  // Issues a deletion timestamp for deletion_event and puts it into
  // deletion_store_. If the put fails and ignore_deletion_event_failure is
  // true, logs the error and returns OK.
  //
  // REQUIRES: ShouldPutDeletionEvents() is true.
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::Status PutDeletionEvent(
      DeletionEvent deletion_event, bool ignore_deletion_event_failure);

  // Implementation of Delete(document_id, current_time_ms,
  // ignore_deletion_event_failure). is_replacement is true when the document is
  // deleted because a newer document with the same namespace and uri replaced
  // it (see InternalPut()). Unless is_replacement is true, also puts a
  // DeletionEvent for the document if ShouldPutDeletionEvents() is true.
  libtextclassifier3::Status InternalDelete(DocumentId document_id,
                                            int64_t current_time_ms,
                                            bool is_replacement,
                                            bool ignore_deletion_event_failure);

  // Resets the unique_ptr to the document_key_mapper, deletes the underlying
  // file, and re-creates a new instance of the document_key_mapper .
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetDocumentKeyMapper();

  // Resets the unique_ptr to the document_id_mapper, deletes the underlying
  // file, and re-creates a new instance of the document_id_mapper.
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetDocumentIdMapper();

  // Resets the unique_ptr to the document_id_to_uri_mapper, deletes the
  // underlying files, and re-creates a new instance of the
  // document_id_to_uri_mapper.
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetDocumentIdToUriMapper();

  // Resets the unique_ptr to the score_cache, deletes the underlying file, and
  // re-creates a new instance of the score_cache.
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetDocumentAssociatedScoreCache();

  // Resets the unique_ptr to the |scorable_property_cache_|, deletes the
  // underlying file, and re-creates a new instance of it.
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetScorablePropertyCache();

  // Resets the unique_ptr to the corpus_score_cache, deletes the underlying
  // file, and re-creates a new instance of the corpus_score_cache.
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetCorpusAssociatedScoreCache();

  // Resets the unique_ptr to the filter_cache, deletes the underlying file, and
  // re-creates a new instance of the filter_cache.
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetFilterCache();

  // Resets the unique_ptr to the namespace_mapper, deletes the underlying file,
  // and re-creates a new instance of the namespace_mapper.
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetNamespaceMapper();

  // Resets the unique_ptr to the corpus_mapper, deletes the underlying file,
  // and re-creates a new instance of the corpus_mapper.
  //
  // Returns OK or any IO errors.
  libtextclassifier3::Status ResetCorpusMapper();

  // Checks if the header exists already. This does not create the header file
  // if it doesn't exist.
  bool HeaderExists();

  libtextclassifier3::StatusOr<PutResult> InternalPut(
      const DocumentWrapper& document_wrapper,
      PutDocumentStatsProto* put_document_stats = nullptr);

  // Helper function to do batch deletes. Documents with the given
  // "namespace_id" and "schema_type_id" will be deleted. If callers don't need
  // to specify the namespace or schema type, pass in kInvalidNamespaceId or
  // kInvalidSchemaTypeId. The document protos with their derived data will be
  // erased / cleared immediately.
  //
  // NOTE: Space is not reclaimed in the derived files until Optimize() is
  // called.
  //
  // Returns:
  //   Number of documents that were actually updated to be deleted
  //   INTERNAL_ERROR on IO error
  libtextclassifier3::StatusOr<int> BatchDelete(NamespaceId namespace_id,
                                                SchemaTypeId schema_type_id);

  // Returns the CorpusAssociatedScoreData of the corpus specified by the
  // corpus_id.
  //
  // If the corpus_id has never been seen before, it returns a
  // CorpusAssociatedScoreData with properties set to default values.
  //
  // NOTE: This does not check if the corpus exists and will return the
  // CorpusAssociatedScoreData of the corpus even if all documents belonging to
  // that corpus have been deleted.
  //
  // Returns:
  //   CorpusAssociatedScoreData on success
  libtextclassifier3::StatusOr<CorpusAssociatedScoreData>
  GetCorpusAssociatedScoreDataToUpdate(CorpusId corpus_id) const;

  // Checks if a document has been deleted.
  //
  // This is for internal-use only because we assume that the document_id is
  // already valid.
  bool IsDeleted(DocumentId document_id) const;

  // Checks if a document has expired.
  //
  // This is for internal-use only because we assume that the document_id is
  // already valid.

  // Returns:
  //   True:DocumentFilterData  if the given document isn't expired.
  //   False                    if the given doesn't document is expired.
  std::optional<DocumentFilterData> GetNonExpiredDocumentFilterData(
      DocumentId document_id, int64_t current_time_ms) const;

  // Updates the entry in the score cache for document_id.
  libtextclassifier3::Status UpdateDocumentAssociatedScoreCache(
      DocumentId document_id, const DocumentAssociatedScoreData& score_data);

  // Updates the entry in the corpus score cache for corpus_id.
  libtextclassifier3::Status UpdateCorpusAssociatedScoreCache(
      CorpusId corpus_id, const CorpusAssociatedScoreData& score_data);

  // Updates the entry in the filter cache for document_id.
  libtextclassifier3::Status UpdateFilterCache(
      DocumentId document_id, const DocumentFilterData& filter_data);

  // Helper method to clear the derived data of a deleted document. The
  // document's existing entry in the score cache must exist.
  libtextclassifier3::Status ClearDerivedData(DocumentId document_id);

  // Helper method to write the derived data of document_id as a deleted
  // document, with the given effective_last_update_timestamp_ms in the score
  // cache.
  libtextclassifier3::Status ResetDerivedData(
      DocumentId document_id, int64_t effective_last_update_timestamp_ms);

  // Sets usage scores for the given document.
  libtextclassifier3::Status SetUsageScores(
      DocumentId document_id, const UsageStore::UsageScores& usage_scores);

  // Returns:
  //   - on success, a DocumentStorageInfoProto with the fields relating to the
  //     size of Document Store member variables populated.
  //   - INTERNAL on failure to get file size
  DocumentStorageInfoProto GetMemberStorageInfo() const;

  // Returns:
  //   - on success, the storage_info that was passed in but with the number of
  //     alive, deleted and expired documents also set.
  //   - OUT_OF_RANGE, this should never happen. This could only be returned if
  //     the document_id_mapper somehow became larger than the filter cache.
  DocumentStorageInfoProto CalculateDocumentStatusCounts(
      DocumentStorageInfoProto storage_info) const;

  // Returns:
  //   - on success, a RepeatedPtrField for CorpusInfo collected.
  //   - OUT_OF_RANGE, this should never happen.
  libtextclassifier3::StatusOr<
      google::protobuf::RepeatedPtrField<DocumentDebugInfoProto::CorpusInfo>>
  CollectCorpusInfo() const;

  // Extracts the ScorablePropertySetProto from the |document| and add it to
  // the |scorable_property_cache_|.
  //
  // Returns:
  //     - Index of the newly inserted ScorablePropertySetProto in the
  //       |scorable_property_cache_|.
  //     - kInvalidScorablePropertyCacheIndex if the schema contains no
  //       scorable properties.
  //     - INVALID_ARGUMENT if |schema_type_id| is invalid, or the converted
  //       ScorablePropertySetProto exceeds the size limit of 16MiB.
  //     - INTERNAL_ERROR on IO error.
  libtextclassifier3::StatusOr<int> UpdateScorablePropertyCache(
      const DocumentProto& document, SchemaTypeId schema_type_id);
};

}  // namespace lib
}  // namespace icing

#endif  // ICING_STORE_DOCUMENT_STORE_H_
