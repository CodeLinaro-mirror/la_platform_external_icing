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

#ifndef ICING_ICING_SEARCH_ENGINE_H_
#define ICING_ICING_SEARCH_ENGINE_H_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "icing/text_classifier/lib3/utils/base/status.h"
#include "icing/text_classifier/lib3/utils/base/statusor.h"
#include "icing/absl_ports/mutex.h"
#include "icing/absl_ports/thread_annotations.h"
#include "icing/feature-flags.h"
#include "icing/file/database-stableness-log.h"
#include "icing/file/derived-file-util.h"
#include "icing/file/filesystem.h"
#include "icing/index/data-indexing-handler.h"
#include "icing/index/embed/embedding-index.h"
#include "icing/index/embed/embedding-query-results.h"
#include "icing/index/index-processor.h"
#include "icing/index/index.h"
#include "icing/index/numeric/numeric-index.h"
#include "icing/jni/jni-cache.h"
#include "icing/join/join-children-fetcher.h"
#include "icing/join/qualified-id-join-index.h"
#include "icing/legacy/index/icing-filesystem.h"
#include "icing/performance-configuration.h"
#include "icing/proto/blob.pb.h"
#include "icing/proto/change_notification.pb.h"
#include "icing/proto/debug.pb.h"
#include "icing/proto/document.pb.h"
#include "icing/proto/initialize.pb.h"
#include "icing/proto/logging.pb.h"
#include "icing/proto/optimize.pb.h"
#include "icing/proto/persist.pb.h"
#include "icing/proto/reset.pb.h"
#include "icing/proto/schema.pb.h"
#include "icing/proto/scoring.pb.h"
#include "icing/proto/search.pb.h"
#include "icing/proto/storage.pb.h"
#include "icing/proto/usage.pb.h"
#include "icing/query/query-terms.h"
#include "icing/result/result-state-manager.h"
#include "icing/schema/schema-store.h"
#include "icing/scoring/scored-document-hit.h"
#include "icing/store/blob-store.h"
#include "icing/store/deletion-store.h"
#include "icing/store/document-group-info.h"
#include "icing/store/document-id.h"
#include "icing/store/document-store.h"
#include "icing/tokenization/language-segmenter.h"
#include "icing/transform/normalizer.h"
#include "icing/util/clock.h"
#include "icing/util/simple-task-scheduler.h"
#include "icing/util/tokenized-document.h"

namespace icing {
namespace lib {

// TODO(cassiewang) Top-level comments and links to design-doc.
class IcingSearchEngine {
 public:
  // Note: It is only required to provide a pointer to a valid instance of
  // JniCache if this instance needs to perform reverse-jni calls. Users on
  // Linux and iOS should always provide a nullptr.
  explicit IcingSearchEngine(
      const IcingSearchEngineOptions& options,
      std::unique_ptr<const JniCache> jni_cache = nullptr);

  // Calculates integrity checks and persists files to disk.
  ~IcingSearchEngine();

  // Loads & verifies the contents previously indexed from disk and gets ready
  // to handle read/write requests.
  //
  // WARNING: This is expected to be fast if Icing had a clean shutdown.
  // Otherwise, it can take longer as it runs integrity checks and attempts
  // to bring the index to a consistent state. If the data on disk is not
  // consistent, it restores the state when PersistToDisk() was last called.
  //
  // TODO(cassiewang): We shouldn't return NOT_FOUND here, this is a symptom
  // of some other error. We should return a broader error group, i.e. data
  // inconsistency or something
  //
  // Returns:
  //   OK on success
  //   DATA_LOSS if encountered any inconsistencies in data and had to restore
  //     its state back to the last time PersistToDisk was called. Or if any
  //     persisted data was lost and could not be recovered.
  //   INTERNAL if any internal state was left in an inconsistent. The instance
  //     of IcingSearchEngine is unusable if this happens. It's recommended to
  //     clear the underlying directory provided in
  //     IcingSearchEngineOptions.base_dir and reinitialize.
  //   RESOURCE_EXHAUSTED if not enough storage space
  //   NOT_FOUND if missing some internal data
  InitializeResultProto Initialize() ICING_LOCKS_EXCLUDED(mutex_);

  // TODO: b/337913932 - Remove this method once all callers are migrated to the
  // new SetSchema method.
  //
  // This method is deprecated. Please use
  // `IcingSearchEngine::SetSchema(SetSchemaRequestProto)` instead.
  //
  // Specifies the schema to be applied on all Documents that are already
  // stored as well as future documents.
  //
  // This SetSchema call only allows setting schemas in the default empty
  // database. Any non-empty database field in `new_schema.types` invalidates
  // this SetSchema request. To set a schema for a non-empty database, please
  // use `IcingSearchEngine::SetSchema(SetSchemaRequestProto)`.
  //
  // A schema can be 'invalid' and/or 'incompatible'. These are two independent
  // concepts.
  //
  // An 'invalid' schema is one that is not constructed properly. For example,
  // a PropertyConfigProto is missing the property name field. A schema can be
  // 'invalid' even if there is no previously existing schema.
  //
  // An 'incompatible' schema is one that is incompatible with a previously
  // existing schema. If there is no previously existing schema, then a new
  // schema cannot be incompatible. An incompatible schema is one that
  // invalidates pre-existing data. For example, a previously OPTIONAL field is
  // now REQUIRED in the new schema, and pre-existing data is considered invalid
  // against the new schema now.
  //
  // Default behavior will not allow a new schema to be set if it is invalid or
  // incompatible.
  //
  // The argument 'ignore_errors_and_delete_documents' can be set to true to
  // force set an incompatible schema. In that case, documents that are
  // invalidated by the new schema would be deleted from Icing. This cannot be
  // used to force set an invalid schema.
  //
  // This schema is persisted to disk and used across multiple instances.
  // So, callers should only have to call this if the schema changed.
  // However, calling it multiple times with the same schema is a no-op.
  //
  // On some errors, Icing will keep using the older schema, but on
  // INTERNAL_ERROR, it is undefined to continue using Icing.
  //
  // Returns:
  //   OK on success
  //   ALREADY_EXISTS if 'new_schema' contains multiple definitions of the same
  //     type or contains a type that has multiple properties with the same
  //     name.
  //   INVALID_ARGUMENT if 'new_schema' is invalid
  //   FAILED_PRECONDITION if 'new_schema' is incompatible, or IcingSearchEngine
  //     has not been initialized yet.
  //   INTERNAL_ERROR if Icing failed to store the new schema or upgrade
  //     existing data based on the new schema. Using Icing beyond this error is
  //     undefined and may cause crashes.
  //   DATA_LOSS_ERROR if 'new_schema' requires the index to be rebuilt and an
  //     IO error leads to some documents being excluded from the index. These
  //     documents will still be retrievable via Get, but won't match queries.
  //
  // TODO(cassiewang) Figure out, document (and maybe even enforce) the best
  // way ordering of calls between Initialize() and SetSchema(), both when
  // the caller is creating an instance of IcingSearchEngine for the first
  // time and when the caller is reinitializing an existing index on disk.
  SetSchemaResultProto SetSchema(
      SchemaProto&& new_schema, bool ignore_errors_and_delete_documents = false)
      ICING_LOCKS_EXCLUDED(mutex_);

  // This function makes a copy of the schema and calls SetSchema(SchemaProto&&
  // new_schema, bool ignore_errors_and_delete_documents)
  //
  // NOTE: It's recommended to call SetSchema(SchemaProto&& new_schema, bool
  // ignore_errors_and_delete_documents) directly to avoid a copy if the caller
  // can make an rvalue SchemaProto.
  SetSchemaResultProto SetSchema(const SchemaProto& new_schema,
                                 bool ignore_errors_and_delete_documents =
                                     false) ICING_LOCKS_EXCLUDED(mutex_);

  // Specifies the schema to be applied on all Documents that are already
  // stored as well as future documents.
  //
  // This operation sets the schema for the single database specified in
  // `set_schema_request.database()`. If unset, the default empty
  // database is assumed.
  //
  // A schema can be 'invalid' and/or 'incompatible'. These are two independent
  // concepts.
  // - An 'invalid' schema is one that is not constructed properly.
  //   - For example, a PropertyConfigProto is missing the property name field.
  //   - A schema can be 'invalid' even if there is no previously existing
  //     schema.
  // - An 'incompatible' schema is one that is incompatible with a previously
  //   existing schema.
  //   - If there is no previously existing schema, then a new schema cannot be
  //     incompatible. An incompatible schema is one that invalidates
  //     pre-existing data.
  //   - For example, a previously OPTIONAL field is now REQUIRED in the new
  //     schema, and pre-existing data is considered invalid against the new
  //     schema now.
  //
  // Default behavior will not allow a new schema to be set if it is invalid or
  // incompatible.
  // - `set_schema_request.ignore_errors_and_delete_documents' can be set to
  //   true to force set an incompatible schema.
  //   - In that case, documents that are invalidated by the new schema would be
  //     deleted from Icing.
  //   - This cannot be used to force set an invalid schema.
  //
  // This schema is persisted to disk and used across multiple instances.
  // So, callers should only have to call this if the schema changed.
  // However, calling it multiple times with the same schema is a no-op.
  //
  // On some errors, Icing will keep using the older schema, but on
  // INTERNAL_ERROR, it is undefined to continue using Icing.
  //
  // Returns:
  // - OK on success
  // - ALREADY_EXISTS if 'set_schema_request.schema' contains multiple
  //     definitions of the same type or contains a type that has multiple
  //     properties with the same name.
  // - INVALID_ARGUMENT if 'set_schema_request.schema' is invalid, or if
  //     `set_schema_request.database` does not match the database fields of
  //     `set_schema_request.schema.types`.
  // - FAILED_PRECONDITION if 'set_schema_request.schema' is incompatible, or
  //     IcingSearchEngine has not been initialized yet.
  // - INTERNAL_ERROR if Icing failed to store the new schema or upgrade
  //     existing data based on the new schema. Using Icing beyond this error is
  //     undefined and may cause crashes.
  // - DATA_LOSS_ERROR if 'set_schema_request.schema' requires the index to be
  //     rebuilt and an IO error leads to some documents being excluded from the
  //     index. These documents will still be retrievable via Get, but won't
  //     match queries.
  SetSchemaResultProto SetSchema(SetSchemaRequestProto&& set_schema_request)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Get Icing's current copy of the schema.
  //
  // Returns:
  //   SchemaProto on success
  //   NOT_FOUND if a schema has not been set yet
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet.
  //   INTERNAL_ERROR on IO error
  GetSchemaResultProto GetSchema() ICING_LOCKS_EXCLUDED(mutex_);

  // Get Icing's current copy of the schema for the given database.
  //
  // NOTE: This is an expensive operation. It is recommended to call GetSchema()
  // instead if you do not need to filter the schema by database, or if you're
  // retrieving the only database in the schema.
  //
  // Returns:
  //   SchemaProto on success
  //   NOT_FOUND if a schema has not been set yet, or if the database is not
  //     present in the schema
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet.
  //   INTERNAL_ERROR on IO error
  GetSchemaResultProto GetSchema(std::string_view database)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Get Icing's copy of the SchemaTypeConfigProto of name schema_type
  //
  // Returns:
  //   SchemaTypeConfigProto on success
  //   FAILED_PRECONDITION if a schema has not been set yet, IcingSearchEngine
  //     has not been initialized yet.
  //   NOT_FOUND if there is no SchemaTypeConfig of schema_type in the
  //     SchemaProto
  //   INTERNAL_ERROR on IO error
  GetSchemaTypeResultProto GetSchemaType(std::string_view schema_type)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Batch puts the documents into icing search engine so that they're stored
  // and indexed. Documents are automatically written to disk, callers can also
  // call PersistToDisk() to flush changes immediately.
  //
  // Returns: BatchPutResultProto with a list of PutResultProtos for each
  // document, and a PersistToDiskResultProto if persist_type is set in the
  // request.
  BatchPutResultProto BatchPut(PutDocumentRequest&& put_document_request)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Puts the document into icing search engine so that it's stored and
  // indexed. Documents are automatically written to disk, callers can also
  // call PersistToDisk() to flush changes immediately.
  //
  // Returns:
  //   OK on success
  //   OUT_OF_SPACE if exceeds maximum number of allowed documents
  //   FAILED_PRECONDITION if a schema has not been set yet, IcingSearchEngine
  //     has not been initialized yet.
  //   NOT_FOUND if there is no SchemaTypeConfig in the SchemaProto that matches
  //     the document's schema
  //   DATA_LOSS if an IO error occurs while merging document into the index and
  //     the index is lost. These documents will still be retrievable via Get,
  //     but won't match queries.
  //   INTERNAL_ERROR on IO error
  PutResultProto Put(DocumentProto&& document) ICING_LOCKS_EXCLUDED(mutex_);

  // This function makes a copy of document and calls Put(DocumentProto&&
  // document).
  //
  // NOTE: It's recommended to call Put(DocumentProto&& document) directly to
  // avoid a copy if the caller can make an rvalue DocumentProto.
  PutResultProto Put(const DocumentProto& document)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Finds and returns the document identified by the given key (namespace +
  // uri)
  //
  // Returns:
  //   The document found on success
  //   NOT_FOUND if the key doesn't exist or doc has been deleted
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on IO error
  GetResultProto Get(std::string_view name_space, std::string_view uri,
                     const GetResultSpecProto& result_spec);

  // Finds and returns the documents identified by the given GetResultSpecProto.
  // Returns:
  //   A BatchGetResultProto with a list of GetResultProto.
  BatchGetResultProto BatchGet(GetResultSpecProto&& get_result_spec);

  // Reports usage. The corresponding usage scores of the specified document in
  // the report will be updated.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if the [namesapce + uri] key in the report doesn't exist
  //   INTERNAL_ERROR on I/O errors.
  ReportUsageResultProto ReportUsage(const UsageReport& usage_report);

  // Returns all the namespaces that have at least one valid document in it.
  //
  // Returns:
  //   All namespaces on success
  GetAllNamespacesResultProto GetAllNamespaces();

  // Returns the documents that changed after the timestamp in page_token,
  // grouped by namespace and schema. Each change is identified by the uri of
  // the changed document and the time at which the change occurred.
  //
  // Returns both documents that were added or updated (and are still alive),
  // and documents that were deleted. Every deletion after the timestamp in
  // page_token is returned, regardless of when the deleted document was last
  // added or updated. Icing can't tell which documents the caller has seen, so
  // it can't safely skip deletions of documents added or updated after the
  // timestamp. For example:
  //   - The caller may have seen an earlier version of a document that was
  //     updated after the timestamp and then deleted.
  //   - The caller may retry with an old token after having already processed
  //     documents that were added after it.
  // As a result, callers may receive deletions of documents they never saw,
  // and must tolerate them.
  //
  // Deletions are only kept for a limited time, and may also be lost to data
  // loss, so deletions after the timestamp in page_token may be missing. If
  // so, deletion_cutoff_timestamp_ms is set in the response: deletions at or
  // before it may be missing, and the caller should resync, e.g. by looking up
  // every document it knows about. If it is unset, no deletions are missing.
  //
  // The same cutoff may be returned on later calls, but its missing deletions
  // only need to be handled once. Callers can remember the last cutoff they
  // handled and ignore it until a different one is returned.
  //
  // TODO(b/592717561): deletion_cutoff_timestamp_ms may still be unset when
  //   deletions are missing after a crash, Reset(), a wipe of lost data in
  //   Initialize(), or when putting a deletion event fails but we still proceed
  //   to delete the document (ignore_deletion_event_failure=true) (see
  //   ResetDeletionStoreCutoffIfNeeded()).
  //
  // Expired documents are returned as deletions too, but only once they are
  // purged, by Optimize or HandleExpiredDocuments, with the time of the purge
  // as the time of the change. Until then, an expired document is neither
  // returned as added or updated nor as deleted. An expired document that was
  // replaced by a newer document with the same namespace and uri is not
  // returned as deleted, since the newer document still exists.
  //
  // If schemas is non-empty, only documents whose schema type is in schemas
  // are returned. If schemas is empty, documents of all schema types are
  // returned.
  //
  // Results are paginated. If has_more_changes is true in the response, call
  // GetDocumentChanges again with the returned next_page_token to get the next
  // page. next_page_token is always populated, and can be saved by the caller
  // to later retrieve changes that occur after this call. Retrieving changes is
  // idempotent: calling this again with the same arguments returns the same
  // changes, plus any that have happened since, so callers should be prepared
  // to process the same change more than once. In particular, if a page ends in
  // the middle of changes that share the same timestamp, the next page
  // re-returns the changes at that timestamp that were already returned.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION if IcingSearchEngine has not been initialized yet, or
  //     if offline observers are not enabled
  //   INTERNAL_ERROR on IO error
  DocumentChangeResponseProto GetDocumentChanges(
      const std::unordered_set<std::string>& schemas,
      const DocumentChangeResponseProto::PaginationToken& page_token);

  // Deletes the Document specified by the given namespace / uri pair from the
  // search engine. Delete changes are automatically applied to disk, callers
  // can also call PersistToDisk() to flush changes immediately.
  //
  // NOTE: Space is not reclaimed for deleted documents until Optimize() is
  // called.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if no document exists with namespace, uri
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on IO error
  DeleteResultProto Delete(std::string_view name_space, std::string_view uri)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Deletes all Documents belonging to the specified namespace from the search
  // engine. Delete changes are automatically applied to disk, callers can also
  // call PersistToDisk() to flush changes immediately.
  //
  // NOTE: Space is not reclaimed for deleted documents until Optimize() is
  // called.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if namespace doesn't exist
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on IO error
  DeleteByNamespaceResultProto DeleteByNamespace(std::string_view name_space)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Deletes all Documents belonging to the specified type from the search
  // engine. Delete changes are automatically applied to disk, callers can also
  // call PersistToDisk() to flush changes immediately.
  //
  // NOTE: Space is not reclaimed for deleted documents until Optimize() is
  // called.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if schema type doesn't exist
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on IO error
  DeleteBySchemaTypeResultProto DeleteBySchemaType(std::string_view schema_type)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Deletes all Documents that match the query specified in search_spec. Delete
  // changes are automatically applied to disk, callers can also call
  // PersistToDisk() to flush changes immediately.
  //
  // NOTE: Space is not reclaimed for deleted documents until Optimize() is
  // called.
  //
  // Returns:
  //   OK on success
  //   NOT_FOUND if the query doesn't match any documents
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on IO error
  DeleteByQueryResultProto DeleteByQuery(
      const SearchSpecProto& search_spec,
      bool return_deleted_document_info = false) ICING_LOCKS_EXCLUDED(mutex_);

  // Retrieves, scores, ranks, and returns the results according to the specs.
  // Results can be empty. If there're multiple pages of results,
  // SearchResultProto.next_page_token will be set to a non-zero token and can
  // be used to fetch more pages via GetNextPage() method. Clients should call
  // InvalidateNextPageToken() after they get the pages they need to release
  // result cache in memory. Please refer to each proto file for spec
  // definitions.
  //
  // Returns a SearchResultProto with status:
  //   OK with results on success
  //   INVALID_ARGUMENT if any of specs is invalid
  //   ABORTED if failed to perform search but existing data is not affected
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on any other errors
  SearchResultProto Search(const SearchSpecProto& search_spec,
                           const ScoringSpecProto& scoring_spec,
                           const ResultSpecProto& result_spec)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Retrieves, scores, ranks and returns the suggested query string according
  // to the specs. Results can be empty.
  //
  // Returns a SuggestionResponse with status:
  //   OK with results on success
  //   INVALID_ARGUMENT if any of specs is invalid
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on any other errors
  SuggestionResponse SearchSuggestions(
      const SuggestionSpecProto& suggestion_spec) ICING_LOCKS_EXCLUDED(mutex_);

  // Fetches the next page of results of a previously executed query. Results
  // can be empty if next-page token is invalid. Invalid next page tokens are
  // tokens that are either zero or were previously passed to
  // InvalidateNextPageToken. If there are pages of results remaining after the
  // one retrieved by this call, SearchResultProto.next_page_token will be
  // set to a non-zero token and can be used to fetch more pages via
  // GetNextPage() method.
  //
  // Returns a SearchResultProto with status:
  //   OK with results on success
  //   ABORTED if failed to get results but existing data is not affected
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on any other errors
  SearchResultProto GetNextPage(GetNextPageRequestProto&& get_next_page_request)
      ICING_LOCKS_EXCLUDED(mutex_);

  // TODO: b/417644758 - Remove this method once all old callers are migrated to
  // the new GetNextPage API. Internally, this should just be used in tests.
  SearchResultProto GetNextPage(uint64_t next_page_token)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Invalidates the next-page token so that no more results of the related
  // query can be returned.
  void InvalidateNextPageToken(uint64_t next_page_token)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Handles expired documents.
  // - Purges expired documents from the document store. Note: it also purges
  //   documents that expire before
  //   current_time_ms + options_.expired_document_purge_threshold_ms().
  // - Propagates the deletion to their child documents.
  // - Reschedules another (background) task to handle the next expired
  //   document(s).
  //
  // This method is called by:
  // - (Icing lib direct client only) Icing's internal task scheduler.
  // - AppSearch task scheduler.
  // - In the last step of Initialize(), to purge documents that expire during
  //   Icing was off. Note: Initialize() calls the locked version of this
  //   method.
  //
  // Returns a HandleExpiredDocumentsResultProto with status:
  // - OK with results on success
  // - FAILED_PRECONDITION_ERROR IcingSearchEngine has not been initialized yet
  // - INTERNAL_ERROR on any other errors
  HandleExpiredDocumentsResultProto HandleExpiredDocuments()
      ICING_LOCKS_EXCLUDED(mutex_);

  // Gets or creates a file for write only purpose for the given blob handle.
  // To mark the blob is completed written, CommitBlob must be called. Once
  // CommitBlob is called, the blob is sealed and rewrite is not allowed.
  //
  // If Icing does not manage blob files, this method only creates necessary
  // metadata for the blob but does not open or manage the file descriptor. The
  // caller is responsible for opening, writing to, and closing the file using
  // the returned file name.
  //
  // Otherwise, a file descriptor is returned, and it is the user's
  // responsibility to close the file descriptor after writing is done and
  // should not operate on the file descriptor after commit or remove it.
  //
  // Returns:
  //   OK with results on success
  //   InvalidArgumentError on invalid blob handle
  //   FailedPreconditionError if the blob is already opened for write
  //   AlreadyExistsError if the blob is already committed
  //   InternalError on IO error
  BlobProto OpenWriteBlob(const PropertyProto::BlobHandleProto& blob_handle)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Removes a blob file and blob handle from the blob store.
  //
  // This will remove the blob on any state. No matter it's committed or not or
  // it has reference document links or not.
  //
  // If Icing does not manage blob files, this method only removes the metadata
  // entry from the blob store, but does not delete the actual blob file. The
  // caller is responsible for deleting the blob file.
  //
  // Returns:
  //   OK with results on success
  //   InvalidArgumentError on invalid blob handle
  //   NotFoundError if the blob is not found
  //   InternalError on IO error
  BlobProto RemoveBlob(const PropertyProto::BlobHandleProto& blob_handle)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Gets a file for read only purpose for the given blob handle.
  // The blob must be committed by calling CommitBlob otherwise it is not
  // accessible.
  //
  // If Icing does not manage blob files, this method only returns the file name
  // associated with the blob but does not open or manage the file descriptor.
  // The caller is responsible for opening, reading from, and closing the file
  // using the returned file name.
  //
  // Otherwise, a file descriptor is returned, and it is the user's
  // responsibility to close the file descriptor after reading.
  //
  // Returns:
  //   OK with results on success
  //   InvalidArgumentError on invalid blob handle
  //   NotFoundError if the blob is not found or is not committed
  BlobProto OpenReadBlob(const PropertyProto::BlobHandleProto& blob_handle)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Commits the given blob when writing of the blob via OpenWrite is complete.
  // Before the blob is committed, it is not visible to any reader
  // via OpenRead. After the blob is committed, it is not allowed to rewrite or
  // update the content.
  //
  // If Icing does not manage blob files, this method marks the blob as
  // committed in the metadata store. The caller is responsible for verifying
  // the digest of the blob file.
  //
  // If blob_key is provided, it is persisted as-is together with the blob info
  // and can later be retrieved via GetBlobKey. The blob key can only be set at
  // commit time. If the commit fails (e.g. digest mismatch), the blob key is
  // dropped and nothing is persisted. See BlobKeyProto for the caller's
  // responsibility regarding the key material.
  //
  // Returns:
  //   OK on success
  //   AlreadyExistsError if the blob is already committed
  //   InvalidArgumentError on invalid blob handle, if the digest is mismatch
  //     with file content, or if blob_key is provided with an empty key
  //   NotFoundError if the blob is not found
  BlobProto CommitBlob(
      const PropertyProto::BlobHandleProto& blob_handle,
      std::optional<BlobKeyProto> blob_key = std::nullopt)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Gets the blob key of a committed blob, which was provided via CommitBlob.
  //
  // Returns:
  //   OK on success. blob_key is set only if the blob was committed with a
  //     blob key; callers should check has_blob_key().
  //   InvalidArgumentError on invalid blob handle
  //   NotFoundError if the blob is not found or is not committed
  BlobProto GetBlobKey(const PropertyProto::BlobHandleProto& blob_handle)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Gets all the blob info from the blob store.
  //
  // The returned BlobInfoProtos include the blob_key of each blob if it has
  // one, so that PutBlobInfos can migrate them to another Icing instance.
  //
  // Returns:
  //   BlobProto with all the blob info on success
  //   InternalError on IO error
  BlobProto GetAllBlobInfos() ICING_LOCKS_EXCLUDED(mutex_);

  // Puts the blob info protos from the blob proto to the blob info proto log
  // file.
  //
  // Returns:
  //   BlobProto with all the blob info on success
  //   InternalError on IO error
  BlobProto PutBlobInfos(const BlobProto& blob_info_protos)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Makes sure that every update/delete received till this point is flushed
  // to disk. If the app crashes after a call to PersistToDisk(), Icing
  // would be able to fully recover all data written up to this point.
  //
  // If persist_type is PersistType::LITE, then only the ground truth will be
  // synced. This should be relatively lightweight to do (order of microseconds)
  // and ensures that there will be no data loss. At worst, Icing may need to
  // recover internal data structures by replaying the document log upon the
  // next startup. Clients should call PersistToDisk(LITE) after each batch of
  // mutations.
  //
  // If persist_type is PersistType::FULL, then all internal data structures in
  // Icing will be synced. This is a heavier operation (order of milliseconds).
  // It ensures that Icing will not need to recover internal data structures
  // upon the next startup. Clients should call PersistToDisk(FULL) before their
  // process dies.
  //
  // NOTE: It is not necessary to call PersistToDisk() to read back data
  // that was recently written. All read APIs will include the most recent
  // updates/deletes regardless of the data being flushed to disk.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL on I/O error
  PersistToDiskResultProto PersistToDisk(PersistType::Code persist_type)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Triggers the maintenance process for all IVF based embedding search
  // indexes.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  //   INTERNAL on I/O error
  MaintainAnnIndexResultProto MaintainAnnIndex(
      const MaintainAnnIndexOptions& options) ICING_LOCKS_EXCLUDED(mutex_);

  // Allows Icing to run tasks that are too expensive and/or unnecessary to be
  // executed in real-time, but are useful to keep it fast and be
  // resource-efficient. This method purely optimizes the internal files and
  // has no functional impact on what gets accepted/returned.
  //
  // WARNING: This method is CPU and IO intensive and depending on the
  // contents stored, it can take from a few seconds to a few minutes.
  // This call also blocks all read/write operations on Icing.
  //
  // SUGGESTION: Assuming the client has no restrictions on their side, it's
  // recommended to call this method about once every 24 hours when the
  // device is idle and charging. It can also be called when the system needs
  // to free up extra disk-space.
  //
  // Returns:
  //   OK on success
  //   ABORTED_ERROR if optimization is aborted due to non-fatal errors before
  //                 actual modifications are made.
  //   DATA_LOSS_ERROR on errors that could potentially cause data loss,
  //                   IcingSearchEngine is still functioning.
  //   INTERNAL_ERROR on any IO errors or other unrecoverable errors. Continued
  //                  use of Icing is undefined.
  //                  Clients could clear and reinitialize IcingSearchEngine.
  //   FAILED_PRECONDITION IcingSearchEngine has not been initialized yet
  OptimizeResultProto Optimize() ICING_LOCKS_EXCLUDED(mutex_);

  // Prepares the destination directory for optimization (Stage 1).
  // Performs the heavy I/O work (copying and optimizing document store and
  // indexes) in a temporary directory. Holds a shared lock, allowing read
  // queries to run concurrently. Writes are blocked during this call.
  //
  // If the temporary directory has already been fully prepared from the
  // current state (e.g. by a previous call without any writes since then), the
  // existing result is reused and the heavy work is skipped.
  //
  // Calls to OptimizePrepareDestDirectory and OptimizeSwapToDestDirectory are
  // serialized.
  //
  // NOTE: It is recommended to call PersistToDisk(PersistType::FULL) before
  // calling this method. Otherwise, if Icing restarts after this method
  // returns, unpersisted changes may be lost or recovered differently, which
  // changes the checksums, and the subsequent OptimizeSwapToDestDirectory call
  // with this result will be aborted.
  //
  // Returns:
  //   OptimizePrepareResultProto with OK and intermediate result on success.
  //   FAILED_PRECONDITION if IcingSearchEngine has not been initialized yet.
  //   INTERNAL_ERROR on I/O errors.
  OptimizePrepareResultProto OptimizePrepareDestDirectory()
      ICING_LOCKS_EXCLUDED(optimize_mutex_, mutex_);

  // Swaps to the optimized destination directory (Stage 2).
  // Verifies if any writes occurred since Prepare using the intermediate
  // result, and that the temporary directory was prepared together with it. If
  // so, swaps the optimized directories and re-initializes the engine. Holds a
  // unique lock, blocking all reads and writes.
  //
  // Returns:
  //   OK on success
  //   ABORTED_ERROR if writes occurred since Prepare, or the temporary
  //     directory doesn't match prepare_result (caller should retry Prepare)
  //   FAILED_PRECONDITION if IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on I/O errors
  OptimizeResultProto OptimizeSwapToDestDirectory(
      const OptimizePrepareResultProto& prepare_result)
      ICING_LOCKS_EXCLUDED(optimize_mutex_, mutex_);

  // Returns potential size and document savings if Optimize were called.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION if IcingSearchEngine has not been initialized yet
  //   INTERNAL_ERROR on IO error
  GetOptimizeInfoResultProto GetOptimizeInfo() ICING_LOCKS_EXCLUDED(mutex_);

  // Calculates the StorageInfo for Icing.
  //
  // If an IO error occurs while trying to calculate the value for a field, then
  // that field will be set to -1.
  StorageInfoResultProto GetStorageInfo() ICING_LOCKS_EXCLUDED(mutex_);

  // Get debug information for Icing.
  DebugInfoResultProto GetDebugInfo(DebugInfoVerbosity::Code verbosity)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Clears all data from Icing and re-initializes. Clients DO NOT need to call
  // Initialize again.
  //
  // Returns:
  //   OK on success
  //   ABORTED_ERROR if failed to delete underlying files
  //   INTERNAL_ERROR if internal state is no longer consistent
  ResetResultProto Reset() ICING_LOCKS_EXCLUDED(mutex_);

  // Clears all data from Icing. Clients DO need to call Initialize again.
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR if failed to delete underlying files
  ResetResultProto ClearAndDestroy() ICING_LOCKS_EXCLUDED(mutex_);

  // Disallow copy and move.
  IcingSearchEngine(const IcingSearchEngine&) = delete;
  IcingSearchEngine& operator=(const IcingSearchEngine&) = delete;

 protected:
  explicit IcingSearchEngine(
      IcingSearchEngineOptions options,
      std::unique_ptr<const Filesystem> filesystem,
      std::unique_ptr<const IcingFilesystem> icing_filesystem,
      std::unique_ptr<Clock> clock,
      std::unique_ptr<const JniCache> jni_cache = nullptr);

 private:
  const IcingSearchEngineOptions options_;
  const FeatureFlags feature_flags_;
  const std::unique_ptr<const Filesystem> filesystem_;
  const std::unique_ptr<const IcingFilesystem> icing_filesystem_;
  bool initialized_ ICING_GUARDED_BY(mutex_) = false;

  // Abstraction for accessing time values.
  const std::unique_ptr<const Clock> clock_;

  // Provides key thresholds that affects the running time and memory of major
  // components in Icing search engine.
  const PerformanceConfiguration performance_configuration_;

  // Used to provide reader and writer locks
  absl_ports::shared_mutex mutex_;

  // Serializes 2-stage optimize calls (OptimizePrepareDestDirectory and
  // OptimizeSwapToDestDirectory), since they share the same temporary
  // directory. It is always acquired before mutex_. Other APIs don't need to
  // acquire this lock.
  absl_ports::shared_mutex optimize_mutex_ ICING_ACQUIRED_BEFORE(mutex_);

  // Stores and processes the schema
  std::unique_ptr<SchemaStore> schema_store_ ICING_GUARDED_BY(mutex_);

  // Stores a DeletionEvent for every deleted or expired document, so that
  // offline observers can retrieve deletions. Only created if offline observers
  // are enabled, nullptr otherwise.
  //
  // Declared before document_store_, which holds a raw pointer to it, so that
  // it is destroyed after document_store_.
  std::unique_ptr<DeletionStore> deletion_store_ ICING_GUARDED_BY(mutex_);

  // Used to store all valid documents
  //
  // Dependencies: schema_store_, deletion_store_
  std::unique_ptr<DocumentStore> document_store_ ICING_GUARDED_BY(mutex_);

  // Used to manage pagination state of query results. Even though
  // ResultStateManager has its own reader-writer lock, mutex_ must still be
  // acquired first in order to adhere to the global lock ordering:
  //   1. mutex_
  //   2. result_state_manager_.lock_
  //
  // Dependencies: document_store_
  std::unique_ptr<ResultStateManager> result_state_manager_
      ICING_GUARDED_BY(mutex_);

  // Used to store all valid blob data
  std::unique_ptr<BlobStore> blob_store_ ICING_GUARDED_BY(mutex_);

  std::unique_ptr<const LanguageSegmenter> language_segmenter_
      ICING_GUARDED_BY(mutex_);

  std::unique_ptr<const Normalizer> normalizer_ ICING_GUARDED_BY(mutex_);

  // Storage for all hits of string contents from the document store.
  std::unique_ptr<Index> index_ ICING_GUARDED_BY(mutex_);

  // Storage for all hits of numeric contents from the document store.
  std::unique_ptr<NumericIndex<int64_t>> integer_index_
      ICING_GUARDED_BY(mutex_);

  // Storage for all join qualified ids from the document store.
  std::unique_ptr<QualifiedIdJoinIndex> qualified_id_join_index_
      ICING_GUARDED_BY(mutex_);

  // Storage for all hits of embedding contents from the document store.
  std::unique_ptr<EmbeddingIndex> embedding_index_ ICING_GUARDED_BY(mutex_);

  // Simple task scheduler for background tasks. Currently, it is used for:
  // - Handle (purge) expired documents.
  //
  // Note: after acquiring the global lock, checking task_scheduler_ is nullptr
  //   or not before accessing it **is ESSENTIAL**.
  // - task_scheduler_ may be always nullptr if
  //   options_.enable_background_task_scheduler() is false.
  // - Race condition during destruction. Consider an example:
  //   - Task scheduler thread: wakes up and ready to run
  //     HandleExpiredDocuments()
  //   - Main thread (which holds IcingSearchEngine object): destructs
  //     IcingSearchEngine instance. IcingSearchEngine destructor destructs
  //     task_scheduler_ via DestroyTaskScheduler() and wait to join the task
  //     scheduler thread. At this point, task_scheduler_ is nullptr.
  //   - Task scheduler thread: start to run HandleExpiredDocuments() and
  //     reaches the point to reschedule the task.
  //   - If task_scheduler_ is not checked, then the code will crash at runtime
  //     because task_scheduler_ is already set to nullptr.
  std::unique_ptr<SimpleTaskScheduler> task_scheduler_ ICING_GUARDED_BY(mutex_);

  // For logging database stableness information.
  std::unique_ptr<DatabaseStablenessLog> database_stableness_log_
      ICING_GUARDED_BY(mutex_);

  // Pointer to JNI class references
  const std::unique_ptr<const JniCache> jni_cache_;

  struct ReplayDocumentsResult {
    libtextclassifier3::Status overall_status;
    int num_failed_reindexed_documents = 0;
    int num_deleted_documents = 0;
  };

  // Prepares documents (tokenization and dependency evaluation) for indexing.
  static libtextclassifier3::StatusOr<TokenizedDocument>
  PrepareDocumentsForIndexing(const DocumentStore* document_store,
                              const SchemaStore* schema_store,
                              const LanguageSegmenter* language_segmenter,
                              bool enable_delete_propagation_from,
                              DocumentProto&& document,
                              int64_t current_time_ms);

  // Replays documents in [start_document_id, end_document_id] into the
  // index_processor, deletes failing documents from document_store, and
  // optionally propagates deletion to child documents.
  static libtextclassifier3::StatusOr<ReplayDocumentsResult>
  ReplayDocumentsForIndexRestoration(
      const IcingSearchEngineOptions& options, DocumentStore* document_store,
      const SchemaStore* schema_store,
      const LanguageSegmenter* language_segmenter,
      const QualifiedIdJoinIndex* qualified_id_join_index,
      IndexProcessor* index_processor, DocumentId start_document_id,
      DocumentId end_document_id, int64_t current_time_ms);

  // Deletes documents propagated from the given deleted document ids via
  // joinable properties with delete propagation enabled, with
  // ignore_deletion_event_failure (see DocumentStore::ForceDelete()).
  static libtextclassifier3::StatusOr<DocumentGroupInfo> PropagateDelete(
      const SchemaStore* schema_store,
      const QualifiedIdJoinIndex* qualified_id_join_index,
      DocumentStore* document_store,
      const std::unordered_set<DocumentId>& deleted_document_ids,
      int64_t current_time_ms, bool enable_delete_propagation_from,
      bool ignore_deletion_event_failure = false);

  // Rebuilds all 4 indices in the temporary directory during Stage 1 (Prepare)
  // under shared_lock if index translation optimization fails or index rebuild
  // is requested.
  static libtextclassifier3::Status RebuildTemporaryIndices(
      const Filesystem* filesystem, const IcingFilesystem* icing_filesystem,
      const Clock* clock, const Normalizer* normalizer,
      const SchemaStore* schema_store,
      const LanguageSegmenter* language_segmenter,
      const FeatureFlags& feature_flags,
      const IcingSearchEngineOptions& options, const std::string& temp_base_dir,
      DocumentStore* temp_doc_store, OptimizeStatsProto* optimize_stats);

  // Resets all members that are created during Initialize.
  //
  // Note: this method DOES NOT reset task_scheduler_. task_scheduler_ should be
  //   reset only if we want to destroy IcingSearchEngine, and in this case,
  //   DestroyTaskScheduler should be called.
  void ResetMembersLocked() ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Resets all members that are created during Initialize, deletes all
  // underlying files and initializes a fresh index.
  ResetResultProto ResetLocked() ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Resets all members and clears all data from Icing.
  ResetResultProto ClearAndDestroyLocked()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Assumes mutex_ is already held.
  PutResultProto PutLocked(DocumentProto&& document, int64_t current_time_ms)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Assumes mutex_ is already held.
  GetResultProto GetLocked(std::string_view name_space, std::string_view uri,
    const GetResultSpecProto& result_spec)
      ICING_SHARED_LOCKS_REQUIRED(mutex_);

  // Checks for the existence of the init marker file. If the failed init count
  // exceeds kMaxUnsuccessfulInitAttempts, all data is deleted and the index is
  // initialized from scratch. The updated count (original failed init count + 1
  // ) is written to the marker file.
  //
  // RETURNS
  //   OK on success
  //   INTERNAL if an IO error occurs while trying to update the marker file.
  libtextclassifier3::Status CheckInitMarkerFile(
      InitializeStatsProto* initialize_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to do the actual work to persist data to disk. We need this
  // separate method so that other public methods don't need to call
  // PersistToDisk(). Public methods calling each other may cause deadlock
  // issues.
  //
  // @param persist_type: The type of persistence guarantee that PersistToDisk
  //                      should provide.
  // @param persist_stats: The NON-null stats about the PersistToDisk call.
  libtextclassifier3::Status PersistToDiskLocked(
      PersistType::Code persist_type, PersistToDiskStatsProto* persist_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to persist all data, compile the latency, and transform the
  // status into the result proto.
  //
  // @param persist_type: The type of persistence guarantee that PersistToDisk
  //                      should provide.
  // @param persist_to_disk_result: The NON-null object to populate status and
  //                                stats.
  void PersistToDiskAndTransformStatusLocked(
      PersistType::Code persist_type,
      PersistToDiskResultProto* persist_to_disk_result)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to persist derived data (excluding document store) with
  // RECOVERY_PROOF mode.
  //
  // @param persist_stats: The NON-null stats about the PersistToDisk call.
  libtextclassifier3::Status PersistDerivedDataRecoveryProofLocked(
      PersistToDiskStatsProto* persist_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to persist derived data (excluding document store) with FULL
  // mode.
  //
  // @param persist_stats: The NON-null stats about the PersistToDisk call.
  libtextclassifier3::Status PersistDerivedDataFullLocked(
      PersistToDiskStatsProto* persist_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to the actual work to Initialize. We need this separate
  // method so that other public methods don't need to call Initialize(). Public
  // methods calling each other may cause deadlock issues.
  InitializeResultProto InitializeLocked()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to the actual work to handle expired documents. Expired
  // documents and the documents their deletion propagates to are deleted with
  // ignore_deletion_event_failure (see DocumentStore::ForceDelete()).
  HandleExpiredDocumentsResultProto HandleExpiredDocumentsLocked(
      bool ignore_deletion_event_failure = false)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to initialize member variables.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION if initialize_stats is null
  //   RESOURCE_EXHAUSTED if the index runs out of storage
  //   NOT_FOUND if some Document's schema type is not in the SchemaStore
  //   INTERNAL on any I/O errors
  libtextclassifier3::Status InitializeMembers(
      InitializeStatsProto* initialize_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Do any initialization/recovery necessary to create a SchemaStore instance.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION if initialize_stats is null
  //   INTERNAL on I/O error
  libtextclassifier3::Status InitializeSchemaStore(
      InitializeStatsProto* initialize_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Creates the DeletionStore if offline observers are enabled. Otherwise,
  // leaves deletion_store_ as nullptr. Must be called before
  // InitializeDocumentStore, which passes deletion_store_ to the DocumentStore.
  // Since document_store_ holds a raw pointer to deletion_store_, this resets
  // document_store_ (and result_state_manager_, which depends on it) first.
  //
  // If the existing DeletionStore can't be created (e.g. its files are
  // corrupted), its directory is deleted and an empty DeletionStore is created
  // instead, discarding all stored DeletionEvents.
  //
  // Returns:
  //   OK on success
  //   INTERNAL on I/O error, or if an empty DeletionStore can't be created
  libtextclassifier3::Status InitializeDeletionStore()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Purges DeletionEvents that are older than the time to live from
  // deletion_store_, if it exists. If deletion_store_ is still initialized
  // after an error (e.g. the swap failed but deletion_store_ was re-initialized
  // from the old or empty files), the error is logged and otherwise ignored.
  // Otherwise, deletion_store_ can't be used until it is recreated, so like a
  // DocumentStore that can't be recreated after Optimize, this marks Icing as
  // uninitialized so that the next Initialize() recreates it.
  //
  // DeletionStore::Optimize re-initializes deletion_store_, so its cutoff is
  // reset afterwards if needed (see ResetDeletionStoreCutoffIfNeeded()).
  //
  // Returns:
  //   OK on success, if deletion_store_ is null, or if deletion_store_ is still
  //   initialized after an error.
  //   INTERNAL if deletion_store_ is left uninitialized.
  libtextclassifier3::Status OptimizeDeletionStore()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // If deletion_store_ needs its cutoff reset (because it is new or lost
  // DeletionEvents without knowing their deletion timestamps), resets it to
  // document_store_'s last issued timestamp, which is at or after every
  // persisted timestamp, including deletion timestamps (see the TODO in the
  // implementation for cases it doesn't cover). Must be called after anything
  // that (re-)initializes deletion_store_, once document_store_ exists.
  // Failing to persist the new cutoff is logged and otherwise ignored, since
  // the new cutoff is still used.
  void ResetDeletionStoreCutoffIfNeeded()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Do any initialization/recovery necessary to create DocumentStore,
  // indices (term index, integer index, qualified id join index, and embedding
  // index), and ResultStateManager instances.
  //
  // Returns:
  //   OK on success
  //   DATA_LOSS_ERROR on partial data loss
  //   INTERNAL on I/O error
  libtextclassifier3::Status InitializeDocumentStoreAndIndices(
      bool force_recovery_and_revalidate_documents,
      InitializeStatsProto* initialize_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Do any initialization/recovery necessary to create a DocumentStore
  // instance.
  //
  // See comments on DocumentStore::Create for explanation of
  // force_recovery_and_revalidate_documents.
  //
  // Returns:
  //   On success, a boolean flag indicating whether derived files of the
  //     document store have been regenerated or not. If true, any other
  //     components depending on them should also be rebuilt if true.
  //   FAILED_PRECONDITION if initialize_stats is null
  //   INTERNAL on I/O error
  libtextclassifier3::StatusOr<bool> InitializeDocumentStore(
      bool force_recovery_and_revalidate_documents,
      InitializeStatsProto* initialize_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Do any initialization necessary to create a BlobStore instance.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION if initialize_stats is null
  libtextclassifier3::Status InitializeBlobStore(
      int64_t orphan_blob_time_to_live_ms, int32_t compression_level,
      int32_t compression_mem_level) ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Do any initialization/recovery necessary to create term index, integer
  // index, and qualified id join index instances.
  //
  // If document_store_derived_files_regenerated is true, then we have to
  // rebuild qualified id join index since NamespaceIds were reassigned.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION if initialize_stats is null
  //   RESOURCE_EXHAUSTED if the index runs out of storage
  //   NOT_FOUND if some Document's schema type is not in the SchemaStore
  //   INTERNAL on I/O error
  libtextclassifier3::Status InitializeIndex(
      bool document_store_derived_files_regenerated,
      InitializeStatsProto* initialize_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Implementation of IcingSearchEngine::Search that only grabs the overall
  // read-lock, allowing for parallel non-exclusive operations.
  // This implementation is used if search_spec.use_read_only_search is true.
  SearchResultProto SearchLockedShared(const SearchSpecProto& search_spec,
                                       const ScoringSpecProto& scoring_spec,
                                       const ResultSpecProto& result_spec)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Implementation of IcingSearchEngine::Search that requires the overall
  // write lock. No other operations of any kind can be executed in parallel if
  // this version is used.
  // This implementation is used if search_spec.use_read_only_search is false.
  SearchResultProto SearchLockedExclusive(const SearchSpecProto& search_spec,
                                          const ScoringSpecProto& scoring_spec,
                                          const ResultSpecProto& result_spec)
      ICING_LOCKS_EXCLUDED(mutex_);

  // Helper method for the actual work to Search. We need this separate
  // method to manage locking for Search.
  SearchResultProto SearchLocked(const SearchSpecProto& search_spec,
                                   const ScoringSpecProto& scoring_spec,
                                   const ResultSpecProto& result_spec)
      ICING_SHARED_LOCKS_REQUIRED(mutex_);

  // Helper method to prepare a document for indexing. This includes
  // tokenization and dependency evaluation.
  //
  // TODO(b/397769319): change the input and output to a vector of documents to
  //   support batch indexing.
  //
  // Returns:
  //   On success, TokenizedDocument.
  //   Any errors from tokenization or dependency evaluation.
  libtextclassifier3::StatusOr<TokenizedDocument> PrepareDocumentsForIndexing(
      DocumentProto&& document, int64_t current_time_ms)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Processes query and scores according to the specs. It is a helper function
  // (called by Search) to process and score normal query and the nested child
  // query for join search.
  //
  // Returns a QueryScoringResults
  //   OK on success with a vector of ScoredDocumentHits,
  //      SectionRestrictQueryTermsMap, and other stats fields for logging.
  //   Any other errors when processing the query or scoring
  struct QueryScoringResults {
    libtextclassifier3::Status status;
    // This will be used to retrieve snippeting match info for the term query.
    SectionRestrictQueryTermsMap query_terms;
    // Contains embedding match infos (scores and section info) from embedding
    // based queries. This will be used to retrieve snippeting match info for
    // the embedding query.
    EmbeddingQueryResults embedding_query_results;
    std::vector<ScoredDocumentHit> scored_document_hits;

    explicit QueryScoringResults(
        libtextclassifier3::Status status_in,
        SectionRestrictQueryTermsMap&& query_terms_in,
        EmbeddingQueryResults&& embedding_query_results_in,
        std::vector<ScoredDocumentHit>&& scored_document_hits_in)
        : status(std::move(status_in)),
          query_terms(std::move(query_terms_in)),
          embedding_query_results(std::move(embedding_query_results_in)),
          scored_document_hits(std::move(scored_document_hits_in)) {}
  };
  QueryScoringResults ProcessQueryAndScore(
      const SearchSpecProto& search_spec, const ScoringSpecProto& scoring_spec,
      const ResultSpecProto& result_spec,
      const JoinChildrenFetcher* join_children_fetcher, int64_t current_time_ms,
      QueryStatsProto::SearchStats* search_stats)
      ICING_SHARED_LOCKS_REQUIRED(mutex_);

  // Deletes documents propagated from the given deleted document ids via
  // joinable properties with delete propagation enabled, with
  // ignore_deletion_event_failure (see DocumentStore::ForceDelete()).
  //
  // Returns:
  //   A DocumentGroupInfo of the propagated documents deleted on success
  //   INTERNAL_ERROR on any I/O errors
  libtextclassifier3::StatusOr<DocumentGroupInfo> PropagateDelete(
      const std::unordered_set<DocumentId>& deleted_document_ids,
      int64_t current_time_ms, bool ignore_deletion_event_failure = false)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Discards derived data that requires rebuild based on rebuild_info.
  //
  // Returns:
  //   OK on success
  //   FAILED_PRECONDITION_ERROR if those instances are valid (non nullptr)
  //   INTERNAL_ERROR on any I/O errors
  libtextclassifier3::Status DiscardDerivedFiles(
      const derived_file_util::DerivedFilesRebuildInfo& rebuild_info)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Repopulates derived data off our ground truths.
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on any IO errors
  libtextclassifier3::Status RegenerateDerivedFiles(
      InitializeStatsProto* initialize_stats = nullptr,
      bool log_document_store_stats = false)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Optimizes the DocumentStore by removing any unneeded documents (i.e.
  // deleted, expired, etc.) from the filesystem storage.
  //
  // NOTE: This may leave the DocumentStore in an invalid/uncreated state. Users
  // would need call Initialize() to reinitialize everything into a valid state.
  //
  // Returns:
  //   On success, OptimizeResult which contains a vector mapping from old
  //   document id to new document id and another vector mapping from old
  //   namespace id to new namespace id. A value of kInvalidDocumentId indicates
  //   that the old document id has been deleted.
  //   ABORTED_ERROR if any error happens before the actual optimization, the
  //                 original document store should be still available
  //   DATA_LOSS_ERROR on errors that could potentially cause data loss,
  //                   document store is still available
  //   INTERNAL_ERROR on any IO errors or other errors that we can't recover
  //                  from
  libtextclassifier3::StatusOr<DocumentStore::OptimizeResult>
  OptimizeDocumentStore(std::unordered_set<std::string>&& mature_blob_handles,
                        OptimizeStatsProto* optimize_stats)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // If we lost the schema during a previous failure, it may "look" the same as
  // not having a schema set before: we don't have a schema proto file. So do
  // some extra checks to differentiate between having-lost the schema, and
  // never having a schema before. This may determine if we need to do extra
  // recovery steps.
  //
  // Returns:
  //   bool indicating if we had a schema and unintentionally lost it
  //   INTERNAL_ERROR on I/O error
  libtextclassifier3::StatusOr<bool> LostPreviousSchema()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to create all types of data indexing handlers to index term,
  // integer, and join qualified ids.
  libtextclassifier3::StatusOr<
      std::vector<std::unique_ptr<DataIndexingHandler>>>
  CreateDataIndexingHandlers() ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Destroys the task scheduler.
  //
  // Task scheduler should be destroyed ONLY IF we want to destroy
  // IcingSearchEngine (e.g. destructor, ClearAndDestroy API, etc).
  void DestroyTaskScheduler() ICING_LOCKS_EXCLUDED(mutex_);

  // Helper method to write database stableness log for the given API call type.
  void WriteDatabaseStablenessLog(IcingApiCallType::Code call_type)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to discard parts of (term, integer, qualified id join,
  // embedding) indices if they contain data for document ids greater than
  // last_stored_document_id.
  //
  // Also notify the caller whether additional restoration action (i.e. replay
  // documents from document store and reindex them) is needed for each index.
  // There are several possibilities for restoration:
  // - This function detects last_added_document_id is ahead of
  //   last_stored_document_id, so truncate the index and notify the caller to
  //   restore the index.
  // - The upper caller (e.g. InitializeMembers) has already discarded the
  //   entire index before entering this function, so no truncation was done in
  //   this function. However, since last_added_document_id is behind
  //   last_stored_document_id now, restoration action must be taken.
  //
  // REQUIRES: last_stored_document_id is valid (!= kInvalidDocumentId). Note:
  //   if we want to truncate everything in the index, then please call
  //   ClearSearchIndices/ClearJoinIndices/ClearAllIndices instead.
  //
  // Returns:
  //   On success, a DocumentId indicating the first document to start for
  //     reindexing and bool flags indicating whether each index needs
  //     restoration.
  //   INTERNAL on any I/O errors
  struct TruncateIndexResult {
    DocumentId first_document_to_reindex;
    bool index_needed_restoration;
    bool integer_index_needed_restoration;
    bool qualified_id_join_index_needed_restoration;
    bool embedding_index_needed_restoration;

    explicit TruncateIndexResult(
        DocumentId first_document_to_reindex_in,
        bool index_needed_restoration_in,
        bool integer_index_needed_restoration_in,
        bool qualified_id_join_index_needed_restoration_in,
        bool embedding_index_needed_restoration_in)
        : first_document_to_reindex(first_document_to_reindex_in),
          index_needed_restoration(index_needed_restoration_in),
          integer_index_needed_restoration(integer_index_needed_restoration_in),
          qualified_id_join_index_needed_restoration(
              qualified_id_join_index_needed_restoration_in),
          embedding_index_needed_restoration(
              embedding_index_needed_restoration_in) {}
  };
  libtextclassifier3::StatusOr<TruncateIndexResult> TruncateIndicesTo(
      DocumentId last_stored_document_id)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to restore missing document data in index_, integer_index_,
  // and qualified_id_join_index_. All documents will be reindexed. This does
  // not clear the index, so it is recommended to call ClearAllIndices,
  // ClearSearchIndices, or ClearJoinIndices first if needed.
  //
  // Returns:
  //   IndexRestorationResult which contains the status of the restoration,
  //   number of failed reindexed documents, and flags indicating whether each
  //   index has been restored:
  //   - True: the corresponding index was restored successfully only if the
  //     status is OK or DATA_LOSS. Otherwise, the corresponding index was
  //     attempted to be restored but failed or interrupted by other errors.
  //   - False: the data in the index was consistent so no restoration action
  //     was taken on it.
  //
  //   The following are the possible status codes:
  //   - On success, OK.
  //   - DATA_LOSS, if an error during index merging caused us to lose indexed
  //     data in any index. Despite the data loss, this is still considered a
  //     successful run and the corresponding boolean flag will be set to true
  //     for the index that was restored.
  //   - RESOURCE_EXHAUSTED if the index fills up before finishing indexing
  //   - NOT_FOUND if some Document's schema type is not in the SchemaStore
  //   - INTERNAL_ERROR on any IO errors
  struct IndexRestorationResult {
    libtextclassifier3::Status status;
    int num_failed_reindexed_documents;  // Only contains documents that failed
                                         // to be reindexed.
    int num_deleted_documents;  // Contains both documents that failed to be
                                // reindexed and propagated deleted documents.
    bool has_index_restored;
    bool has_integer_index_restored;
    bool has_qualified_id_join_index_restored;
    bool has_embedding_index_restored;

    explicit IndexRestorationResult(libtextclassifier3::Status status_in)
        : status(std::move(status_in)),
          num_failed_reindexed_documents(0),
          num_deleted_documents(0),
          has_index_restored(false),
          has_integer_index_restored(false),
          has_qualified_id_join_index_restored(false),
          has_embedding_index_restored(false) {}

    explicit IndexRestorationResult(libtextclassifier3::Status status_in,
                                    int num_failed_reindexed_documents_in,
                                    int num_deleted_documents_in,
                                    const TruncateIndexResult& truncate_result)
        : status(std::move(status_in)),
          num_failed_reindexed_documents(num_failed_reindexed_documents_in),
          num_deleted_documents(num_deleted_documents_in),
          has_index_restored(truncate_result.index_needed_restoration),
          has_integer_index_restored(
              truncate_result.integer_index_needed_restoration),
          has_qualified_id_join_index_restored(
              truncate_result.qualified_id_join_index_needed_restoration),
          has_embedding_index_restored(
              truncate_result.embedding_index_needed_restoration) {}
  };
  IndexRestorationResult RestoreIndexIfNeeded()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to discard all search indices (term, integer, embedding).
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on any I/O errors
  libtextclassifier3::Status ClearSearchIndices()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to discard join (qualified id) indices.
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on any I/O errors
  libtextclassifier3::Status ClearJoinIndices()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to discard all search and join indices.
  //
  // Returns:
  //   OK on success
  //   INTERNAL_ERROR on any I/O errors
  libtextclassifier3::Status ClearAllIndices()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to create a lambda function for handling expired documents
  // task. This is used to schedule the task with the task scheduler.
  std::function<void()> CreateHandleExpiredDocumentsTask()
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to create a lambda function for MaintainAnnIndex task.
  // This is used to schedule the task with the task scheduler.
  std::function<void()> CreateMaintainAnnIndexTask(int retry_count = 0)
      ICING_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  // Helper method to run MaintainAnnIndex with shared lock.
  void MaintainAnnIndexLocked(const MaintainAnnIndexOptions& options,
                              Timer* maintain_timer, StatusProto* result_status,
                              MaintainAnnIndexResultProto& result_proto)
      ICING_SHARED_LOCKS_REQUIRED(mutex_);
};

}  // namespace lib
}  // namespace icing

#endif  // ICING_ICING_SEARCH_ENGINE_H_
