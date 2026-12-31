"""Persisted ingestion: load -> chunk -> store, with incremental re-index.

This is the wiring ARP never had (ADR-0001 gap #1: a persistence-capable
store existed but no entry point used it). The :class:`Indexer` connects the
loader/chunker to the metadata store and skips sources whose processing
fingerprint is unchanged (ADR-0002 incremental re-index) — content *plus*
the chunker, chunking configuration and extractor identity that decide what
rows the content becomes, so a settings change or extractor upgrade
re-indexes instead of hash-matching its way into a collection of stale rows
(see :func:`_processing_fingerprint`).

Phase 3 Wave B adds an optional dense write path: constructed with an
embedder *and* a vector store, the same pipeline also embeds every changed
document's chunks and keeps the vector store in lockstep with SQLite —
replacing or pruning a document deletes its vectors in the same logical
operation, the ADR-0004 embedding-identity manifest is verified before any
dense mutation and bound on the first dense write, and the existing
fingerprint gate doubles as the re-embed gate. With neither supplied, the
behaviour is exactly the Phase 1 BM25-only path.

**This is the only ingest path** (ADR-0010). The directory walk below
resembles :meth:`~groundkit.ingestion.pipeline.IngestionPipeline.ingest_directory`
and shares its :func:`~groundkit.ingestion.pipeline.discover_files` and
concurrency bound, but the two are not merged and must not be: the
fingerprint comparison in :meth:`Indexer._process` runs *before* chunking,
which is what makes an unchanged document cost neither a re-chunk nor a
re-embed. ``IngestionPipeline`` always chunks, so routing this path through
it would separate the skip from the work it exists to skip.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from groundkit import snapshots
from groundkit.config import ChunkingConfig
from groundkit.errors import ConfigurationError, IngestionError, StorageError
from groundkit.identity import identity_of, validate_dense_pair
from groundkit.index.dense import verify_dense_side_present
from groundkit.index.metadata import collection_store_exists, validate_collection_name
from groundkit.index.protocols import (
    BatchMetadataStoreProtocol,
    BatchVectorStoreProtocol,
    DocumentRecordStoreProtocol,
    DocumentReplacement,
)
from groundkit.ingestion.chunking import RecursiveChunker
from groundkit.ingestion.pipeline import DEFAULT_MAX_CONCURRENT, discover_files
from groundkit.telemetry import get_tracer, span_attributes
from groundkit.utils.path_safety import is_within_base
from groundkit.utils.url_safety import sanitize_url

if TYPE_CHECKING:
    from groundkit.contracts import Chunk, Document
    from groundkit.index.protocols import MetadataStoreProtocol, VectorStoreProtocol
    from groundkit.ingestion.protocols import ChunkerProtocol, LoaderProtocol
    from groundkit.providers.protocols import EmbeddingProtocol

logger = logging.getLogger(__name__)

#: Tracer for this module's two ingest spans (ADR-0022 decision 5): one per
#: public entry point (`index_source`, `index_directory`), never one per file
#: processed inside `_process` — that per-file shape is a recorded follow-up,
#: not this change (see the phase's ERRATUM note: `Indexer.run`, the method
#: ADR-0022 decision 5 names, has never existed; the two real entry points
#: below are what it actually describes).
tracer = get_tracer()

#: Default micro-batch document budget for :meth:`Indexer.index_directory`.
#: Chosen as a multiple of :attr:`~groundkit.config.EmbeddingConfig.batch_size`
#: (32) so small 1- and 2-chunk files pack full HTTP embedding batches while
#: keeping per-wave memory bounded.
DEFAULT_BATCH_DOCUMENTS: Final[int] = 64

#: Default micro-batch chunk budget for :meth:`Indexer.index_directory`.
#: Splits waves of large multi-chunk documents into bounded embedding and
#: storage flushes (a single document exceeding this budget still flushes on
#: its own).
DEFAULT_BATCH_CHUNKS: Final[int] = 256


def _is_url_source(source: str) -> bool:
    """True when ``source`` is shaped like an http(s) URL, not a filesystem path.

    Answers a narrower question than the CLI's own classification
    (``groundkit.cli``'s dispatch to :class:`~groundkit.ingestion.url_loader.UrlLoader`
    vs :class:`~groundkit.ingestion.loaders.FileLoader`) and is deliberately
    a second, tiny copy rather than an import of it: this one exists only so
    the two prune paths can decide whether a stored ``source`` may be treated
    as a filesystem path at all. A URL's ``source`` field is never
    realpath-resolved (:class:`UrlLoader` stores it verbatim, exactly as
    fetched — ADR-0016 decision 4), and ``os.path.realpath`` turns a URL
    string into a relative path under the cwd, so each prune path has to ask
    before any path logic runs:

    - :meth:`Indexer._prune_emptied_source` compares a URL literally, since a
      realpath-resolved URL could never match the literal one stored.
    - :meth:`Indexer._prune_missing` skips URLs outright. Without that,
      ``is_within_base`` passed for every URL whenever the walked root was
      the cwd or one of its ancestors, and re-ingesting such a directory
      deleted every URL-ingested document.

    The prune paths read bare source strings rather than the recorded
    ``source_class`` so they keep working against pre-ADR-0016 stores (see
    ``SQLiteMetadataStore.get_document_sources``).
    """
    return urlsplit(source).scheme in {"http", "https"}


class IndexReport(BaseModel):
    """Outcome of an indexing run.

    Attributes:
        files_seen: Files considered (matched a supported extension).
        documents_indexed: Documents newly written or replaced.
        documents_skipped: Documents skipped because their processing
            fingerprint — content, chunker, chunking configuration, and
            extractor identity — was unchanged since the last run.
        chunks_written: Total chunks persisted this run.
        documents_pruned: Stored documents deleted because their source no
            longer has anything to index. Two distinct cases feed this
            count: the source vanished from disk entirely (a renamed or
            deleted file — :meth:`Indexer.index_directory` only, detected by
            its post-pass sweep), and the source still exists but its
            content was emptied to nothing or whitespace, so the loader
            yields no documents for it (both :meth:`Indexer.index_directory`
            and :meth:`Indexer.index_source`). No longer always ``0`` for
            :meth:`Indexer.index_source`: it counts the emptied-content case
            for the exact source it was given, but never a vanished one.
        vectors_written: Embedding vectors persisted to the dense store this
            run — one per chunk of every document written through the dense
            path. Always ``0`` on a BM25-only indexer (no embedder/vector
            store configured).
        vectors_deleted: Vectors removed from the dense store this run, by
            document replacement and by both prune cases. Surfaced rather
            than swallowed because ADR-0004 decision 6 makes dense deletion
            verified-by-count, not assumed: the total lets a caller
            reconcile what the dense store reported removing against what
            SQLite deleted. Always ``0`` on a BM25-only indexer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    files_seen: int = Field(ge=0)
    documents_indexed: int = Field(ge=0)
    documents_skipped: int = Field(ge=0)
    chunks_written: int = Field(ge=0)
    documents_pruned: int = Field(default=0, ge=0)
    vectors_written: int = Field(default=0, ge=0)
    vectors_deleted: int = Field(default=0, ge=0)


class DeleteReport(BaseModel):
    """Outcome of deleting one indexed document across all collection stores.

    Attributes:
        documents_deleted: Number of document rows removed from SQLite.
        chunks_deleted: Number of chunk rows removed from SQLite.
        vectors_deleted: Number of vectors removed from the dense store
            (always ``0`` on a BM25-only collection).
        snapshots_deleted: Number of URL snapshot files removed from disk
            (``1`` when a stored snapshot existed and was unlinked, else ``0``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    documents_deleted: int = Field(ge=0)
    chunks_deleted: int = Field(ge=0)
    vectors_deleted: int = Field(default=0, ge=0)
    snapshots_deleted: int = Field(default=0, ge=0)


class CollectionDeleteReport(BaseModel):
    """Outcome of dropping an entire collection and its on-disk artifacts.

    Attributes:
        collection: Name of the deleted collection.
        removed_artifacts: Basenames of on-disk files and directories removed
            from the index directory (e.g. ``<name>.sqlite3``, ``<name>.lance``,
            ``<name>.snapshots``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    collection: str
    removed_artifacts: tuple[str, ...] = ()


@dataclass(frozen=True)
class _SourceOutcome:
    """Per-source tally returned by :meth:`Indexer._process` (module-private).

    Six counters outgrew the positional tuple ``_process`` used to return;
    named fields keep :meth:`Indexer.index_directory`'s aggregation
    self-describing. Mirrors :class:`IndexReport` minus ``files_seen``,
    which only the caller can know.
    """

    documents_indexed: int = 0
    documents_skipped: int = 0
    chunks_written: int = 0
    documents_pruned: int = 0
    vectors_written: int = 0
    vectors_deleted: int = 0


@dataclass(frozen=True)
class _PreparedDocument:
    """One loaded, fingerprinted, and chunked document ready for batch persistence."""

    doc: Document
    doc_hash: str
    chunks: list[Chunk]


@dataclass(frozen=True)
class _PreparedSource:
    """Outcome of preparing one source inside a directory micro-batch."""

    documents: list[_PreparedDocument] = field(default_factory=list)
    documents_skipped: int = 0
    documents_pruned: int = 0
    vectors_deleted: int = 0


class Indexer:
    """Ingest sources into the persisted index, incrementally.

    Constructed with only a metadata store, this is the Phase 1 BM25-only
    pipeline, unchanged. Constructed additionally with an ``embedder`` and
    a ``vector_store`` (keyword-only, both or neither), every mutation also
    maintains the dense side, under one ordering invariant:

    **The dense store is updated before SQLite commits, in every mutation.
    SQLite may never be ahead of the dense store.**

    The two stores share no transaction, so ordering alone decides which
    residue a failure between them leaves behind. SQLite's ``content_hash``
    is the incremental skip key: were SQLite to commit first and the dense
    write then fail, the document would carry its new hash with no vectors,
    and every later run would hash-skip it — permanently absent from dense
    results with no error ever raised, exactly the silent gap SPEC.md §2
    fail-closed forbids. The residue the chosen order risks instead — the
    dense store ahead of SQLite — is *detectable*: ``Retriever.search``
    raises ``RetrievalError("Index inconsistency")`` for a dense hit whose
    document has no stored source, and an interrupted deletion leaves the
    SQLite row that keeps the document on the next run's prune list, so
    cleanup retries to completion. Prefer the loud residue over the silent
    one. (A BM25-only ``Indexer`` mutating a collection that *does* hold
    vectors cannot honor the dense half at all — it has no handle to the
    vector store — so it is no longer allowed to try: :meth:`_verify_identity`
    refuses a manifest-bound collection outright, per ADR-0011. Tolerating it
    for the loudness of the residue was defensible while only edited documents
    were at risk; ADR-0009's fingerprint made the *first* such run rewrite
    every document at once, which is a whole collection's dense side for one
    ordinary command.)

    Args:
        store: The collection's metadata store (durable truth, ADR-0002).
            Typed as ``MetadataStoreProtocol``, not a concrete store: the
            indexer writes through
            :meth:`~groundkit.index.protocols.MetadataStoreProtocol.replace_document`,
            whose one-commit atomicity is part of the protocol contract
            precisely because it is the guarantee the indexer depends on.
        loader: Document loader (containment enforced by the loader itself).
        chunker: Chunker; defaults to :class:`RecursiveChunker`.
        chunking_config: Chunking settings passed to the chunker.
        embedder: Optional embedding provider for the dense write path
            (keyword-only). The collection's ADR-0004 identity triple is
            read straight off this object — ``provider`` / ``model_name`` /
            ``dimensions`` — never off a config object, so the manifest can
            only ever describe the model that actually embedded.
        vector_store: Optional dense vector store (keyword-only), mutated
            in lockstep with the metadata store per the invariant above.
        collection: Optional collection name (keyword-only), attached to
            this indexer's two ingest spans as the ``groundkit.collection``
            attribute (ADR-0022 decision 5) so an operator can filter a
            trace backend by collection. Purely a telemetry label — nothing
            in this class reads it back, and containment / storage scoping
            still come entirely from ``store`` and ``loader``, unaffected
            by whether this is supplied.

    Raises:
        ConfigurationError: Exactly one of ``embedder`` / ``vector_store``
            was supplied. The pair is inseparable — an embedder with no
            store silently discards every vector it produces, and a store
            with no embedder can never be written to.
    """

    def __init__(
        self,
        store: MetadataStoreProtocol,
        loader: LoaderProtocol | None = None,
        chunker: ChunkerProtocol | None = None,
        chunking_config: ChunkingConfig | None = None,
        *,
        embedder: EmbeddingProtocol | None = None,
        vector_store: VectorStoreProtocol | None = None,
        collection: str | None = None,
        snapshot_dir: Path | None = None,
        max_batch_documents: int = DEFAULT_BATCH_DOCUMENTS,
        max_batch_chunks: int = DEFAULT_BATCH_CHUNKS,
    ) -> None:
        if max_batch_documents < 1:
            raise ValueError(f"max_batch_documents must be >= 1, got {max_batch_documents}")
        if max_batch_chunks < 1:
            raise ValueError(f"max_batch_chunks must be >= 1, got {max_batch_chunks}")
        if loader is not None:
            # The dense pair is validated at construction, not discovered
            # mid-ingest: half a dense path is always a caller bug, and each
            # half fails differently (see the messages), so name the missing one.
            validate_dense_pair(
                embedder,
                vector_store,
                subject="Indexer",
                without_store=(
                    "with no store to receive them, every vector the embedder produced "
                    "would be silently discarded."
                ),
                without_embedder=(
                    "with nothing to produce vectors, the store could never be written to."
                ),
            )
        elif embedder is not None and vector_store is None:
            validate_dense_pair(
                embedder,
                vector_store,
                subject="Indexer",
                without_store=(
                    "with no store to receive them, every vector the embedder produced "
                    "would be silently discarded."
                ),
                without_embedder="",
            )
        self._store = store
        self._loader = loader
        self._chunker: ChunkerProtocol
        if chunker is not None:
            self._chunker = chunker
        else:
            self._chunker = RecursiveChunker()
        self._chunking_config = chunking_config
        self._embedder = embedder
        self._vector_store = vector_store
        self._collection = collection
        # Where this collection's URL snapshots live, or None when it stores
        # none (every FileLoader caller). ADR-0023: the loader writes a
        # snapshot because only it has the bytes, but only this class knows
        # whether the document was stored, replaced, skipped or deleted --
        # so cleanup is this class's job, and a collection that never
        # ingested a URL pays nothing for it.
        self._snapshot_dir = snapshot_dir
        self._max_batch_documents = max_batch_documents
        self._max_batch_chunks = max_batch_chunks
        # True once this instance has successfully bound the collection
        # manifest; see _ensure_manifest for why binding waits for the
        # first real dense write instead of happening here or at run start.
        self._manifest_bound: bool = False

    @classmethod
    def for_deletion(
        cls,
        store: MetadataStoreProtocol,
        *,
        vector_store: VectorStoreProtocol | None = None,
        collection: str | None = None,
        snapshot_dir: Path | None = None,
    ) -> Indexer:
        """Construct a delete-only :class:`Indexer` without a loader or embedder.

        Deleting from a dense-bound collection requires a handle to its
        ``vector_store`` so LanceDB vectors are removed in lockstep with
        SQLite, but never requires a live embedding provider. Calling
        :meth:`index_source` or :meth:`index_directory` on the returned
        instance raises :class:`~groundkit.errors.ConfigurationError`.
        """
        return cls(
            store,
            loader=None,
            vector_store=vector_store,
            collection=collection,
            snapshot_dir=snapshot_dir,
        )

    def _require_loader(self) -> LoaderProtocol:
        if self._loader is None:
            raise ConfigurationError(
                "This Indexer was constructed without a loader (delete-only) and "
                "cannot ingest documents. Construct Indexer with a loader to ingest."
            )
        return self._loader

    async def delete_source(self, source: str) -> DeleteReport:
        """Delete one indexed document by its source path or URL.

        Normalizes local filesystem paths via ``os.path.realpath`` off the
        event loop while matching ``http`` and ``https`` URLs verbatim via
        :func:`_is_url_source`. Follows the dense-first, SQLite-second,
        snapshot-last ordering invariant of :meth:`_delete_document_everywhere`.

        Wrapped in one OTel span, ``groundkit.delete.delete_source``, attaching
        only allowlisted attributes (collection name and counts, or failure
        kind on error) and never attaching ``source``.

        Raises:
            ConfigurationError: ``source`` is empty, the collection is
                dense-bound but this indexer has no ``vector_store``, or no
                indexed document matches ``source``.
            StorageError: If deleting from the vector store or metadata store
                fails.
        """
        with tracer.start_as_current_span("groundkit.delete.delete_source") as span:
            try:
                if not source.strip():
                    raise ConfigurationError("source must not be empty")
                await self._verify_delete_capable()
                if _is_url_source(source):
                    comparable = source
                else:
                    comparable = await asyncio.to_thread(os.path.realpath, source)
                document_id = await self._store.get_document_id(comparable)
                if document_id is None:
                    raise ConfigurationError(
                        f"no indexed document found for source {sanitize_url(source)!r}"
                    )
                (
                    chunks_deleted,
                    vectors_deleted,
                    snapshots_deleted,
                ) = await self._delete_document_everywhere(document_id)
                report = DeleteReport(
                    documents_deleted=1,
                    chunks_deleted=chunks_deleted,
                    vectors_deleted=vectors_deleted,
                    snapshots_deleted=snapshots_deleted,
                )
            except Exception as exc:
                span.set_attributes(
                    span_attributes(collection=self._collection, failure_kind=type(exc).__name__)
                )
                raise
            span.set_attributes(
                span_attributes(
                    collection=self._collection,
                    document_count=report.documents_deleted,
                    chunk_count=report.chunks_deleted,
                )
            )
            return report

    async def delete_document(self, document_id: str) -> DeleteReport:
        """Delete one indexed document by its ``document_id``.

        Follows the dense-first, SQLite-second, snapshot-last ordering
        invariant of :meth:`_delete_document_everywhere`, and fails closed if
        no document with ``document_id`` exists in the store.

        Wrapped in one OTel span, ``groundkit.delete.delete_document``,
        attaching only allowlisted attributes (collection name and counts, or
        failure kind on error).

        Raises:
            ConfigurationError: ``document_id`` is empty, the collection is
                dense-bound but this indexer has no ``vector_store``, or no
                indexed document matches ``document_id``.
            StorageError: If deleting from the vector store or metadata store
                fails.
        """
        with tracer.start_as_current_span("groundkit.delete.delete_document") as span:
            try:
                if not document_id.strip():
                    raise ConfigurationError("document_id must not be empty")
                await self._verify_delete_capable()
                exists = await self._document_exists(document_id)
                if not exists:
                    raise ConfigurationError(
                        f"no indexed document found with document_id {document_id!r}"
                    )
                (
                    chunks_deleted,
                    vectors_deleted,
                    snapshots_deleted,
                ) = await self._delete_document_everywhere(document_id)
                report = DeleteReport(
                    documents_deleted=1,
                    chunks_deleted=chunks_deleted,
                    vectors_deleted=vectors_deleted,
                    snapshots_deleted=snapshots_deleted,
                )
            except Exception as exc:
                span.set_attributes(
                    span_attributes(collection=self._collection, failure_kind=type(exc).__name__)
                )
                raise
            span.set_attributes(
                span_attributes(
                    collection=self._collection,
                    document_count=report.documents_deleted,
                    chunk_count=report.chunks_deleted,
                )
            )
            return report

    async def _verify_delete_capable(self) -> None:
        """Refuse deleting from a dense-bound collection without a ``vector_store``."""
        if self._vector_store is None and await self._store.get_manifest() is not None:
            raise ConfigurationError(
                "This collection has a dense side (it is bound to an embedding "
                "identity), but this Indexer was built without a vector store. "
                "Deleting from SQLite without removing vectors would leave orphaned "
                "vectors in LanceDB. Supply the collection's vector_store (an "
                "embedder is not required for deletion) or drop the entire collection."
            )

    async def _document_exists(self, document_id: str) -> bool:
        """Return True when ``document_id`` is currently stored in SQLite."""
        if isinstance(self._store, DocumentRecordStoreProtocol):
            return await self._store.get_document_record(document_id) is not None
        sources = await self._store.get_document_sources()
        return document_id in sources

    async def index_source(self, source: str) -> IndexReport:
        """Ingest one file into the store (skipping if unchanged).

        If ``source`` now loads to no content (empty or whitespace-only),
        any document previously stored for it is deleted and counted in
        ``documents_pruned`` — the loader yields ``[]`` in that case, so
        without this the stale document and its chunks would remain
        searchable forever even though the source no longer contains them.
        This is narrower than :meth:`index_directory`'s pruning: it still
        never chases a source that has *vanished* from disk (that requires
        the full set of sources under a root, which only a directory walk
        provides) — it only forgets the exact source it was explicitly given
        once that source's content disappears.

        On a dense-enabled indexer, the collection's embedding-identity
        manifest is verified before anything is loaded, chunked, embedded,
        or deleted — see :meth:`_verify_identity` for why it must come
        first.

        Wrapped in one OTel span, ``groundkit.ingest.index_source``
        (SPEC.md §3, ADR-0022 decision 5 — one span per public ingest entry
        point, not one per file inside :meth:`_process`). Only allowlisted
        attributes ever reach it: the collection name, the report's
        document and chunk counts on success, and — on any failure — the
        raised exception's type name as a typed failure code. ``source``
        itself is a path and is never attached at any point (ADR-0022
        decision 3 forbids absolute source paths on a span, at every
        level); nothing in this method reads it back once loading starts.

        Raises:
            IngestionError: If loading or chunking fails.
            IndexIdentityError: The dense path is enabled and the
                collection is bound to a different embedding identity
                (ADR-0004 — never a re-embed, never a fallback).
            EmbeddingError: A dense-enabled run failed to embed.
            StorageError: If persisting fails.
        """
        with tracer.start_as_current_span("groundkit.ingest.index_source") as span:
            try:
                self._require_loader()
                await self._verify_identity()
                outcome = await self._process(source)
                report = IndexReport(
                    files_seen=1,
                    documents_indexed=outcome.documents_indexed,
                    documents_skipped=outcome.documents_skipped,
                    chunks_written=outcome.chunks_written,
                    documents_pruned=outcome.documents_pruned,
                    vectors_written=outcome.vectors_written,
                    vectors_deleted=outcome.vectors_deleted,
                )
            except Exception as exc:
                # Telemetry only: this except exists to label the span, never
                # to handle the failure. The bare `raise` below re-raises the
                # exact exception, unwrapped, so callers see exactly what they
                # would have without this span.
                span.set_attributes(
                    span_attributes(collection=self._collection, failure_kind=type(exc).__name__)
                )
                raise
            span.set_attributes(
                span_attributes(
                    collection=self._collection,
                    document_count=report.documents_indexed,
                    chunk_count=report.chunks_written,
                )
            )
            return report

    async def index_directory(
        self, source_dir: str, max_concurrent: int = DEFAULT_MAX_CONCURRENT
    ) -> IndexReport:
        """Walk ``source_dir`` and ingest every supported file, incrementally.

        Wrapped in one OTel span, ``groundkit.ingest.index_directory``
        (SPEC.md §3, ADR-0022 decision 5 — one span per public ingest entry
        point, not one per file). The walk-and-ingest logic itself is
        unchanged and lives in :meth:`_index_directory_impl`, split out so
        the span/error-labeling wrapper here does not push that long,
        heavily-commented method two indent levels deeper. Only allowlisted
        attributes ever reach the span: the collection name, the report's
        document and chunk counts on success, and — on any failure — the
        raised exception's type name as a typed failure code.
        ``source_dir`` is a path and is never attached, at any point
        (ADR-0022 decision 3).

        See :meth:`_index_directory_impl` for the full behavior, ordering,
        and pruning semantics — repeated there verbatim from before this
        span existed.
        """
        with tracer.start_as_current_span("groundkit.ingest.index_directory") as span:
            try:
                report = await self._index_directory_impl(source_dir, max_concurrent)
            except Exception as exc:
                # Telemetry only: this except exists to label the span, never
                # to handle the failure. The bare `raise` below re-raises the
                # exact exception, unwrapped, so callers see exactly what they
                # would have without this span.
                span.set_attributes(
                    span_attributes(collection=self._collection, failure_kind=type(exc).__name__)
                )
                raise
            span.set_attributes(
                span_attributes(
                    collection=self._collection,
                    document_count=report.documents_indexed,
                    chunk_count=report.chunks_written,
                )
            )
            return report

    async def _index_directory_impl(self, source_dir: str, max_concurrent: int) -> IndexReport:
        """Walk ``source_dir`` and ingest every supported file, incrementally.

        The pre-instrumentation body of :meth:`index_directory`, moved here
        unchanged so that method's new span wrapper stays shallow. Every
        comment and ordering decision below predates this split.

        Discovery mirrors ``IngestionPipeline.ingest_directory`` (hidden
        directories skipped, deterministic path order). Loading and chunking
        run with bounded concurrency; store writes are serialized by the
        store itself.

        On a dense-enabled indexer, the collection's embedding-identity
        manifest is verified up front, before discovery even runs — only
        the plain ``max_concurrent`` argument check precedes it. See
        :meth:`_verify_identity` for why it must come first.

        After ingesting, prunes stored documents whose source no longer
        exists on disk (a renamed or deleted file) — otherwise a rename
        leaves both the old and new document rows in the store forever
        (duplicate search results, and a citation that resolves against a
        source that no longer exists). A second, narrower case is pruned
        per-source inside :meth:`_process` itself, before this sweep even
        runs: a file that still exists but whose content was emptied to
        nothing or whitespace yields no documents from the loader, so it
        never appears here as a "missing" source (it was discovered on
        disk just fine) and would otherwise never be pruned at all. Pruning
        is scoped to ``source_dir``: only stored documents whose source
        resolves *under* ``source_dir`` are candidates, so indexing a
        subdirectory never touches documents ingested from outside it (e.g.
        a sibling directory, or a prior :meth:`index_source` call
        elsewhere). :meth:`index_source` never prunes a *vanished* source —
        that requires knowing the full set of sources that should currently
        exist under a root, which only a directory walk provides — but it
        does prune the emptied-content case for the exact source it is
        given, via the same :meth:`_process` path used here. When the dense
        path is enabled, every prune also deletes the document's vectors —
        see :meth:`_delete_document_everywhere` for the ordering and the
        count reconciliation.

        Raises:
            IngestionError: The directory is missing, cannot be walked, or
                any file fails to load/chunk.
            IndexIdentityError: The dense path is enabled and the
                collection is bound to a different embedding identity
                (ADR-0004 — never a re-embed, never a fallback).
            EmbeddingError: A dense-enabled run failed to embed.
            StorageError: If persisting fails.
            ValueError: ``max_concurrent`` is less than 1.
        """
        if max_concurrent < 1:
            raise ValueError(f"max_concurrent must be >= 1, got {max_concurrent}")
        loader = self._require_loader()
        await self._verify_identity()

        root = Path(source_dir)
        exists, is_dir = await asyncio.to_thread(lambda: (root.exists(), root.is_dir()))
        if not exists or not is_dir:
            raise IngestionError(f"Directory not found: {source_dir!r}")

        extensions = tuple(ext.lower() for ext in loader.supported_extensions)
        try:
            files = await asyncio.to_thread(discover_files, root, extensions)
        except OSError as exc:
            raise IngestionError(f"Failed to walk directory {source_dir!r}: {exc}") from exc

        semaphore = asyncio.Semaphore(max_concurrent)

        async def _prepare_one(
            path: Path,
            *,
            prefetched_hashes: dict[str, str] | None = None,
            prefetched_sources: frozenset[str] | None = None,
        ) -> _PreparedSource:
            async with semaphore:
                return await self._prepare_source(
                    str(path),
                    prefetched_hashes=prefetched_hashes,
                    prefetched_sources=prefetched_sources,
                )

        outcomes: list[_SourceOutcome] = []
        # Raised only after every wave has run, so one unreadable file or failed
        # batch never stops the files after it from being indexed.
        first_error: BaseException | None = None
        # Process files in bounded waves of max_batch_documents, flushing each
        # wave before loading the next so peak memory stays bounded.
        for start in range(0, len(files), self._max_batch_documents):
            wave = files[start : start + self._max_batch_documents]
            prefetched_hashes: dict[str, str] | None = None
            prefetched_sources: frozenset[str] | None = None
            if isinstance(self._store, BatchMetadataStoreProtocol):
                try:
                    candidates = await asyncio.to_thread(_wave_source_candidates, wave)
                    prefetched_hashes = await self._store.get_document_hashes(candidates)
                    prefetched_sources = frozenset(candidates)
                except Exception as exc:
                    if first_error is None:
                        first_error = exc
                    continue

            # return_exceptions=True: a bare gather propagates the first failure
            # immediately and cancels every in-flight sibling. Letting every
            # sibling in the wave settle preserves deterministic path-ordered
            # error propagation and ensures completed siblings are not abandoned
            # mid-flight.
            settled = await asyncio.gather(
                *(
                    _prepare_one(
                        path,
                        prefetched_hashes=prefetched_hashes,
                        prefetched_sources=prefetched_sources,
                    )
                    for path in wave
                ),
                return_exceptions=True,
            )

            prepared_docs: list[_PreparedDocument] = []
            wave_skipped = 0
            wave_pruned = 0
            wave_vectors_deleted = 0
            for result in settled:
                if isinstance(result, BaseException):
                    # files is path-sorted and gather resolves in argument order,
                    # so "first" is deterministic across runs.
                    if first_error is None:
                        first_error = result
                else:
                    prepared_docs.extend(result.documents)
                    wave_skipped += result.documents_skipped
                    wave_pruned += result.documents_pruned
                    wave_vectors_deleted += result.vectors_deleted

            wave_indexed = 0
            wave_chunks = 0
            wave_vectors_written = 0
            if prepared_docs:
                for batch in _partition_by_chunk_budget(prepared_docs, self._max_batch_chunks):
                    try:
                        written, deleted = await self._persist_batch(batch)
                    except Exception as exc:
                        if first_error is None:
                            first_error = exc
                        continue
                    wave_indexed += len(batch)
                    wave_chunks += sum(len(item.chunks) for item in batch)
                    wave_vectors_written += written
                    wave_vectors_deleted += deleted

            outcomes.append(
                _SourceOutcome(
                    documents_indexed=wave_indexed,
                    documents_skipped=wave_skipped,
                    chunks_written=wave_chunks,
                    documents_pruned=wave_pruned,
                    vectors_written=wave_vectors_written,
                    vectors_deleted=wave_vectors_deleted,
                )
            )

        if first_error is not None:
            raise first_error

        totals = _aggregate(outcomes)

        # Runs after every _process call has completed, so it can never see
        # (and re-count) a document _process already deleted above.
        missing_pruned, missing_vectors_deleted = await self._prune_missing(root, files)
        pruned = totals.documents_pruned + missing_pruned
        vectors_deleted = totals.vectors_deleted + missing_vectors_deleted
        logger.info(
            "Indexed %s: %d files, %d indexed, %d skipped, %d pruned, %d chunks, "
            "%d vectors written, %d vectors deleted",
            source_dir,
            len(files),
            totals.documents_indexed,
            totals.documents_skipped,
            pruned,
            totals.chunks_written,
            totals.vectors_written,
            vectors_deleted,
        )
        return IndexReport(
            files_seen=len(files),
            documents_indexed=totals.documents_indexed,
            documents_skipped=totals.documents_skipped,
            chunks_written=totals.chunks_written,
            documents_pruned=pruned,
            vectors_written=totals.vectors_written,
            vectors_deleted=vectors_deleted,
        )

    async def _verify_identity(self) -> None:
        """Verify the collection manifest before any run does work.

        On a **BM25-only** indexer this refuses a collection that is already
        manifest-bound, which is to say one that has a dense side. Such a run
        cannot maintain that side: every replacement and both prune paths
        delete vectors only when a vector store is present, while
        ``replace_document`` installs a fresh document id regardless. The old
        vectors keep the old id, SQLite stops referencing it, and they are
        orphaned — and because the same write also stores the new processing
        fingerprint, a later dense run hash-skips those documents and never
        re-embeds them, so the orphans are permanent. Dense and hybrid
        searches then fail closed on the first orphan that ranks into a
        candidate window, with an error naming an index inconsistency rather
        than the BM25-only ingest that caused it.

        ADR-0009 is what makes this urgent rather than occasional. When the
        skip key was a content hash, a BM25-only re-ingest of unchanged
        content matched and skipped, so nothing was rewritten and nothing was
        orphaned; only genuinely edited documents were at risk. A fingerprint
        derived differently matches nothing stored by an earlier build, so the
        *first* BM25-only ingest after that change rewrites every document in
        the collection and orphans the entire dense side in one ordinary
        command. Refusing is the ADR-0004 decision 3 ingest boundary applied
        to the case it previously skipped: this method returned immediately
        whenever there was no embedder, which is exactly the configuration
        that cannot keep the two stores in step.

        The refusal is narrow by construction. A collection with no manifest
        was never dense-ingested, so a BM25-only run over it is ordinary and
        proceeds — including the documented BM25-first-then-dense flow, where
        the manifest does not exist until the first dense write.

        On a dense-enabled indexer this is the
        first thing every run does — before loading, chunking, embedding,
        or deleting — for two reasons: it fails fast rather than after the
        expensive walk-and-embed work, and, decisively, an identity
        mismatch is discovered *before* this run has deleted anybody's
        vectors. Both prune paths and every replacement delete vectors, so
        a misconfigured process must be stopped here, not after it has
        already destroyed part of a healthy collection's dense side on the
        way to its error.

        The same reasoning covers the dense-side integrity check that
        follows it: a collection that kept its SQLite file but lost its
        vectors must be refused *before* this run hash-skips every document
        and writes nothing, not after. Identity is checked first — a
        mismatched embedder is a misconfiguration, and reporting a missing
        dense side to a process that was never entitled to touch this
        collection would name the wrong problem.

        Raises:
            ConfigurationError: This indexer has no dense pair but the
                collection is manifest-bound. Names the remedy, matching
                ADR-0008's symmetric refusal on the read side.
            IndexIdentityError: The collection is bound to a different
                embedding identity (never a re-embed, never a fallback).
            StorageError: The collection is manifest-bound and holds
                documents, but its vector store is empty — see
                :func:`~groundkit.index.dense.verify_dense_side_present`.
        """
        if self._embedder is None:
            if await self._store.get_manifest() is not None:
                raise ConfigurationError(
                    "This collection has a dense side (it is bound to an embedding "
                    "identity), but this Indexer was built without an embedder and "
                    "vector store. Writing to it would strand every rewritten "
                    "document's vectors under an id SQLite no longer references, and "
                    "the processing fingerprint stored by the same write would stop a "
                    "later dense run from ever re-embedding them. Supply the same "
                    "embedder and vector store the collection was built with, or "
                    "delete the collection and re-ingest it from scratch."
                )
            return
        manifest = await self._store.verify_manifest(identity_of(self._embedder))
        if self._vector_store is not None:
            await verify_dense_side_present(
                self._store, self._vector_store, self._embedder.dimensions, manifest=manifest
            )

    async def _ensure_manifest(self, embedder: EmbeddingProtocol) -> None:
        """Bind the collection to this embedder's identity on the first real write.

        ADR-0004 writes the manifest on the collection's *first dense
        write*. Binding on intent instead — at construction or at run start
        — would let an ingest that turns out to be a complete no-op (every
        document hash-skipped) bind the collection to an identity that
        never produced a single vector. So this is called immediately
        before every ``vector_store.add``, and flag-guarded so it costs one
        store call per indexer instance rather than one per document: the
        identity is fixed for the instance's lifetime and the manifest is
        immutable once written, so after one successful bind there is
        nothing left to write — including on later runs of the same
        instance, whose run-start :meth:`_verify_identity` already proved
        the stored manifest matches. The flag is set only after the write
        succeeds, so a failed bind is retried on the next dense write. Two
        documents racing to be the run's first write may both reach the
        store call, which is safe without a lock: ``write_manifest`` is a
        no-op for a matching triple, so the duplicate is absorbed.
        """
        if self._manifest_bound:
            return
        await self._store.write_manifest(identity_of(embedder))
        self._manifest_bound = True

    async def _persist_document(
        self, doc: Document, doc_hash: str, chunks: list[Chunk]
    ) -> tuple[int, int]:
        """Write one changed document to every store — dense first, SQLite last.

        The class ordering invariant applied to the replace path.
        ``replace_document`` — the SQLite commit that installs the new
        ``content_hash`` — must come last: committed first, a subsequent
        dense failure would leave the new hash with no vectors, and every
        later run would hash-skip the document (a permanent, silent dense
        gap). The dense-first residue — vectors for a commit that never
        landed — is loud instead: ``Retriever.search`` raises
        ``RetrievalError`` on a dense hit it cannot join to a stored
        document, and the un-advanced hash means the next run redoes the
        whole document.

        Within the dense half the order is also load-bearing:

        - The old document id is read *before* ``replace_document`` runs,
          because ``replace_document`` destroys the row
          ``get_document_id`` reads it from.
        - The new vectors are added *before* the old ones are deleted.
          Deleting first opens a window in which the document has no
          vectors at all: a crash there, followed by a content reversion
          (``git checkout``), leaves SQLite's ``content_hash`` matching
          the restored bytes, so every later run hash-skips the document
          and it stays silently absent from dense results forever. The
          add-first residue is the benign one — both versions' vectors
          present, the un-advanced hash guaranteeing the next run redoes
          the document and deletes the stale set.
        - The manifest is bound after embedding succeeds and before the
          first ``add`` (see :meth:`_ensure_manifest`).

        ``doc.source_class``/``doc.extractor`` are passed through to
        ``replace_document`` unchanged (ADR-0016): before this, the store
        silently dropped both on every write and every later read reported
        the ``("text", None)`` default regardless of what was actually
        ingested — a downgrade, not an absence, since the value existed on
        ``doc`` the whole time and was simply never carried past this call.

        Replace-path reconciliation: unlike the prune paths, there is no
        chunk-delete count to reconcile the dense delete against —
        ``replace_document`` returns ``None``, and the previous version's
        chunk count is not obtainable without inventing an extra store
        query, which ADR-0004 decision 6 does not justify. The
        deleted-vector count is therefore surfaced in the report totals,
        and per-document reconciliation happens only on the prune paths,
        where ``delete_document`` does return the chunk count.

        Returns:
            ``(vectors_written, vectors_deleted)`` — both ``0`` on the
            BM25-only path.
        """
        vectors_written = vectors_deleted = 0
        embedder = self._embedder
        vector_store = self._vector_store
        dense = embedder is not None and vector_store is not None
        # The prior id is what the dense path deletes vectors under and what
        # snapshot cleanup unlinks (ADR-0023 decision 2), so it is resolved
        # once and shared. Fetching it on the BM25-only path is new, and
        # costs one extra query per document only for a collection that
        # actually stores snapshots.
        old_id: str | None = None
        if dense or self._snapshot_dir is not None:
            old_id = await self._store.get_document_id(doc.source)
        if embedder is not None and vector_store is not None:
            embeddings = await embedder.embed([chunk.content for chunk in chunks])
            await self._ensure_manifest(embedder)
            if old_id is not None and old_id == doc.document_id:
                # Ids collide, so rows added under the new id are
                # indistinguishable from the old ones and the delete cannot
                # come second — it would take the new vectors with it. Not
                # reachable while Document.document_id defaults to a fresh
                # uuid4 per load (contracts.py), but a content-derived id
                # would make it the normal path, and the failure it guards
                # against is silent data loss rather than an error.
                vectors_deleted = await vector_store.delete(old_id)
                await vector_store.add(chunks, embeddings)
            else:
                await vector_store.add(chunks, embeddings)
                if old_id is not None:
                    vectors_deleted = await vector_store.delete(old_id)
            vectors_written = len(embeddings)
        await self._store.replace_document(
            source=doc.source,
            document_id=doc.document_id,
            content_hash=doc_hash,
            chunks=chunks,
            source_class=doc.source_class,
            extractor=doc.extractor,
        )
        # After the replace commits, never before: the prior snapshot stops
        # being referenced only once the new row is durable, so a failed
        # replace can never strand a row pointing at a file this removed
        # (ADR-0023 decision 2).
        if old_id is not None and old_id != doc.document_id:
            await self._remove_snapshot(old_id)
        return vectors_written, vectors_deleted

    async def _persist_batch(self, items: list[_PreparedDocument]) -> tuple[int, int]:
        """Write a micro-batch of changed documents — dense first, SQLite last.

        Preserves the exact same durability and ordering invariants as
        :meth:`_persist_document` across the entire micro-batch:

        - On dense-enabled runs, all chunks in the batch are concatenated into
          one :meth:`embedder.embed` call, the returned vectors are sliced back
          to each document, the collection manifest is bound via
          :meth:`_ensure_manifest` after embedding succeeds and before the first
          vector-store mutation, any same-ID colliding prior vectors are deleted
          before :meth:`vector_store.add`, all new vectors are appended in one
          :meth:`vector_store.add` call, and non-colliding replaced prior
          vectors are deleted before SQLite commits.
        - SQLite writes all documents and chunks in one transaction via
          :class:`~groundkit.index.protocols.BatchMetadataStoreProtocol` when
          supported, falling back to :meth:`replace_document` per document for
          custom stores or minimal test doubles.
        - Best-effort :meth:`_remove_snapshot` cleanup for replaced document
          IDs runs only after the SQLite commit succeeds.

        Returns:
            ``(vectors_written, vectors_deleted)`` for the micro-batch.
        """
        if not items:
            return 0, 0

        vectors_written = vectors_deleted = 0
        embedder = self._embedder
        vector_store = self._vector_store
        dense = embedder is not None and vector_store is not None

        old_ids: list[str | None] = [None] * len(items)
        if dense or self._snapshot_dir is not None:
            stored_ids: dict[str, str] | None = (
                await self._store.get_document_ids(item.doc.source for item in items)
                if isinstance(self._store, BatchMetadataStoreProtocol)
                else None
            )
            seen_source_doc_id: dict[str, str] = {}
            for i, item in enumerate(items):
                if item.doc.source in seen_source_doc_id:
                    old_ids[i] = seen_source_doc_id[item.doc.source]
                elif stored_ids is not None:
                    old_ids[i] = stored_ids.get(item.doc.source)
                else:
                    old_ids[i] = await self._store.get_document_id(item.doc.source)
                seen_source_doc_id[item.doc.source] = item.doc.document_id

        new_ids = {item.doc.document_id for item in items}

        if embedder is not None and vector_store is not None:
            all_chunks: list[Chunk] = []
            doc_slices: list[tuple[int, int]] = []
            for item in items:
                slice_start = len(all_chunks)
                all_chunks.extend(item.chunks)
                doc_slices.append((slice_start, len(all_chunks)))

            colliding_ids = [
                old_id for old_id in old_ids if old_id is not None and old_id in new_ids
            ]
            replaced_ids = [
                old_id for old_id in old_ids if old_id is not None and old_id not in new_ids
            ]

            if all_chunks:
                all_embeddings = await embedder.embed([chunk.content for chunk in all_chunks])
                if len(all_embeddings) != len(all_chunks):
                    raise StorageError(
                        f"chunks ({len(all_chunks)}) and embeddings ({len(all_embeddings)}) "
                        "must have the same length"
                    )
                await self._ensure_manifest(embedder)
                if colliding_ids:
                    vectors_deleted += await _delete_vectors(vector_store, colliding_ids)
                # Slice returned vectors back to each document to verify per-document
                # alignment while keeping one batched vector_store.add call.
                ordered_chunks: list[Chunk] = []
                ordered_embeddings: list[list[float]] = []
                for item, (slice_start, slice_end) in zip(items, doc_slices, strict=True):
                    doc_embeddings = all_embeddings[slice_start:slice_end]
                    ordered_chunks.extend(item.chunks)
                    ordered_embeddings.extend(doc_embeddings)
                await vector_store.add(ordered_chunks, ordered_embeddings)
                vectors_written = len(ordered_embeddings)
                if replaced_ids:
                    vectors_deleted += await _delete_vectors(vector_store, replaced_ids)
            elif colliding_ids or replaced_ids:
                vectors_deleted += await _delete_vectors(
                    vector_store, [*colliding_ids, *replaced_ids]
                )

        replacements = [
            DocumentReplacement(
                source=item.doc.source,
                document_id=item.doc.document_id,
                content_hash=item.doc_hash,
                chunks=item.chunks,
                source_class=item.doc.source_class,
                extractor=item.doc.extractor,
            )
            for item in items
        ]
        if isinstance(self._store, BatchMetadataStoreProtocol):
            await self._store.replace_documents(replacements)
        else:
            for rep in replacements:
                await self._store.replace_document(
                    source=rep.source,
                    document_id=rep.document_id,
                    content_hash=rep.content_hash,
                    chunks=rep.chunks,
                    source_class=rep.source_class,
                    extractor=rep.extractor,
                )

        for old_id in old_ids:
            if old_id is not None and old_id not in new_ids:
                await self._remove_snapshot(old_id)
        return vectors_written, vectors_deleted

    async def _remove_snapshot(self, document_id: str) -> bool:
        """Unlink one document's snapshot, if this collection stores any.

        ADR-0023 decision 1: a snapshot exists if and only if a ``documents``
        row references it, so every caller of this is a point where a
        document stopped referencing one — skipped as unchanged, replaced,
        deleted or pruned.

        **Best-effort and never fatal** (ADR-0023 decision 3). Every call
        site runs *after* the durable state is already correct, so a failed
        unlink leaves disk litter that the next ingest of the same source
        retries, never an index that disagrees with itself. Raising here
        would fail an otherwise-complete ingest over cleanup of a file that
        no longer matters.

        **Containment-checked** (ADR-0023 decision 4). ``document_id`` is a
        plain string field with no character class, so it is
        attacker-influenced in principle, and unlinking is strictly more
        dangerous than reading. Two guards apply, in order:
        :func:`~groundkit.snapshots.snapshot_path_for` refuses a
        ``document_id`` that is not a single path component, and
        ``is_within_base`` then refuses a path that escapes the root.
        ``is_within_base`` rather than ``ensure_within_base``, and the shape
        refusal caught rather than propagated, so either rejection is logged
        rather than raised -- matching this method's non-fatal contract.

        Returns:
            ``True`` when a snapshot file existed and was unlinked; ``False``
            otherwise.
        """
        snapshot_dir = self._snapshot_dir
        if snapshot_dir is None:
            return False
        try:
            path = snapshots.snapshot_path_for(snapshot_dir, document_id)
        except ValueError as exc:
            logger.warning("Refusing to remove a snapshot for document %s: %s", document_id, exc)
            return False
        if not is_within_base(path, snapshot_dir):
            logger.warning(
                "Refusing to remove a snapshot path outside %s for document %s",
                snapshot_dir,
                document_id,
            )
            return False

        def _unlink_if_exists() -> bool:
            try:
                path.unlink()
            except FileNotFoundError:
                return False
            return True

        try:
            return await asyncio.to_thread(_unlink_if_exists)
        except OSError as exc:
            # Litter, not corruption -- see the contract above.
            logger.warning("Could not remove snapshot for document %s: %s", document_id, exc)
            return False

    async def _delete_document_everywhere(self, document_id: str) -> tuple[int, int, int]:
        """Delete one document's vectors, then its SQLite row, reconciling counts.

        The class ordering invariant applied to deletion, where it earns
        its keep a second way: the prune sweep builds its candidate list
        from SQLite (``get_document_sources``), so deleting the SQLite row
        first and then failing the dense delete would remove the document
        from the very list that could ever retry the cleanup — stranding
        its vectors as permanent orphans that turn every dense hit on them
        into a ``RetrievalError``. Dense-first instead leaves the SQLite
        row (and with it the document's prune candidacy) intact on failure,
        so the next run simply retries the deletion to completion.

        Reconciliation (ADR-0004 decision 6: deletion is verified by
        count, not assumed) is a logged warning naming both counts —
        deliberately not a raised error: a collection first ingested
        BM25-only and later worked on with the dense path enabled
        legitimately deletes N chunks and 0 vectors, because its documents
        never had vectors, so strict equality would fail a completely
        healthy upgrade. No reconciliation is attempted on a BM25-only
        indexer: no dense delete happened, so there is no count to verify.

        Returns:
            ``(chunks_deleted, vectors_deleted, snapshots_deleted)``.
        """
        vector_store = self._vector_store
        vectors_deleted = 0
        if vector_store is not None:
            vectors_deleted = await vector_store.delete(document_id)
        chunks_deleted = await self._store.delete_document(document_id)
        if vector_store is not None and vectors_deleted != chunks_deleted:
            logger.warning(
                "Delete count mismatch for document %s: dense store removed %d "
                "vectors, SQLite removed %d chunks. Benign when the document "
                "predates the dense path (it never had vectors); otherwise the "
                "two stores had already drifted.",
                document_id,
                vectors_deleted,
                chunks_deleted,
            )
        # Last, after the SQLite row is gone: the snapshot is this document's
        # only copy of what was fetched, so it is removed once nothing can
        # still cite it. Deleting it earlier would leave a live row pointing
        # at a missing file if the row delete then failed. Without this, the
        # full text of a fetched remote document survived an explicit delete
        # indefinitely (ADR-0023, defect 2).
        snapshot_removed = await self._remove_snapshot(document_id)
        return chunks_deleted, vectors_deleted, 1 if snapshot_removed else 0

    async def _prune_missing(self, root: Path, files: list[Path]) -> tuple[int, int]:
        """Delete stored documents under ``root`` whose source no longer exists on disk.

        Each deletion goes through :meth:`_delete_document_everywhere`, so
        a pruned document's vectors are removed first and reconciled by
        count (ADR-0004 decision 6) — the sweep that forgets a document in
        SQLite must not strand its dense rows.

        URL sources are never candidates: they are not files, so a directory
        walk can neither find nor miss them.

        A source whose file still exists is never pruned, whatever the walk
        filters were: the walk skips hidden directories and files outside the
        loader's extensions, so "not in ``files``" does not mean "gone". Only
        a source the walk did not return *and* that is absent from disk is
        deleted (GK-01).

        Args:
            root: The directory just walked — the prune scope. A stored
                document is only a deletion candidate when its source
                resolves under ``root``.
            files: The files just discovered under ``root``, i.e. the
                current, authoritative set of sources that should exist.

        Returns:
            ``(documents_pruned, vectors_deleted)``: the number of
            documents pruned, and the vectors deleted with them (always
            ``0`` on a BM25-only indexer).
        """

        def _current_sources() -> set[str]:
            return {os.path.realpath(str(path)) for path in files}

        current = await asyncio.to_thread(_current_sources)
        sources = await self._store.get_document_sources()

        missing_ids: list[str] = []
        for document_id, source in sources.items():
            # A URL is never part of a directory walk, so it is never
            # "missing" from one. It must be skipped before is_within_base:
            # realpath resolves a URL string as a relative path under the
            # cwd, so containment passes whenever ``root`` is the cwd or one
            # of its ancestors, and the URL document was deleted as if its
            # file had vanished (see _is_url_source).
            if _is_url_source(source):
                continue
            if source in current or not is_within_base(source, root):
                continue
            if await asyncio.to_thread(os.path.exists, source):
                continue
            missing_ids.append(document_id)

        if not missing_ids:
            return 0, 0

        vector_store = self._vector_store
        vectors_deleted = 0
        if vector_store is not None:
            vectors_deleted = await _delete_vectors(vector_store, missing_ids)

        if isinstance(self._store, BatchMetadataStoreProtocol):
            chunks_deleted = await self._store.delete_documents(missing_ids)
        else:
            chunks_deleted = 0
            for document_id in missing_ids:
                chunks_deleted += await self._store.delete_document(document_id)

        if vector_store is not None and vectors_deleted != chunks_deleted:
            logger.warning(
                "Delete count mismatch while pruning %d missing documents: "
                "dense store removed %d vectors, SQLite removed %d chunks. "
                "Benign when documents predate the dense path (they never had "
                "vectors); otherwise the two stores had already drifted.",
                len(missing_ids),
                vectors_deleted,
                chunks_deleted,
            )

        for document_id in missing_ids:
            await self._remove_snapshot(document_id)

        return len(missing_ids), vectors_deleted

    async def _prepare_source(
        self,
        source: str,
        *,
        prefetched_hashes: dict[str, str] | None = None,
        prefetched_sources: frozenset[str] | None = None,
    ) -> _PreparedSource:
        """Load, hash-compare, prune emptied source, and chunk off the event loop."""
        loader = self._require_loader()
        try:
            documents = await loader.load(source)
        except IngestionError:
            raise
        except Exception as exc:
            # Sanitized like IngestionPipeline's twin site: a URL source may
            # carry a credential the loader never got far enough to refuse.
            raise IngestionError(f"Loader failed for {sanitize_url(source)!r}: {exc}") from exc

        if not documents:
            pruned, vectors_deleted = await self._prune_emptied_source(source)
            return _PreparedSource(documents_pruned=pruned, vectors_deleted=vectors_deleted)

        prepared: list[_PreparedDocument] = []
        skipped = 0
        for doc in documents:
            doc_hash = _processing_fingerprint(doc, self._chunker, self._chunking_config)
            if (
                prefetched_hashes is not None
                and prefetched_sources is not None
                and doc.source in prefetched_sources
            ):
                stored = prefetched_hashes.get(doc.source)
            else:
                stored = await self._store.get_document_hash(doc.source)
            if stored == doc_hash:
                logger.debug("Unchanged, skipping: %s", doc.source)
                await self._remove_snapshot(doc.document_id)
                skipped += 1
                continue

            try:
                chunks = await asyncio.to_thread(
                    self._chunker.chunk, doc, config=self._chunking_config
                )
            except Exception as exc:
                raise IngestionError(
                    f"Chunking failed for document {doc.document_id}: {exc}"
                ) from exc

            prepared.append(_PreparedDocument(doc=doc, doc_hash=doc_hash, chunks=chunks))
        return _PreparedSource(documents=prepared, documents_skipped=skipped)

    async def _process(self, source: str) -> _SourceOutcome:
        """Load, hash-compare, chunk, embed (dense path), and persist one source.

        When the loader returns no documents for ``source`` (empty or
        whitespace-only content), any document previously stored for that
        exact source is deleted via :meth:`_prune_emptied_source` — the
        ``for doc in documents`` loop below would otherwise never execute,
        so the stale document and its chunks would remain in the store
        forever even though the source no longer contains them.

        The fingerprint gate (:func:`_processing_fingerprint`) is also the
        dense path's re-embed gate: an unchanged document ``continue``s
        before chunking, so it is never embedded either. Incremental
        re-embedding is therefore a property of the one existing skip, not a
        second mechanism that could drift from it — which is also why the
        fingerprint has to cover chunking settings. A chunk-boundary change
        that skipped here would have kept the *old* vectors as well, since
        they are written per chunk.

        Returns:
            A :class:`_SourceOutcome` tallying this source's documents,
            chunks, and (dense path only) vectors.
        """
        loader = self._require_loader()
        try:
            documents = await loader.load(source)
        except IngestionError:
            raise
        except Exception as exc:
            # Sanitized like IngestionPipeline's twin site: a URL source may
            # carry a credential the loader never got far enough to refuse.
            raise IngestionError(f"Loader failed for {sanitize_url(source)!r}: {exc}") from exc

        if not documents:
            pruned, vectors_deleted = await self._prune_emptied_source(source)
            return _SourceOutcome(documents_pruned=pruned, vectors_deleted=vectors_deleted)

        indexed = skipped = chunks_written = vectors_written = vectors_deleted = 0
        for doc in documents:
            doc_hash = _processing_fingerprint(doc, self._chunker, self._chunking_config)
            stored = await self._store.get_document_hash(doc.source)
            if stored == doc_hash:
                logger.debug("Unchanged, skipping: %s", doc.source)
                # The loader has already written a snapshot under this
                # document's throwaway id (Document.document_id is a fresh
                # uuid4 per load), while the stored document keeps its own --
                # still byte-correct, since the fingerprint just matched.
                # Without this, every re-ingest of an unchanged URL orphaned
                # a full copy of the fetched text (ADR-0023, defect 1).
                await self._remove_snapshot(doc.document_id)
                skipped += 1
                continue

            try:
                chunks = await asyncio.to_thread(
                    self._chunker.chunk, doc, config=self._chunking_config
                )
            except Exception as exc:
                raise IngestionError(
                    f"Chunking failed for document {doc.document_id}: {exc}"
                ) from exc

            written, deleted = await self._persist_document(doc, doc_hash, chunks)
            indexed += 1
            chunks_written += len(chunks)
            vectors_written += written
            vectors_deleted += deleted
        return _SourceOutcome(
            documents_indexed=indexed,
            documents_skipped=skipped,
            chunks_written=chunks_written,
            vectors_written=vectors_written,
            vectors_deleted=vectors_deleted,
        )

    async def _prune_emptied_source(self, source: str) -> tuple[int, int]:
        """Delete the stored document for ``source`` if one exists.

        Called only when the loader just returned no documents for
        ``source`` (empty or whitespace-only content) — the file still
        exists on disk, so it is not a "missing source" :meth:`_prune_missing`
        would ever catch, but it now has nothing to index. Deletion goes
        through :meth:`_delete_document_everywhere`: vectors first, SQLite
        second, counts reconciled (ADR-0004 decision 6).

        Stored sources are realpath-normalized (:class:`FileLoader` resolves
        every path via
        :func:`~groundkit.utils.path_safety.ensure_within_base` before
        storing it), so ``source`` must be realpath-resolved the same way
        before comparing — done off the event loop, consistent with every
        other blocking filesystem call in this module. A URL ``source`` is
        the one exception: :class:`~groundkit.ingestion.url_loader.UrlLoader`
        stores it verbatim, never realpath-resolved (ADR-0016 decision 4 —
        ``os.path.realpath`` would mangle a URL into an unrelated relative
        path, so realpath-resolving it here first would guarantee the
        comparison below never matches), so a URL ``source`` is compared
        literally instead.

        Args:
            source: The path or URL this run was asked to index, as given by
                the caller (relative or absolute, not yet resolved; verbatim
                for a URL).

        Returns:
            ``(1, vectors_deleted)`` if a stored document was found and
            deleted — ``vectors_deleted`` being the dense rows removed with
            it — or ``(0, 0)`` if ``source`` was never indexed (nothing to
            prune).
        """
        if _is_url_source(source):
            comparable = source
        else:
            comparable = await asyncio.to_thread(os.path.realpath, source)
        document_id = await self._store.get_document_id(comparable)
        if document_id is None:
            return 0, 0
        _, vectors_deleted, _ = await self._delete_document_everywhere(document_id)
        logger.info("Emptied source, pruning stored document: %s", source)
        return 1, vectors_deleted


def delete_collection(index_dir: Path, collection: str) -> CollectionDeleteReport:
    """Remove an entire collection and all of its on-disk artifacts.

    Validates ``collection`` with :func:`~groundkit.index.metadata.validate_collection_name`,
    verifies the collection exists with
    :func:`~groundkit.index.metadata.collection_store_exists` (failing closed
    without creating any files when absent), checks containment of every target
    path inside ``index_dir`` via :func:`~groundkit.utils.path_safety.is_within_base`,
    and removes:

    - ``<collection>.lance`` (when present)
    - ``<collection>.snapshots/`` (when present)
    - SQLite ``-wal``/``-shm`` sidecars and ``<collection>.sqlite3``

    The database file goes last. It is what makes the collection exist, so a
    removal that fails part-way leaves something the caller can delete again,
    rather than vectors and fetched page text that no command can reach.

    Args:
        index_dir: Directory containing persisted collection stores.
        collection: Name of the collection to remove.

    Returns:
        A :class:`CollectionDeleteReport` naming the removed artifacts.

    Raises:
        ConfigurationError: ``collection`` is invalid, does not exist in
            ``index_dir``, differs only in case from an existing collection, or
            any target path resolves outside ``index_dir`` or is a symlink.
        StorageError: An underlying filesystem removal failed.
    """
    validate_collection_name(collection)
    if not collection_store_exists(index_dir, collection):
        raise ConfigurationError(f"collection {collection!r} does not exist in {index_dir}.")

    file_targets = (
        index_dir / f"{collection}.sqlite3-wal",
        index_dir / f"{collection}.sqlite3-shm",
        index_dir / f"{collection}.sqlite3",
    )
    dir_targets = (
        index_dir / f"{collection}.lance",
        snapshots.snapshot_dir_for(index_dir, collection),
    )

    for target in (*file_targets, *dir_targets):
        if target.is_symlink():
            raise ConfigurationError(
                f"Refusing to remove symlinked collection artifact in {index_dir}: {target.name}"
            )
        if not is_within_base(target, index_dir):
            raise ConfigurationError(
                f"Refusing to remove path outside index directory {index_dir}: {target}"
            )
    for dir_target in dir_targets:
        if dir_target.exists() and not dir_target.is_dir():
            raise StorageError(
                f"expected directory for collection artifact {dir_target.name} in {index_dir}"
            )

    removed: list[str] = []
    try:
        for dir_target in dir_targets:
            if dir_target.is_dir():
                shutil.rmtree(dir_target)
                removed.append(dir_target.name)
        for file_target in file_targets:
            if file_target.exists():
                file_target.unlink()
                removed.append(file_target.name)
    except OSError as exc:
        raise StorageError(
            f"failed to delete collection {collection!r} in {index_dir}: {exc.strerror or exc}"
        ) from exc

    return CollectionDeleteReport(collection=collection, removed_artifacts=tuple(removed))


def _wave_source_candidates(paths: list[Path]) -> list[str]:
    """Return deduplicated realpath and raw source strings for a wave of files."""
    raw = [str(path) for path in paths]
    resolved = [os.path.realpath(s) for s in raw]
    return list(dict.fromkeys((*resolved, *raw)))


def _partition_by_chunk_budget(
    docs: list[_PreparedDocument], max_batch_chunks: int
) -> list[list[_PreparedDocument]]:
    """Split ``docs`` into contiguous sub-batches bounded by ``max_batch_chunks``.

    A single document whose chunk count exceeds ``max_batch_chunks`` is placed
    in its own single-document batch rather than dropped or split across
    transactions.
    """
    batches: list[list[_PreparedDocument]] = []
    current: list[_PreparedDocument] = []
    current_chunks = 0
    for doc in docs:
        doc_chunks = len(doc.chunks)
        if current and current_chunks + doc_chunks > max_batch_chunks:
            batches.append(current)
            current = []
            current_chunks = 0
        current.append(doc)
        current_chunks += doc_chunks
    if current:
        batches.append(current)
    return batches


async def _delete_vectors(vector_store: VectorStoreProtocol, document_ids: list[str]) -> int:
    """Delete vectors for ``document_ids``, using batch delete when supported."""
    if not document_ids:
        return 0
    unique_ids = list(dict.fromkeys(document_ids))
    if isinstance(vector_store, BatchVectorStoreProtocol):
        return await vector_store.delete_many(unique_ids)
    total = 0
    for doc_id in unique_ids:
        total += await vector_store.delete(doc_id)
    return total


def _aggregate(outcomes: list[_SourceOutcome]) -> _SourceOutcome:
    """Sum per-source outcomes into a new combined outcome (inputs untouched)."""
    return _SourceOutcome(
        documents_indexed=sum(o.documents_indexed for o in outcomes),
        documents_skipped=sum(o.documents_skipped for o in outcomes),
        chunks_written=sum(o.chunks_written for o in outcomes),
        documents_pruned=sum(o.documents_pruned for o in outcomes),
        vectors_written=sum(o.vectors_written for o in outcomes),
        vectors_deleted=sum(o.vectors_deleted for o in outcomes),
    )


def _custom_metadata(document: Document) -> dict[str, Any]:
    """The document's metadata without what a local loader derives from its path."""
    path = Path(document.source)
    derived = {"file_name": path.name, "file_extension": path.suffix}
    return {
        key: value
        for key, value in document.metadata.items()
        if key not in derived or derived[key] != value
    }


def _processing_fingerprint(
    document: Document, chunker: ChunkerProtocol, chunking_config: ChunkingConfig | None
) -> str:
    """SHA-256 over every input that decides a document's stored rows.

    The incremental re-index skip key, and deliberately *not* a hash of the
    content alone. Content-only, the skip answered "have these bytes
    changed?" when the question it is actually asked is "would re-processing
    this source produce different rows?" — so re-ingesting with a different
    ``ChunkingConfig`` (or a different chunker) hash-matched, skipped, and
    left the collection holding chunks built to the *previous* configuration
    with nothing anywhere recording that. Silent, permanent, and invisible
    to every later run: exactly the shape SPEC.md §2's fail-closed rule
    exists to keep out. It is also the dense path's re-embed gate, so those
    stale chunks kept their stale vectors too.

    The inputs, all of them things the indexer can actually see:

    - the document content;
    - the chunking configuration, normalized through ``ChunkingConfig()``
      so a caller passing ``None`` and a caller passing the defaults
      explicitly agree — ``RecursiveChunker`` resolves ``None`` to exactly
      that, and a fingerprint that disagreed would re-index a corpus for a
      no-op change;
    - the chunker's type name, because swapping the chunker changes the
      output as surely as changing its settings does. Type name rather than
      anything richer: ``ChunkerProtocol`` exposes no identity, and a name
      is the strongest signal available without widening that seam;
    - the extractor identity, for ``extracted`` documents. An upgrade can
      leave the text identical, and a skip would then keep the old identity
      stored, which ``resolve_citation`` refuses (ADR-0016 decision 2).
      Documents with no extractor add nothing, so their digests are the same
      as before this input existed and they are not re-embedded;
    - the custom metadata, as canonical JSON, so a changed tag (``--meta``,
      ``extra_metadata``, ``file_metadata``) or frontmatter field reaches the
      stored chunks. The file name and extension a local loader fills in are
      left out, because the source already decides them. A local file with no
      custom metadata keeps the digest it had before this input existed, so it
      is not re-embedded.

    The consequence on an existing collection is one full re-index the
    first time this runs — the stored hashes were computed the old way, so
    nothing matches. That is correct rather than merely tolerable: those
    chunks were produced under a configuration this store never recorded,
    and re-deriving them is seconds of work (ADR-0004 decision 5's
    reasoning, applied to chunks rather than vectors).

    Args:
        document: The freshly loaded document.
        chunker: The chunker that will split it.
        chunking_config: The configuration it will be split under, or
            ``None`` to accept the chunker's defaults.

    Returns:
        Hex-encoded SHA-256 digest over them, domain-separated by NULs
        so no concatenation of one field can impersonate another.
    """
    config = chunking_config if chunking_config is not None else ChunkingConfig()
    parts = [
        document.content.encode(),
        type(chunker).__qualname__.encode(),
        config.model_dump_json().encode(),
    ]
    if document.extractor is not None:
        parts.append(document.extractor.encode())
    custom_metadata = _custom_metadata(document)
    if custom_metadata:
        canonical_metadata = json.dumps(
            custom_metadata,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
        parts.append(canonical_metadata.encode())
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(part)
        hasher.update(b"\0")
    return hasher.hexdigest()
