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
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field

from groundkit import snapshots
from groundkit.config import ChunkingConfig, EmbeddingConfig
from groundkit.errors import ConfigurationError, IngestionError, StorageError
from groundkit.identity import identity_of, validate_dense_pair
from groundkit.index.dense import verify_dense_side_present
from groundkit.index.protocols import (
    BatchMetadataStoreProtocol,
    BatchVectorStoreProtocol,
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

_T = TypeVar("_T")

#: Default maximum wait in Stage 2 before flushing a partial batch so a slow
#: file in Stage 1 cannot stall embedding of already-prepared documents.
DEFAULT_BATCH_FLUSH_INTERVAL_SECONDS: float = 0.05

#: Bounded capacity of the Stage 2 -> Stage 3 channel so slow disk writes apply
#: backpressure upstream without letting embedded batches accumulate unboundedly.
DEFAULT_EMBED_QUEUE_SIZE: int = 2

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
    """A changed document prepared by Stage 1 for Stage 2 batching."""

    doc: Document
    doc_hash: str
    chunks: list[Chunk]


@dataclass(frozen=True)
class _EmbeddedBatch:
    """A flushed batch of prepared documents and their embeddings for Stage 3."""

    items: list[_PreparedDocument]
    chunks: list[Chunk]
    embeddings: list[list[float]]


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
        loader: LoaderProtocol,
        chunker: ChunkerProtocol | None = None,
        chunking_config: ChunkingConfig | None = None,
        *,
        embedder: EmbeddingProtocol | None = None,
        vector_store: VectorStoreProtocol | None = None,
        collection: str | None = None,
        snapshot_dir: Path | None = None,
        batch_chunk_target: int | None = None,
        batch_flush_interval_seconds: float = DEFAULT_BATCH_FLUSH_INTERVAL_SECONDS,
        max_batch_documents: int | None = None,
        max_batch_chunks: int | None = None,
    ) -> None:
        if max_batch_documents is not None and max_batch_documents < 1:
            raise ValueError(f"max_batch_documents must be >= 1, got {max_batch_documents}")
        if max_batch_chunks is not None and max_batch_chunks < 1:
            raise ValueError(f"max_batch_chunks must be >= 1, got {max_batch_chunks}")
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
        if batch_flush_interval_seconds <= 0:
            raise ValueError(
                f"batch_flush_interval_seconds must be > 0, got {batch_flush_interval_seconds}"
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
        self._batch_chunk_target = _resolve_batch_chunk_target(
            embedder,
            batch_chunk_target,
            max_batch_documents=max_batch_documents,
            max_batch_chunks=max_batch_chunks,
        )
        self._batch_flush_interval_seconds = batch_flush_interval_seconds
        self._max_batch_documents = max_batch_documents
        self._max_batch_chunks = max_batch_chunks
        # True once this instance has successfully bound the collection
        # manifest; see _ensure_manifest for why binding waits for the
        # first real dense write instead of happening here or at run start.
        self._manifest_bound: bool = False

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
        await self._verify_identity()

        root = Path(source_dir)
        exists, is_dir = await asyncio.to_thread(lambda: (root.exists(), root.is_dir()))
        if not exists or not is_dir:
            raise IngestionError(f"Directory not found: {source_dir!r}")

        extensions = tuple(ext.lower() for ext in self._loader.supported_extensions)
        try:
            files = await asyncio.to_thread(discover_files, root, extensions)
        except OSError as exc:
            raise IngestionError(f"Failed to walk directory {source_dir!r}: {exc}") from exc

        if files:
            totals = await self._run_staged_pipeline(files, max_concurrent)
        else:
            totals = _SourceOutcome()

        # Runs after every stage has completed, so it can never see
        # (and re-count) a document already deleted above.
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

    async def _run_staged_pipeline(self, files: list[Path], max_concurrent: int) -> _SourceOutcome:
        """Run the three-stage producer-consumer directory ingestion pipeline.

        Stage 1 (bounded pool of ``max_concurrent`` workers) loads files, checks
        fingerprints, cleans up unchanged snapshots, prunes emptied sources,
        chunks changed documents in worker threads via ``asyncio.to_thread``,
        and enqueues prepared documents into ``prepared_queue``.

        Stage 2 drains ``prepared_queue`` into batches flushed by chunk count
        threshold, flush interval, duplicate source, or Stage 1 completion,
        embeds each flushed batch once on dense-enabled runs, and enqueues the
        embedded batch into ``embed_queue``.

        Stage 3 persists each embedded batch under the dense-first, SQLite-last
        ordering invariant without being cancelled between ``vector_store.add``
        and the SQLite commit.
        """
        target_chunks = self._batch_chunk_target
        max_batch_docs = self._max_batch_documents
        max_batch_chunks = self._max_batch_chunks
        flush_interval = self._batch_flush_interval_seconds
        prepared_queue: asyncio.Queue[_PreparedDocument | None] = asyncio.Queue(
            maxsize=max(max_concurrent * 2, target_chunks, max_batch_docs or 0)
        )
        embed_queue: asyncio.Queue[_EmbeddedBatch | None] = asyncio.Queue(
            maxsize=DEFAULT_EMBED_QUEUE_SIZE
        )

        stop_accepting = asyncio.Event()
        downstream_failed = asyncio.Event()
        stage3_failed = asyncio.Event()
        cancel_stage3 = asyncio.Event()

        stage1_errors: list[tuple[int, BaseException]] = []
        stage2_error: BaseException | None = None
        stage3_error: BaseException | None = None

        skipped = 0
        pruned = 0
        stage1_vectors_deleted = 0
        indexed = 0
        chunks_written = 0
        vectors_written = 0
        stage3_vectors_deleted = 0

        next_index = 0

        async def _stage1_worker() -> None:
            nonlocal next_index, skipped, pruned, stage1_vectors_deleted
            while not stop_accepting.is_set():
                if next_index >= len(files):
                    return
                file_idx = next_index
                next_index += 1
                path = files[file_idx]
                try:
                    w_skipped, w_pruned, w_vdel = await self._prepare_source(
                        str(path), prepared_queue, downstream_failed
                    )
                    skipped += w_skipped
                    pruned += w_pruned
                    stage1_vectors_deleted += w_vdel
                except Exception as exc:
                    # Record the failure with its path-sorted index and keep
                    # processing remaining files so one unreadable file never
                    # prevents later files from being indexed; the earliest
                    # failure is still raised deterministically after completion.
                    stage1_errors.append((file_idx, exc))

        async def _stage1_prepare() -> None:
            worker_count = min(max_concurrent, len(files))
            workers = [asyncio.create_task(_stage1_worker()) for _ in range(worker_count)]
            try:
                await asyncio.gather(*workers)
            except asyncio.CancelledError:
                for worker in workers:
                    if not worker.done():
                        worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise
            finally:
                await _put_or_abort(prepared_queue, None, downstream_failed)

        async def _stage2_batch_and_embed() -> None:
            nonlocal stage2_error
            embedder = self._embedder
            vector_store = self._vector_store
            dense = embedder is not None and vector_store is not None

            pending: list[_PreparedDocument] = []
            pending_sources: set[str] = set()
            pending_chunks = 0

            def _batch_is_full() -> bool:
                if pending_chunks >= target_chunks:
                    return True
                return max_batch_docs is not None and len(pending) >= max_batch_docs

            def _needs_flush_before(item: _PreparedDocument) -> bool:
                if not pending:
                    return False
                if item.doc.source in pending_sources:
                    return True
                return (
                    max_batch_chunks is not None
                    and pending_chunks + len(item.chunks) > max_batch_chunks
                )

            async def _flush() -> bool:
                nonlocal pending, pending_sources, pending_chunks
                if not pending:
                    return True
                items = pending
                pending = []
                pending_sources = set()
                pending_chunks = 0

                batch_chunks = [chunk for item in items for chunk in item.chunks]
                batch_embeddings: list[list[float]] = []
                if dense and embedder is not None and batch_chunks:
                    batch_embeddings = await embedder.embed(
                        [chunk.content for chunk in batch_chunks]
                    )
                    if len(batch_embeddings) != len(batch_chunks):
                        raise StorageError(
                            f"chunks ({len(batch_chunks)}) and embeddings "
                            f"({len(batch_embeddings)}) must have the same length"
                        )
                embedded = _EmbeddedBatch(
                    items=items,
                    chunks=batch_chunks,
                    embeddings=batch_embeddings,
                )
                return await _put_or_abort(embed_queue, embedded, stage3_failed)

            try:
                while not stage3_failed.is_set():
                    timeout: float | None = flush_interval if pending else None

                    aborted, timed_out, item = await _get_or_abort(
                        prepared_queue, stage3_failed, timeout
                    )
                    if aborted:
                        break
                    if timed_out:
                        if not await _flush():
                            break
                        continue
                    if item is None:
                        await _flush()
                        break

                    if _needs_flush_before(item) and not await _flush():
                        break
                    pending.append(item)
                    pending_sources.add(item.doc.source)
                    pending_chunks += len(item.chunks)

                    saw_sentinel = False
                    while not _batch_is_full() and not stage3_failed.is_set():
                        try:
                            next_item = prepared_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if next_item is None:
                            saw_sentinel = True
                            break
                        if _needs_flush_before(next_item) and not await _flush():
                            saw_sentinel = True
                            break
                        pending.append(next_item)
                        pending_sources.add(next_item.doc.source)
                        pending_chunks += len(next_item.chunks)

                    if stage3_failed.is_set():
                        break
                    if _batch_is_full() or saw_sentinel:
                        if not await _flush():
                            break
                        if saw_sentinel:
                            break
            except Exception as exc:
                stage2_error = exc
                stop_accepting.set()
                downstream_failed.set()
            finally:
                await _put_or_abort(embed_queue, None, stage3_failed)

        async def _stage3_persist() -> None:
            nonlocal stage3_error, indexed, chunks_written, vectors_written, stage3_vectors_deleted
            try:
                while not cancel_stage3.is_set():
                    aborted, _, batch = await _get_or_abort(
                        embed_queue, cancel_stage3, timeout=None
                    )
                    if aborted or batch is None:
                        break
                    b_indexed, b_chunks, b_vw, b_vd = await self._persist_batch(batch)
                    indexed += b_indexed
                    chunks_written += b_chunks
                    vectors_written += b_vw
                    stage3_vectors_deleted += b_vd
            except Exception as exc:
                stage3_error = exc
                stop_accepting.set()
                downstream_failed.set()
                stage3_failed.set()

        stage1_task = asyncio.create_task(_stage1_prepare())
        stage2_task = asyncio.create_task(_stage2_batch_and_embed())
        stage3_task = asyncio.create_task(_stage3_persist())
        try:
            # Shield stage3_task from gather's automatic child cancellation so
            # an outer cancellation never lands between vector_store.add and
            # the SQLite commit; cancel_stage3 stops Stage 3 cleanly between
            # batches instead.
            await asyncio.gather(stage1_task, stage2_task, asyncio.shield(stage3_task))
        except asyncio.CancelledError:
            stop_accepting.set()
            downstream_failed.set()
            cancel_stage3.set()
            stage1_task.cancel()
            stage2_task.cancel()
            await asyncio.gather(stage1_task, stage2_task, return_exceptions=True)
            # Never cancel Stage 3 mid-write: allow any in-flight
            # vector_store.add -> SQLite commit to finish cleanly.
            await asyncio.shield(stage3_task)
            raise

        if stage1_errors:
            stage1_errors.sort(key=lambda pair: pair[0])
            raise stage1_errors[0][1]
        if stage2_error is not None:
            raise stage2_error
        if stage3_error is not None:
            raise stage3_error

        return _SourceOutcome(
            documents_indexed=indexed,
            documents_skipped=skipped,
            chunks_written=chunks_written,
            documents_pruned=pruned,
            vectors_written=vectors_written,
            vectors_deleted=stage1_vectors_deleted + stage3_vectors_deleted,
        )

    async def _prepare_source(
        self,
        source: str,
        prepared_queue: asyncio.Queue[_PreparedDocument | None],
        downstream_failed: asyncio.Event,
    ) -> tuple[int, int, int]:
        """Stage 1 work for one source: load, fingerprint-skip/prune, chunk, enqueue.

        Returns:
            ``(documents_skipped, documents_pruned, vectors_deleted)``.
        """
        try:
            documents = await self._loader.load(source)
        except IngestionError:
            raise
        except Exception as exc:
            raise IngestionError(f"Loader failed for {sanitize_url(source)!r}: {exc}") from exc

        if not documents:
            pruned, vectors_deleted = await self._prune_emptied_source(source)
            return 0, pruned, vectors_deleted

        skipped = 0
        for doc in documents:
            if downstream_failed.is_set():
                return skipped, 0, 0
            doc_hash = _processing_fingerprint(doc, self._chunker, self._chunking_config)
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

            prepared = _PreparedDocument(doc=doc, doc_hash=doc_hash, chunks=chunks)
            if not await _put_or_abort(prepared_queue, prepared, downstream_failed):
                return skipped, 0, 0

        return skipped, 0, 0

    async def _persist_batch(self, batch: _EmbeddedBatch) -> tuple[int, int, int, int]:
        """Stage 3 persistence for one embedded batch — dense first, SQLite last.

        Preserves every ordering invariant of :meth:`_persist_document`:
        - Colliding prior IDs (``old_id == doc.document_id``) are deleted
          before ``vector_store.add`` so new vectors are never deleted.
        - Non-colliding superseded prior IDs are deleted *after*
          ``vector_store.add`` so a failure never leaves a document vectorless.
        - All documents in the batch commit to SQLite after dense mutations
          succeed, in one transaction when ``self._store`` implements
          :class:`BatchMetadataStoreProtocol` (falling back to
          :meth:`MetadataStoreProtocol.replace_document` otherwise).
        - Replaced snapshots are removed only after SQLite commits.

        Returns:
            ``(documents_indexed, chunks_written, vectors_written, vectors_deleted)``.
        """
        embedder = self._embedder
        vector_store = self._vector_store
        dense = embedder is not None and vector_store is not None
        vectors_written = 0
        vectors_deleted = 0

        old_ids: list[str | None]
        if dense or self._snapshot_dir is not None:
            old_ids = [await self._store.get_document_id(item.doc.source) for item in batch.items]
        else:
            old_ids = [None] * len(batch.items)

        if embedder is not None and vector_store is not None:
            await self._ensure_manifest(embedder)
            colliding_old_ids: list[str] = []
            superseded_old_ids: list[str] = []
            for item, old_id in zip(batch.items, old_ids, strict=True):
                if old_id is None:
                    continue
                if old_id == item.doc.document_id:
                    colliding_old_ids.append(old_id)
                else:
                    superseded_old_ids.append(old_id)

            if colliding_old_ids:
                vectors_deleted += await self._delete_vectors_batch(vector_store, colliding_old_ids)
            if batch.chunks:
                await vector_store.add(batch.chunks, batch.embeddings)
                vectors_written = len(batch.embeddings)
            if superseded_old_ids:
                vectors_deleted += await self._delete_vectors_batch(
                    vector_store, superseded_old_ids
                )

        if isinstance(self._store, BatchMetadataStoreProtocol):
            replacements = [
                DocumentReplacement(
                    source=item.doc.source,
                    document_id=item.doc.document_id,
                    content_hash=item.doc_hash,
                    chunks=item.chunks,
                    source_class=item.doc.source_class,
                    extractor=item.doc.extractor,
                )
                for item in batch.items
            ]
            await self._store.replace_documents(replacements)
        else:
            for item in batch.items:
                await self._store.replace_document(
                    source=item.doc.source,
                    document_id=item.doc.document_id,
                    content_hash=item.doc_hash,
                    chunks=item.chunks,
                    source_class=item.doc.source_class,
                    extractor=item.doc.extractor,
                )

        for item, old_id in zip(batch.items, old_ids, strict=True):
            if old_id is not None and old_id != item.doc.document_id:
                await self._remove_snapshot(old_id)

        return len(batch.items), len(batch.chunks), vectors_written, vectors_deleted

    async def _delete_vectors_batch(
        self, vector_store: VectorStoreProtocol, document_ids: list[str]
    ) -> int:
        """Delete vectors for ``document_ids``, using batch delete when supported."""
        if not document_ids:
            return 0
        if isinstance(vector_store, BatchVectorStoreProtocol):
            return await vector_store.delete_many(document_ids)
        total = 0
        for doc_id in document_ids:
            total += await vector_store.delete(doc_id)
        return total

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

    async def _remove_snapshot(self, document_id: str) -> None:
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
        """
        snapshot_dir = self._snapshot_dir
        if snapshot_dir is None:
            return
        try:
            path = snapshots.snapshot_path_for(snapshot_dir, document_id)
        except ValueError as exc:
            logger.warning("Refusing to remove a snapshot for document %s: %s", document_id, exc)
            return
        if not is_within_base(path, snapshot_dir):
            logger.warning(
                "Refusing to remove a snapshot path outside %s for document %s",
                snapshot_dir,
                document_id,
            )
            return
        try:
            await asyncio.to_thread(path.unlink, missing_ok=True)
        except OSError as exc:
            # Litter, not corruption -- see the contract above.
            logger.warning("Could not remove snapshot for document %s: %s", document_id, exc)

    async def _delete_document_everywhere(self, document_id: str) -> tuple[int, int]:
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
            ``(chunks_deleted, vectors_deleted)``.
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
        await self._remove_snapshot(document_id)
        return chunks_deleted, vectors_deleted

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

        pruned = 0
        vectors_deleted = 0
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
            _, vectors = await self._delete_document_everywhere(document_id)
            pruned += 1
            vectors_deleted += vectors
        return pruned, vectors_deleted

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
        try:
            documents = await self._loader.load(source)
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
        sources = await self._store.get_document_sources()
        for document_id, stored_source in sources.items():
            if stored_source == comparable:
                _, vectors_deleted = await self._delete_document_everywhere(document_id)
                logger.info("Emptied source, pruning stored document: %s", source)
                return 1, vectors_deleted
        return 0, 0


def _resolve_batch_chunk_target(
    embedder: EmbeddingProtocol | None,
    override: int | None,
    *,
    max_batch_documents: int | None = None,
    max_batch_chunks: int | None = None,
) -> int:
    """Resolve Stage 2's chunk-count flush threshold.

    Uses ``override`` when explicitly supplied. Otherwise, if the caller
    explicitly configured micro-batch caps (``max_batch_chunks`` or
    ``max_batch_documents``), respects ``max_batch_chunks`` (defaulting to
    :data:`DEFAULT_BATCH_CHUNKS`). Otherwise matches the embedder's configured
    ``batch_size`` when available, falling back to
    :attr:`EmbeddingConfig.batch_size` (32).
    """
    if override is not None:
        if override < 1:
            raise ValueError(f"batch_chunk_target must be >= 1, got {override}")
        return override
    if max_batch_chunks is not None:
        return max_batch_chunks
    if max_batch_documents is not None:
        return DEFAULT_BATCH_CHUNKS
    if embedder is not None:
        config = getattr(embedder, "_config", None)
        batch_size = getattr(config, "batch_size", None)
        if isinstance(batch_size, int) and not isinstance(batch_size, bool) and batch_size > 0:
            return batch_size
    return EmbeddingConfig().batch_size


async def _put_or_abort(queue: asyncio.Queue[_T], item: _T, abort: asyncio.Event) -> bool:
    """Put ``item`` into ``queue`` unless ``abort`` fires first.

    Returns ``True`` if ``item`` was enqueued, ``False`` if aborted before
    space became available.
    """
    if abort.is_set():
        return False
    try:
        queue.put_nowait(item)
        return True
    except asyncio.QueueFull:
        pass
    put_task = asyncio.create_task(queue.put(item))
    abort_task = asyncio.create_task(abort.wait())
    try:
        done, pending = await asyncio.wait(
            {put_task, abort_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if put_task in done and not put_task.cancelled():
            put_task.result()
            return True
        return False
    except BaseException:
        for task in (put_task, abort_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(put_task, abort_task, return_exceptions=True)
        raise


async def _get_or_abort(
    queue: asyncio.Queue[_T], abort: asyncio.Event, timeout: float | None
) -> tuple[bool, bool, _T | None]:
    """Get one item from ``queue``, racing against ``abort`` and ``timeout``.

    Returns:
        ``(aborted, timed_out, item)``.
    """
    if abort.is_set():
        return True, False, None
    try:
        return False, False, queue.get_nowait()
    except asyncio.QueueEmpty:
        pass
    if timeout is not None and timeout <= 0.0:
        return False, True, None

    get_task = asyncio.create_task(queue.get())
    abort_task = asyncio.create_task(abort.wait())
    try:
        done, pending = await asyncio.wait(
            {get_task, abort_task},
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if abort.is_set():
            if get_task in done and not get_task.cancelled():
                get_task.result()
            return True, False, None
        if get_task in done and not get_task.cancelled():
            return False, False, get_task.result()
        return False, True, None
    except BaseException:
        for task in (get_task, abort_task):
            if not task.done():
                task.cancel()
        await asyncio.gather(get_task, abort_task, return_exceptions=True)
        raise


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
      as before this input existed and they are not re-embedded.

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
    hasher = hashlib.sha256()
    for part in parts:
        hasher.update(part)
        hasher.update(b"\0")
    return hasher.hexdigest()
