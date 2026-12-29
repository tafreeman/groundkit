"""Tests for batched SQLite document lookups and concurrent hybrid search.

Verifies:
- ``SQLiteMetadataStore.get_document_records_by_ids`` deduplication, SQL ``IN``
  chunking, pre-v3 schema refusal, and agreement with ``get_document_records``.
- Single batched SQLite query in ``Retriever._resolve`` (e.g., 50 distinct
  documents resolved in 1 query instead of 50) and in
  ``Retriever._apply_snapshot_filter``.
- Concurrent execution of ``_bm25_search`` and ``_dense_candidates`` in
  ``Retriever.search(..., mode="hybrid")`` via a deterministic barrier test.
- Live fail-closed behavior on documents deleted after ``Retriever.open()``.
- Fallback compatibility for custom stores implementing only
  ``MetadataStoreProtocol`` or single-key ``get_document_record``.
- Before-and-after benchmark assertions for 10-document and 50-document lookups.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from typing import TYPE_CHECKING

import pytest

from groundkit.config import RetrievalConfig
from groundkit.contracts import Chunk, EmbeddingIdentity
from groundkit.errors import RetrievalError, StorageError
from groundkit.index.bm25 import BM25Index
from groundkit.index.dense import InMemoryVectorStore
from groundkit.index.metadata import _SQLITE_IN_CHUNK_SIZE, SQLiteMetadataStore
from groundkit.index.protocols import DocumentRecord, DocumentRecordStoreProtocol
from groundkit.providers.embeddings import InMemoryEmbedder
from groundkit.retrieval.fusion import reciprocal_rank_fusion
from groundkit.retrieval.search import Retriever, _DocumentRecordLookup
from metadata_store_doubles import DelegatingMetadataStore, RefusingMetadataStore

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path


def _chunk(
    chunk_id: str,
    document_id: str,
    content: str,
    *,
    chunk_index: int = 0,
    start_offset: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        content=content,
        start_offset=start_offset,
        end_offset=start_offset + len(content),
    )


def _documents_reads(statements: list[str]) -> list[str]:
    return [s for s in statements if "from documents" in s.lower()]


# -- SQLiteMetadataStore.get_document_records_by_ids --------------------------


def test_get_document_records_by_ids_matches_whole_table_across_source_classes(
    tmp_path: Path,
) -> None:
    """Batch lookup returns identical records to ``get_document_records``, deduplicates,
    and omits unknown IDs."""

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            await store.replace_document("plain.md", "doc-text", "h1", [])
            await store.replace_document(
                "paper.pdf",
                "doc-extracted",
                "h2",
                [],
                source_class="extracted",
                extractor="pdf-x/1",
            )
            await store.upsert_document(
                "https://example.com/page",
                "doc-snapshot",
                "h3",
                source_class="snapshot",
            )
            whole_table = await store.get_document_records()
            batched = await store.get_document_records_by_ids(
                ["doc-text", "doc-extracted", "doc-text", "doc-missing", "doc-snapshot"]
            )
            assert batched == whole_table
            assert "doc-missing" not in batched
        finally:
            await store.close()

    asyncio.run(run())


def test_get_document_records_by_ids_empty_input_issues_no_sql(tmp_path: Path) -> None:
    """An empty ID iterable returns ``{}`` without executing any SQL statement."""

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            statements: list[str] = []
            store._conn.set_trace_callback(statements.append)
            try:
                result = await store.get_document_records_by_ids([])
            finally:
                store._conn.set_trace_callback(None)
            assert result == {}
            assert statements == []
        finally:
            await store.close()

    asyncio.run(run())


def test_get_document_records_by_ids_refuses_pre_v3_store(tmp_path: Path) -> None:
    """Pre-v3 stores without ``source_class``/``extractor`` fail closed cleanly."""
    db_path = tmp_path / "col.sqlite3"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE documents (
                document_id TEXT PRIMARY KEY,
                source TEXT UNIQUE NOT NULL,
                content_hash TEXT NOT NULL,
                ingested_at TEXT NOT NULL
            );
            CREATE TABLE chunks (
                chunk_id TEXT PRIMARY KEY,
                document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                start_offset INTEGER NOT NULL,
                end_offset INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                metadata TEXT NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path, "col")
        try:
            with pytest.raises(StorageError, match="re-ingest"):
                await store.get_document_records_by_ids(["doc-0"])
            with pytest.raises(StorageError, match="re-ingest"):
                await store.get_document_records_by_ids([])
        finally:
            await store.close()

    asyncio.run(run())


def test_get_document_records_by_ids_chunks_large_batches_within_sqlite_limit(
    tmp_path: Path,
) -> None:
    """Batches larger than ``_SQLITE_IN_CHUNK_SIZE`` are chunked inside one ``_run`` call."""
    total_docs = _SQLITE_IN_CHUNK_SIZE + 150

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            # Seed directly in one transaction so test setup stays fast.
            rows = [
                (f"doc-{i}", f"file-{i}.md", f"hash-{i}", "2026-01-01T00:00:00Z")
                for i in range(total_docs)
            ]
            store._conn.executemany(
                "INSERT INTO documents (document_id, source, content_hash, ingested_at) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )
            store._conn.commit()

            requested = [f"doc-{i}" for i in range(total_docs)]
            # Add duplicates and an unknown ID to verify deduplication before chunking.
            requested.extend(["doc-0", "doc-1", "doc-unknown"])

            statements: list[str] = []
            store._conn.set_trace_callback(statements.append)
            try:
                records = await store.get_document_records_by_ids(requested)
            finally:
                store._conn.set_trace_callback(None)

            assert len(records) == total_docs
            assert "doc-unknown" not in records
            assert records["doc-0"].source == "file-0.md"
            assert records[f"doc-{total_docs - 1}"].source == f"file-{total_docs - 1}.md"

            reads = _documents_reads(statements)
            assert len(reads) == 2, f"expected 2 chunked IN queries, got {len(reads)}"
            for stmt in reads:
                assert "where document_id in (" in stmt.lower()
        finally:
            await store.close()

    asyncio.run(run())


# -- Retriever._resolve batching ----------------------------------------------


def test_resolve_50_distinct_documents_issues_single_batched_query(tmp_path: Path) -> None:
    """Resolving 50 distinct documents executes 1 batched SQLite query instead of 50."""

    class _CountingBatchStore(DelegatingMetadataStore):
        def __init__(self, inner: SQLiteMetadataStore) -> None:
            super().__init__(inner)
            self.batch_calls = 0
            self.single_calls = 0

        async def get_document_records_by_ids(
            self, document_ids: Iterable[str]
        ) -> dict[str, DocumentRecord]:
            self.batch_calls += 1
            return await super().get_document_records_by_ids(document_ids)

        async def get_document_record(self, document_id: str) -> DocumentRecord | None:
            self.single_calls += 1
            return await super().get_document_record(document_id)

    async def run() -> None:
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        store = _CountingBatchStore(raw_store)
        try:
            for i in range(50):
                content = f"Turbine blade maintenance procedure revision {i}."
                await raw_store.replace_document(
                    f"doc-{i}.md",
                    f"doc-{i}",
                    f"hash-{i}",
                    [_chunk(f"chunk-{i}", f"doc-{i}", content)],
                )

            retriever = await Retriever.open(store)
            statements: list[str] = []
            raw_store._conn.set_trace_callback(statements.append)
            try:
                response = await retriever.search("turbine blade maintenance", top_k=50)
            finally:
                raw_store._conn.set_trace_callback(None)

            assert response.total_results == 50
            assert len({r.document_id for r in response.results}) == 50
            assert store.batch_calls == 1
            assert store.single_calls == 0

            reads = _documents_reads(statements)
            assert len(reads) == 1, f"expected 1 batched read, got {len(reads)}: {reads!r}"
            assert "where document_id in (" in reads[0].lower()
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_deleted_document_after_open_fails_closed_with_batched_lookup(tmp_path: Path) -> None:
    """Deleting a document after ``Retriever.open()`` still fails closed with ``RetrievalError``."""

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            for i in range(10):
                content = f"Hydrofoil lift dynamics report {i}."
                await store.replace_document(
                    f"hydro-{i}.md",
                    f"doc-{i}",
                    f"hash-{i}",
                    [_chunk(f"chunk-{i}", f"doc-{i}", content)],
                )

            retriever = await Retriever.open(store)

            # Delete one matching document through a second handle.
            other = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
            try:
                assert await other.delete_document("doc-4") == 1
            finally:
                await other.close()

            with pytest.raises(RetrievalError, match="Index inconsistency"):
                await retriever.search("hydrofoil lift dynamics", top_k=10)
        finally:
            await store.close()

    asyncio.run(run())


# -- Retriever._apply_snapshot_filter batching --------------------------------


def test_apply_snapshot_filter_batches_out_of_snapshot_hits(tmp_path: Path) -> None:
    """Multiple out-of-snapshot dense hits are resolved in one batch call per widening attempt."""

    class _BatchSpyStore(DelegatingMetadataStore):
        def __init__(self, inner: SQLiteMetadataStore) -> None:
            super().__init__(inner)
            self.batch_calls: list[list[str]] = []
            self.single_calls = 0

        async def get_document_records_by_ids(
            self, document_ids: Iterable[str]
        ) -> dict[str, DocumentRecord]:
            ids = list(document_ids)
            self.batch_calls.append(ids)
            return await super().get_document_records_by_ids(ids)

        async def get_document_record(self, document_id: str) -> DocumentRecord | None:
            self.single_calls += 1
            return await super().get_document_record(document_id)

    async def run() -> None:
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        spy_store = _BatchSpyStore(raw_store)
        embedder = InMemoryEmbedder(dimensions=16)
        vector_store = InMemoryVectorStore()
        try:
            await raw_store.write_manifest(
                EmbeddingIdentity(
                    provider=embedder.provider,
                    model_name=embedder.model_name,
                    dimensions=embedder.dimensions,
                )
            )
            # Seed 2 pre-open documents.
            pre_chunks: list[Chunk] = []
            for i in range(2):
                content = f"Pre-open baseline maritime propulsion note {i}."
                chunk = _chunk(f"pre-c-{i}", f"pre-doc-{i}", content)
                pre_chunks.append(chunk)
                await raw_store.replace_document(f"pre-{i}.md", f"pre-doc-{i}", f"ph-{i}", [chunk])
            pre_vecs = await embedder.embed([c.content for c in pre_chunks])
            await vector_store.add(pre_chunks, pre_vecs)

            retriever = await Retriever.open(
                spy_store, embedder=embedder, vector_store=vector_store
            )

            # Ingest 4 post-open documents that match the query text closely so they
            # rank at the top of the live vector store and trigger _apply_snapshot_filter.
            post_chunks: list[Chunk] = []
            for i in range(4):
                content = f"exact target query alpha {i}"
                chunk = _chunk(f"post-c-{i}", f"post-doc-{i}", content)
                post_chunks.append(chunk)
                await raw_store.replace_document(
                    f"post-{i}.md", f"post-doc-{i}", f"nh-{i}", [chunk]
                )
            post_vecs = await embedder.embed([c.content for c in post_chunks])
            await vector_store.add(post_chunks, post_vecs)

            response = await retriever.search("exact target query alpha", top_k=2, mode="dense")

            assert spy_store.single_calls == 0
            # All returned results must be from the pre-open snapshot.
            assert {r.document_id for r in response.results} == {"pre-doc-0", "pre-doc-1"}
            # Every out-of-snapshot batch call must have resolved multiple IDs in one shot
            # (never 4 separate single-ID calls).
            snapshot_batches = [
                ids for ids in spy_store.batch_calls if any(d.startswith("post-doc-") for d in ids)
            ]
            assert snapshot_batches, "expected at least one out-of-snapshot batch lookup"
            assert any(len(ids) >= 2 for ids in snapshot_batches)

            # Now insert an orphaned dense vector (no SQLite document row) and verify fail-closed.
            orphan = _chunk("orphan-c", "orphan-doc", "exact target query alpha orphan")
            orphan_vec = await embedder.embed([orphan.content])
            await vector_store.add([orphan], orphan_vec)

            with pytest.raises(RetrievalError, match="orphaned"):
                await retriever.search("exact target query alpha", top_k=2, mode="dense")
        finally:
            await raw_store.close()

    asyncio.run(run())


# -- Concurrent hybrid search -------------------------------------------------


def test_hybrid_search_runs_bm25_and_dense_concurrently(tmp_path: Path) -> None:
    """``mode='hybrid'`` executes ``_bm25_search`` and ``_dense_candidates`` concurrently.

    Uses a two-way synchronization barrier: BM25 (running in a worker thread)
    waits for the dense embedder to start, while the dense embedder awaits
    BM25 starting. If either waited for the other to finish first, this test
    would deadlock and fail on timeout.
    """

    class _BarrierBM25(BM25Index):
        def __init__(
            self,
            inner: BM25Index,
            loop: asyncio.AbstractEventLoop,
            bm25_started: asyncio.Event,
            dense_started: threading.Event,
        ) -> None:
            super().__init__()
            self._inner = inner
            self._loop = loop
            self._bm25_started = bm25_started
            self._dense_started = dense_started
            self.saw_dense_concurrently = False

        @property
        def size(self) -> int:
            return self._inner.size

        def index_chunks(self, chunks: list[Chunk]) -> None:
            self._inner.index_chunks(chunks)

        def search(
            self,
            query: str,
            *,
            top_k: int = 5,
            metadata_filter: dict[str, object] | None = None,
        ) -> list[tuple[Chunk, float]]:
            self._loop.call_soon_threadsafe(self._bm25_started.set)
            self.saw_dense_concurrently = self._dense_started.wait(timeout=3.0)
            return self._inner.search(query, top_k=top_k, metadata_filter=metadata_filter)

    class _BarrierEmbedder:
        def __init__(
            self,
            inner: InMemoryEmbedder,
            bm25_started: asyncio.Event,
            dense_started: threading.Event,
        ) -> None:
            self._inner = inner
            self._bm25_started = bm25_started
            self._dense_started = dense_started
            self.saw_bm25_concurrently = False

        @property
        def provider(self) -> str:
            return self._inner.provider

        @property
        def model_name(self) -> str:
            return self._inner.model_name

        @property
        def dimensions(self) -> int:
            return self._inner.dimensions

        async def embed(self, texts: list[str]) -> list[list[float]]:
            self._dense_started.set()
            try:
                await asyncio.wait_for(self._bm25_started.wait(), timeout=3.0)
                self.saw_bm25_concurrently = True
            except TimeoutError:
                self.saw_bm25_concurrently = False
            return await self._inner.embed(texts)

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        base_embedder = InMemoryEmbedder(dimensions=16)
        vector_store = InMemoryVectorStore()
        try:
            await store.write_manifest(
                EmbeddingIdentity(
                    provider=base_embedder.provider,
                    model_name=base_embedder.model_name,
                    dimensions=base_embedder.dimensions,
                )
            )
            chunks = [
                _chunk("c-0", "doc-0", "Turbine maintenance intervals depend on load factor."),
                _chunk("c-1", "doc-1", "Hydrofoil lift scales with forward speed."),
                _chunk("c-2", "doc-2", "Turbine hydrofoil coupling efficiency study."),
            ]
            for i, chunk in enumerate(chunks):
                await store.replace_document(f"d-{i}.md", chunk.document_id, f"h-{i}", [chunk])
            vecs = await base_embedder.embed([c.content for c in chunks])
            await vector_store.add(chunks, vecs)

            bm25 = await BM25Index.from_store(store)
            loop = asyncio.get_running_loop()
            bm25_started = asyncio.Event()
            dense_started = threading.Event()
            barrier_bm25 = _BarrierBM25(bm25, loop, bm25_started, dense_started)
            barrier_embedder = _BarrierEmbedder(base_embedder, bm25_started, dense_started)

            config = RetrievalConfig()
            retriever = Retriever(
                store,
                barrier_bm25,
                config,
                embedder=barrier_embedder,
                vector_store=vector_store,
                documents_at_open=frozenset(await store.get_document_sources()),
                collection_is_dense_bound=True,
            )

            response = await retriever.search("turbine hydrofoil", top_k=3, mode="hybrid")

            assert barrier_bm25.saw_dense_concurrently, "BM25 did not overlap with dense branch"
            assert barrier_embedder.saw_bm25_concurrently, "dense did not overlap with BM25 branch"
            assert response.metadata["stage"] == "fusion"

            # Verify exact ordering matches reciprocal_rank_fusion([bm25_pairs, dense_pairs]).
            expected_bm25 = bm25.search("turbine hydrofoil", top_k=3)
            q_vec = (await base_embedder.embed(["turbine hydrofoil"]))[0]
            expected_dense = await vector_store.search(q_vec, top_k=3)
            expected_fused = reciprocal_rank_fusion(
                [expected_bm25, expected_dense], rrf_k=config.rrf_k, top_k=3
            )
            assert [r.chunk_id for r in response.results] == [c.chunk_id for c, _ in expected_fused]
        finally:
            await store.close()

    asyncio.run(run())


# -- Fallback & lookup memoization --------------------------------------------


def test_custom_store_with_only_single_key_get_document_record_works() -> None:
    """A custom store with only single-key ``get_document_record`` resolves and fails closed."""

    class _SingleKeyOnlyStore(RefusingMetadataStore):
        def __init__(self, records: dict[str, DocumentRecord]) -> None:
            self._records = records
            self.calls: list[str] = []

        async def get_chunks(self) -> list[Chunk]:
            return [
                _chunk("c-0", "doc-0", "turbine inspection checklist"),
                _chunk("c-1", "doc-0", "turbine inspection follow-up"),
                _chunk("c-2", "doc-1", "turbine overhaul manual"),
            ]

        async def get_document_record(self, document_id: str) -> DocumentRecord | None:
            self.calls.append(document_id)
            return self._records.get(document_id)

    store = _SingleKeyOnlyStore(
        {
            "doc-0": DocumentRecord(
                source="checklist.pdf", source_class="extracted", extractor="pdf:v1"
            ),
            "doc-1": DocumentRecord(source="manual.md"),
        }
    )
    assert not isinstance(store, DocumentRecordStoreProtocol)

    async def run() -> None:
        retriever = await Retriever.open(store)
        response = await retriever.search("turbine", top_k=5)
        assert response.total_results == 3
        # Memoized across repeated chunks of doc-0: only 2 single-key calls total.
        assert sorted(store.calls) == ["doc-0", "doc-1"]
        by_id = {r.chunk_id: r for r in response.results}
        assert by_id["c-0"].source_class == "extracted"
        assert by_id["c-0"].extractor == "pdf:v1"
        assert by_id["c-2"].source == "manual.md"

        # Fail closed when a document is missing.
        missing_store = _SingleKeyOnlyStore({"doc-0": DocumentRecord(source="checklist.pdf")})
        retriever_missing = await Retriever.open(missing_store)
        with pytest.raises(RetrievalError, match="Index inconsistency"):
            await retriever_missing.search("turbine", top_k=5)

    asyncio.run(run())


def test_document_record_lookup_memoizes_found_and_missing_entries() -> None:
    """``_DocumentRecordLookup`` caches found records and ``None`` across calls."""

    class _BatchOnlyStore(RefusingMetadataStore):
        def __init__(self) -> None:
            self.batch_calls: list[list[str]] = []

        async def get_document_records_by_ids(
            self, document_ids: Iterable[str]
        ) -> dict[str, DocumentRecord]:
            ids = list(document_ids)
            self.batch_calls.append(ids)
            if "doc-1" in ids:
                return {"doc-1": DocumentRecord(source="one.md")}
            return {}

    async def run() -> None:
        store = _BatchOnlyStore()
        lookup = _DocumentRecordLookup(store)

        first = await lookup.get_many(["doc-1", "doc-missing", "doc-1"])
        assert first["doc-1"] == DocumentRecord(source="one.md")
        assert first["doc-missing"] is None
        assert len(store.batch_calls) == 1
        assert store.batch_calls[0] == ["doc-1", "doc-missing"]

        # Subsequent calls for already-seen found and missing IDs hit the memo map.
        assert await lookup.get("doc-1") == DocumentRecord(source="one.md")
        assert await lookup.get("doc-missing") is None
        assert await lookup.get_many(["doc-1", "doc-missing"]) == first
        assert len(store.batch_calls) == 1

        # Calling get() on an unseen ID on a batch-only store uses get_document_records_by_ids.
        assert await lookup.get("doc-other-missing") is None
        assert len(store.batch_calls) == 2
        assert store.batch_calls[1] == ["doc-other-missing"]

    asyncio.run(run())


# -- Before-and-after benchmark test ------------------------------------------


def test_benchmark_batched_vs_sequential_10_and_50_documents(tmp_path: Path) -> None:
    """Batched lookup reduces both query count and latency for 10 and 50 documents."""

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "bench", "default")
        try:
            num_docs = 500
            rows = [
                (f"doc-{i:04d}", f"corpus/doc-{i:04d}.md", f"h-{i}", "2026-01-01T00:00:00Z")
                for i in range(num_docs)
            ]
            store._conn.executemany(
                "INSERT INTO documents (document_id, source, content_hash, ingested_at) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )
            store._conn.commit()

            for batch_size in (10, 50):
                target_ids = [f"doc-{i * 7:04d}" for i in range(batch_size)]

                # Verify query counts: N sequential vs 1 batched.
                seq_stmts: list[str] = []
                store._conn.set_trace_callback(seq_stmts.append)
                try:
                    seq_records = {
                        doc_id: await store.get_document_record(doc_id) for doc_id in target_ids
                    }
                finally:
                    store._conn.set_trace_callback(None)

                batch_stmts: list[str] = []
                store._conn.set_trace_callback(batch_stmts.append)
                try:
                    batch_records = await store.get_document_records_by_ids(target_ids)
                finally:
                    store._conn.set_trace_callback(None)

                assert len(_documents_reads(seq_stmts)) == batch_size
                assert len(_documents_reads(batch_stmts)) == 1
                assert batch_records == {k: v for k, v in seq_records.items() if v is not None}

                # Measure latency across multiple iterations (no trace callback overhead).
                iterations = 10
                t0 = time.perf_counter()
                for _ in range(iterations):
                    for doc_id in target_ids:
                        await store.get_document_record(doc_id)
                seq_ms = (time.perf_counter() - t0) * 1000.0 / iterations

                t1 = time.perf_counter()
                for _ in range(iterations):
                    await store.get_document_records_by_ids(target_ids)
                batch_ms = (time.perf_counter() - t1) * 1000.0 / iterations

                assert batch_ms < seq_ms, (
                    f"expected batched ({batch_ms:.2f} ms) < sequential ({seq_ms:.2f} ms) "
                    f"for {batch_size} documents"
                )
        finally:
            await store.close()

    asyncio.run(run())
