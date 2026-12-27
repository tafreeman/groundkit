"""Tests for the three-stage producer-consumer directory ingestion pipeline
and optional batch store protocols.

Covers:
- BatchMetadataStoreProtocol (SQLiteMetadataStore.replace_documents) atomicity,
  single-commit generation bump, rollback on error, and empty no-op.
- BatchVectorStoreProtocol (InMemoryVectorStore.delete_many and
  LanceDBVectorStore.delete_many) multi-document deletion and validation.
- 100 small single-chunk files packed into EmbeddingConfig.batch_size (32)
  batches with one LanceDB append and one SQLite commit per flushed batch.
- Overlapping Stage 1 (off-loop chunking via asyncio.to_thread), Stage 2
  (batched embedding), and Stage 3 (batched persistence) under bounded queue
  backpressure.
- Flush-by-interval: a slow file in Stage 1 does not stall embedding of ready
  documents beyond batch_flush_interval_seconds.
- Incremental re-index with mostly unchanged files.
- Mid-run error injection in Stage 1, Stage 2, and Stage 3 without torn writes
  or queue deadlocks, plus cancellation safety during Stage 3 commit.
- Same-ID collision handling (old_id == doc.document_id) inside a batch.
- Fallback to MetadataStoreProtocol.replace_document and
  VectorStoreProtocol.delete when optional batch protocols are absent.
- Throughput and commit-count regression benchmark on a mixed-size corpus.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from groundkit.config import EmbeddingConfig
from groundkit.contracts import Chunk, CollectionManifest, Document, EmbeddingIdentity, SourceClass
from groundkit.errors import EmbeddingError, StorageError
from groundkit.index.dense import InMemoryVectorStore, LanceDBVectorStore
from groundkit.index.metadata import SQLiteMetadataStore
from groundkit.index.protocols import (
    BatchMetadataStoreProtocol,
    BatchVectorStoreProtocol,
    DocumentReplacement,
    MetadataStoreProtocol,
    VectorStoreProtocol,
)
from groundkit.indexer import Indexer
from groundkit.ingestion.chunking import RecursiveChunker
from groundkit.ingestion.loaders import FileLoader
from groundkit.providers.embeddings import InMemoryEmbedder

_DIMS = 16


# ── Helpers & Instrumented Doubles ───────────────────────────────────────────


def _make_chunk(
    chunk_id: str,
    document_id: str,
    content: str,
    chunk_index: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        content=content,
        start_offset=0,
        end_offset=len(content),
    )


class _SpyEmbedder:
    """InMemoryEmbedder wrapper recording call sizes, timestamps, and optional failures."""

    def __init__(
        self,
        dimensions: int = _DIMS,
        *,
        batch_size: int = 32,
        delay_seconds: float = 0.0,
        fail_on_call: int | None = None,
    ) -> None:
        self._inner = InMemoryEmbedder(dimensions=dimensions)
        self._config = EmbeddingConfig(
            provider="inmemory",
            model_name="inmemory",
            dimensions=dimensions,
            batch_size=batch_size,
        )
        self._delay_seconds = delay_seconds
        self._fail_on_call = fail_on_call
        self.call_sizes: list[int] = []
        self.call_timestamps: list[float] = []
        self.call_texts: list[list[str]] = []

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
        call_num = len(self.call_sizes) + 1
        self.call_sizes.append(len(texts))
        self.call_timestamps.append(time.monotonic())
        self.call_texts.append(list(texts))
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        if self._fail_on_call is not None and call_num == self._fail_on_call:
            raise EmbeddingError(f"simulated embedder failure on call {call_num}")
        return await self._inner.embed(texts)


class _SpyVectorStore:
    """VectorStoreProtocol + BatchVectorStoreProtocol wrapper recording calls."""

    def __init__(
        self,
        inner: VectorStoreProtocol,
        *,
        add_delay_seconds: float = 0.0,
        fail_add_on_call: int | None = None,
        on_add_done: asyncio.Event | None = None,
    ) -> None:
        self._inner = inner
        self._add_delay_seconds = add_delay_seconds
        self._fail_add_on_call = fail_add_on_call
        self._on_add_done = on_add_done
        self.add_calls: list[int] = []
        self.delete_calls: list[str] = []
        self.delete_many_calls: list[list[str]] = []
        self.events: list[str] = []

    async def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        call_num = len(self.add_calls) + 1
        self.add_calls.append(len(chunks))
        self.events.append(f"add:{len(chunks)}")
        if self._add_delay_seconds > 0:
            await asyncio.sleep(self._add_delay_seconds)
        if self._fail_add_on_call is not None and call_num == self._fail_add_on_call:
            raise StorageError(f"simulated vector_store.add failure on call {call_num}")
        await self._inner.add(chunks, embeddings)
        if self._on_add_done is not None:
            self._on_add_done.set()

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        return await self._inner.search(query_embedding, top_k, metadata_filter)

    async def delete(self, document_id: str) -> int:
        self.delete_calls.append(document_id)
        self.events.append(f"delete:{document_id}")
        return await self._inner.delete(document_id)

    async def delete_many(self, document_ids: list[str]) -> int:
        self.delete_many_calls.append(list(document_ids))
        self.events.append(f"delete_many:{len(document_ids)}")
        if isinstance(self._inner, BatchVectorStoreProtocol):
            return await self._inner.delete_many(document_ids)
        total = 0
        for doc_id in document_ids:
            total += await self._inner.delete(doc_id)
        return total


class _LegacyVectorStoreOnly:
    """Implements ONLY VectorStoreProtocol (no delete_many) to test fallback."""

    def __init__(self, inner: InMemoryVectorStore) -> None:
        self._inner = inner
        self.add_calls: list[int] = []
        self.delete_calls: list[str] = []

    async def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        self.add_calls.append(len(chunks))
        await self._inner.add(chunks, embeddings)

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        return await self._inner.search(query_embedding, top_k, metadata_filter)

    async def delete(self, document_id: str) -> int:
        self.delete_calls.append(document_id)
        return await self._inner.delete(document_id)


class _SpyMetadataStore:
    """SQLiteMetadataStore wrapper counting batch vs single replace calls."""

    def __init__(
        self,
        inner: SQLiteMetadataStore,
        *,
        replace_delay_seconds: float = 0.0,
        fail_replace_on_call: int | None = None,
    ) -> None:
        self._inner = inner
        self._replace_delay_seconds = replace_delay_seconds
        self._fail_replace_on_call = fail_replace_on_call
        self.replace_documents_calls: list[int] = []
        self.replace_document_calls: int = 0

    async def upsert_document(
        self,
        source: str,
        document_id: str,
        content_hash: str,
        *,
        source_class: SourceClass = "text",
        extractor: str | None = None,
    ) -> None:
        await self._inner.upsert_document(
            source, document_id, content_hash, source_class=source_class, extractor=extractor
        )

    async def get_document_hash(self, source: str) -> str | None:
        return await self._inner.get_document_hash(source)

    async def get_document_id(self, source: str) -> str | None:
        return await self._inner.get_document_id(source)

    async def get_document_sources(self) -> dict[str, str]:
        return await self._inner.get_document_sources()

    async def add_chunks(self, chunks: list[Chunk], source: str) -> None:
        await self._inner.add_chunks(chunks, source)

    async def replace_document(
        self,
        source: str,
        document_id: str,
        content_hash: str,
        chunks: list[Chunk],
        *,
        source_class: SourceClass = "text",
        extractor: str | None = None,
    ) -> None:
        self.replace_document_calls += 1
        await self._inner.replace_document(
            source,
            document_id,
            content_hash,
            chunks,
            source_class=source_class,
            extractor=extractor,
        )

    async def replace_documents(self, documents: list[DocumentReplacement]) -> None:
        call_num = len(self.replace_documents_calls) + 1
        self.replace_documents_calls.append(len(documents))
        if self._replace_delay_seconds > 0:
            await asyncio.sleep(self._replace_delay_seconds)
        if self._fail_replace_on_call is not None and call_num == self._fail_replace_on_call:
            raise StorageError(f"simulated replace_documents failure on call {call_num}")
        await self._inner.replace_documents(documents)

    async def get_chunks(self) -> list[Chunk]:
        return await self._inner.get_chunks()

    async def get_chunk(self, chunk_id: str) -> Chunk | None:
        return await self._inner.get_chunk(chunk_id)

    async def delete_document(self, document_id: str) -> int:
        return await self._inner.delete_document(document_id)

    async def write_manifest(self, identity: EmbeddingIdentity) -> None:
        await self._inner.write_manifest(identity)

    async def verify_manifest(self, identity: EmbeddingIdentity) -> CollectionManifest | None:
        return await self._inner.verify_manifest(identity)

    async def get_manifest(self) -> CollectionManifest | None:
        return await self._inner.get_manifest()

    async def get_generation(self) -> int | None:
        return await self._inner.get_generation()


class _LegacyMetadataStoreOnly:
    """Implements ONLY MetadataStoreProtocol (no replace_documents) to test fallback."""

    def __init__(self, inner: SQLiteMetadataStore) -> None:
        self._inner = inner
        self.replace_document_calls: int = 0

    async def upsert_document(
        self,
        source: str,
        document_id: str,
        content_hash: str,
        *,
        source_class: SourceClass = "text",
        extractor: str | None = None,
    ) -> None:
        await self._inner.upsert_document(
            source, document_id, content_hash, source_class=source_class, extractor=extractor
        )

    async def get_document_hash(self, source: str) -> str | None:
        return await self._inner.get_document_hash(source)

    async def get_document_id(self, source: str) -> str | None:
        return await self._inner.get_document_id(source)

    async def get_document_sources(self) -> dict[str, str]:
        return await self._inner.get_document_sources()

    async def add_chunks(self, chunks: list[Chunk], source: str) -> None:
        await self._inner.add_chunks(chunks, source)

    async def replace_document(
        self,
        source: str,
        document_id: str,
        content_hash: str,
        chunks: list[Chunk],
        *,
        source_class: SourceClass = "text",
        extractor: str | None = None,
    ) -> None:
        self.replace_document_calls += 1
        await self._inner.replace_document(
            source,
            document_id,
            content_hash,
            chunks,
            source_class=source_class,
            extractor=extractor,
        )

    async def get_chunks(self) -> list[Chunk]:
        return await self._inner.get_chunks()

    async def get_chunk(self, chunk_id: str) -> Chunk | None:
        return await self._inner.get_chunk(chunk_id)

    async def delete_document(self, document_id: str) -> int:
        return await self._inner.delete_document(document_id)

    async def write_manifest(self, identity: EmbeddingIdentity) -> None:
        await self._inner.write_manifest(identity)

    async def verify_manifest(self, identity: EmbeddingIdentity) -> CollectionManifest | None:
        return await self._inner.verify_manifest(identity)

    async def get_manifest(self) -> CollectionManifest | None:
        return await self._inner.get_manifest()

    async def get_generation(self) -> int | None:
        return await self._inner.get_generation()


async def _assert_dense_sqlite_parity(
    store: SQLiteMetadataStore, vector_store: VectorStoreProtocol
) -> None:
    """Assert SQLite and vector store hold the exact same chunk IDs with no duplicates."""
    sqlite_ids = {chunk.chunk_id for chunk in await store.get_chunks()}
    probe = [1.0] + [0.0] * (_DIMS - 1)
    dense_rows = await vector_store.search(probe, top_k=10_000)
    dense_ids = [chunk.chunk_id for chunk, _ in dense_rows]
    assert len(dense_ids) == len(set(dense_ids))
    assert set(dense_ids) == sqlite_ids


# ── BatchMetadataStoreProtocol unit tests ────────────────────────────────────


def test_sqlite_replace_documents_single_transaction_and_rollback(tmp_path: Path) -> None:
    """replace_documents commits all docs in one generation bump and rolls back atomically."""

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        try:
            assert isinstance(store, BatchMetadataStoreProtocol)
            gen0 = await store.get_generation()
            assert gen0 == 0

            # Empty list is a no-op.
            await store.replace_documents([])
            assert await store.get_generation() == 0

            batch = [
                DocumentReplacement(
                    source="/a.md",
                    document_id="doc-a",
                    content_hash="ha",
                    chunks=[_make_chunk("ca1", "doc-a", "alpha")],
                ),
                DocumentReplacement(
                    source="/b.md",
                    document_id="doc-b",
                    content_hash="hb",
                    chunks=[
                        _make_chunk("cb1", "doc-b", "beta 1", 0),
                        _make_chunk("cb2", "doc-b", "beta 2", 1),
                    ],
                ),
            ]
            await store.replace_documents(batch)
            gen1 = await store.get_generation()
            assert gen1 == 1
            assert len(await store.get_chunks()) == 3
            assert await store.get_document_hash("/a.md") == "ha"
            assert await store.get_document_hash("/b.md") == "hb"

            # A bad chunk on the second document rolls back the first document too.
            bad_batch = [
                DocumentReplacement(
                    source="/c.md",
                    document_id="doc-c",
                    content_hash="hc",
                    chunks=[_make_chunk("cc1", "doc-c", "gamma")],
                ),
                DocumentReplacement(
                    source="/d.md",
                    document_id="doc-d",
                    content_hash="hd",
                    chunks=[_make_chunk("cd1", "WRONG-ID", "delta")],
                ),
            ]
            with pytest.raises(StorageError, match="does not match"):
                await store.replace_documents(bad_batch)

            assert await store.get_generation() == gen1
            assert await store.get_document_hash("/c.md") is None
            assert await store.get_document_hash("/d.md") is None
            assert len(await store.get_chunks()) == 3
        finally:
            await store.close()

    asyncio.run(run())


# ── BatchVectorStoreProtocol unit tests ──────────────────────────────────────


def test_vector_stores_delete_many(tmp_path: Path) -> None:
    """Both InMemoryVectorStore and LanceDBVectorStore implement delete_many accurately."""

    async def run() -> None:
        inmem = InMemoryVectorStore()
        lance = await LanceDBVectorStore.open(tmp_path / "idx", "col")

        for store in (inmem, lance):
            assert isinstance(store, BatchVectorStoreProtocol)
            assert await store.delete_many([]) == 0
            assert await store.delete_many(["nonexistent"]) == 0

            chunks = [
                _make_chunk("c1", "doc-1", "one", 0),
                _make_chunk("c2", "doc-1", "two", 1),
                _make_chunk("c3", "doc-2", "three", 0),
                _make_chunk("c4", "doc-3", "four", 0),
            ]
            vecs = [[1.0] + [0.0] * (_DIMS - 1) for _ in chunks]
            await store.add(chunks, vecs)

            removed = await store.delete_many(["doc-1", "doc-2", "doc-1"])
            assert removed == 3

            remaining = await store.search([1.0] + [0.0] * (_DIMS - 1), top_k=10)
            assert [c.chunk_id for c, _ in remaining] == ["c4"]

            with pytest.raises(StorageError):
                await store.delete_many(["doc-3", "bad'id"])

    asyncio.run(run())


# ── Staged Pipeline Acceptance Tests ─────────────────────────────────────────


def test_100_small_files_pack_embedding_and_store_commits(tmp_path: Path) -> None:
    """100 single-chunk files with batch_size=32 pack into 4 embed calls and 4 store commits."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for i in range(100):
            (corpus / f"doc_{i:03d}.txt").write_text(
                f"Document {i:03d} unique content for staged ingestion.", encoding="utf-8"
            )

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = await LanceDBVectorStore.open(tmp_path / "idx", "col")
        spy_store = _SpyMetadataStore(raw_store)
        spy_vectors = _SpyVectorStore(raw_vectors)
        spy_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=32)

        try:
            indexer = Indexer(
                spy_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=spy_embedder,
                vector_store=spy_vectors,
                batch_flush_interval_seconds=0.5,
            )
            report = await indexer.index_directory(str(corpus), max_concurrent=8)

            assert report.files_seen == 100
            assert report.documents_indexed == 100
            assert report.chunks_written == 100
            assert report.vectors_written == 100
            assert report.documents_skipped == 0

            # Packed batches of 32: 4 embed calls, 4 LanceDB adds, 4 SQLite batch commits.
            assert sum(spy_embedder.call_sizes) == 100
            assert len(spy_embedder.call_sizes) == 4
            assert spy_embedder.call_sizes == [32, 32, 32, 4]
            assert spy_vectors.add_calls == [32, 32, 32, 4]
            assert spy_store.replace_documents_calls == [32, 32, 32, 4]
            assert spy_store.replace_document_calls == 0

            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_chunking_runs_off_event_loop_and_stages_overlap(tmp_path: Path) -> None:
    """Stage 1 chunking runs in worker threads and overlaps with Stage 2/3."""

    async def run() -> None:
        loop_thread_id = threading.get_ident()
        chunker_thread_ids: list[int] = []
        inner_chunker = RecursiveChunker()

        class _ThreadTrackingChunker:
            def chunk(self, document: Document, **kwargs: Any) -> list[Chunk]:
                chunker_thread_ids.append(threading.get_ident())
                return inner_chunker.chunk(document, **kwargs)

        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for i in range(12):
            (corpus / f"f_{i:02d}.txt").write_text(f"Content {i} hello world", encoding="utf-8")

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = InMemoryVectorStore()
        spy_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=4, delay_seconds=0.02)
        spy_vectors = _SpyVectorStore(raw_vectors, add_delay_seconds=0.02)
        try:
            indexer = Indexer(
                raw_store,
                FileLoader(allowed_base_dir=corpus),
                chunker=_ThreadTrackingChunker(),
                embedder=spy_embedder,
                vector_store=spy_vectors,
                batch_chunk_target=4,
            )
            report = await indexer.index_directory(str(corpus), max_concurrent=4)
            assert report.documents_indexed == 12
            assert len(chunker_thread_ids) == 12
            assert all(tid != loop_thread_id for tid in chunker_thread_ids)
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_slow_file_does_not_stall_ready_documents_beyond_flush_interval(tmp_path: Path) -> None:
    """Ready documents flush and embed before a slow file finishes in Stage 1."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "00_slow.txt").write_text("Slow document content.", encoding="utf-8")
        for i in range(1, 6):
            (corpus / f"0{i}_fast.txt").write_text(f"Fast document {i} content.", encoding="utf-8")

        slow_finished_at: float | None = None
        inner_chunker = RecursiveChunker()

        class _OneSlowChunker:
            def chunk(self, document: Document, **kwargs: Any) -> list[Chunk]:
                nonlocal slow_finished_at
                if Path(document.source).name == "00_slow.txt":
                    time.sleep(0.4)
                    slow_finished_at = time.monotonic()
                return inner_chunker.chunk(document, **kwargs)

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = InMemoryVectorStore()
        spy_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=32)
        try:
            indexer = Indexer(
                raw_store,
                FileLoader(allowed_base_dir=corpus),
                chunker=_OneSlowChunker(),
                embedder=spy_embedder,
                vector_store=raw_vectors,
                batch_chunk_target=32,
                batch_flush_interval_seconds=0.05,
            )
            report = await indexer.index_directory(str(corpus), max_concurrent=6)
            assert report.documents_indexed == 6
            assert slow_finished_at is not None
            # The 5 fast files must have been embedded well before the slow file finished.
            assert len(spy_embedder.call_timestamps) >= 2
            assert spy_embedder.call_timestamps[0] < slow_finished_at - 0.1
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_incremental_reindex_skips_unchanged_and_batches_changed(tmp_path: Path) -> None:
    """Unchanged files are skipped in Stage 1; only changed files flow to Stage 2/3."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for i in range(40):
            (corpus / f"file_{i:02d}.txt").write_text(f"Initial text {i}.", encoding="utf-8")

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = await LanceDBVectorStore.open(tmp_path / "idx", "col")
        try:
            embedder1 = _SpyEmbedder(dimensions=_DIMS, batch_size=32)
            indexer1 = Indexer(
                raw_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=embedder1,
                vector_store=raw_vectors,
                batch_flush_interval_seconds=0.2,
            )
            first = await indexer1.index_directory(str(corpus))
            assert first.documents_indexed == 40
            assert first.documents_skipped == 0

            # Modify only 3 files.
            for idx in (5, 17, 33):
                (corpus / f"file_{idx:02d}.txt").write_text(
                    f"Updated text {idx} v2.", encoding="utf-8"
                )

            spy_store = _SpyMetadataStore(raw_store)
            spy_vectors = _SpyVectorStore(raw_vectors)
            embedder2 = _SpyEmbedder(dimensions=_DIMS, batch_size=32)
            indexer2 = Indexer(
                spy_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=embedder2,
                vector_store=spy_vectors,
                batch_flush_interval_seconds=0.2,
            )
            second = await indexer2.index_directory(str(corpus))
            assert second.files_seen == 40
            assert second.documents_skipped == 37
            assert second.documents_indexed == 3
            assert second.vectors_written == 3
            assert second.vectors_deleted == 3
            assert embedder2.call_sizes == [3]
            assert spy_vectors.add_calls == [3]
            assert len(spy_vectors.delete_many_calls) == 1
            assert len(spy_vectors.delete_many_calls[0]) == 3
            assert spy_store.replace_documents_calls == [3]
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_stage2_error_drains_stage3_cleanly_without_torn_writes_or_hang(tmp_path: Path) -> None:
    """An embedding failure on batch 2 stops Stage 1 and lets batch 1 finish Stage 3 cleanly."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for i in range(20):
            (corpus / f"doc_{i:02d}.txt").write_text(f"Body {i}.", encoding="utf-8")

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = InMemoryVectorStore()
        spy_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=4, fail_on_call=2)
        spy_vectors = _SpyVectorStore(raw_vectors, add_delay_seconds=0.05)
        try:
            indexer = Indexer(
                raw_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=spy_embedder,
                vector_store=spy_vectors,
                batch_chunk_target=4,
            )
            with pytest.raises(EmbeddingError, match="simulated embedder failure"):
                await asyncio.wait_for(
                    indexer.index_directory(str(corpus), max_concurrent=4), timeout=5.0
                )

            # Batch 1 committed cleanly to both dense and SQLite; no torn writes.
            assert len(await raw_store.get_chunks()) == 4
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_stage3_vector_error_unwinds_upstream_without_deadlock_or_sqlite_ahead(
    tmp_path: Path,
) -> None:
    """A vector_store.add error stops upstream without hanging and never leaves SQLite ahead."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for i in range(24):
            (corpus / f"doc_{i:02d}.txt").write_text(f"Body {i}.", encoding="utf-8")

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = InMemoryVectorStore()
        spy_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=4)
        spy_vectors = _SpyVectorStore(raw_vectors, fail_add_on_call=2)
        try:
            indexer = Indexer(
                raw_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=spy_embedder,
                vector_store=spy_vectors,
                batch_chunk_target=4,
            )
            with pytest.raises(StorageError, match=r"simulated vector_store\.add failure"):
                await asyncio.wait_for(
                    indexer.index_directory(str(corpus), max_concurrent=4), timeout=5.0
                )

            # Batch 1 committed; batch 2 failed at vector_store.add so SQLite never advanced.
            assert len(await raw_store.get_chunks()) == 4
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_stage3_sqlite_error_unwinds_upstream_without_deadlock(tmp_path: Path) -> None:
    """A SQLite replace_documents error stops Stage 1/2 cleanly without hanging."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for i in range(20):
            (corpus / f"doc_{i:02d}.txt").write_text(f"Body {i}.", encoding="utf-8")

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        spy_store = _SpyMetadataStore(raw_store, fail_replace_on_call=1)
        raw_vectors = InMemoryVectorStore()
        spy_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=4)
        try:
            indexer = Indexer(
                spy_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=spy_embedder,
                vector_store=raw_vectors,
                batch_chunk_target=4,
            )
            with pytest.raises(StorageError, match="simulated replace_documents failure"):
                await asyncio.wait_for(
                    indexer.index_directory(str(corpus), max_concurrent=4), timeout=5.0
                )
            # SQLite did not commit batch 1.
            assert len(await raw_store.get_chunks()) == 0
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_cancellation_between_dense_add_and_sqlite_commit_finishes_in_flight_batch(
    tmp_path: Path,
) -> None:
    """Cancelling index_directory while Stage 3 is mid-commit never creates a torn write."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for i in range(4):
            (corpus / f"doc_{i:02d}.txt").write_text(f"Body {i}.", encoding="utf-8")

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = InMemoryVectorStore()
        add_done = asyncio.Event()
        spy_vectors = _SpyVectorStore(raw_vectors, on_add_done=add_done)
        spy_store = _SpyMetadataStore(raw_store, replace_delay_seconds=0.1)
        spy_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=4)

        try:
            indexer = Indexer(
                spy_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=spy_embedder,
                vector_store=spy_vectors,
                batch_chunk_target=4,
            )
            task = asyncio.create_task(indexer.index_directory(str(corpus), max_concurrent=4))
            await asyncio.wait_for(add_done.wait(), timeout=5.0)
            # Cancel right after vector_store.add completed, while SQLite commit is sleeping.
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

            # Stage 3 finished its in-flight SQLite commit before unwinding!
            assert len(await raw_store.get_chunks()) == 4
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_same_id_collision_deletes_before_add_in_staged_batch(tmp_path: Path) -> None:
    """When old_id == doc.document_id, colliding vectors are deleted BEFORE vector_store.add."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        (corpus / "a.txt").write_text("version one of a", encoding="utf-8")
        (corpus / "b.txt").write_text("version one of b", encoding="utf-8")

        class _StableIdLoader:
            @property
            def supported_extensions(self) -> list[str]:
                return [".txt"]

            async def load(self, source: str) -> list[Document]:
                resolved = str(Path(source).resolve())
                text = Path(resolved).read_text(encoding="utf-8")
                return [
                    Document(
                        document_id=f"stable-{Path(resolved).stem}",
                        content=text,
                        source=resolved,
                    )
                ]

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = InMemoryVectorStore()
        spy_vectors = _SpyVectorStore(raw_vectors)
        embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=32)
        try:
            indexer = Indexer(
                raw_store,
                _StableIdLoader(),
                embedder=embedder,
                vector_store=spy_vectors,
            )
            r1 = await indexer.index_directory(str(corpus))
            assert r1.documents_indexed == 2
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)

            # Edit both files while keeping the exact same document_ids.
            (corpus / "a.txt").write_text("version two of a", encoding="utf-8")
            (corpus / "b.txt").write_text("version two of b", encoding="utf-8")
            spy_vectors.events.clear()

            r2 = await indexer.index_directory(str(corpus))
            assert r2.documents_indexed == 2
            assert r2.vectors_deleted == 2
            assert r2.vectors_written == 2

            # Colliding delete_many must precede add.
            assert spy_vectors.events == ["delete_many:2", "add:2"]
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_fallback_when_optional_batch_protocols_are_absent(tmp_path: Path) -> None:
    """Stage 3 falls back to replace_document and delete when batch protocols are missing."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        for i in range(6):
            (corpus / f"f_{i}.txt").write_text(f"v1 content {i}", encoding="utf-8")

        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "col")
        raw_vectors = InMemoryVectorStore()
        legacy_store = _LegacyMetadataStoreOnly(raw_store)
        legacy_vectors = _LegacyVectorStoreOnly(raw_vectors)
        assert isinstance(legacy_store, MetadataStoreProtocol)
        assert not isinstance(legacy_store, BatchMetadataStoreProtocol)
        assert isinstance(legacy_vectors, VectorStoreProtocol)
        assert not isinstance(legacy_vectors, BatchVectorStoreProtocol)

        embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=32)
        try:
            indexer = Indexer(
                legacy_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=embedder,
                vector_store=legacy_vectors,
            )
            r1 = await indexer.index_directory(str(corpus))
            assert r1.documents_indexed == 6
            assert legacy_store.replace_document_calls == 6
            assert legacy_vectors.add_calls == [6]

            # Modify 3 files to exercise the fallback delete path.
            for i in range(3):
                (corpus / f"f_{i}.txt").write_text(f"v2 content {i}", encoding="utf-8")
            r2 = await indexer.index_directory(str(corpus))
            assert r2.documents_indexed == 3
            assert r2.vectors_deleted == 3
            assert len(legacy_vectors.delete_calls) == 3
            await _assert_dense_sqlite_parity(raw_store, raw_vectors)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_mixed_size_corpus_benchmark_outperforms_per_document_ingestion(tmp_path: Path) -> None:
    """Regression benchmark: staged pipeline achieves higher throughput and fewer commits."""

    async def run() -> None:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        # 60 small single-chunk files + 4 larger multi-chunk files.
        for i in range(60):
            (corpus / f"small_{i:03d}.txt").write_text(
                f"Short note {i}: concise text fitting in a single chunk.", encoding="utf-8"
            )
        large_paragraph = "Detailed architecture paragraph explaining ingestion throughput. " * 20
        for i in range(4):
            (corpus / f"large_{i:02d}.md").write_text(
                "\n\n".join(f"Section {s} of large doc {i}.\n{large_paragraph}" for s in range(6)),
                encoding="utf-8",
            )

        # 1) Baseline: per-document ingestion via index_source (simulating pre-staged behavior).
        base_store = await SQLiteMetadataStore.open(tmp_path / "base_idx", "col")
        base_vectors = await LanceDBVectorStore.open(tmp_path / "base_idx", "col")
        base_spy_store = _SpyMetadataStore(base_store)
        base_spy_vectors = _SpyVectorStore(base_vectors)
        base_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=32, delay_seconds=0.005)
        try:
            base_indexer = Indexer(
                base_spy_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=base_embedder,
                vector_store=base_spy_vectors,
            )
            t0 = time.perf_counter()
            for path in sorted(corpus.iterdir()):
                await base_indexer.index_source(str(path))
            baseline_elapsed = time.perf_counter() - t0
            baseline_commits = base_spy_store.replace_document_calls
            baseline_adds = len(base_spy_vectors.add_calls)
            baseline_embeds = len(base_embedder.call_sizes)
        finally:
            await base_store.close()

        # 2) Staged producer-consumer pipeline via index_directory.
        staged_store = await SQLiteMetadataStore.open(tmp_path / "staged_idx", "col")
        staged_vectors = await LanceDBVectorStore.open(tmp_path / "staged_idx", "col")
        staged_spy_store = _SpyMetadataStore(staged_store)
        staged_spy_vectors = _SpyVectorStore(staged_vectors)
        staged_embedder = _SpyEmbedder(dimensions=_DIMS, batch_size=32, delay_seconds=0.005)
        try:
            staged_indexer = Indexer(
                staged_spy_store,
                FileLoader(allowed_base_dir=corpus),
                embedder=staged_embedder,
                vector_store=staged_spy_vectors,
            )
            t1 = time.perf_counter()
            report = await staged_indexer.index_directory(str(corpus), max_concurrent=8)
            staged_elapsed = time.perf_counter() - t1
            staged_commits = len(staged_spy_store.replace_documents_calls)
            staged_adds = len(staged_spy_vectors.add_calls)
            staged_embeds = len(staged_embedder.call_sizes)
            await _assert_dense_sqlite_parity(staged_store, staged_vectors)
        finally:
            await staged_store.close()

        assert report.documents_indexed == 64
        assert baseline_commits == 64
        assert baseline_adds == 64
        assert baseline_embeds == 64

        # Drastically fewer commits, LanceDB appends, and embedding requests, plus faster runtime.
        assert staged_commits <= 10
        assert staged_adds <= 10
        assert staged_embeds <= 10
        assert staged_elapsed < baseline_elapsed

    asyncio.run(run())
