"""Tests for micro-batched directory ingestion in :class:`groundkit.indexer.Indexer`.

Covers:
- HTTP embedding request packing (100 single-chunk files -> <= 4 requests at
  batch_size=32; 1,000 2-chunk files -> 63 requests).
- One SQLite transaction commit and one LanceDB table append per micro-batch.
- Chunk budget partitioning and single-document oversized chunk lists.
- Incremental re-index: hash skipping, batch replacement, obsolete vector &
  snapshot cleanup (strictly after SQLite commit), and pruning.
- Same-ID collisions (``old_id == doc.document_id``) deleted before ``add``.
- Mid-run failures in ``embedder.embed`` and ``vector_store.add`` leaving
  SQLite uncommitted for that micro-batch, with clean retry.
- Runtime fallback to ``MetadataStoreProtocol.replace_document`` and
  ``VectorStoreProtocol.delete`` for minimal custom stores / test doubles.
- Regression benchmark verifying wall-clock speedup and reduced embedding and
  storage call counts on a multi-file fixture.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx
import pytest

from groundkit import snapshots
from groundkit.config import ChunkingConfig, EmbeddingConfig
from groundkit.contracts import Chunk, Document, SourceClass
from groundkit.errors import EmbeddingError, IngestionError, StorageError
from groundkit.index.dense import InMemoryVectorStore, LanceDBVectorStore
from groundkit.index.metadata import SQLiteMetadataStore
from groundkit.index.protocols import BatchMetadataStoreProtocol, BatchVectorStoreProtocol
from groundkit.indexer import Indexer, _PreparedDocument
from groundkit.ingestion.loaders import FileLoader
from groundkit.providers.embeddings import InMemoryEmbedder, OllamaEmbedder
from metadata_store_doubles import DelegatingMetadataStore, RefusingMetadataStore


def _make_mock_ollama_embedder(
    *, batch_size: int = 32, dimensions: int = 8
) -> tuple[OllamaEmbedder, httpx.AsyncClient, list[int]]:
    """Build an OllamaEmbedder backed by MockTransport recording batch lengths."""
    request_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        texts = payload["input"]
        request_sizes.append(len(texts))
        vectors = [
            [float((i % dimensions) + 1) for _ in range(dimensions)] for i in range(len(texts))
        ]
        return httpx.Response(200, json={"embeddings": vectors})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    config = EmbeddingConfig(
        provider="ollama",
        model_name="test-embed",
        dimensions=dimensions,
        batch_size=batch_size,
    )
    return OllamaEmbedder(config, client=client), client, request_sizes


def test_100_single_chunk_files_pack_into_at_most_4_embedding_requests(tmp_path: Path) -> None:
    """AC1: 100 small single-chunk files with batch_size=32 issue at most 4 provider requests."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(100):
        (docs / f"file_{i:03d}.md").write_text(f"Short document number {i}.", encoding="utf-8")

    async def run() -> None:
        embedder, client, request_sizes = _make_mock_ollama_embedder(batch_size=32)
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        vstore = InMemoryVectorStore()
        try:
            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                embedder=embedder,
                vector_store=vstore,
            )
            report = await indexer.index_directory(str(docs))
            assert report.files_seen == 100
            assert report.documents_indexed == 100
            assert report.chunks_written == 100
            assert report.vectors_written == 100
            assert len(request_sizes) <= 4
            assert sum(request_sizes) == 100
        finally:
            await store.close()
            await client.aclose()

    asyncio.run(run())


def test_1000_two_chunk_files_issue_63_embedding_requests(tmp_path: Path) -> None:
    """Success metric: 1,000 files x 2 chunks at batch_size=32 drops from 1,000 to 63 requests."""
    docs = tmp_path / "docs"
    docs.mkdir()
    body = ("Groundkit micro-batched ingestion test paragraph.\n\n" * 6).strip()
    for i in range(1000):
        (docs / f"doc_{i:04d}.md").write_text(f"{body}\n\nDoc {i:04d}.", encoding="utf-8")

    async def run() -> None:
        embedder, client, request_sizes = _make_mock_ollama_embedder(batch_size=32)
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        vstore = InMemoryVectorStore()
        try:
            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                chunking_config=ChunkingConfig(chunk_size=200, chunk_overlap=0),
                embedder=embedder,
                vector_store=vstore,
            )
            report = await indexer.index_directory(str(docs))
            assert report.documents_indexed == 1000
            assert report.chunks_written == 2000
            assert len(request_sizes) == 63
            assert sum(request_sizes) == 2000
        finally:
            await store.close()
            await client.aclose()

    asyncio.run(run())


def test_sqlite_commit_and_lancedb_add_scale_with_micro_batch_count(tmp_path: Path) -> None:
    """AC2: 1 SQLite commit and 1 LanceDB table append per micro-batch, not per document."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(150):
        (docs / f"f_{i:03d}.md").write_text(f"Content for document {i}.", encoding="utf-8")

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        vstore = await LanceDBVectorStore.open(tmp_path / "idx" / "vectors.lance", "chunks")
        add_calls = 0
        orig_add = vstore.add

        async def _counting_add(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
            nonlocal add_calls
            add_calls += 1
            await orig_add(chunks, embeddings)

        vstore.add = _counting_add  # type: ignore[method-assign]
        try:
            gen_before = await store.get_generation()
            assert gen_before == 0

            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                embedder=InMemoryEmbedder(dimensions=8),
                vector_store=vstore,
                max_batch_documents=64,
            )
            report = await indexer.index_directory(str(docs))
            assert report.documents_indexed == 150
            assert report.vectors_written == 150
            # 150 / 64 = 3 micro-batches (64 + 64 + 22)
            assert add_calls == 3
            # 1 generation bump for write_manifest + 3 for the 3 micro-batch commits
            assert await store.get_generation() == 4
        finally:
            await store.close()

    asyncio.run(run())


def test_chunk_budget_splits_wave_and_handles_oversized_single_doc(tmp_path: Path) -> None:
    """max_batch_chunks splits waves into bounded flushes and allows single docs over budget."""
    docs = tmp_path / "docs"
    docs.mkdir()
    # Create 4 docs with ~4 chunks each, plus 1 doc with ~10 chunks
    for i in range(4):
        (docs / f"normal_{i}.md").write_text(("word " * 80) + f"doc{i}", encoding="utf-8")
    (docs / "huge.md").write_text("giant " * 220, encoding="utf-8")

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        vstore = InMemoryVectorStore()
        add_calls: list[int] = []
        orig_add = vstore.add

        async def _counting_add(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
            add_calls.append(len(chunks))
            await orig_add(chunks, embeddings)

        vstore.add = _counting_add  # type: ignore[method-assign]
        try:
            with pytest.raises(ValueError, match="max_batch_documents"):
                Indexer(store, FileLoader(allowed_base_dir=docs), max_batch_documents=0)
            with pytest.raises(ValueError, match="max_batch_chunks"):
                Indexer(store, FileLoader(allowed_base_dir=docs), max_batch_chunks=0)

            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                chunking_config=ChunkingConfig(chunk_size=120, chunk_overlap=0),
                embedder=InMemoryEmbedder(dimensions=8),
                vector_store=vstore,
                max_batch_documents=64,
                max_batch_chunks=8,
            )
            report = await indexer.index_directory(str(docs))
            assert report.documents_indexed == 5
            assert len(add_calls) >= 3
            assert sum(add_calls) == report.chunks_written
        finally:
            await store.close()

    asyncio.run(run())


def test_same_id_collision_deletes_before_add_in_batch(tmp_path: Path) -> None:
    """Same-ID collision (old_id == doc.document_id) deletes colliding vectors before add."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Version one alpha.", encoding="utf-8")
    (docs / "b.md").write_text("Version one beta.", encoding="utf-8")

    class _StableIdLoader:
        @property
        def supported_extensions(self) -> list[str]:
            return [".md"]

        async def load(self, source: str) -> list[Document]:
            p = Path(source)
            text = p.read_text(encoding="utf-8").strip()
            if not text:
                return []
            return [
                Document(
                    document_id=f"stable-{p.stem}",
                    content=text,
                    source=str(p.resolve()),
                )
            ]

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        vstore = await LanceDBVectorStore.open(tmp_path / "idx" / "vectors.lance", "chunks")
        try:
            indexer = Indexer(
                store,
                _StableIdLoader(),
                embedder=InMemoryEmbedder(dimensions=8),
                vector_store=vstore,
            )
            first = await indexer.index_directory(str(docs))
            assert first.documents_indexed == 2
            assert first.vectors_written == 2

            # Edit both files; loader keeps the exact same document_ids.
            (docs / "a.md").write_text("Version two alpha updated.", encoding="utf-8")
            (docs / "b.md").write_text("Version two beta updated.", encoding="utf-8")
            second = await indexer.index_directory(str(docs))
            assert second.documents_indexed == 2
            assert second.vectors_deleted == 2
            assert second.vectors_written == 2

            # New vectors must survive (not deleted after add).
            rows = await vstore.search([1.0] + [0.0] * 7, top_k=100)
            contents = sorted(c.content for c, _ in rows)
            assert contents == ["Version two alpha updated.", "Version two beta updated."]
        finally:
            await store.close()

    asyncio.run(run())


def test_embed_and_vector_add_failures_leave_sqlite_uncommitted_and_retry_cleanly(
    tmp_path: Path,
) -> None:
    """AC3: Failure in embedder.embed or vector_store.add leaves SQLite hashes uncommitted."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(6):
        (docs / f"doc_{i:02d}.md").write_text(f"Document {i} body.", encoding="utf-8")

    class _FailSecondEmbedder:
        def __init__(self) -> None:
            self._inner = InMemoryEmbedder(dimensions=8)
            self.calls = 0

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
            self.calls += 1
            if self.calls == 2:
                raise EmbeddingError("simulated provider outage on batch 2")
            return await self._inner.embed(texts)

    async def run() -> None:
        # 1. Embedder fails on batch 2 (batch size 3 -> 2 batches of 3 docs).
        store1 = await SQLiteMetadataStore.open(tmp_path / "idx1", "default")
        vstore1 = InMemoryVectorStore()
        embedder1 = _FailSecondEmbedder()
        try:
            indexer1 = Indexer(
                store1,
                FileLoader(allowed_base_dir=docs),
                embedder=embedder1,
                vector_store=vstore1,
                max_batch_documents=3,
            )
            with pytest.raises(EmbeddingError, match="simulated provider outage"):
                await indexer1.index_directory(str(docs))

            # Batch 1 committed (3 docs); batch 2 left uncommitted in SQLite.
            assert len(await store1.get_document_sources()) == 3
            assert len(await vstore1.search([1.0] + [0.0] * 7, top_k=100)) == 3

            # Retry skips the 3 committed docs and ingests the remaining 3 cleanly.
            retry1 = await indexer1.index_directory(str(docs))
            assert retry1.documents_skipped == 3
            assert retry1.documents_indexed == 3
            assert retry1.vectors_written == 3
            assert len(await store1.get_document_sources()) == 6
            assert len(await vstore1.search([1.0] + [0.0] * 7, top_k=100)) == 6
        finally:
            await store1.close()

        # 2. Vector store add fails on batch 2.
        store2 = await SQLiteMetadataStore.open(tmp_path / "idx2", "default")
        vstore2 = InMemoryVectorStore()
        orig_add = vstore2.add
        add_attempts = 0

        async def _fail_second_add(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
            nonlocal add_attempts
            add_attempts += 1
            if add_attempts == 2:
                raise StorageError("simulated vector add failure on batch 2")
            await orig_add(chunks, embeddings)

        vstore2.add = _fail_second_add  # type: ignore[method-assign]
        try:
            indexer2 = Indexer(
                store2,
                FileLoader(allowed_base_dir=docs),
                embedder=InMemoryEmbedder(dimensions=8),
                vector_store=vstore2,
                max_batch_documents=3,
            )
            with pytest.raises(StorageError, match="simulated vector add failure"):
                await indexer2.index_directory(str(docs))

            assert len(await store2.get_document_sources()) == 3
            assert len(await vstore2.search([1.0] + [0.0] * 7, top_k=100)) == 3

            retry2 = await indexer2.index_directory(str(docs))
            assert retry2.documents_skipped == 3
            assert retry2.documents_indexed == 3
            assert len(await store2.get_document_sources()) == 6
            assert len(await vstore2.search([1.0] + [0.0] * 7, top_k=100)) == 6
        finally:
            await store2.close()

    asyncio.run(run())


def test_snapshot_cleanup_runs_only_after_sqlite_batch_commit(tmp_path: Path) -> None:
    """Requirement 8: replaced snapshots survive if SQLite batch commit fails, unlinked after."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("First version.", encoding="utf-8")
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()

    async def run() -> None:
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")

        class _FailBatchOnceStore(DelegatingMetadataStore):
            def __init__(self, inner: SQLiteMetadataStore) -> None:
                super().__init__(inner)
                self.armed = False

            async def replace_documents(self, replacements: Any) -> None:
                if self.armed:
                    self.armed = False
                    raise StorageError("simulated commit failure")
                await super().replace_documents(replacements)

        store = _FailBatchOnceStore(raw_store)
        try:
            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                snapshot_dir=snap_dir,
            )
            await indexer.index_directory(str(docs))
            old_id = await store.get_document_id(str((docs / "a.md").resolve()))
            assert old_id is not None
            snap_file = snapshots.snapshot_path_for(snap_dir, old_id)
            snap_file.write_text("First version.", encoding="utf-8")

            # Edit file and fail the SQLite batch commit -> snapshot must NOT be unlinked.
            (docs / "a.md").write_text("Second version.", encoding="utf-8")
            store.armed = True
            with pytest.raises(StorageError, match="simulated commit failure"):
                await indexer.index_directory(str(docs))
            assert snap_file.exists()

            # Retry succeeds -> old snapshot is unlinked after commit.
            report = await indexer.index_directory(str(docs))
            assert report.documents_indexed == 1
            assert not snap_file.exists()
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_minimal_protocol_store_doubles_use_fallback_methods(tmp_path: Path) -> None:
    """AC4 & Req 7: minimal MetadataStoreProtocol/VectorStoreProtocol doubles use fallback."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(5):
        (docs / f"doc_{i}.md").write_text(f"Initial text {i}.", encoding="utf-8")

    class _MinimalMetadataStore(RefusingMetadataStore):
        def __init__(self) -> None:
            self._docs: dict[str, tuple[str, str]] = {}  # source -> (doc_id, hash)
            self._chunks: dict[str, list[Chunk]] = {}
            self._manifest: Any = None
            self.replace_calls = 0

        async def get_document_hash(self, source: str) -> str | None:
            entry = self._docs.get(source)
            return entry[1] if entry is not None else None

        async def get_document_id(self, source: str) -> str | None:
            entry = self._docs.get(source)
            return entry[0] if entry is not None else None

        async def get_document_sources(self) -> dict[str, str]:
            return {doc_id: src for src, (doc_id, _) in self._docs.items()}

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
            self.replace_calls += 1
            old = self._docs.get(source)
            if old is not None:
                self._chunks.pop(old[0], None)
            self._docs[source] = (document_id, content_hash)
            self._chunks[document_id] = list(chunks)

        async def verify_manifest(self, identity: Any) -> Any:
            return self._manifest

        async def write_manifest(self, identity: Any) -> None:
            self._manifest = identity

        async def get_manifest(self) -> Any:
            return self._manifest

    class _MinimalVectorStore:
        """Implements VectorStoreProtocol only — no delete_many."""

        def __init__(self) -> None:
            self._inner = InMemoryVectorStore()
            self.delete_calls = 0

        async def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
            await self._inner.add(chunks, embeddings)

        async def search(
            self,
            query_embedding: list[float],
            top_k: int = 5,
            metadata_filter: dict[str, Any] | None = None,
        ) -> list[tuple[Chunk, float]]:
            return await self._inner.search(query_embedding, top_k, metadata_filter)

        async def delete(self, document_id: str) -> int:
            self.delete_calls += 1
            return await self._inner.delete(document_id)

    async def run() -> None:
        mstore = _MinimalMetadataStore()
        vstore = _MinimalVectorStore()
        assert not isinstance(mstore, BatchMetadataStoreProtocol)
        assert not isinstance(vstore, BatchVectorStoreProtocol)

        indexer = Indexer(
            mstore,
            FileLoader(allowed_base_dir=docs),
            embedder=InMemoryEmbedder(dimensions=8),
            vector_store=vstore,
        )
        first = await indexer.index_directory(str(docs))
        assert first.documents_indexed == 5
        assert mstore.replace_calls == 5
        assert vstore.delete_calls == 0

        # Edit 2 files -> fallback replace_document & delete run for those 2 only.
        (docs / "doc_0.md").write_text("Updated text 0.", encoding="utf-8")
        (docs / "doc_3.md").write_text("Updated text 3.", encoding="utf-8")
        second = await indexer.index_directory(str(docs))
        assert second.documents_indexed == 2
        assert second.documents_skipped == 3
        assert second.vectors_deleted == 2
        assert mstore.replace_calls == 7
        assert vstore.delete_calls == 2

    asyncio.run(run())


def test_regression_benchmark_micro_batched_beats_per_document(tmp_path: Path) -> None:
    """AC5: Regression benchmark verifying lower wall-clock time and reduced call counts."""
    docs = tmp_path / "docs"
    docs.mkdir()
    body = ("Groundkit indexes local documents into SQLite and LanceDB.\n\n" * 12).strip()
    file_count = 160
    for i in range(file_count):
        (docs / f"doc_{i:04d}.md").write_text(f"# Doc {i}\n\n{body}\n\nId {i}.", encoding="utf-8")

    async def _run_once(label: str, *, max_batch_documents: int) -> tuple[float, int, int, int]:
        embedder, client, req_sizes = _make_mock_ollama_embedder(batch_size=32)
        store = await SQLiteMetadataStore.open(tmp_path / f"idx_{label}", "default")
        vstore = await LanceDBVectorStore.open(
            tmp_path / f"idx_{label}" / "vectors.lance", "chunks"
        )
        add_calls = 0
        orig_add = vstore.add

        async def _counting_add(chunks: list[Chunk], embeddings: list[list[float]]) -> None:
            nonlocal add_calls
            add_calls += 1
            await orig_add(chunks, embeddings)

        vstore.add = _counting_add  # type: ignore[method-assign]
        try:
            t0 = time.perf_counter()
            report = await Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                chunking_config=ChunkingConfig(chunk_size=350, chunk_overlap=32),
                embedder=embedder,
                vector_store=vstore,
                max_batch_documents=max_batch_documents,
            ).index_directory(str(docs))
            elapsed = time.perf_counter() - t0
            gen = await store.get_generation()
            assert gen is not None
            assert report.documents_indexed == file_count
            return elapsed, len(req_sizes), add_calls, gen
        finally:
            await store.close()
            await client.aclose()

    async def run() -> None:
        t_single, reqs_single, adds_single, gen_single = await _run_once(
            "single", max_batch_documents=1
        )
        t_batch, reqs_batch, adds_batch, gen_batch = await _run_once(
            "batched", max_batch_documents=64
        )
        assert reqs_batch < reqs_single // 5
        assert adds_batch == 3
        assert adds_single == file_count
        assert gen_batch < gen_single // 10
        assert t_batch < t_single

    asyncio.run(run())


def test_one_unreadable_file_does_not_stop_later_waves(tmp_path: Path) -> None:
    """A bad file in the first wave still leaves every other file indexed."""
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a_bad.txt").write_bytes(b"\xff\xfe\x00bad\x80\x81")
    for i in range(7):
        (docs / f"f{i}.txt").write_text(f"document number {i}", encoding="utf-8")

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=docs), max_batch_documents=2)
            with pytest.raises(IngestionError, match=r"a_bad\.txt"):
                await indexer.index_directory(str(docs))
            assert len(await store.get_document_sources()) == 7
        finally:
            await store.close()

    asyncio.run(run())


def test_prune_missing_batches_vector_and_metadata_deletes_and_removes_snapshots(
    tmp_path: Path,
) -> None:
    """_prune_missing uses one delete_many, one delete_documents commit, and cleans snapshots."""
    docs = tmp_path / "docs"
    docs.mkdir()
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    for i in range(6):
        (docs / f"doc_{i}.md").write_text(f"Document {i} body.", encoding="utf-8")

    async def run() -> None:
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        vstore = InMemoryVectorStore()

        delete_many_calls: list[list[str]] = []
        delete_single_calls: list[str] = []
        orig_delete_many = vstore.delete_many
        orig_delete = vstore.delete

        async def _tracking_delete_many(document_ids: list[str]) -> int:
            delete_many_calls.append(list(document_ids))
            return await orig_delete_many(document_ids)

        async def _tracking_delete(document_id: str) -> int:
            delete_single_calls.append(document_id)
            return await orig_delete(document_id)

        vstore.delete_many = _tracking_delete_many  # type: ignore[method-assign]
        vstore.delete = _tracking_delete  # type: ignore[method-assign]

        class _CountingMetadataStore(DelegatingMetadataStore):
            def __init__(self, inner: SQLiteMetadataStore) -> None:
                super().__init__(inner)
                self.delete_documents_calls: list[list[str]] = []
                self.delete_document_calls: list[str] = []

            async def delete_documents(self, document_ids: list[str]) -> int:
                self.delete_documents_calls.append(list(document_ids))
                return await super().delete_documents(document_ids)

            async def delete_document(self, document_id: str) -> int:
                self.delete_document_calls.append(document_id)
                return await super().delete_document(document_id)

        store = _CountingMetadataStore(raw_store)
        try:
            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                embedder=InMemoryEmbedder(dimensions=8),
                vector_store=vstore,
                snapshot_dir=snap_dir,
            )
            await indexer.index_directory(str(docs))

            # Create snapshot files for the 4 docs we are about to delete.
            deleted_ids: list[str] = []
            snap_paths: list[Path] = []
            for i in range(4):
                p = docs / f"doc_{i}.md"
                doc_id = await store.get_document_id(str(p.resolve()))
                assert doc_id is not None
                deleted_ids.append(doc_id)
                sp = snapshots.snapshot_path_for(snap_dir, doc_id)
                sp.write_text(f"snapshot {i}", encoding="utf-8")
                snap_paths.append(sp)
                p.unlink()

            gen_before = await raw_store.get_generation()
            assert gen_before is not None

            report = await indexer.index_directory(str(docs))
            assert report.documents_pruned == 4
            assert report.vectors_deleted == 4
            assert len(delete_many_calls) == 1
            assert set(delete_many_calls[0]) == set(deleted_ids)
            assert delete_single_calls == []
            assert len(store.delete_documents_calls) == 1
            assert set(store.delete_documents_calls[0]) == set(deleted_ids)
            assert store.delete_document_calls == []
            assert await raw_store.get_generation() == gen_before + 1
            assert len(await store.get_document_sources()) == 2
            assert len(await vstore.search([1.0] + [0.0] * 7, top_k=100)) == 2
            assert all(not sp.exists() for sp in snap_paths)
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_prune_missing_preserves_dense_first_ordering_on_vector_delete_failure(
    tmp_path: Path,
) -> None:
    """Vector delete failure during _prune_missing leaves SQLite rows and snapshots for retry."""
    docs = tmp_path / "docs"
    docs.mkdir()
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()
    for i in range(3):
        (docs / f"doc_{i}.md").write_text(f"Document {i} text.", encoding="utf-8")

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        vstore = InMemoryVectorStore()
        orig_delete_many = vstore.delete_many
        fail_once = True

        async def _flaky_delete_many(document_ids: list[str]) -> int:
            nonlocal fail_once
            if fail_once:
                fail_once = False
                raise StorageError("simulated dense delete outage")
            return await orig_delete_many(document_ids)

        vstore.delete_many = _flaky_delete_many  # type: ignore[method-assign]
        try:
            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                embedder=InMemoryEmbedder(dimensions=8),
                vector_store=vstore,
                snapshot_dir=snap_dir,
            )
            await indexer.index_directory(str(docs))

            p0 = docs / "doc_0.md"
            p1 = docs / "doc_1.md"
            id0 = await store.get_document_id(str(p0.resolve()))
            id1 = await store.get_document_id(str(p1.resolve()))
            assert id0 is not None and id1 is not None
            snap0 = snapshots.snapshot_path_for(snap_dir, id0)
            snap0.write_text("snap0", encoding="utf-8")
            p0.unlink()
            p1.unlink()

            with pytest.raises(StorageError, match="simulated dense delete outage"):
                await indexer.index_directory(str(docs))

            # SQLite rows and snapshot survived the dense failure.
            assert len(await store.get_document_sources()) == 3
            assert snap0.exists()

            # Retry completes cleanly.
            retry = await indexer.index_directory(str(docs))
            assert retry.documents_pruned == 2
            assert retry.vectors_deleted == 2
            assert len(await store.get_document_sources()) == 1
            assert not snap0.exists()
        finally:
            await store.close()

    asyncio.run(run())


def test_prune_missing_falls_back_on_non_batch_stores_and_warns_on_count_mismatch(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Minimal non-batch stores use delete / delete_document fallbacks and log mismatch warnings."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(3):
        (docs / f"doc_{i}.md").write_text(f"Body {i}.", encoding="utf-8")

    class _MinimalMetadataStore(RefusingMetadataStore):
        def __init__(self) -> None:
            self._docs: dict[str, tuple[str, str]] = {}
            self._chunks: dict[str, list[Chunk]] = {}
            self._manifest: Any = None
            self.delete_document_calls: list[str] = []

        async def get_document_hash(self, source: str) -> str | None:
            entry = self._docs.get(source)
            return entry[1] if entry is not None else None

        async def get_document_id(self, source: str) -> str | None:
            entry = self._docs.get(source)
            return entry[0] if entry is not None else None

        async def get_document_sources(self) -> dict[str, str]:
            return {doc_id: src for src, (doc_id, _) in self._docs.items()}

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
            old = self._docs.get(source)
            if old is not None:
                self._chunks.pop(old[0], None)
            self._docs[source] = (document_id, content_hash)
            self._chunks[document_id] = list(chunks)

        async def delete_document(self, document_id: str) -> int:
            self.delete_document_calls.append(document_id)
            for src, (did, _) in list(self._docs.items()):
                if did == document_id:
                    del self._docs[src]
                    break
            return len(self._chunks.pop(document_id, []))

        async def verify_manifest(self, identity: Any) -> Any:
            return self._manifest

        async def write_manifest(self, identity: Any) -> None:
            self._manifest = identity

        async def get_manifest(self) -> Any:
            return self._manifest

    class _MinimalVectorStore:
        def __init__(self) -> None:
            self._inner = InMemoryVectorStore()
            self.delete_calls: list[str] = []

        async def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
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
            # Simulate a pre-dense document with 0 vectors to trigger the mismatch warning.
            await self._inner.delete(document_id)
            return 0

    async def run() -> None:
        mstore = _MinimalMetadataStore()
        vstore = _MinimalVectorStore()
        assert not isinstance(mstore, BatchMetadataStoreProtocol)
        assert not isinstance(vstore, BatchVectorStoreProtocol)

        indexer = Indexer(
            mstore,
            FileLoader(allowed_base_dir=docs),
            embedder=InMemoryEmbedder(dimensions=8),
            vector_store=vstore,
        )
        await indexer.index_directory(str(docs))
        (docs / "doc_0.md").unlink()
        (docs / "doc_1.md").unlink()

        with caplog.at_level("WARNING", logger="groundkit.indexer"):
            report = await indexer.index_directory(str(docs))

        assert report.documents_pruned == 2
        assert report.vectors_deleted == 0
        assert len(vstore.delete_calls) == 2
        assert len(mstore.delete_document_calls) == 2
        assert "Delete count mismatch" in caplog.text

    asyncio.run(run())


def test_prune_emptied_source_uses_keyed_get_document_id_not_full_scan(tmp_path: Path) -> None:
    """_prune_emptied_source looks up by get_document_id without calling get_document_sources."""
    docs = tmp_path / "docs"
    docs.mkdir()
    doc_file = docs / "emptied.md"
    doc_file.write_text("Initial content.", encoding="utf-8")

    async def run() -> None:
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")

        class _NoScanStore(DelegatingMetadataStore):
            def __init__(self, inner: SQLiteMetadataStore) -> None:
                super().__init__(inner)
                self.forbid_full_scan = False
                self.get_document_id_calls: list[str] = []

            async def get_document_id(self, source: str) -> str | None:
                self.get_document_id_calls.append(source)
                return await super().get_document_id(source)

            async def get_document_sources(self) -> dict[str, str]:
                if self.forbid_full_scan:
                    raise AssertionError("get_document_sources must not be called")
                return await super().get_document_sources()

        store = _NoScanStore(raw_store)
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=docs))
            await indexer.index_source(str(doc_file))

            # Also seed a URL document to verify URL sources are looked up literally.
            url = "https://example.com/emptied"
            await raw_store.replace_document(
                url,
                "url-doc-1",
                "hash-url",
                [
                    Chunk(
                        chunk_id="c-url-1",
                        document_id="url-doc-1",
                        content="hello",
                        chunk_index=0,
                        start_offset=0,
                        end_offset=5,
                    )
                ],
            )

            store.forbid_full_scan = True
            store.get_document_id_calls.clear()

            # 1. Empty existing file -> pruned via get_document_id.
            doc_file.write_text("   \n", encoding="utf-8")
            report = await indexer.index_source(str(doc_file))
            assert report.documents_pruned == 1
            assert str(doc_file.resolve()) in store.get_document_id_calls

            # 2. Empty file already absent from store -> returns (0, 0).
            report_again = await indexer.index_source(str(doc_file))
            assert report_again.documents_pruned == 0

            # 3. URL source -> compared literally without realpath.
            pruned_url, _ = await indexer._prune_emptied_source(url)
            assert pruned_url == 1
            assert url in store.get_document_id_calls
            assert await raw_store.get_document_id(url) is None
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_persist_batch_uses_single_get_document_ids_call_and_zero_get_document_id_calls(
    tmp_path: Path,
) -> None:
    """Batch-capable stores resolve prior IDs with one get_document_ids call per micro-batch."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(20):
        (docs / f"doc_{i:02d}.md").write_text(f"Initial body {i}.", encoding="utf-8")

    class _CountingBatchStore(DelegatingMetadataStore):
        def __init__(self, inner: SQLiteMetadataStore) -> None:
            super().__init__(inner)
            self.get_document_id_calls: list[str] = []
            self.get_document_ids_calls: list[list[str]] = []

        async def get_document_id(self, source: str) -> str | None:
            self.get_document_id_calls.append(source)
            return await super().get_document_id(source)

        async def get_document_ids(self, sources: Iterable[str]) -> dict[str, str]:
            batch = list(sources)
            self.get_document_ids_calls.append(batch)
            return await super().get_document_ids(batch)

    async def run() -> None:
        # 1. Dense-enabled path: 1 micro-batch -> 1 get_document_ids, 0 get_document_id.
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx_dense", "default")
        store = _CountingBatchStore(raw_store)
        vstore = InMemoryVectorStore()
        try:
            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                embedder=InMemoryEmbedder(dimensions=8),
                vector_store=vstore,
                max_batch_documents=64,
            )
            first = await indexer.index_directory(str(docs))
            assert first.documents_indexed == 20
            assert len(store.get_document_ids_calls) == 1
            assert len(store.get_document_ids_calls[0]) == 20
            assert store.get_document_id_calls == []

            # Edit 5 files -> second wave triggers 1 more get_document_ids for those 5 only.
            for i in range(5):
                (docs / f"doc_{i:02d}.md").write_text(f"Updated body {i}.", encoding="utf-8")
            second = await indexer.index_directory(str(docs))
            assert second.documents_indexed == 5
            assert second.documents_skipped == 15
            assert second.vectors_deleted == 5
            assert len(store.get_document_ids_calls) == 2
            assert len(store.get_document_ids_calls[1]) == 5
            assert store.get_document_id_calls == []
        finally:
            await raw_store.close()

        # 2. Snapshot-only path (no dense): still uses 1 get_document_ids, 0 get_document_id.
        snap_dir = tmp_path / "snapshots"
        snap_dir.mkdir()
        raw_snap = await SQLiteMetadataStore.open(tmp_path / "idx_snap", "default")
        snap_store = _CountingBatchStore(raw_snap)
        try:
            snap_indexer = Indexer(
                snap_store,
                FileLoader(allowed_base_dir=docs),
                snapshot_dir=snap_dir,
                max_batch_documents=64,
            )
            await snap_indexer.index_directory(str(docs))
            assert len(snap_store.get_document_ids_calls) == 1
            assert snap_store.get_document_id_calls == []

            old_id = await raw_snap.get_document_id(str((docs / "doc_00.md").resolve()))
            assert old_id is not None
            old_snap = snapshots.snapshot_path_for(snap_dir, old_id)
            old_snap.write_text("prior snapshot", encoding="utf-8")

            (docs / "doc_00.md").write_text("Third body 0.", encoding="utf-8")
            await snap_indexer.index_directory(str(docs))
            assert len(snap_store.get_document_ids_calls) == 2
            assert snap_store.get_document_id_calls == []
            assert not old_snap.exists()
        finally:
            await raw_snap.close()

    asyncio.run(run())


def test_persist_batch_duplicate_source_chains_old_ids_on_batch_store(tmp_path: Path) -> None:
    """Duplicate sources in one _persist_batch call chain old_ids through seen_source_doc_id."""

    class _CountingBatchStore(DelegatingMetadataStore):
        def __init__(self, inner: SQLiteMetadataStore) -> None:
            super().__init__(inner)
            self.get_document_id_calls: list[str] = []
            self.get_document_ids_calls: list[list[str]] = []

        async def get_document_id(self, source: str) -> str | None:
            self.get_document_id_calls.append(source)
            return await super().get_document_id(source)

        async def get_document_ids(self, sources: Iterable[str]) -> dict[str, str]:
            batch = list(sources)
            self.get_document_ids_calls.append(batch)
            return await super().get_document_ids(batch)

    async def run() -> None:
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        store = _CountingBatchStore(raw_store)
        vstore = InMemoryVectorStore()
        embedder = InMemoryEmbedder(dimensions=8)
        try:
            # Seed initial version doc-0 in both SQLite and vector store.
            chunk0 = Chunk(
                chunk_id="c-0",
                document_id="doc-0",
                content="version zero",
                chunk_index=0,
                start_offset=0,
                end_offset=12,
            )
            await raw_store.replace_document("dup.md", "doc-0", "h-0", [chunk0])
            emb0 = await embedder.embed([chunk0.content])
            await vstore.add([chunk0], emb0)

            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=tmp_path),
                embedder=embedder,
                vector_store=vstore,
            )
            item1 = _PreparedDocument(
                doc=Document(document_id="doc-1", source="dup.md", content="version one"),
                doc_hash="h-1",
                chunks=[
                    Chunk(
                        chunk_id="c-1",
                        document_id="doc-1",
                        content="version one",
                        chunk_index=0,
                        start_offset=0,
                        end_offset=11,
                    )
                ],
            )
            item2 = _PreparedDocument(
                doc=Document(document_id="doc-2", source="dup.md", content="version two"),
                doc_hash="h-2",
                chunks=[
                    Chunk(
                        chunk_id="c-2",
                        document_id="doc-2",
                        content="version two",
                        chunk_index=0,
                        start_offset=0,
                        end_offset=11,
                    )
                ],
            )
            written, deleted = await indexer._persist_batch([item1, item2])
            assert written == 2
            # Both prior doc-0 and intra-batch colliding doc-1 must be deleted.
            assert deleted == 1
            assert len(store.get_document_ids_calls) == 1
            assert store.get_document_id_calls == []
            assert await raw_store.get_document_id("dup.md") == "doc-2"
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_persist_batch_fallback_parity_on_minimal_store(tmp_path: Path) -> None:
    """Minimal non-batch stores fall back to get_document_id with exact parity."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(6):
        (docs / f"doc_{i}.md").write_text(f"Initial {i}.", encoding="utf-8")

    class _MinimalCountingStore(RefusingMetadataStore):
        def __init__(self) -> None:
            self._docs: dict[str, tuple[str, str]] = {}
            self._chunks: dict[str, list[Chunk]] = {}
            self._manifest: Any = None
            self.get_document_id_calls: list[str] = []

        async def get_document_hash(self, source: str) -> str | None:
            entry = self._docs.get(source)
            return entry[1] if entry is not None else None

        async def get_document_id(self, source: str) -> str | None:
            self.get_document_id_calls.append(source)
            entry = self._docs.get(source)
            return entry[0] if entry is not None else None

        async def get_document_sources(self) -> dict[str, str]:
            return {doc_id: src for src, (doc_id, _) in self._docs.items()}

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
            old = self._docs.get(source)
            if old is not None:
                self._chunks.pop(old[0], None)
            self._docs[source] = (document_id, content_hash)
            self._chunks[document_id] = list(chunks)

        async def verify_manifest(self, identity: Any) -> Any:
            return self._manifest

        async def write_manifest(self, identity: Any) -> None:
            self._manifest = identity

        async def get_manifest(self) -> Any:
            return self._manifest

    async def run() -> None:
        minimal_store = _MinimalCountingStore()
        assert not isinstance(minimal_store, BatchMetadataStoreProtocol)
        minimal_vstore = InMemoryVectorStore()

        batch_store = await SQLiteMetadataStore.open(tmp_path / "idx_batch", "default")
        assert isinstance(batch_store, BatchMetadataStoreProtocol)
        batch_vstore = InMemoryVectorStore()

        try:
            embedder = InMemoryEmbedder(dimensions=8)
            minimal_indexer = Indexer(
                minimal_store,
                FileLoader(allowed_base_dir=docs),
                embedder=embedder,
                vector_store=minimal_vstore,
            )
            batch_indexer = Indexer(
                batch_store,
                FileLoader(allowed_base_dir=docs),
                embedder=embedder,
                vector_store=batch_vstore,
            )

            r1_min = await minimal_indexer.index_directory(str(docs))
            r1_bat = await batch_indexer.index_directory(str(docs))
            assert r1_min.documents_indexed == r1_bat.documents_indexed == 6
            assert r1_min.vectors_written == r1_bat.vectors_written
            assert r1_min.vectors_deleted == r1_bat.vectors_deleted == 0
            assert len(minimal_store.get_document_id_calls) == 6

            (docs / "doc_1.md").write_text("Edited 1.", encoding="utf-8")
            (docs / "doc_4.md").write_text("Edited 4.", encoding="utf-8")
            minimal_store.get_document_id_calls.clear()

            r2_min = await minimal_indexer.index_directory(str(docs))
            r2_bat = await batch_indexer.index_directory(str(docs))
            assert r2_min.documents_indexed == r2_bat.documents_indexed == 2
            assert r2_min.documents_skipped == r2_bat.documents_skipped == 4
            assert r2_min.vectors_deleted == r2_bat.vectors_deleted == 2
            assert len(minimal_store.get_document_id_calls) == 2
            min_sources = await minimal_store.get_document_sources()
            bat_sources = await batch_store.get_document_sources()
            assert len(min_sources) == len(bat_sources) == 6
            assert set(min_sources.values()) == set(bat_sources.values())
        finally:
            await batch_store.close()

    asyncio.run(run())


def test_benchmark_batched_get_document_ids_beats_per_item_lookups_on_64_file_wave(
    tmp_path: Path,
) -> None:
    """64-file wave resolves prior document IDs faster and with 1 _run call via get_document_ids."""
    wave_size = 64
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(wave_size):
        (docs / f"doc_{i:02d}.md").write_text(f"Wave document {i}.", encoding="utf-8")

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=docs))
            report = await indexer.index_directory(str(docs))
            assert report.documents_indexed == wave_size

            sources = [str((docs / f"doc_{i:02d}.md").resolve()) for i in range(wave_size)]

            run_calls = 0
            orig_run = store._run

            async def _counting_run(fn: Any) -> Any:
                nonlocal run_calls
                run_calls += 1
                return await orig_run(fn)

            store._run = _counting_run  # type: ignore[method-assign]
            try:
                # Warm up once, then compare 5 waves of 64 lookups each.
                iterations = 5
                run_calls = 0
                t0 = time.perf_counter()
                seq_map: dict[str, str] = {}
                for _ in range(iterations):
                    seq_map = {}
                    for src in sources:
                        doc_id = await store.get_document_id(src)
                        if doc_id is not None:
                            seq_map[src] = doc_id
                t_seq = time.perf_counter() - t0
                seq_runs = run_calls

                run_calls = 0
                t0 = time.perf_counter()
                bat_map: dict[str, str] = {}
                for _ in range(iterations):
                    bat_map = await store.get_document_ids(sources)
                t_bat = time.perf_counter() - t0
                bat_runs = run_calls
            finally:
                store._run = orig_run  # type: ignore[method-assign]

            assert bat_map == seq_map
            assert len(bat_map) == wave_size
            assert seq_runs == wave_size * iterations
            assert bat_runs == iterations
            assert t_bat < t_seq
        finally:
            await store.close()

    asyncio.run(run())


def test_index_directory_prefetches_hashes_once_per_wave_with_zero_single_hash_calls(
    tmp_path: Path,
) -> None:
    """Batch-capable stores prefetch hashes once per wave and make zero get_document_hash calls."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(10):
        (docs / f"doc_{i:02d}.md").write_text(f"Initial document {i}.", encoding="utf-8")

    class _CountingHashStore(DelegatingMetadataStore):
        def __init__(self, inner: SQLiteMetadataStore) -> None:
            super().__init__(inner)
            self.get_document_hash_calls: list[str] = []
            self.get_document_hashes_calls: list[list[str]] = []

        async def get_document_hash(self, source: str) -> str | None:
            self.get_document_hash_calls.append(source)
            return await super().get_document_hash(source)

        async def get_document_hashes(self, sources: Iterable[str]) -> dict[str, str]:
            batch = list(sources)
            self.get_document_hashes_calls.append(batch)
            return await super().get_document_hashes(batch)

    async def run() -> None:
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        store = _CountingHashStore(raw_store)
        try:
            indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                max_batch_documents=4,
            )
            # 10 files at max_batch_documents=4 -> 3 waves (4, 4, 2).
            first = await indexer.index_directory(str(docs))
            assert first.documents_indexed == 10
            assert first.documents_skipped == 0
            assert len(store.get_document_hashes_calls) == 3
            assert [len(c) for c in store.get_document_hashes_calls] == [4, 4, 2]
            assert store.get_document_hash_calls == []

            # Unchanged re-index: all 10 skipped via 3 wave prefetches, 0 single lookups.
            store.get_document_hashes_calls.clear()
            second = await indexer.index_directory(str(docs))
            assert second.documents_indexed == 0
            assert second.documents_skipped == 10
            assert len(store.get_document_hashes_calls) == 3
            assert store.get_document_hash_calls == []

            # Edit 3 files across waves -> 3 indexed, 7 skipped, still 3 wave prefetches.
            for idx in (0, 5, 9):
                (docs / f"doc_{idx:02d}.md").write_text(
                    f"Updated document {idx}.", encoding="utf-8"
                )
            store.get_document_hashes_calls.clear()
            third = await indexer.index_directory(str(docs))
            assert third.documents_indexed == 3
            assert third.documents_skipped == 7
            assert len(store.get_document_hashes_calls) == 3
            assert store.get_document_hash_calls == []
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_index_directory_prefetch_handles_relative_symlink_and_custom_loader_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relative/symlinked paths match realpath prefetch; custom doc.source falls back cleanly."""
    real_docs = tmp_path / "real_docs"
    real_docs.mkdir()
    for i in range(4):
        (real_docs / f"doc_{i}.md").write_text(f"Body {i}.", encoding="utf-8")
    link_docs = tmp_path / "link_docs"
    link_docs.symlink_to(real_docs, target_is_directory=True)
    monkeypatch.chdir(tmp_path)

    class _CountingHashStore(DelegatingMetadataStore):
        def __init__(self, inner: SQLiteMetadataStore) -> None:
            super().__init__(inner)
            self.get_document_hash_calls: list[str] = []
            self.get_document_hashes_calls: list[list[str]] = []

        async def get_document_hash(self, source: str) -> str | None:
            self.get_document_hash_calls.append(source)
            return await super().get_document_hash(source)

        async def get_document_hashes(self, sources: Iterable[str]) -> dict[str, str]:
            batch = list(sources)
            self.get_document_hashes_calls.append(batch)
            return await super().get_document_hashes(batch)

    class _CustomSourceLoader:
        @property
        def supported_extensions(self) -> list[str]:
            return [".md"]

        async def load(self, source: str) -> list[Document]:
            p = Path(source)
            return [
                Document(
                    content=p.read_text(encoding="utf-8"),
                    source=f"custom://{p.name}",
                )
            ]

    async def run() -> None:
        # 1. Relative symlinked directory: FileLoader emits realpath sources matching prefetch.
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx_sym", "default")
        store = _CountingHashStore(raw_store)
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=real_docs))
            r1 = await indexer.index_directory("link_docs")
            assert r1.documents_indexed == 4
            assert len(store.get_document_hashes_calls) == 1
            assert store.get_document_hash_calls == []

            r2 = await indexer.index_directory("link_docs")
            assert r2.documents_indexed == 0
            assert r2.documents_skipped == 4
            assert len(store.get_document_hashes_calls) == 2
            assert store.get_document_hash_calls == []
        finally:
            await raw_store.close()

        # 2. Custom loader emitting distinct doc.source strings falls back to get_document_hash.
        raw_custom = await SQLiteMetadataStore.open(tmp_path / "idx_custom", "default")
        custom_store = _CountingHashStore(raw_custom)
        try:
            custom_indexer = Indexer(custom_store, _CustomSourceLoader())
            c1 = await custom_indexer.index_directory(str(real_docs))
            assert c1.documents_indexed == 4
            assert len(custom_store.get_document_hashes_calls) == 1
            assert len(custom_store.get_document_hash_calls) == 4

            custom_store.get_document_hash_calls.clear()
            c2 = await custom_indexer.index_directory(str(real_docs))
            assert c2.documents_indexed == 0
            assert c2.documents_skipped == 4
            assert len(custom_store.get_document_hash_calls) == 4
        finally:
            await raw_custom.close()

    asyncio.run(run())


def test_index_directory_prefetch_error_records_first_error_and_continues_waves(
    tmp_path: Path,
) -> None:
    """If get_document_hashes raises on one wave, later waves still run and first_error raises."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(6):
        (docs / f"doc_{i:02d}.md").write_text(f"Wave doc {i}.", encoding="utf-8")

    class _FailFirstPrefetchStore(DelegatingMetadataStore):
        def __init__(self, inner: SQLiteMetadataStore) -> None:
            super().__init__(inner)
            self.calls = 0

        async def get_document_hashes(self, sources: Iterable[str]) -> dict[str, str]:
            self.calls += 1
            if self.calls == 1:
                raise StorageError("simulated prefetch outage on wave 1")
            return await super().get_document_hashes(sources)

    async def run() -> None:
        raw_store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        store = _FailFirstPrefetchStore(raw_store)
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=docs), max_batch_documents=2)
            with pytest.raises(StorageError, match="simulated prefetch outage on wave 1"):
                await indexer.index_directory(str(docs))

            # Wave 1 failed prefetch (2 docs); waves 2 and 3 (4 docs) still indexed.
            assert store.calls == 3
            assert len(await raw_store.get_document_sources()) == 4

            # Retry indexes the remaining 2 docs and skips the 4 already committed.
            retry = await indexer.index_directory(str(docs))
            assert retry.documents_indexed == 2
            assert retry.documents_skipped == 4
            assert len(await raw_store.get_document_sources()) == 6
        finally:
            await raw_store.close()

    asyncio.run(run())


def test_index_directory_minimal_store_falls_back_to_get_document_hash(tmp_path: Path) -> None:
    """Non-batch stores fall back to get_document_hash with exact incremental parity."""
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(6):
        (docs / f"doc_{i}.md").write_text(f"Minimal body {i}.", encoding="utf-8")

    class _MinimalHashCountingStore(RefusingMetadataStore):
        def __init__(self) -> None:
            self._docs: dict[str, tuple[str, str]] = {}
            self._chunks: dict[str, list[Chunk]] = {}
            self._manifest: Any = None
            self.get_document_hash_calls: list[str] = []

        async def get_document_hash(self, source: str) -> str | None:
            self.get_document_hash_calls.append(source)
            entry = self._docs.get(source)
            return entry[1] if entry is not None else None

        async def get_document_id(self, source: str) -> str | None:
            entry = self._docs.get(source)
            return entry[0] if entry is not None else None

        async def get_document_sources(self) -> dict[str, str]:
            return {doc_id: src for src, (doc_id, _) in self._docs.items()}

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
            old = self._docs.get(source)
            if old is not None:
                self._chunks.pop(old[0], None)
            self._docs[source] = (document_id, content_hash)
            self._chunks[document_id] = list(chunks)

        async def get_manifest(self) -> Any:
            return self._manifest

    async def run() -> None:
        mstore = _MinimalHashCountingStore()
        assert not isinstance(mstore, BatchMetadataStoreProtocol)
        indexer = Indexer(mstore, FileLoader(allowed_base_dir=docs), max_batch_documents=3)

        r1 = await indexer.index_directory(str(docs))
        assert r1.documents_indexed == 6
        assert r1.documents_skipped == 0
        assert len(mstore.get_document_hash_calls) == 6

        mstore.get_document_hash_calls.clear()
        (docs / "doc_2.md").write_text("Edited body 2.", encoding="utf-8")
        r2 = await indexer.index_directory(str(docs))
        assert r2.documents_indexed == 1
        assert r2.documents_skipped == 5
        assert len(mstore.get_document_hash_calls) == 6

    asyncio.run(run())


def test_benchmark_batched_get_document_hashes_beats_per_item_lookups_on_64_file_wave(
    tmp_path: Path,
) -> None:
    """64-file wave resolves document hashes faster and with 1 _run call via get_document_hashes."""
    wave_size = 64
    docs = tmp_path / "docs"
    docs.mkdir()
    for i in range(wave_size):
        (docs / f"doc_{i:02d}.md").write_text(f"Hash wave document {i}.", encoding="utf-8")

    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=docs))
            report = await indexer.index_directory(str(docs))
            assert report.documents_indexed == wave_size

            sources = [str((docs / f"doc_{i:02d}.md").resolve()) for i in range(wave_size)]

            run_calls = 0
            orig_run = store._run

            async def _counting_run(fn: Any) -> Any:
                nonlocal run_calls
                run_calls += 1
                return await orig_run(fn)

            store._run = _counting_run  # type: ignore[method-assign]
            try:
                iterations = 5
                run_calls = 0
                t0 = time.perf_counter()
                seq_map: dict[str, str] = {}
                for _ in range(iterations):
                    seq_map = {}
                    for src in sources:
                        doc_hash = await store.get_document_hash(src)
                        if doc_hash is not None:
                            seq_map[src] = doc_hash
                t_seq = time.perf_counter() - t0
                seq_runs = run_calls

                run_calls = 0
                t0 = time.perf_counter()
                bat_map: dict[str, str] = {}
                for _ in range(iterations):
                    bat_map = await store.get_document_hashes(sources)
                t_bat = time.perf_counter() - t0
                bat_runs = run_calls
            finally:
                store._run = orig_run  # type: ignore[method-assign]

            assert bat_map == seq_map
            assert len(bat_map) == wave_size
            assert seq_runs == wave_size * iterations
            assert bat_runs == iterations
            assert t_bat < t_seq
        finally:
            await store.close()

    asyncio.run(run())
