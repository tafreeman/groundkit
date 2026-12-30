"""Tests for document and collection deletion (Indexer, delete_collection, grk delete)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType

import pytest

from groundkit import indexer as indexer_module
from groundkit import snapshots
from groundkit._cli_common import dense_store_path
from groundkit.cli import main
from groundkit.config import RetrievalConfig
from groundkit.contracts import Chunk, Document, EmbeddingIdentity
from groundkit.errors import ConfigurationError, StorageError
from groundkit.index.dense import InMemoryVectorStore, LanceDBVectorStore
from groundkit.index.metadata import SQLiteMetadataStore
from groundkit.indexer import (
    CollectionDeleteReport,
    DeleteReport,
    Indexer,
    delete_collection,
)
from groundkit.ingestion.loaders import FileLoader
from groundkit.providers.embeddings import InMemoryEmbedder
from groundkit.retrieval.search import Retriever
from groundkit.runtime import CollectionRuntime
from metadata_store_doubles import RefusingMetadataStore

_DIMS = 8


class _FailingDeleteVectorStore(InMemoryVectorStore):
    """Vector store whose delete() raises StorageError to test dense-first ordering."""

    async def delete(self, document_id: str) -> int:
        raise StorageError(f"simulated vector delete failure for {document_id}")


class _FakeSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, str | int | float] = {}

    def set_attributes(self, attributes: Mapping[str, str | int | float]) -> None:
        self.attributes.update(attributes)

    def __enter__(self) -> _FakeSpan:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        return None


class _FakeTracer:
    def __init__(self) -> None:
        self.spans: list[_FakeSpan] = []

    def start_as_current_span(self, name: str) -> _FakeSpan:
        span = _FakeSpan(name)
        self.spans.append(span)
        return span


# ── Indexer.delete_source / Indexer.delete_document (BM25-only) ──────────


def test_bm25_delete_source_and_delete_document(tmp_path: Path) -> None:
    async def run() -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        alpha = docs / "alpha.md"
        beta = docs / "beta.md"
        alpha.write_text("Zephyr turbine telemetry specification.", encoding="utf-8")
        beta.write_text("Quantum lattice cryogenic calibration.", encoding="utf-8")

        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=docs), collection="default")
            await indexer.index_directory(str(docs))

            # Delete alpha by source path
            report = await indexer.delete_source(str(alpha))
            assert isinstance(report, DeleteReport)
            assert report.documents_deleted == 1
            assert report.chunks_deleted >= 1
            assert report.vectors_deleted == 0
            assert report.snapshots_deleted == 0

            retriever = await Retriever.open(store)
            assert (await retriever.search("Zephyr turbine")).total_results == 0
            assert (await retriever.search("Quantum lattice")).total_results == 1

            # Delete beta by document_id using delete-only Indexer
            sources = await store.get_document_sources()
            assert len(sources) == 1
            beta_id = next(iter(sources))

            del_indexer = Indexer.for_deletion(store, collection="default")
            report2 = await del_indexer.delete_document(beta_id)
            assert report2.documents_deleted == 1
            assert report2.chunks_deleted >= 1
            assert report2.vectors_deleted == 0
            assert report2.snapshots_deleted == 0
            assert await store.get_document_sources() == {}
            assert await store.get_chunks() == []
        finally:
            await store.close()

    asyncio.run(run())


def test_collection_runtime_rebuilds_bm25_after_delete(tmp_path: Path) -> None:
    """An active CollectionRuntime detects the generation bump and rebuilds BM25Index."""

    async def run() -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        alpha = docs / "alpha.md"
        beta = docs / "beta.md"
        alpha.write_text("Obsidian monolith basalt formation.", encoding="utf-8")
        beta.write_text("Alabaster marble quarry notes.", encoding="utf-8")

        idx_dir = tmp_path / "idx"
        store = await SQLiteMetadataStore.open(idx_dir, "docs")
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=docs), collection="docs")
            await indexer.index_directory(str(docs))

            runtime = await CollectionRuntime.open(idx_dir, "docs", RetrievalConfig())
            try:
                first = await runtime.acquire()
                assert (await first.retriever.search("Obsidian monolith")).total_results == 1

                await indexer.delete_source(str(alpha))

                second = await runtime.acquire()
                assert (await second.retriever.search("Obsidian monolith")).total_results == 0
                assert (await second.retriever.search("Alabaster marble")).total_results == 1
            finally:
                await runtime.aclose()
        finally:
            await store.close()

    asyncio.run(run())


# ── Dense-bound deletion without live embedder ───────────────────────────


def test_dense_delete_without_embedder_removes_vectors_and_sqlite(tmp_path: Path) -> None:
    async def run() -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        alpha = docs / "alpha.md"
        beta = docs / "beta.md"
        alpha.write_text("Hyperbolic paraboloid architecture.", encoding="utf-8")
        beta.write_text("Geodesic dome tension struts.", encoding="utf-8")

        idx_dir = tmp_path / "idx"
        store = await SQLiteMetadataStore.open(idx_dir, "densecol")
        vector_store = await LanceDBVectorStore.open(dense_store_path(idx_dir, "densecol"))
        embedder = InMemoryEmbedder(dimensions=_DIMS)
        try:
            ingest_indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                embedder=embedder,
                vector_store=vector_store,
                collection="densecol",
            )
            await ingest_indexer.index_directory(str(docs))

            # Construct delete-only Indexer with NO embedder
            del_indexer = Indexer.for_deletion(
                store, vector_store=vector_store, collection="densecol"
            )
            report = await del_indexer.delete_source(str(alpha))
            assert report.documents_deleted == 1
            assert report.chunks_deleted >= 1
            assert report.vectors_deleted == report.chunks_deleted
            assert report.snapshots_deleted == 0

            # Confirm zero orphan vectors for alpha remain in LanceDB
            query_vec = (await embedder.embed(["Hyperbolic paraboloid"]))[0]
            remaining = await vector_store.search(query_vec, top_k=100)
            remaining_sources = await store.get_document_sources()
            assert len(remaining_sources) == 1
            beta_id = next(iter(remaining_sources))
            assert all(chunk.document_id == beta_id for chunk, _ in remaining)
        finally:
            await store.close()

    asyncio.run(run())


def test_dense_delete_refused_without_vector_store(tmp_path: Path) -> None:
    async def run() -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        alpha = docs / "alpha.md"
        alpha.write_text("Manifest-bound document.", encoding="utf-8")

        store = await SQLiteMetadataStore.open(tmp_path / "idx", "densecol")
        vector_store = InMemoryVectorStore()
        embedder = InMemoryEmbedder(dimensions=_DIMS)
        try:
            ingest_indexer = Indexer(
                store,
                FileLoader(allowed_base_dir=docs),
                embedder=embedder,
                vector_store=vector_store,
            )
            await ingest_indexer.index_source(str(alpha))
            doc_id = next(iter(await store.get_document_sources()))

            bm25_only = Indexer.for_deletion(store)
            with pytest.raises(ConfigurationError, match="vector store"):
                await bm25_only.delete_source(str(alpha))
            with pytest.raises(ConfigurationError, match="vector store"):
                await bm25_only.delete_document(doc_id)

            # Nothing was deleted
            assert len(await store.get_document_sources()) == 1
        finally:
            await store.close()

    asyncio.run(run())


def test_dense_first_ordering_preserves_sqlite_and_snapshot_on_vector_failure(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        idx_dir = tmp_path / "idx"
        snap_dir = snapshots.snapshot_dir_for(idx_dir, "docs")
        snap_dir.mkdir(parents=True)

        store = await SQLiteMetadataStore.open(idx_dir, "docs")
        failing_vs = _FailingDeleteVectorStore()
        try:
            url = "https://example.com/retired"
            doc = Document(source=url, content="Retired page body", source_class="snapshot")
            chunk = Chunk(
                document_id=doc.document_id,
                chunk_index=0,
                content=doc.content,
                start_offset=0,
                end_offset=len(doc.content),
                metadata={},
            )
            await store.write_manifest(
                EmbeddingIdentity(provider="inmemory", model_name="test", dimensions=_DIMS)
            )
            await store.replace_document(
                source=doc.source,
                document_id=doc.document_id,
                content_hash="hash1",
                chunks=[chunk],
                source_class="snapshot",
            )
            snap_file = snapshots.snapshot_path_for(snap_dir, doc.document_id)
            snap_file.write_text(doc.content, encoding="utf-8")

            del_indexer = Indexer.for_deletion(
                store, vector_store=failing_vs, snapshot_dir=snap_dir
            )
            with pytest.raises(StorageError, match="simulated vector delete failure"):
                await del_indexer.delete_source(url)

            # SQLite row and snapshot must remain untouched because dense delete failed first
            assert await store.get_document_id(url) == doc.document_id
            assert snap_file.exists()
        finally:
            await store.close()

    asyncio.run(run())


def test_delete_only_indexer_refuses_ingest_and_bad_pair(tmp_path: Path) -> None:
    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            # Embedder without vector_store is always rejected even when loader=None
            with pytest.raises(ConfigurationError):
                Indexer(store, loader=None, embedder=InMemoryEmbedder(dimensions=_DIMS))

            del_indexer = Indexer.for_deletion(store)
            with pytest.raises(ConfigurationError, match="delete-only"):
                await del_indexer.index_source(str(tmp_path / "a.md"))
            with pytest.raises(ConfigurationError, match="delete-only"):
                await del_indexer.index_directory(str(tmp_path))
        finally:
            await store.close()

    asyncio.run(run())


# ── URL document deletion and snapshot cleanup ───────────────────────────


def test_url_delete_source_removes_snapshot_and_counts_it(tmp_path: Path) -> None:
    async def run() -> None:
        idx_dir = tmp_path / "idx"
        snap_dir = snapshots.snapshot_dir_for(idx_dir, "web")
        snap_dir.mkdir(parents=True)

        store = await SQLiteMetadataStore.open(idx_dir, "web")
        try:
            url = "https://docs.example.com/v1/guide"
            doc = Document(
                source=url,
                content="Remote documentation text.",
                source_class="snapshot",
            )
            chunk = Chunk(
                document_id=doc.document_id,
                chunk_index=0,
                content=doc.content,
                start_offset=0,
                end_offset=len(doc.content),
                metadata={},
            )
            await store.replace_document(
                source=doc.source,
                document_id=doc.document_id,
                content_hash="urlhash",
                chunks=[chunk],
                source_class="snapshot",
            )
            snap_file = snapshots.snapshot_path_for(snap_dir, doc.document_id)
            snap_file.write_text(doc.content, encoding="utf-8")

            del_indexer = Indexer.for_deletion(store, collection="web", snapshot_dir=snap_dir)
            report = await del_indexer.delete_source(url)
            assert report == DeleteReport(
                documents_deleted=1,
                chunks_deleted=1,
                vectors_deleted=0,
                snapshots_deleted=1,
            )
            assert not snap_file.exists()
            assert await store.get_document_id(url) is None
        finally:
            await store.close()

    asyncio.run(run())


# ── Missing targets and minimal store protocol fallback ──────────────────


def test_delete_missing_targets_fail_closed(tmp_path: Path) -> None:
    async def run() -> None:
        store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
        try:
            del_indexer = Indexer.for_deletion(store)
            with pytest.raises(ConfigurationError, match="must not be empty"):
                await del_indexer.delete_source("   ")
            with pytest.raises(ConfigurationError, match="must not be empty"):
                await del_indexer.delete_document("   ")
            with pytest.raises(ConfigurationError, match="no indexed document found"):
                await del_indexer.delete_source(str(tmp_path / "missing.md"))
            with pytest.raises(ConfigurationError, match="no indexed document found"):
                await del_indexer.delete_document("nonexistent-doc-id")

            # Credential in missing URL must be sanitized in error message
            with pytest.raises(ConfigurationError) as exc_info:
                await del_indexer.delete_source("https://user:supersecret@example.com/page")
            assert "supersecret" not in str(exc_info.value)
        finally:
            await store.close()

    asyncio.run(run())


def test_delete_document_works_with_minimal_metadata_store_double() -> None:
    """Falls back to get_document_sources() when store lacks DocumentRecordStoreProtocol."""

    class _DeletingDouble(RefusingMetadataStore):
        def __init__(self) -> None:
            self._docs: dict[str, str] = {"doc-1": "docs/a.md"}

        async def get_manifest(self) -> None:
            return None

        async def get_document_sources(self) -> dict[str, str]:
            return dict(self._docs)

        async def delete_document(self, document_id: str) -> int:
            if document_id in self._docs:
                del self._docs[document_id]
                return 2
            return 0

    async def run() -> None:
        double = _DeletingDouble()
        del_indexer = Indexer.for_deletion(double)
        with pytest.raises(ConfigurationError, match="no indexed document found"):
            await del_indexer.delete_document("missing-id")
        report = await del_indexer.delete_document("doc-1")
        assert report.documents_deleted == 1
        assert report.chunks_deleted == 2

    asyncio.run(run())


# ── delete_collection helper ─────────────────────────────────────────────


def test_delete_collection_removes_all_artifacts_and_preserves_siblings(tmp_path: Path) -> None:
    idx_dir = tmp_path / "idx"

    async def seed() -> None:
        for col in ("target", "sibling"):
            store = await SQLiteMetadataStore.open(idx_dir, col)
            await store.close()
            lance_dir = dense_store_path(idx_dir, col)
            lance_dir.mkdir(parents=True, exist_ok=True)
            (lance_dir / "data.bin").write_bytes(b"vectors")
            snap_dir = snapshots.snapshot_dir_for(idx_dir, col)
            snap_dir.mkdir(parents=True, exist_ok=True)
            (snap_dir / "doc1").write_text("snapshot", encoding="utf-8")
        # Create WAL and SHM sidecars for target
        (idx_dir / "target.sqlite3-wal").write_bytes(b"wal")
        (idx_dir / "target.sqlite3-shm").write_bytes(b"shm")

    asyncio.run(seed())

    report = delete_collection(idx_dir, "target")
    assert isinstance(report, CollectionDeleteReport)
    assert report.collection == "target"
    assert set(report.removed_artifacts) == {
        "target.sqlite3",
        "target.sqlite3-wal",
        "target.sqlite3-shm",
        "target.lance",
        "target.snapshots",
    }

    # Target artifacts are all gone
    assert not (idx_dir / "target.sqlite3").exists()
    assert not (idx_dir / "target.sqlite3-wal").exists()
    assert not (idx_dir / "target.sqlite3-shm").exists()
    assert not dense_store_path(idx_dir, "target").exists()
    assert not snapshots.snapshot_dir_for(idx_dir, "target").exists()

    # Sibling collection is completely untouched
    assert (idx_dir / "sibling.sqlite3").exists()
    assert (dense_store_path(idx_dir, "sibling") / "data.bin").exists()
    assert (snapshots.snapshot_dir_for(idx_dir, "sibling") / "doc1").exists()


def test_delete_collection_can_be_retried_after_a_partial_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    idx_dir = tmp_path / "idx"

    async def seed() -> None:
        store = await SQLiteMetadataStore.open(idx_dir, "target")
        await store.close()

    asyncio.run(seed())
    snap_dir = snapshots.snapshot_dir_for(idx_dir, "target")
    snap_dir.mkdir(parents=True)
    (snap_dir / "doc1").write_text("snapshot", encoding="utf-8")

    def refuse(path: Path) -> None:
        raise PermissionError(13, "Permission denied", str(path))

    with monkeypatch.context() as mp:
        mp.setattr("groundkit.indexer.shutil.rmtree", refuse)
        with pytest.raises(StorageError, match="Permission denied"):
            delete_collection(idx_dir, "target")
    assert (idx_dir / "target.sqlite3").exists()

    report = delete_collection(idx_dir, "target")
    assert set(report.removed_artifacts) >= {"target.snapshots", "target.sqlite3"}
    assert list(idx_dir.iterdir()) == []


def test_delete_collection_fails_closed_on_missing_or_traversal_or_symlink(
    tmp_path: Path,
) -> None:
    idx_dir = tmp_path / "idx"

    # Missing directory / missing collection -> ConfigurationError, no files created
    with pytest.raises(ConfigurationError, match="does not exist"):
        delete_collection(idx_dir, "missing")
    assert not idx_dir.exists()

    # Traversal names -> ConfigurationError, no files created
    for bad_name in ("../escape", "a/b", "", ".."):
        with pytest.raises(ConfigurationError):
            delete_collection(idx_dir, bad_name)
    assert not idx_dir.exists()

    # Symlinked artifact pointing outside index_dir -> refused before deleting anything
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "keep.txt"
    secret.write_text("do not delete", encoding="utf-8")

    async def seed_symlink() -> None:
        store = await SQLiteMetadataStore.open(idx_dir, "symcol")
        await store.close()

    asyncio.run(seed_symlink())
    (idx_dir / "symcol.lance").symlink_to(outside, target_is_directory=True)

    with pytest.raises(ConfigurationError, match="symlink"):
        delete_collection(idx_dir, "symcol")

    # Neither outside nor sqlite3 was touched
    assert secret.exists()
    assert (idx_dir / "symcol.sqlite3").exists()


# ── CLI `grk delete` end-to-end ──────────────────────────────────────────


def test_cli_delete_local_file_and_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    alpha = docs / "alpha.md"
    beta = docs / "beta.md"
    alpha.write_text("Saffron cardamom spice blend.", encoding="utf-8")
    beta.write_text("Cinnamon nutmeg baking recipe.", encoding="utf-8")
    idx = str(tmp_path / "idx")

    assert main(["ingest", str(docs), "--index-dir", idx]) == 0
    capsys.readouterr()

    assert main(["delete", str(alpha), "--index-dir", idx, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["documents_deleted"] == 1
    assert payload["chunks_deleted"] >= 1
    assert payload["vectors_deleted"] == 0
    assert payload["snapshots_deleted"] == 0

    assert main(["search", "Saffron cardamom", "--index-dir", idx, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total_results"] == 0

    assert main(["search", "Cinnamon nutmeg", "--index-dir", idx, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["total_results"] == 1


def test_cli_delete_dense_by_document_id_without_embedder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    alpha = docs / "alpha.md"
    alpha.write_text("Dense vector search lifecycle test.", encoding="utf-8")
    idx = tmp_path / "idx"

    assert (
        main(
            [
                "ingest",
                str(alpha),
                "--index-dir",
                str(idx),
                "--collection",
                "densecol",
                "--dense",
                "--embed-provider",
                "inmemory",
            ]
        )
        == 0
    )
    capsys.readouterr()

    async def get_doc_id() -> str:
        store = await SQLiteMetadataStore.open(idx, "densecol")
        try:
            sources = await store.get_document_sources()
            return next(iter(sources))
        finally:
            await store.close()

    doc_id = asyncio.run(get_doc_id())

    # No --embed-* flags, no embedding provider running
    assert (
        main(
            [
                "delete",
                "--document-id",
                doc_id,
                "--index-dir",
                str(idx),
                "--collection",
                "densecol",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "1 document" in out
    assert "vectors" in out

    assert (
        main(
            [
                "search",
                "Dense vector search",
                "--index-dir",
                str(idx),
                "--collection",
                "densecol",
                "--mode",
                "dense",
                "--embed-provider",
                "inmemory",
                "--json",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["total_results"] == 0


def test_cli_delete_url_removes_snapshot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "idx"
    snap_dir = snapshots.snapshot_dir_for(idx, "docs")
    snap_dir.mkdir(parents=True)
    url = "https://example.com/old-page"

    async def seed_url() -> Path:
        store = await SQLiteMetadataStore.open(idx, "docs")
        try:
            doc = Document(
                source=url,
                content="Retired documentation page.",
                source_class="snapshot",
            )
            chunk = Chunk(
                document_id=doc.document_id,
                chunk_index=0,
                content=doc.content,
                start_offset=0,
                end_offset=len(doc.content),
                metadata={},
            )
            await store.replace_document(
                source=doc.source,
                document_id=doc.document_id,
                content_hash="h",
                chunks=[chunk],
                source_class="snapshot",
            )
            snap_file = snapshots.snapshot_path_for(snap_dir, doc.document_id)
            snap_file.write_text(doc.content, encoding="utf-8")
            return snap_file
        finally:
            await store.close()

    snap_file = asyncio.run(seed_url())
    assert snap_file.exists()

    assert main(["delete", url, "--index-dir", str(idx), "--collection", "docs"]) == 0
    out = capsys.readouterr().out
    assert "1 document" in out
    assert "1 snapshot" in out
    assert not snap_file.exists()


def test_cli_drop_collection_requires_yes_and_removes_artifacts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Collection teardown test.", encoding="utf-8")
    idx = tmp_path / "idx"

    assert (
        main(
            [
                "ingest",
                str(docs),
                "--index-dir",
                str(idx),
                "--collection",
                "dropme",
                "--dense",
                "--embed-provider",
                "inmemory",
            ]
        )
        == 0
    )
    assert main(["ingest", str(docs), "--index-dir", str(idx), "--collection", "keepme"]) == 0
    capsys.readouterr()

    # Without --yes: exits non-zero and leaves all files untouched
    assert (
        main(["delete", "--index-dir", str(idx), "--collection", "dropme", "--drop-collection"])
        == 1
    )
    assert "--yes" in capsys.readouterr().err
    assert (idx / "dropme.sqlite3").exists()
    assert dense_store_path(idx, "dropme").exists()

    # With --yes: removes dropme artifacts and keeps sibling intact
    assert (
        main(
            [
                "delete",
                "--index-dir",
                str(idx),
                "--collection",
                "dropme",
                "--drop-collection",
                "--yes",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["collection"] == "dropme"
    assert "dropme.sqlite3" in payload["removed_artifacts"]
    assert "dropme.lance" in payload["removed_artifacts"]
    assert not (idx / "dropme.sqlite3").exists()
    assert not dense_store_path(idx, "dropme").exists()
    assert (idx / "keepme.sqlite3").exists()

    # Text output for dropping keepme
    assert (
        main(
            [
                "delete",
                "--index-dir",
                str(idx),
                "--collection",
                "keepme",
                "--drop-collection",
                "--yes",
            ]
        )
        == 0
    )
    assert "deleted collection 'keepme'" in capsys.readouterr().out
    assert not (idx / "keepme.sqlite3").exists()


def test_cli_delete_invalid_flags_and_missing_collection(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "idx"

    # Neither source nor --document-id
    assert main(["delete", "--index-dir", str(idx)]) == 1
    assert capsys.readouterr().err

    # Both source and --document-id
    assert main(["delete", "a.md", "--document-id", "id1", "--index-dir", str(idx)]) == 1
    assert capsys.readouterr().err

    # --yes without --drop-collection
    assert main(["delete", "a.md", "--yes", "--index-dir", str(idx)]) == 1
    assert capsys.readouterr().err

    # --drop-collection combined with source
    assert main(["delete", "a.md", "--drop-collection", "--yes", "--index-dir", str(idx)]) == 1
    assert capsys.readouterr().err

    # Missing collection fails closed and creates no files
    assert main(["delete", "a.md", "--index-dir", str(idx), "--collection", "nope"]) == 1
    assert "does not exist" in capsys.readouterr().err
    assert not idx.exists()


# ── Telemetry privacy: no raw paths or URLs on delete spans ──────────────


def test_delete_spans_attach_only_allowlisted_attributes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracer = _FakeTracer()
    monkeypatch.setattr(indexer_module, "tracer", tracer)

    sentinel_path_part = "zzz-secret-delete-path-9a8b7c"
    sentinel_url = f"https://example.com/{sentinel_path_part}/doc"

    async def run() -> None:
        docs = tmp_path / sentinel_path_part
        docs.mkdir()
        f = docs / "note.md"
        f.write_text("Telemetry privacy check content.", encoding="utf-8")

        store = await SQLiteMetadataStore.open(tmp_path / "idx", "mycol")
        try:
            indexer = Indexer(store, FileLoader(allowed_base_dir=docs), collection="mycol")
            await indexer.index_source(str(f))
            tracer.spans.clear()

            await indexer.delete_source(str(f))
            assert len(tracer.spans) == 1
            span = tracer.spans[0]
            assert span.name == "groundkit.delete.delete_source"
            assert span.attributes["groundkit.collection"] == "mycol"
            assert span.attributes["groundkit.document_count"] == 1
            assert int(span.attributes["groundkit.chunk_count"]) >= 1

            # Trigger failure span with URL sentinel
            with pytest.raises(ConfigurationError):
                await indexer.delete_source(sentinel_url)
            err_span = tracer.spans[1]
            assert err_span.name == "groundkit.delete.delete_source"
            assert err_span.attributes["groundkit.failure_kind"] == "ConfigurationError"

            # Trigger delete_document failure span
            with pytest.raises(ConfigurationError):
                await indexer.delete_document("missing-doc-id")
            doc_err_span = tracer.spans[2]
            assert doc_err_span.name == "groundkit.delete.delete_document"
            assert doc_err_span.attributes["groundkit.failure_kind"] == "ConfigurationError"

            for recorded in tracer.spans:
                for key, val in recorded.attributes.items():
                    assert sentinel_path_part not in key
                    assert sentinel_path_part not in str(val)
        finally:
            await store.close()

    asyncio.run(run())
