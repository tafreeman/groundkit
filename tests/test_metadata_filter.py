"""End-to-end tests for equality metadata_filter across BM25, dense, hybrid, service, and CLI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mcp import Client
from pydantic import ValidationError

from groundkit._cli_common import dense_store_path
from groundkit.answer import AnswerPipeline
from groundkit.cli import main
from groundkit.contracts import Chunk, SearchResponse
from groundkit.errors import SynthesisError
from groundkit.index.bm25 import BM25Index
from groundkit.index.dense import InMemoryVectorStore, LanceDBVectorStore
from groundkit.index.filtering import matches_filter
from groundkit.index.metadata import SQLiteMetadataStore
from groundkit.indexer import Indexer
from groundkit.ingestion.loaders import FileLoader
from groundkit.providers.embeddings import InMemoryEmbedder
from groundkit.providers.synthesis import Synthesizer
from groundkit.retrieval.search import Retriever
from groundkit.runtime import CollectionRegistry
from groundkit.service.api import VALIDATION_ERROR_KIND, create_app
from groundkit.service.mcp_server import build_mcp_server, list_tool_definitions
from groundkit.service.schemas import (
    MAX_METADATA_FILTER_KEY_LEN,
    MAX_METADATA_FILTER_KEYS,
    MAX_METADATA_FILTER_VALUE_LEN,
    SearchRequest,
)
from groundkit.service.tools import ServiceContext


def _chunk(
    chunk_id: str,
    content: str,
    *,
    document_id: str = "doc-1",
    chunk_index: int = 0,
    metadata: dict[str, Any] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        content=content,
        start_offset=0,
        end_offset=len(content),
        metadata=metadata or {},
    )


class _ScriptedChat:
    def __init__(self, completion: str = "[1] Retry policy uses exponential backoff.") -> None:
        self._completion = completion

    @property
    def provider(self) -> str:
        return "scripted"

    @property
    def model_name(self) -> str:
        return "scripted-v1"

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        return self._completion


class TestMatchesFilterHelper:
    def test_none_and_empty_match_everything(self) -> None:
        assert matches_filter({}, None) is True
        assert matches_filter({}, {}) is True
        assert matches_filter({"file_extension": ".md"}, None) is True
        assert matches_filter({"file_extension": ".md"}, {}) is True

    def test_single_and_multi_key_equality(self) -> None:
        meta = {"file_extension": ".md", "team": "platform", "version": 2, "published": True}
        assert matches_filter(meta, {"file_extension": ".md"}) is True
        assert matches_filter(meta, {"file_extension": ".md", "team": "platform"}) is True
        assert matches_filter(meta, {"version": 2, "published": True}) is True
        assert matches_filter(meta, {"file_extension": ".txt"}) is False
        assert matches_filter(meta, {"file_extension": ".md", "missing": "x"}) is False


class TestBM25MetadataFilter:
    def test_filters_before_top_k_so_eligible_matches_are_not_truncated(self) -> None:
        # Three high-scoring .txt chunks plus two lower-scoring .md chunks.
        # Asking for top_k=2 with file_extension=.md must still return both .md chunks.
        chunks = [
            _chunk("txt-1", "retry retry retry retry policy", metadata={"file_extension": ".txt"}),
            _chunk("txt-2", "retry retry retry policy", metadata={"file_extension": ".txt"}),
            _chunk("txt-3", "retry retry policy", metadata={"file_extension": ".txt"}),
            _chunk("md-1", "retry policy overview", metadata={"file_extension": ".md"}),
            _chunk("md-2", "retry guidance", metadata={"file_extension": ".md"}),
        ]
        index = BM25Index()
        index.index_chunks(chunks)

        filtered = index.search("retry policy", top_k=2, metadata_filter={"file_extension": ".md"})
        assert [c.chunk_id for c, _ in filtered] == ["md-1", "md-2"]

    def test_multi_key_and_missing_key_and_noop(self) -> None:
        chunks = [
            _chunk("c1", "retry policy", metadata={"file_extension": ".md", "team": "core"}),
            _chunk("c2", "retry policy", metadata={"file_extension": ".md", "team": "ml"}),
            _chunk("c3", "retry policy", metadata={"file_extension": ".txt", "team": "core"}),
        ]
        index = BM25Index()
        index.index_chunks(chunks)

        unfiltered = index.search("retry policy", top_k=5)
        assert index.search("retry policy", top_k=5, metadata_filter=None) == unfiltered
        assert index.search("retry policy", top_k=5, metadata_filter={}) == unfiltered

        both = index.search(
            "retry policy",
            top_k=5,
            metadata_filter={"file_extension": ".md", "team": "core"},
        )
        assert [c.chunk_id for c, _ in both] == ["c1"]

        none_match = index.search("retry policy", top_k=5, metadata_filter={"absent": "val"})
        assert none_match == []


async def _seed_mixed_collection(
    tmp_path: Path, *, dense: bool = True
) -> tuple[Path, Path, InMemoryEmbedder | None]:
    """Ingest two .md files and two .txt files into one collection."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "runbook.md").write_text(
        "Retry policy for service calls uses bounded exponential backoff.",
        encoding="utf-8",
    )
    (corpus / "guide.md").write_text(
        "Retry policy guidelines explain jitter and deadline budgets.",
        encoding="utf-8",
    )
    (corpus / "notes.txt").write_text(
        "Retry policy retry policy retry policy raw scratch notes.",
        encoding="utf-8",
    )
    (corpus / "log.txt").write_text(
        "Retry policy retry policy operational log excerpt.",
        encoding="utf-8",
    )

    index_dir = tmp_path / "index"
    store = await SQLiteMetadataStore.open(index_dir, "default")
    embedder = InMemoryEmbedder(dimensions=768) if dense else None
    vector_store = (
        await LanceDBVectorStore.open(dense_store_path(index_dir, "default")) if dense else None
    )
    try:
        indexer = Indexer(
            store,
            FileLoader(allowed_base_dir=corpus),
            embedder=embedder,
            vector_store=vector_store,
            collection="default",
        )
        await indexer.index_directory(str(corpus))
    finally:
        await store.close()
    return index_dir, corpus, embedder


class TestRetrieverMetadataFilter:
    def test_bm25_dense_and_hybrid_never_leak_excluded_chunks(self, tmp_path: Path) -> None:
        async def run() -> None:
            index_dir, _corpus, embedder = await _seed_mixed_collection(tmp_path, dense=True)
            assert embedder is not None
            store = await SQLiteMetadataStore.open(index_dir, "default")
            vector_store = await LanceDBVectorStore.open(dense_store_path(index_dir, "default"))
            try:
                retriever = await Retriever.open(
                    store,
                    embedder=embedder,
                    vector_store=vector_store,
                    collection="default",
                )

                # Unfiltered returns .txt chunks (higher term frequency for "retry policy").
                unfiltered_bm25 = await retriever.search("retry policy", top_k=2, mode="bm25")
                assert any(r.source.endswith(".txt") for r in unfiltered_bm25.results)

                for mode in ("bm25", "dense", "hybrid"):
                    resp = await retriever.search(
                        "retry policy",
                        top_k=2,
                        mode=mode,
                        metadata_filter={"file_extension": ".md"},
                    )
                    assert len(resp.results) == 2
                    assert all(r.source.endswith(".md") for r in resp.results), (
                        f"mode={mode} leaked non-.md result: {[r.source for r in resp.results]}"
                    )

                    empty = await retriever.search(
                        "retry policy",
                        top_k=2,
                        mode=mode,
                        metadata_filter={"file_extension": ".rst"},
                    )
                    assert empty.results == []
            finally:
                await store.close()

        asyncio.run(run())

    def test_in_memory_vector_store_and_hybrid_parity(self, tmp_path: Path) -> None:
        async def run() -> None:
            corpus = tmp_path / "corpus"
            corpus.mkdir()
            (corpus / "a.md").write_text("Retry policy for markdown docs.", encoding="utf-8")
            (corpus / "b.txt").write_text("Retry policy retry policy in text.", encoding="utf-8")

            store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
            embedder = InMemoryEmbedder()
            vector_store = InMemoryVectorStore()
            try:
                indexer = Indexer(
                    store,
                    FileLoader(allowed_base_dir=corpus),
                    embedder=embedder,
                    vector_store=vector_store,
                )
                await indexer.index_directory(str(corpus))
                retriever = await Retriever.open(
                    store, embedder=embedder, vector_store=vector_store
                )
                resp = await retriever.search(
                    "retry policy",
                    top_k=5,
                    mode="hybrid",
                    metadata_filter={"file_extension": ".md"},
                )
                assert len(resp.results) == 1
                assert resp.results[0].source.endswith("a.md")
            finally:
                await store.close()

        asyncio.run(run())


class TestAnswerPipelineMetadataFilter:
    def test_forwards_metadata_filter_to_search_and_fails_closed_when_empty(
        self, tmp_path: Path
    ) -> None:
        async def run() -> None:
            index_dir, _corpus, _embedder = await _seed_mixed_collection(tmp_path, dense=False)
            store = await SQLiteMetadataStore.open(index_dir, "default")
            try:
                retriever = await Retriever.open(store)
                pipeline = AnswerPipeline(retriever.search, Synthesizer(_ScriptedChat()))

                report = await pipeline.answer(
                    "What is the retry policy?",
                    top_k=2,
                    mode="bm25",
                    metadata_filter={"file_extension": ".md"},
                )
                assert len(report.results) == 2
                assert all(r.source.endswith(".md") for r in report.results)
                assert len(report.citations) == 1
                assert report.citations[0].source.endswith(".md")

                with pytest.raises(SynthesisError):
                    await pipeline.answer(
                        "What is the retry policy?",
                        top_k=2,
                        mode="bm25",
                        metadata_filter={"file_extension": ".doesnotexist"},
                    )
            finally:
                await store.close()

        asyncio.run(run())


class TestSearchRequestMetadataFilterSchema:
    def test_accepts_flat_scalar_values(self) -> None:
        req = SearchRequest(
            query="retry policy",
            metadata_filter={
                "file_extension": ".md",
                "version": 2,
                "weight": 0.75,
                "published": True,
                "doc.type-1": "",
            },
        )
        assert req.metadata_filter == {
            "file_extension": ".md",
            "version": 2,
            "weight": 0.75,
            "published": True,
            "doc.type-1": "",
        }

    @pytest.mark.parametrize(
        "bad_filter",
        [
            {"nested": {"a": 1}},
            {"list_val": ["a", "b"]},
            {"null_val": None},
            {"": "val"},
            {"bad key": "val"},
            {"a;DROP": "val"},
            {"a/b": "val"},
            {"k" * (MAX_METADATA_FILTER_KEY_LEN + 1): "val"},
            {"key": "v" * (MAX_METADATA_FILTER_VALUE_LEN + 1)},
            {f"k{i}": "v" for i in range(MAX_METADATA_FILTER_KEYS + 1)},
            {"nan_val": float("nan")},
            {"inf_val": float("inf")},
        ],
    )
    def test_rejects_malformed_or_oversized_filters(self, bad_filter: dict[str, Any]) -> None:
        with pytest.raises(ValidationError):
            SearchRequest(query="retry policy", metadata_filter=bad_filter)

    def test_extra_forbid_still_enforced(self) -> None:
        with pytest.raises(ValidationError):
            SearchRequest.model_validate({"query": "retry", "unknown_field": 1})


class TestServiceRestAndMcpMetadataFilter:
    def test_rest_and_mcp_schemas_expose_metadata_filter(self, tmp_path: Path) -> None:
        ctx = ServiceContext(
            registry=CollectionRegistry(tmp_path),
            index_dir=tmp_path,
            base_dir=tmp_path,
        )
        mcp_tools = {t.name: t for t in asyncio.run(list_tool_definitions(ctx))}
        assert "metadata_filter" in mcp_tools["search"].input_schema["properties"]

        rest_schema = SearchRequest.model_json_schema()
        assert "metadata_filter" in rest_schema["properties"]

    def test_rest_search_filters_and_rejects_malformed_before_retriever(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        index_dir, corpus, embedder = asyncio.run(_seed_mixed_collection(tmp_path, dense=True))

        async def _open_vectors(collection: str) -> LanceDBVectorStore:
            return await LanceDBVectorStore.open(dense_store_path(index_dir, collection))

        ctx = ServiceContext(
            registry=CollectionRegistry(
                index_dir, embedder=embedder, vector_store_factory=_open_vectors
            ),
            index_dir=index_dir,
            base_dir=corpus,
        )
        app = create_app(ctx)
        with TestClient(app, base_url="http://127.0.0.1") as client:
            for mode in ("bm25", "dense", "hybrid"):
                resp = client.post(
                    "/v1/search",
                    json={
                        "query": "retry policy",
                        "top_k": 2,
                        "mode": mode,
                        "metadata_filter": {"file_extension": ".md"},
                    },
                )
                assert resp.status_code == 200
                data = resp.json()
                assert len(data["results"]) == 2
                assert all(r["source"].endswith(".md") for r in data["results"])

            # Ensure malformed filter is rejected BEFORE Retriever.search is ever called.
            called = False

            async def _boom(*_args: Any, **_kwargs: Any) -> SearchResponse:
                nonlocal called
                called = True
                raise AssertionError("Retriever.search should not be called")

            monkeypatch.setattr(Retriever, "search", _boom)
            bad_resp = client.post(
                "/v1/search",
                json={
                    "query": "retry policy",
                    "metadata_filter": {"nested": {"bad": 1}},
                },
            )
            assert bad_resp.status_code == 422
            assert bad_resp.json()["kind"] == VALIDATION_ERROR_KIND
            assert called is False

    def test_mcp_search_filters_and_rejects_malformed_before_retriever(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def run() -> None:
            index_dir, corpus, embedder = await _seed_mixed_collection(tmp_path, dense=True)

            async def _open_vectors(collection: str) -> LanceDBVectorStore:
                return await LanceDBVectorStore.open(dense_store_path(index_dir, collection))

            ctx = ServiceContext(
                registry=CollectionRegistry(
                    index_dir, embedder=embedder, vector_store_factory=_open_vectors
                ),
                index_dir=index_dir,
                base_dir=corpus,
            )
            server = build_mcp_server(ctx)
            try:
                async with Client(server, mode="legacy") as client:
                    ok = await client.call_tool(
                        "search",
                        {
                            "query": "retry policy",
                            "top_k": 2,
                            "mode": "hybrid",
                            "metadata_filter": {"file_extension": ".md"},
                        },
                    )
                    assert not ok.is_error
                    payload = ok.structured_content
                    assert isinstance(payload, dict)
                    assert len(payload["results"]) == 2
                    assert all(r["source"].endswith(".md") for r in payload["results"])

                    called = False

                    async def _boom(*_args: Any, **_kwargs: Any) -> SearchResponse:
                        nonlocal called
                        called = True
                        raise AssertionError("Retriever.search should not be called")

                    monkeypatch.setattr(Retriever, "search", _boom)
                    bad = await client.call_tool(
                        "search",
                        {
                            "query": "retry policy",
                            "metadata_filter": {"bad key": "x"},
                        },
                    )
                    assert bad.is_error
                    assert called is False
            finally:
                await ctx.registry.aclose()

        asyncio.run(run())


class TestCliMetadataFilter:
    def test_cli_search_filters_across_modes(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        index_dir, _corpus, _embedder = asyncio.run(_seed_mixed_collection(tmp_path, dense=True))

        for mode in ("bm25", "dense", "hybrid"):
            argv = [
                "search",
                "retry policy",
                "--index-dir",
                str(index_dir),
                "--mode",
                mode,
                "--top-k",
                "2",
                "--filter",
                "file_extension=.md",
                "--json",
            ]
            if mode in ("dense", "hybrid"):
                argv.extend(["--embed-provider", "inmemory"])
            rc = main(argv)
            assert rc == 0
            data = json.loads(capsys.readouterr().out)
            assert len(data["results"]) == 2
            assert all(r["source"].endswith(".md") for r in data["results"])

    def test_cli_search_repeatable_filters_and_equals_in_value(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        index_dir, corpus, _embedder = asyncio.run(_seed_mixed_collection(tmp_path, dense=False))
        target_source = str(corpus / "runbook.md")
        rc = main(
            [
                "search",
                "retry policy",
                "--index-dir",
                str(index_dir),
                "--filter",
                "file_extension=.md",
                "--filter",
                f"source={target_source}",
                "--json",
            ]
        )
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert len(data["results"]) == 1
        assert data["results"][0]["source"] == target_source

    def test_cli_answer_with_filter(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        index_dir, _corpus, _embedder = asyncio.run(_seed_mixed_collection(tmp_path, dense=False))
        monkeypatch.setattr("groundkit.cli.build_chat", lambda _cfg: _ScriptedChat())

        rc = main(
            [
                "answer",
                "What is the retry policy?",
                "--index-dir",
                str(index_dir),
                "--filter",
                "file_extension=.md",
                "--json",
            ]
        )
        assert rc == 0
        data = json.loads(capsys.readouterr().out)
        assert len(data["results"]) == 2
        assert all(r["source"].endswith(".md") for r in data["results"])

    @pytest.mark.parametrize("subcommand", ["search", "answer"])
    @pytest.mark.parametrize(
        "filter_args",
        [
            ["--filter", "missing_equals"],
            ["--filter", "=empty_key"],
            ["--filter", "file_extension=.md", "--filter", "file_extension=.txt"],
            ["--filter", "bad key=val"],
        ],
    )
    def test_cli_rejects_malformed_filters_with_nonzero_exit(
        self,
        tmp_path: Path,
        subcommand: str,
        filter_args: list[str],
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        rc = main(
            [
                subcommand,
                "retry policy",
                "--index-dir",
                str(tmp_path / "nonexistent"),
                *filter_args,
            ]
        )
        assert rc != 0
        err = capsys.readouterr().err
        assert "error:" in err
