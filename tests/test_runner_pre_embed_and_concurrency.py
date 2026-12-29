"""Tests for batch query pre-embedding and bounded stage concurrency in ``run_eval``.

Covers:
- ``_CachingEmbedder`` protocol conformance (``assert_signature_parity``),
  identity delegation, cache hits, cache-miss fallback, and fail-closed
  propagation of ``EmbeddingError`` / ``ProviderNotConfiguredError``.
- Single batched query pre-embedding in deterministic file order before
  ``_score_stages`` (1 query-embedding call instead of ``3 * Q`` on four-stage
  runs), with ``Indexer`` and ``RunConfig.embedding`` kept bound to the
  original embedder.
- ``scoring_max_concurrent`` validation (``>= 1``) in ``run_eval`` and
  ``_score_stages``, peak in-flight concurrency enforcement, and strict serial
  mode (``scoring_max_concurrent=1``).
- Bit-for-bit parity of all stage metrics, retrieved hits, and
  ``synthesis_inputs`` between serial and concurrent execution under staggered
  async delays.
- Clean sibling settling and deterministic first-failure propagation in
  judgment order for ``RetrievalError`` and ``EvalError``.
- Before-and-after wall-clock benchmark and regression checks for simulated
  remote embedding and reranker latency.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

import pytest

from groundkit.contracts import Chunk, RetrievalResult
from groundkit.errors import EmbeddingError, EvalError, ProviderNotConfiguredError, RetrievalError
from groundkit.evals import runner as runner_module
from groundkit.evals.runner import (
    DEFAULT_SCORING_MAX_CONCURRENT,
    _CachingEmbedder,
    _score_stages,
    run_eval,
)
from groundkit.evals.schema import EvalReport, QueryResult
from groundkit.evals.scoring import _evaluate_judgment
from groundkit.evals.synthesis_eval import run_synthesis_eval
from groundkit.index.dense import InMemoryVectorStore
from groundkit.indexer import Indexer
from groundkit.providers.embeddings import InMemoryEmbedder
from groundkit.providers.protocols import ChatProtocol, EmbeddingProtocol
from groundkit.retrieval.protocols import RerankerProtocol
from groundkit.retrieval.search import Retriever
from test_protocol_conformance import assert_signature_parity


def _write_judgments(path: Path, judgments: list[dict[str, Any]]) -> None:
    lines = [json.dumps(judgment) for judgment in judgments]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_corpus_and_judgments(
    tmp_path: Path,
    *,
    num_docs: int = 6,
    duplicate_first_query: bool = False,
) -> tuple[Path, Path, list[dict[str, Any]]]:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    judgments: list[dict[str, Any]] = []
    for i in range(num_docs):
        doc_name = f"doc_{i:02d}.md"
        quote = f"unique-topic-{i:02d} observation"
        (corpus / doc_name).write_text(
            f"Field report {i:02d}: the {quote} was recorded at station {i:02d}.",
            encoding="utf-8",
        )
        judgments.append(
            {
                "query_id": f"q-{i:02d}",
                "query": f"unique-topic-{i:02d} station {i:02d}",
                "category": "normal" if i % 2 == 0 else "adversarial",
                "gold": [{"doc": doc_name, "quote": quote}],
            }
        )
    if duplicate_first_query and judgments:
        judgments.append(
            {
                "query_id": "q-dup",
                "query": judgments[0]["query"],
                "category": "normal",
                "gold": list(judgments[0]["gold"]),
            }
        )
    judgments_path = tmp_path / "judgments.jsonl"
    _write_judgments(judgments_path, judgments)
    return corpus, judgments_path, judgments


class _RecordingEmbedder:
    """``EmbeddingProtocol`` double recording every ``embed()`` batch and optional delay."""

    def __init__(
        self,
        *,
        dimensions: int = 32,
        delay_seconds: float = 0.0,
        provider: str = "recording-embedder",
        model_name: str = "recording-embedder-v1",
    ) -> None:
        self._inner = InMemoryEmbedder(dimensions=dimensions)
        self._delay_seconds = delay_seconds
        self._provider = provider
        self._model_name = model_name
        self.calls: list[list[str]] = []

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        return await self._inner.embed(texts)


class _FailingEmbedder:
    """``EmbeddingProtocol`` double that always raises a configured error."""

    def __init__(self, error: Exception, *, dimensions: int = 16) -> None:
        self._error = error
        self._dimensions = dimensions
        self.calls: list[list[str]] = []

    @property
    def provider(self) -> str:
        return "failing-embedder"

    @property
    def model_name(self) -> str:
        return "failing-embedder-v1"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    async def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        raise self._error


class _TrackingReranker:
    """Deterministic ``RerankerProtocol`` double tracking in-flight concurrency and delays."""

    def __init__(
        self,
        *,
        delay_seconds: float = 0.0,
        per_query_delay: dict[str, float] | None = None,
        model_name: str = "tracking-reranker-v1",
    ) -> None:
        self._delay_seconds = delay_seconds
        self._per_query_delay = per_query_delay or {}
        self.model_name = model_name
        self.calls: list[str] = []
        self._in_flight = 0
        self.peak = 0

    async def rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        *,
        top_k: int | None = None,
    ) -> list[RetrievalResult]:
        self.calls.append(query)
        self._in_flight += 1
        self.peak = max(self.peak, self._in_flight)
        try:
            delay = self._per_query_delay.get(query, self._delay_seconds)
            if delay > 0:
                await asyncio.sleep(delay)
            ordered = sorted(
                results,
                key=lambda item: (-item.score, item.source, item.start_offset),
            )
            return ordered if top_k is None else ordered[:top_k]
        finally:
            self._in_flight -= 1


class _DelayedVectorStore(InMemoryVectorStore):
    """``InMemoryVectorStore`` with optional async search delay and concurrency tracking."""

    def __init__(self, *, search_delay: float = 0.0) -> None:
        super().__init__()
        self._search_delay = search_delay
        self._in_flight = 0
        self.peak = 0

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        self._in_flight += 1
        self.peak = max(self.peak, self._in_flight)
        try:
            if self._search_delay > 0:
                await asyncio.sleep(self._search_delay)
            return await super().search(
                query_embedding, top_k=top_k, metadata_filter=metadata_filter
            )
        finally:
            self._in_flight -= 1


class _DeterministicChat:
    """Stateless ``ChatProtocol`` double for verifying synthesis parity."""

    @property
    def provider(self) -> str:
        return "deterministic-chat"

    @property
    def model_name(self) -> str:
        return "deterministic-chat-v1"

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        return "Grounded answer [1]"


def _strip_timing(report: EvalReport) -> dict[str, Any]:
    """Return a JSON-serializable view of ``report`` excluding run ID and timing fields."""
    data = report.model_dump()
    data["run"]["run_id"] = "<stripped>"
    data["run"]["started_at"] = "<stripped>"
    for stage in data["stages"]:
        stage["latency_p50_ms"] = 0.0
        stage["latency_p95_ms"] = 0.0
        stage["latency_p99_ms"] = 0.0
        for query in stage["queries"]:
            query["latency_ms"] = 0.0
    return data


# ── _CachingEmbedder unit tests ────────────────────────────────────────────


class TestCachingEmbedder:
    """Protocol conformance, identity delegation, caching, fallback, and fail-closed errors."""

    def test_implements_embedding_protocol_with_exact_signature_parity(self) -> None:
        inner = _RecordingEmbedder()
        wrapper = _CachingEmbedder(inner)
        assert isinstance(wrapper, EmbeddingProtocol)
        assert_signature_parity(_CachingEmbedder, EmbeddingProtocol)

    def test_delegates_provider_model_name_and_dimensions(self) -> None:
        inner = _RecordingEmbedder(
            dimensions=48,
            provider="custom-provider",
            model_name="custom-model-v2",
        )
        wrapper = _CachingEmbedder(inner)
        assert wrapper.provider == "custom-provider"
        assert wrapper.model_name == "custom-model-v2"
        assert wrapper.dimensions == 48

    def test_serves_cached_vectors_without_calling_inner_and_isolates_mutations(self) -> None:
        async def run() -> None:
            inner = _RecordingEmbedder(dimensions=8)
            wrapper = _CachingEmbedder(inner)

            first = await wrapper.embed(["alpha", "beta"])
            assert inner.calls == [["alpha", "beta"]]

            # Mutating caller's returned vector must not corrupt the cache.
            first_alpha_snapshot = list(first[0])
            first[0][0] = 9999.0

            second = await wrapper.embed(["beta", "alpha"])
            assert inner.calls == [["alpha", "beta"]]
            assert second[0] == first[1]
            assert second[1] == first_alpha_snapshot

        asyncio.run(run())

    def test_falls_back_to_inner_when_any_text_is_uncached(self) -> None:
        async def run() -> None:
            inner = _RecordingEmbedder(dimensions=8)
            wrapper = _CachingEmbedder(inner)

            await wrapper.embed(["alpha"])
            assert inner.calls == [["alpha"]]

            # Mixed cached + uncached falls back to inner.embed(texts) and caches the new text.
            mixed = await wrapper.embed(["alpha", "gamma"])
            assert inner.calls == [["alpha"], ["alpha", "gamma"]]
            assert len(mixed) == 2

            # Subsequent lookup of "gamma" is now served from cache.
            cached_gamma = await wrapper.embed(["gamma"])
            assert inner.calls == [["alpha"], ["alpha", "gamma"]]
            assert cached_gamma == [mixed[1]]

        asyncio.run(run())

    @pytest.mark.parametrize(
        "error",
        [
            EmbeddingError("provider timeout"),
            ProviderNotConfiguredError("missing API key"),
        ],
    )
    def test_uncached_fallback_preserves_fail_closed_errors(self, error: Exception) -> None:
        async def run() -> None:
            inner = _FailingEmbedder(error)
            wrapper = _CachingEmbedder(inner)

            with pytest.raises(type(error), match=str(error)):
                await wrapper.embed(["uncached query"])

            assert inner.calls == [["uncached query"]]

        asyncio.run(run())


# ── Pre-embedding & embedder binding tests ─────────────────────────────────


class TestBatchQueryPreEmbedding:
    """Four-stage runs pre-embed unique queries once in file order before scoring."""

    def test_four_stage_run_pre_embeds_unique_queries_once_instead_of_three_per_query(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corpus, judgments_path, judgments = _build_corpus_and_judgments(
            tmp_path, num_docs=5, duplicate_first_query=True
        )
        embedder = _RecordingEmbedder(dimensions=32)
        vector_store = InMemoryVectorStore()
        reranker: RerankerProtocol = _TrackingReranker()

        embed_calls_before_scoring: int = 0
        embed_calls_during_scoring: int = 0
        real_score_stages = runner_module._score_stages

        async def observing_score_stages(*args: Any, **kwargs: Any) -> Any:
            nonlocal embed_calls_before_scoring, embed_calls_during_scoring
            embed_calls_before_scoring = len(embedder.calls)
            result = await real_score_stages(*args, **kwargs)
            embed_calls_during_scoring = len(embedder.calls) - embed_calls_before_scoring
            return result

        monkeypatch.setattr(runner_module, "_score_stages", observing_score_stages)

        report = asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                embedder=embedder,
                vector_store=vector_store,
                reranker=reranker,
            )
        )

        assert [s.stage for s in report.stages] == ["bm25", "dense", "fusion", "rerank"]
        # Regression guard: zero embedder calls during _score_stages.
        assert embed_calls_during_scoring == 0

        # Expected unique queries in deterministic file order (q-dup deduplicated).
        expected_unique_queries = list(dict.fromkeys(j["query"] for j in judgments))
        assert len(expected_unique_queries) == 5
        assert len(judgments) == 6

        # Exactly one query-embedding call (the last call before _score_stages),
        # carrying all unique queries in deterministic file order.
        query_embed_calls = [call for call in embedder.calls if call == expected_unique_queries]
        assert len(query_embed_calls) == 1
        assert embedder.calls[-1] == expected_unique_queries
        assert embed_calls_before_scoring == len(embedder.calls)

        # Report identity comes from the original embedder.
        assert report.run.config.embedding is not None
        assert report.run.config.embedding.provider == "recording-embedder"
        assert report.run.config.embedding.model_name == "recording-embedder-v1"
        assert report.run.config.embedding.dimensions == 32

    def test_indexer_receives_original_embedder_while_retriever_receives_caching_wrapper(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corpus, judgments_path, _ = _build_corpus_and_judgments(tmp_path, num_docs=2)
        embedder = _RecordingEmbedder(dimensions=16)
        vector_store = InMemoryVectorStore()

        seen_indexer_embedders: list[Any] = []
        seen_retriever_embedders: list[Any] = []

        real_retriever_open = Retriever.open

        class _SpyIndexer(Indexer):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                seen_indexer_embedders.append(kwargs.get("embedder"))
                super().__init__(*args, **kwargs)

        async def _spy_retriever_open(*args: Any, **kwargs: Any) -> Any:
            seen_retriever_embedders.append(kwargs.get("embedder"))
            return await real_retriever_open(*args, **kwargs)

        monkeypatch.setattr(runner_module, "Indexer", _SpyIndexer)
        monkeypatch.setattr(Retriever, "open", _spy_retriever_open)

        asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                embedder=embedder,
                vector_store=vector_store,
            )
        )

        assert seen_indexer_embedders == [embedder]
        assert len(seen_retriever_embedders) == 1
        assert isinstance(seen_retriever_embedders[0], _CachingEmbedder)
        assert seen_retriever_embedders[0]._inner is embedder


# ── Bounded concurrency, validation, determinism, and error settling ───────


class TestScoringBoundedConcurrency:
    """Validation, concurrency cap, bit-for-bit determinism, and sibling settling."""

    def test_default_scoring_max_concurrent_is_positive(self) -> None:
        assert DEFAULT_SCORING_MAX_CONCURRENT >= 1

    @pytest.mark.parametrize("bad_value", [0, -1])
    def test_invalid_scoring_max_concurrent_raises_before_indexing(
        self,
        bad_value: int,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        corpus, judgments_path, _ = _build_corpus_and_judgments(tmp_path, num_docs=1)

        async def fail_if_called(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("corpus preparation/indexing must not run on invalid input")

        monkeypatch.setattr(runner_module, "_prepare_corpus", fail_if_called)
        monkeypatch.setattr(runner_module, "_index_corpus", fail_if_called)

        with pytest.raises(ValueError, match="scoring_max_concurrent"):
            asyncio.run(
                run_eval(
                    corpus,
                    judgments_path,
                    scoring_max_concurrent=bad_value,
                )
            )

    @pytest.mark.parametrize("bad_value", [0, -2])
    def test_score_stages_rejects_invalid_max_concurrent_directly(self, bad_value: int) -> None:
        with pytest.raises(ValueError, match="max_concurrent"):
            asyncio.run(
                _score_stages(
                    [],
                    None,  # type: ignore[arg-type]
                    None,  # type: ignore[arg-type]
                    capture_synthesis_inputs=False,
                    max_concurrent=bad_value,
                )
            )

    def test_peak_in_flight_concurrency_respects_scoring_max_concurrent(
        self, tmp_path: Path
    ) -> None:
        corpus, judgments_path, _ = _build_corpus_and_judgments(tmp_path, num_docs=8)

        concurrent_reranker = _TrackingReranker(delay_seconds=0.025)
        asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                reranker=concurrent_reranker,
                scoring_max_concurrent=3,
            )
        )
        # Regression guard: must actually execute concurrently (> 1) up to cap (3).
        assert concurrent_reranker.peak == 3

        serial_reranker = _TrackingReranker(delay_seconds=0.01)
        asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                reranker=serial_reranker,
                scoring_max_concurrent=1,
            )
        )
        assert serial_reranker.peak == 1

    def test_concurrent_four_stage_report_and_synthesis_inputs_match_serial_bit_for_bit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        corpus, judgments_path, judgments = _build_corpus_and_judgments(
            tmp_path, num_docs=6, duplicate_first_query=True
        )
        # Stagger rerank delays so later judgments finish before earlier ones.
        staggered_delays = {
            j["query"]: 0.005 * (len(judgments) - idx) for idx, j in enumerate(judgments)
        }

        captured_synthesis_inputs: list[list[tuple[str, list[RetrievalResult]]]] = []
        real_run_synthesis_eval = run_synthesis_eval

        async def recording_run_synthesis_eval(
            query_results: Any, *args: Any, **kwargs: Any
        ) -> Any:
            captured_synthesis_inputs.append(list(query_results))
            return await real_run_synthesis_eval(query_results, *args, **kwargs)

        monkeypatch.setattr(runner_module, "run_synthesis_eval", recording_run_synthesis_eval)

        chat: ChatProtocol = _DeterministicChat()
        serial_report = asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                embedder=_RecordingEmbedder(dimensions=32),
                vector_store=InMemoryVectorStore(),
                reranker=_TrackingReranker(per_query_delay=staggered_delays),
                chat=chat,
                scoring_max_concurrent=1,
                synthesis_max_concurrent=1,
            )
        )
        concurrent_report = asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                embedder=_RecordingEmbedder(dimensions=32),
                vector_store=InMemoryVectorStore(),
                reranker=_TrackingReranker(per_query_delay=staggered_delays),
                chat=chat,
                scoring_max_concurrent=4,
                synthesis_max_concurrent=4,
            )
        )

        assert _strip_timing(concurrent_report) == _strip_timing(serial_report)
        assert len(captured_synthesis_inputs) == 2

        def _normalize_synth(
            entries: list[tuple[str, list[RetrievalResult]]],
        ) -> list[tuple[str, list[tuple[str, int, int, float, str]]]]:
            return [
                (
                    query,
                    [(r.source, r.start_offset, r.end_offset, r.score, r.content) for r in results],
                )
                for query, results in entries
            ]

        assert _normalize_synth(captured_synthesis_inputs[0]) == _normalize_synth(
            captured_synthesis_inputs[1]
        )

        # Confirm exact judgment ordering is preserved in every stage.
        expected_ids = [j["query_id"] for j in judgments]
        for stage in concurrent_report.stages:
            assert [qr.query_id for qr in stage.queries] == expected_ids

    @pytest.mark.parametrize(
        ("first_error", "second_error"),
        [
            (RetrievalError("retrieval-boom-q0"), EvalError("eval-boom-q1")),
            (EvalError("eval-boom-q0"), RetrievalError("retrieval-boom-q1")),
        ],
    )
    def test_first_error_in_judgment_order_raised_after_in_flight_siblings_settle(
        self,
        first_error: Exception,
        second_error: Exception,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        corpus, judgments_path, _ = _build_corpus_and_judgments(tmp_path, num_docs=3)
        started: list[str] = []
        finished: list[str] = []
        real_evaluate_judgment = _evaluate_judgment

        async def failing_evaluate_judgment(
            judgment: Any, *args: Any, **kwargs: Any
        ) -> tuple[QueryResult, list[RetrievalResult]]:
            started.append(judgment.query_id)
            if judgment.query_id == "q-00":
                await asyncio.sleep(0.03)
                raise first_error
            if judgment.query_id == "q-01":
                await asyncio.sleep(0)
                raise second_error
            if judgment.query_id == "q-02":
                await asyncio.sleep(0.05)
                result = await real_evaluate_judgment(judgment, *args, **kwargs)
                finished.append(judgment.query_id)
                return result
            return await real_evaluate_judgment(judgment, *args, **kwargs)

        monkeypatch.setattr(runner_module, "_evaluate_judgment", failing_evaluate_judgment)

        with pytest.raises(type(first_error), match=str(first_error)):
            asyncio.run(
                run_eval(
                    corpus,
                    judgments_path,
                    scoring_max_concurrent=3,
                )
            )

        assert set(started) == {"q-00", "q-01", "q-02"}
        assert finished == ["q-02"]


# ── Before-and-after benchmark tests ───────────────────────────────────────


class TestPreEmbedAndConcurrencyBenchmark:
    """Before-and-after wall-clock benchmark on simulated remote embedding and reranker latency."""

    def test_batched_pre_embed_and_bounded_concurrency_beat_serial_wall_clock(
        self, tmp_path: Path
    ) -> None:
        corpus, judgments_path, _ = _build_corpus_and_judgments(tmp_path, num_docs=6)
        embed_delay = 0.025
        rerank_delay = 0.025
        search_delay = 0.01

        # Serial scoring (concurrency=1) with pre-embedding still enabled.
        serial_embedder = _RecordingEmbedder(dimensions=32, delay_seconds=embed_delay)
        serial_reranker = _TrackingReranker(delay_seconds=rerank_delay)
        serial_store = _DelayedVectorStore(search_delay=search_delay)

        serial_started = time.perf_counter()
        serial_report = asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                embedder=serial_embedder,
                vector_store=serial_store,
                reranker=serial_reranker,
                scoring_max_concurrent=1,
            )
        )
        serial_elapsed = time.perf_counter() - serial_started

        # Concurrent scoring (concurrency=6) with pre-embedding enabled.
        concurrent_embedder = _RecordingEmbedder(dimensions=32, delay_seconds=embed_delay)
        concurrent_reranker = _TrackingReranker(delay_seconds=rerank_delay)
        concurrent_store = _DelayedVectorStore(search_delay=search_delay)

        concurrent_started = time.perf_counter()
        concurrent_report = asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                embedder=concurrent_embedder,
                vector_store=concurrent_store,
                reranker=concurrent_reranker,
                scoring_max_concurrent=6,
            )
        )
        concurrent_elapsed = time.perf_counter() - concurrent_started

        # Simulated pre-optimization baseline: 3 * Q = 18 remote query-embedding
        # round-trips alone would take 18 * 25ms = 450ms, plus 6 * 25ms = 150ms
        # serial rerank, plus 18 * 10ms = 180ms serial vector search (~780ms).
        # With pre-embedding (1 batch) + concurrency=6, concurrent_elapsed should
        # be materially faster than serial_elapsed and well under the uncached baseline.
        assert concurrent_reranker.peak > 1
        assert concurrent_store.peak > 1
        assert concurrent_elapsed < serial_elapsed * 0.75
        assert _strip_timing(concurrent_report) == _strip_timing(serial_report)

        # Verify query embedding ran once (not 3 * 6 = 18 times) in both runs.
        assert len(concurrent_embedder.calls[-1]) == 6
        assert len(serial_embedder.calls[-1]) == 6
        # Indexing embeds corpus chunks + 1 batched query pre-embed call.
        # In particular, total embed calls must be far below 3 * Q (18).
        assert len(concurrent_embedder.calls) <= 7

    def test_pre_embedding_eliminates_repeated_remote_embed_latency_vs_uncached_baseline(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Compare uncached+serial baseline against pre-embedded+concurrent ``run_eval``."""
        corpus, judgments_path, _ = _build_corpus_and_judgments(tmp_path, num_docs=5)
        embed_delay = 0.02
        rerank_delay = 0.02

        # Baseline ("before"): bypass _CachingEmbedder so every dense/fusion/rerank
        # query re-embeds remotely, and run serially with scoring_max_concurrent=1.
        class _PassthroughEmbedder:
            def __init__(self, inner: EmbeddingProtocol) -> None:
                self._inner = inner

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
                return await self._inner.embed(texts)

        baseline_embedder = _RecordingEmbedder(dimensions=32, delay_seconds=embed_delay)
        with monkeypatch.context() as mp:
            mp.setattr(runner_module, "_CachingEmbedder", _PassthroughEmbedder)
            before_started = time.perf_counter()
            baseline_report = asyncio.run(
                run_eval(
                    corpus,
                    judgments_path,
                    embedder=baseline_embedder,
                    vector_store=InMemoryVectorStore(),
                    reranker=_TrackingReranker(delay_seconds=rerank_delay),
                    scoring_max_concurrent=1,
                )
            )
            before_elapsed = time.perf_counter() - before_started

        # Optimized ("after"): real _CachingEmbedder + scoring_max_concurrent=5.
        after_embedder = _RecordingEmbedder(dimensions=32, delay_seconds=embed_delay)
        after_reranker = _TrackingReranker(delay_seconds=rerank_delay)
        after_started = time.perf_counter()
        after_report = asyncio.run(
            run_eval(
                corpus,
                judgments_path,
                embedder=after_embedder,
                vector_store=InMemoryVectorStore(),
                reranker=after_reranker,
                scoring_max_concurrent=5,
            )
        )
        after_elapsed = time.perf_counter() - after_started

        # Uncached baseline made 3 * 5 = 15 single-query embed calls during scoring;
        # optimized run made 0 single-query embed calls during scoring.
        baseline_single_query_calls = [c for c in baseline_embedder.calls if len(c) == 1]
        after_single_query_calls = [c for c in after_embedder.calls if len(c) == 1]
        assert len(baseline_single_query_calls) >= 15
        assert len(after_single_query_calls) < len(baseline_single_query_calls)
        assert after_reranker.peak > 1
        assert after_elapsed < before_elapsed * 0.5
        assert _strip_timing(after_report) == _strip_timing(baseline_report)
