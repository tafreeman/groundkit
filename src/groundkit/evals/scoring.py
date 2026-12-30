"""Aggregation and per-stage scoring for the eval harness.

Holds the scoring half of the eval harness, split out of
:mod:`groundkit.evals.runner`:

- **Aggregation** (pure functions over already-scored
  :class:`~groundkit.evals.schema.QueryResult` lists): the mean metric set, the
  per-category breakdown, the nearest-rank latency percentiles and the assembled
  :class:`~groundkit.evals.schema.StageResult`.
- **Ground truth**: :class:`_JudgmentGold` (one judgment's resolved ground
  truth) and :func:`_build_gold` (resolves it against the persisted chunks).
- **Per-query scoring**: :func:`_fetch_stage_results` (retrieve, and rerank if
  configured, for one query) and :func:`_evaluate_judgment` (score one judgment
  against a live retriever).

:mod:`groundkit.evals.runner` keeps the orchestration (corpus preparation,
indexing, report assembly) and imports from here; this module never imports the
runner.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import TYPE_CHECKING, NamedTuple

from groundkit.errors import EvalError
from groundkit.evals.corpus import chunk_overlaps_span
from groundkit.evals.metrics import (
    NDCG_K,
    RECALL_K_VALUES,
    mean,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from groundkit.evals.schema import (
    GoldSpanResult,
    MetricSet,
    QueryMetrics,
    QueryResult,
    RetrievedHit,
    StageName,
    StageResult,
)
from groundkit.retrieval.search import MAX_TOP_K

if TYPE_CHECKING:
    from collections.abc import Sequence

    from groundkit.contracts import Chunk, RetrievalResult
    from groundkit.evals.corpus import GoldSpan, Judgment
    from groundkit.retrieval.protocols import RerankerProtocol
    from groundkit.retrieval.search import Retriever, SearchMode

#: Nanoseconds per millisecond, matching ``retrieval/search.py``'s own
#: conversion so a rerank stage's latency is expressed in the same unit as
#: the retrieval latency it is added to.
_NS_PER_MS: float = 1_000_000.0


def _aggregate_metric_set(query_results: Sequence[QueryResult]) -> MetricSet:
    """Aggregate metrics over every answerable (non-no-answer) result.

    Args:
        query_results: Results to aggregate; entries with ``metrics is None``
            (no-answer queries) are skipped.

    Returns:
        The aggregate :class:`~groundkit.evals.schema.MetricSet`.

    Raises:
        EvalError: None of ``query_results`` is answerable — an aggregate
            over zero queries would be meaningless.
    """
    answerable = [qr.metrics for qr in query_results if qr.metrics is not None]
    if not answerable:
        raise EvalError("no answerable judgments to aggregate metrics over")
    return MetricSet(
        query_count=len(answerable),
        recall_at_1=mean([m.recall_at_1 for m in answerable]),
        recall_at_5=mean([m.recall_at_5 for m in answerable]),
        recall_at_10=mean([m.recall_at_10 for m in answerable]),
        mrr=mean([m.reciprocal_rank for m in answerable]),
        ndcg_at_10=mean([m.ndcg_at_10 for m in answerable]),
    )


def _aggregate_by_category(query_results: Sequence[QueryResult]) -> dict[str, MetricSet]:
    """Aggregate metrics per judgment category, excluding no-answer queries.

    Args:
        query_results: Results to group and aggregate.

    Returns:
        ``category -> MetricSet`` for every category with at least one
        answerable result. ``"no_answer"`` never appears as a key — those
        queries have no metrics to aggregate, by construction.
    """
    grouped: dict[str, list[QueryResult]] = defaultdict(list)
    for query_result in query_results:
        if query_result.metrics is not None:
            grouped[query_result.category].append(query_result)
    return {category: _aggregate_metric_set(results) for category, results in grouped.items()}


def _build_stage_result(
    query_results: list[QueryResult], *, stage: StageName, is_baseline: bool
) -> StageResult:
    """Assemble one stage's result from its per-query results.

    Latency percentiles are computed from *this* stage's own per-query
    latencies, which is what makes SPEC.md §6's "latency percentiles per
    stage (BM25 / dense / fusion / rerank)" a real per-stage measurement:
    every stage times its own retrieval calls independently over the same
    judgment set.

    Args:
        query_results: Every judgment's scored result for this stage, in
            judgment order.
        stage: The stage name, typed as the schema's own
            :data:`~groundkit.evals.schema.StageName` so an unrecognized
            stage is a type error rather than a runtime surprise.
        is_baseline: Whether this is the run's baseline stage. The caller
            sets it for ``stages[0]`` only; ``EvalReport``'s validators
            enforce that there is exactly one and that it is BM25.

    Returns:
        The assembled stage result.
    """
    no_answer_results = [qr for qr in query_results if qr.is_no_answer]
    no_answer_abstained = sum(1 for qr in no_answer_results if not qr.retrieved)
    latencies = sorted(qr.latency_ms for qr in query_results)

    return StageResult(
        stage=stage,
        is_baseline=is_baseline,
        aggregate=_aggregate_metric_set(query_results),
        by_category=_aggregate_by_category(query_results),
        no_answer_query_count=len(no_answer_results),
        no_answer_abstained_count=no_answer_abstained,
        latency_p50_ms=_percentile(latencies, 50),
        latency_p95_ms=_percentile(latencies, 95),
        latency_p99_ms=_percentile(latencies, 99),
        queries=query_results,
    )


def _percentile(sorted_values: Sequence[float], percentile: float) -> float:
    """Nearest-rank percentile of a pre-sorted sample.

    Uses the nearest-rank method rather than ``statistics.quantiles``'
    interpolation: rank ``= ceil(percentile / 100 * n)``, clamped to
    ``[1, n]`` and taken 1-indexed into ``sorted_values``. Nearest-rank
    always returns an observed sample value rather than one interpolated
    between two samples. Documented explicitly because with an eval run of
    a few dozen judgments, the p95/p99 tails are order-of-magnitude
    estimates regardless of method — the choice doesn't materially change
    what the numbers mean, but it does change what they are, so a reader
    diffing two runs needs to know which one was used.

    Args:
        sorted_values: Latency samples in ascending order. The caller must
            have sorted them; this function trusts the ordering rather than
            re-sorting.
        percentile: Target percentile in ``[0, 100]``.

    Returns:
        The sample at the computed rank, or ``0.0`` if ``sorted_values`` is
        empty.
    """
    if not sorted_values:
        return 0.0
    n = len(sorted_values)
    rank = max(1, min(n, math.ceil(percentile / 100 * n)))
    return sorted_values[rank - 1]


class _JudgmentGold(NamedTuple):
    """One judgment's ground truth, resolved once and reused by every stage.

    Attributes:
        chunk_ids: Every persisted chunk whose offsets overlap a gold span.
        spans: The resolved gold spans, for the artifact.
    """

    chunk_ids: set[str]
    spans: list[GoldSpanResult]


def _build_gold(
    judgment: Judgment,
    resolved_gold_spans: list[tuple[GoldSpan, int, int]],
    *,
    chunks_by_document: dict[str, list[Chunk]],
    relpath_to_document_id: dict[str, str],
) -> _JudgmentGold:
    """Resolve one judgment's ground truth against the persisted chunk set.

    Ground truth is built from every persisted chunk whose document matches
    a gold span's document and whose offsets overlap that span —
    deliberately over *all* chunks in ``chunks_by_document``, not just the
    chunks some retrieval call happens to return, so nDCG's IDCG reflects
    the true count of relevant chunks rather than being capped by ``top_k``.

    Computed once per judgment and shared across stages: it depends only on
    the corpus and the judgments, so a per-stage recomputation would be both
    wasted work and an opportunity for two stages to disagree about what
    counted as relevant.

    Args:
        judgment: The judgment to resolve.
        resolved_gold_spans: ``(gold_span, start, end)`` triples, one per
            ``judgment.gold`` entry, already resolved against the corpus
            text before ingestion.
        chunks_by_document: Every persisted chunk, grouped by
            ``document_id``.
        relpath_to_document_id: Corpus-relative posix path ->
            ``document_id``, for looking up a gold span's document.

    Returns:
        The judgment's :class:`_JudgmentGold`.

    Raises:
        EvalError: A gold span's document has no corresponding entry among
            the indexed corpus documents — it was never actually persisted,
            so ground truth cannot be computed.
    """
    chunk_ids: set[str] = set()
    spans: list[GoldSpanResult] = []
    for gold_span, start, end in resolved_gold_spans:
        spans.append(
            GoldSpanResult(
                document=gold_span.doc,
                start_offset=start,
                end_offset=end,
                quote=gold_span.quote,
            )
        )
        document_id = relpath_to_document_id.get(gold_span.doc)
        if document_id is None:
            raise EvalError(
                f"judgment {judgment.query_id!r}: gold document {gold_span.doc!r} "
                "was not found among the indexed corpus documents"
            )
        for chunk in chunks_by_document.get(document_id, []):
            if chunk_overlaps_span(chunk.start_offset, chunk.end_offset, (start, end)):
                chunk_ids.add(chunk.chunk_id)
    return _JudgmentGold(chunk_ids=chunk_ids, spans=spans)


async def _fetch_stage_results(
    retriever: Retriever,
    query: str,
    *,
    top_k: int,
    mode: SearchMode,
    reranker: RerankerProtocol | None,
    rerank_candidates: int,
) -> tuple[list[RetrievalResult], float]:
    """Retrieve one query's candidates for a stage, reranking if configured.

    The one place "what would this stage return for this query" is answered
    — shared by :func:`_evaluate_judgment` (scoring a stage against the
    golden corpus judgments) and :func:`run_eval`'s golden-corpus synthesis
    pass (the ``chat`` argument), so the two cannot independently drift on
    what a rerank stage's candidates actually are.

    Args:
        retriever: An open retriever snapshotting the freshly-ingested
            corpus.
        query: The query to retrieve for.
        top_k: Results requested. With a ``reranker``, this is the count
            reranking truncates back down to after reordering.
        mode: The retrieval mode. For a rerank stage this is the *input*
            stage's mode — a reranker consumes results rather than
            producing them (ADR-0012 decision 2).
        reranker: Reranker to apply, or ``None`` for a plain retrieval call.
        rerank_candidates: Candidates fetched before reranking. Unused when
            ``reranker`` is ``None``.

    Returns:
        The stage's results (reranked, when ``reranker`` is given) and the
        latency, in milliseconds, retrieval (plus reranking, if applied)
        took. When ``run_eval`` pre-embeds unique judgment queries into a
        run-scoped caching embedder before stage scoring, this ``latency_ms``
        excludes remote query-embedding round-trip time because embedding
        already ran once per unique query up front.

    Raises:
        RerankerNotConfiguredError: The reranker cannot load its model.
        RetrievalError: The search or the reranker failed.
    """
    fetch_k = rerank_candidates if reranker is not None else top_k
    response = await retriever.search(query, top_k=fetch_k, mode=mode)
    # Note: when `run_eval` supplies a run-scoped caching embedder pre-warmed
    # with all unique judgment queries before stage scoring, `latency_ms` here
    # reflects cached query lookup + retrieval rather than remote embedding
    # round-trip time (which runs once per unique query before `_score_stages`).
    latency_ms = float(response.metadata["latency_ms"])
    results = list(response.results)

    if reranker is not None:
        # Timed here and ADDED to the retrieval latency, rather than
        # replacing it or being dropped. The cross-encoder is by a wide
        # margin the most expensive thing in this stage — it is the cost a
        # reader is weighing the quality gain against — so a rerank stage
        # reporting only its retrieval time would show the model as very
        # nearly free, which is the opposite of true and is the number
        # `latency_p50_delta_ms` would then publish.
        rerank_started = time.perf_counter_ns()
        results = await reranker.rerank(query, results, top_k=top_k)
        latency_ms += (time.perf_counter_ns() - rerank_started) / _NS_PER_MS

    return results, latency_ms


async def _evaluate_judgment(
    judgment: Judgment,
    gold: _JudgmentGold,
    *,
    retriever: Retriever,
    top_k: int,
    mode: SearchMode,
    document_id_to_relpath: dict[str, str],
    reranker: RerankerProtocol | None = None,
    rerank_candidates: int = MAX_TOP_K,
) -> tuple[QueryResult, list[RetrievalResult]]:
    """Score one judgment against a live retriever in one retrieval mode.

    With a ``reranker``, this asks the retriever for ``rerank_candidates``
    results rather than ``top_k`` and reranks them back down. The wider
    fetch is the whole point: reranking truncates *after* reordering, so
    handing the model exactly ``top_k`` candidates leaves it able only to
    permute a fixed set, and every ``@k`` metric at the full cutoff is then
    pinned to the input stage's by arithmetic (ADR-0012 decision 1a).

    Args:
        judgment: The judgment to score.
        gold: The judgment's pre-resolved ground truth (:func:`_build_gold`).
        retriever: An open retriever snapshotting the freshly-ingested
            corpus.
        top_k: Results requested for this query.
        mode: The retrieval mode this stage measures. For a rerank stage
            this is the *input* stage's mode.
        document_id_to_relpath: ``document_id`` -> corpus-relative path, for
            labeling retrieved hits.
        reranker: Reranker to apply to this stage's candidates, or ``None``
            for a plain retrieval stage.
        rerank_candidates: Candidates fetched before reranking. Unused when
            ``reranker`` is ``None``.

    Returns:
        This judgment's fully-scored
        :class:`~groundkit.evals.schema.QueryResult`, and the raw
        :class:`~groundkit.contracts.RetrievalResult` list it was scored
        from. The raw list is returned rather than discarded so the synthesis
        pass can reuse the retrieval this call already performed: it used to
        re-fetch the winning stage for every judgment, doubling retrieval work
        on the ``--judge`` path and, with a dense or hybrid stage, doubling
        the embedding-provider calls too.

    Raises:
        EvalError: A retrieved hit's document has no corresponding entry
            among the indexed corpus documents, so the result cannot be
            labeled.
        RerankerNotConfiguredError: The reranker cannot load its model.
        RetrievalError: The reranker failed while scoring.
    """
    is_no_answer = judgment.category == "no_answer"
    gold_ids = gold.chunk_ids
    gold_results = gold.spans

    results, latency_ms = await _fetch_stage_results(
        retriever,
        judgment.query,
        top_k=top_k,
        mode=mode,
        reranker=reranker,
        rerank_candidates=rerank_candidates,
    )

    ranked_ids = [result.chunk_id for result in results]

    retrieved: list[RetrievedHit] = []
    for rank, result in enumerate(results, start=1):
        document = document_id_to_relpath.get(result.document_id)
        if document is None:
            raise EvalError(
                f"judgment {judgment.query_id!r}: retrieved document_id "
                f"{result.document_id!r} has no known corpus-relative path"
            )
        retrieved.append(
            RetrievedHit(
                rank=rank,
                document=document,
                start_offset=result.start_offset,
                end_offset=result.end_offset,
                score=result.score,
                is_relevant=result.chunk_id in gold_ids,
            )
        )

    metrics: QueryMetrics | None = None
    total_relevant_chunks = 0
    if not is_no_answer:
        recalls = {k: recall_at_k(ranked_ids, gold_ids, k=k) for k in RECALL_K_VALUES}
        metrics = QueryMetrics(
            recall_at_1=recalls[1],
            recall_at_5=recalls[5],
            recall_at_10=recalls[10],
            reciprocal_rank=reciprocal_rank(ranked_ids, gold_ids),
            ndcg_at_10=ndcg_at_k(ranked_ids, gold_ids, k=NDCG_K),
        )
        total_relevant_chunks = len(gold_ids)

    return (
        QueryResult(
            query_id=judgment.query_id,
            query=judgment.query,
            category=judgment.category,
            is_no_answer=is_no_answer,
            gold=gold_results,
            total_relevant_chunks=total_relevant_chunks,
            retrieved=retrieved,
            metrics=metrics,
            latency_ms=latency_ms,
        ),
        results,
    )
