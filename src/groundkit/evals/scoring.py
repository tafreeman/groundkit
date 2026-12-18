"""Aggregation and per-stage scoring for the eval harness.

Pure functions over already-scored :class:`~groundkit.evals.schema.QueryResult`
lists: the mean metric set, the per-category breakdown, the nearest-rank latency
percentiles and the assembled :class:`~groundkit.evals.schema.StageResult`.
Split out of :mod:`groundkit.evals.runner`, which keeps the orchestration
(corpus preparation, indexing, retrieval, report assembly) and re-exports these
names so existing imports keep working.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING

from groundkit.errors import EvalError
from groundkit.evals.metrics import mean
from groundkit.evals.schema import MetricSet, QueryResult, StageName, StageResult

if TYPE_CHECKING:
    from collections.abc import Sequence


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
