# Retrieval modes

groundkit can find results in three ways: by matching the literal words in a query, by
matching what the query *means*, or by combining both approaches. This page helps you
choose between them, and you select one on `grk search` with `--mode bm25` (the
default), `--mode dense` or `--mode hybrid`.

## The short answer

Use **hybrid** retrieval if you have an embedding provider configured and your users
ask open-ended questions. Stay on **BM25** if your application needs "I found nothing"
to remain a possible answer.

| Mode | What it is | What it buys you | What it costs | Can it say "I don't know"? |
|---|---|---|---|---|
| **BM25** (the default) | Keyword matching: ranks a chunk by how many words it shares with your query, the scored version of Ctrl+F | Works instantly, everywhere | Nothing beyond the base install | **Yes.** Returns nothing when no indexed chunk shares a term with the query |
| **Dense** | Meaning-based matching: an embedding model turns text into a vector, so a query about "cars" can find a chunk about "automobiles" | Finds relevant results that share no words with the query | An embedding provider must be running (local Ollama or a cloud endpoint), and documents must be ingested with `--dense` (see below) | In principle, yes, but no safe default cutoff has been measured, so it ships off |
| **Hybrid** | BM25 and dense run together and their two ranked lists are merged (reciprocal rank fusion, RRF) | Combines literal-word and meaning-based matches; measured better than BM25 alone on every retrieval-quality metric | Same setup as dense, plus noticeably more time per query | **No.** Always returns its top results, however irrelevant (see the warning below) |

The golden corpus is a small, fixed set of documents and questions with
known-correct answers (see the [eval harness guide](evals.md)). Measured against it
with a real embedding model, hybrid retrieval beat the BM25 baseline on every retrieval-quality
metric, and no metric regressed. No figure is written here on purpose (SPEC.md §2), but
you can reproduce the comparison with one command:

```bash
uv run grk eval --dense --embed-model nomic-embed-text
```

Read that result as a point estimate over a few dozen queries on one small corpus,
not as a general finding about hybrid retrieval. With a query set that small, you
cannot tell by inspecting the number whether a modest delta reflects the retrieval
mode or the particular queries in the set. `groundkit.evals.significance` separates
those two effects, and the [eval harness guide](evals.md#is-a-delta-real) shows how to
put a confidence interval around a stage comparison. For your own corpus, let the
tradeoff described below decide the choice.

## Why BM25 is still the default

The default retrieval path must not require a model server. `grk` works end to end
with no cloud credentials and nothing running locally, and BM25 is what makes that
possible. Hybrid retrieval scoring *better* on the metrics does not make it a safe
default, because it cannot run on a machine without Ollama.
[ADR-0007](../adr/ADR-0007-default-retrieval-mode.md) records the decision.

## The tradeoff the metrics do not show

!!! warning "Hybrid cannot abstain"

    BM25 returns nothing when no indexed chunk shares a term with your query. Hybrid
    always returns its top-k, however irrelevant, because fused scores are
    rank-derived and no score threshold applies to them
    ([ADR-0005](../adr/ADR-0005-fusion-and-rerank-scoring.md) decision 6).

    Ask a question your corpus cannot answer and BM25 says nothing while hybrid
    answers confidently. `--mode dense` *does* honour `score_threshold` (a minimum
    relevance score below which a mode returns nothing), but no defensible default
    has been measured, so it is off.

Hybrid retrieval also needs a running embedding provider and adds substantially more
latency to every query, while BM25 requires neither.

## Building a dense collection

A collection is a named, self-contained index, and the `--collection NAME` option
lets you keep several of them side by side, each searched independently. The commands
below run from a clone. With a PyPI install, drop `uv run`. **`--mode
hybrid` only works against a collection that was ingested with `--dense`, and you
cannot upgrade a collection in place.**

```bash
uv run grk ingest ./docs                       # BM25-only collection
uv run grk search "your query" --mode hybrid   # error: no embedding-identity manifest
uv run grk ingest ./docs --dense               # "0 vectors written" — all hash-skipped
```

Ingestion is incremental by content hash, and the hash comparison runs *before*
embedding. That ordering prevents unchanged documents from being embedded again on
every run, but it is also why adding `--dense` afterwards backfills nothing. Only
documents whose content changes later gain vectors, so the collection stays without
vectors.

Pass `--dense` from the first ingest instead:

```bash
ollama pull nomic-embed-text                       # the default model
uv run grk ingest ./docs --collection dense --dense
uv run grk search "your query" --collection dense --mode hybrid
```

To use another embedding model, pass `--embed-model` and `--embed-dimensions` on both
the ingest and the search. A collection stays bound to the model it was built with.

To convert an existing collection, you have to delete it and ingest the documents
again. Remove both `.groundkit/<collection>.sqlite3` **and**
`.groundkit/<collection>.lance`, then run the `--dense` ingest shown above, because
deleting one without the other leaves a collection whose two halves disagree.

### Why the mismatch is an error

The search fails loudly rather than answering
([ADR-0008](../adr/ADR-0008-dense-search-requires-a-dense-collection.md)). It used to
return BM25's ranking stamped `"stage": "fusion"`: lexical results labelled as hybrid,
with no error and no way for a caller to tell.

`--mode bm25` is unaffected, and a dense-paired retriever may still search with `bm25`,
because only the modes that need vectors are refused. The inverse hazard is a BM25-only
ingest over a dense collection, which would orphan its vectors, and it is refused too
([ADR-0011](../adr/ADR-0011-bm25-only-ingest-refuses-a-dense-collection.md)).

## Rerank

A reranker is an optional second pass that re-scores the top few results more
accurately, at the cost of speed. It refines the output of whichever retrieval mode
already ran rather than replacing that mode, and the optional local cross-encoder
reranker reorders the best available upstream stage
([ADR-0012](../adr/ADR-0012-rerank-eval-stage-reorders-upstream-stage.md)). The
reranker runs entirely in-process, so no text is transmitted anywhere to rerank it,
and it requires the `rerank` extra (see
[Installation](../getting-started/installation.md)). You can use it through
`grk eval --rerank` and through the service (`grk serve --rerank` or
`grk serve-mcp --rerank`), but not through `grk search`.

Raw cross-encoder logits are unbounded and often negative, so groundkit applies
sigmoid normalization before they reach a `RetrievalResult`, whose score contract
requires a non-negative value ([ADR-0005](../adr/ADR-0005-fusion-and-rerank-scoring.md)
decision 4).

## Next

[Eval harness](evals.md) shows how the hybrid-versus-BM25 comparison is produced and
how to reproduce it on your own corpus. [Deployment](deployment.md) covers running
these modes as a service.
