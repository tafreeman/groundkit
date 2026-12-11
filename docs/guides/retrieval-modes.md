# Retrieval modes

groundkit can find results three ways: by matching the literal words in a query, by
matching what the query *means*, or by combining both. This page helps you choose.
`grk search` takes `--mode bm25` (the default), `--mode dense` or `--mode hybrid`.

## The short answer

Use **hybrid** if you have an embedding provider configured and your users ask
open-ended questions. Stay on **BM25** if "I found nothing" needs to be a possible
answer.

| Mode | What it is | What it buys you | What it costs | Can it say "I don't know"? |
|---|---|---|---|---|
| **BM25** (the default) | Keyword matching: ranks a chunk by how many words it shares with your query, the scored version of Ctrl+F | Works instantly, everywhere | Nothing beyond the base install | **Yes.** Returns nothing when no indexed chunk shares a term with the query |
| **Dense** | Meaning-based matching: an embedding model turns text into a vector, so a query about "cars" can find a chunk about "automobiles" | Finds relevant results that share no words with the query | An embedding provider must be running (local Ollama or a cloud endpoint), and documents must be ingested with `--dense` (see below) | In principle, yes, but no safe default cutoff has been measured, so it ships off |
| **Hybrid** | BM25 and dense run together and their two ranked lists are merged (reciprocal rank fusion, RRF) | Combines literal-word and meaning-based matches; measured better than BM25 alone on every retrieval-quality metric | Same setup as dense, plus noticeably more time per query | **No.** Always returns its top results, however irrelevant (see the warning below) |

Measured against the golden corpus (a small, fixed set of documents and questions
with known-correct answers; see the [eval harness guide](evals.md)) with a real
embedding model, hybrid beat the BM25 baseline on every retrieval-quality metric
with no metric regressing. No figure is written here on purpose (SPEC.md §2), and
you can reproduce it in one command:

```bash
uv run grk eval --dense --embed-model nomic-embed-text
```

Read that as a point estimate over a few dozen queries on one small corpus, not a
general result about hybrid retrieval. On a set that size, a modest delta and the
particular queries in the set cannot be told apart by inspecting the number.
`groundkit.evals.significance` separates them, and the
[eval harness guide](evals.md#is-a-delta-real) shows how to put a confidence
interval around a stage comparison. The tradeoff below should decide the choice for
your corpus.

## Why BM25 is still the default

The default path may not require a model server. `grk` works end to end with no
cloud credentials and nothing running locally, and BM25 is what makes that true.
Hybrid being *better* on the metrics does not make it a safe default when it cannot
run on a machine without Ollama.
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

Hybrid also needs a running embedding provider and costs substantially more latency
per query. BM25 needs neither.

## Building a dense collection

A collection is a named, self-contained index. `--collection NAME` lets you keep
several side by side, each searched independently. **`--mode hybrid` only works
against a collection ingested with `--dense`, and you cannot upgrade a collection in
place.**

```bash
uv run grk ingest ./docs                       # BM25-only collection
uv run grk search "your query" --mode hybrid   # error: no embedding-identity manifest
uv run grk ingest ./docs --dense               # "0 vectors written" — all hash-skipped
```

Ingestion is incremental by content hash, and that check runs *before* embedding.
That stops unchanged documents being re-embedded on every run, and it is also why
turning `--dense` on afterwards backfills nothing. Only documents whose content
changes later gain vectors, so the collection stays vector-less.

Do this from the first ingest instead:

```bash
ollama pull nomic-embed-text                       # any embedding model works
uv run grk ingest ./docs --collection dense --dense
uv run grk search "your query" --collection dense --mode hybrid
```

To convert an existing collection, delete it and re-ingest. Remove both
`.groundkit/<collection>.sqlite3` **and** `.groundkit/<collection>.lance`, then run
the `--dense` ingest above. Deleting one without the other leaves a collection whose
two halves disagree.

### Why the mismatch is an error

The search fails loudly rather than answering
([ADR-0008](../adr/ADR-0008-dense-search-requires-a-dense-collection.md)). It used to
return BM25's ranking stamped `"stage": "fusion"`: lexical results labelled as
hybrid, with no error and no way for a caller to tell.

`--mode bm25` is unaffected, and a dense-paired retriever may still search `bm25`;
only the modes that need vectors are refused. The inverse hazard, a BM25-only ingest
over a dense collection, which would orphan its vectors, is refused too
([ADR-0011](../adr/ADR-0011-bm25-only-ingest-refuses-a-dense-collection.md)).

## Rerank

A reranker is an optional, slower, more accurate second pass that re-scores the top
few results. It refines whichever mode already ran and does not replace it. The
optional local cross-encoder reranker reorders the best available upstream stage
([ADR-0012](../adr/ADR-0012-rerank-eval-stage-reorders-upstream-stage.md)). It runs
entirely in-process, so no text is transmitted to rerank it, and it needs the
`rerank` extra (see [Installation](../getting-started/installation.md)). It is
reachable through `grk eval --rerank` and the service (`grk serve --rerank`), not
through `grk search`.

Raw cross-encoder logits are unbounded and often negative, so groundkit
sigmoid-normalizes them before they reach a `RetrievalResult`, whose score contract
is non-negative ([ADR-0005](../adr/ADR-0005-fusion-and-rerank-scoring.md)
decision 4).

## Next

[Eval harness](evals.md) shows how the hybrid-versus-BM25 comparison is produced and
how to reproduce it on your own corpus. [Deployment](deployment.md) covers running
these modes as a service.
