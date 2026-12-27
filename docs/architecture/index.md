# Architecture

This page shows how groundkit's components fit together and which mechanism enforces
each of its non-negotiable principles. It is written for anyone who is about to change
the code, or who wants to understand the structure of the system before reading about
one component. If a term such as chunk, BM25, hybrid, eval harness or ADR is new to
you, [Concepts](../concepts.md) explains it first.

groundkit is a retrieval service built around one commitment:
**[the core is deterministic, and the LLM sits at the boundary](../concepts.md#deterministic-core-llm-at-the-boundary).**
Ingestion, chunking, indexing, scoring, fusion and citation resolution are all pure,
typed, tested code, and no generative model runs in the retrieval path. As a result,
retrieval quality is *measurable*, which is why the
[eval harness](../concepts.md#measuring-quality-the-eval-harness) was built before hybrid
retrieval and rerank. Dense search and rerank do run embedding and cross-encoder models,
but those only score text and never write it.

## Components

```
ingestion/          loaders (path-contained), chunking (offset-preserving)
index/              bm25 (persisted), dense (LanceDB), metadata (SQLite)
retrieval/          search orchestration, RRF fusion, rerank, citations
providers/          embeddings (Ollama | OpenAI-compat), redaction,
                    optional query-rewrite/synthesis
service/            FastAPI api, MCP server
evals/ (package)    deterministic metrics engine
cli                 grk
```

Packages sit in six layers (kernel, core, providers, answer-evals, service, cli) and
dependencies point downward only: `tests/test_layer_contract.py` fails when any import,
including one under `TYPE_CHECKING`, reaches a layer its rule does not allow, reading the
layer map from `.archify/analysis.config.json`, the same file Archify analyzes with.
Findings the project has decided to leave as they are sit in
`.archify/analysis-baseline.json`, each with its reason; pass that file to Archify with
`--baseline`.

Every component boundary is a `typing.Protocol` seam with a conformance test.
The predecessor project allowed its implementations to drift from their interfaces
because nothing checked them, and [ADR-0001](../adr/ADR-0001-promote-vs-rewrite.md)
hazards 3-4 record what that cost.

## The principles, and what enforces each

Each of SPEC.md §2's non-negotiables has a mechanism:

| Principle | What enforces it |
|---|---|
| Deterministic core, LLM at the boundary | No LLM import anywhere under `retrieval/`; the rerank model import is deferred and optional. See [The LLM boundary](llm-boundary.md). |
| Citations are verifiable | Every result carries document ID, chunk ID and char offsets; `retrieval.verify_citation` re-reads the source and checks them. |
| Anonymization at the LLM boundary | Enforced on **chat** prompts that leave the machine (`build_chat` wraps the provider in `RedactingChat`, no opt-out); deliberately absent on the embedding boundary (ADR-0017 decision 5). [The LLM boundary](llm-boundary.md) states what the pattern pass does and does not cover. |
| Fail closed | Frozen Pydantic models with `extra="forbid"`; an unconfigured provider raises a typed error; no cross-provider embedding fallback, ever. |
| Real data only | No metric value is written into any document by policy. Numbers come from generated eval artifacts or live badges. |
| No in-process state shadowing persisted state | SQLite is the durable truth; the BM25 index is rebuilt at open ([ADR-0002](../adr/ADR-0002-index-persistence.md)). |

## Data model

The data model is frozen Pydantic v2 models with `extra="forbid"`: `Document`,
`Chunk` (`chunk_id`, `document_id`, `chunk_index`, `content`, character offsets
`start_offset` and `end_offset`, `metadata`), `RetrievalResult` and `Citation`.
Confidence thresholds are defined as named constants. See the
[contracts reference](../reference/contracts.md) for the full definitions.

## Persistence

Each collection has its own set of files in the index directory. A LanceDB table holds
the vectors and chunk references, while a SQLite database holds the documents, chunks,
offsets and the ingestion state that makes re-indexing incremental. Content-hash deduplication
runs when data is written, and a collection that has ingested URLs also has a
`<collection>.snapshots/` directory that holds the fetched content.

This layout has two consequences to know before you deploy:

- **SQLite here is content-bearing data, not just an index.** It holds your document
  text, so deletion behaviour, file permissions, backup scope and retention are product
  decisions, not details to settle later.
- **Deleting a collection means deleting all of its files:** the `.sqlite3` file, the
  `.lance` directory and, if you ingested URLs, the `.snapshots` directory. None is
  inferable from another's absence, and
  [ADR-0011](../adr/ADR-0011-bm25-only-ingest-refuses-a-dense-collection.md) covers the
  failure when they disagree.

## Where the decisions are recorded

Every irreversible decision gets an **ADR**, which is a short record of what was
decided, which alternatives were rejected and why (see
[Concepts](../concepts.md#adrs-recording-a-decision-so-it-stays-one)). The
[ADR index](../adr/index.md) is the full list, and the following records explain the
most about retrieval behaviour:

- [ADR-0002](../adr/ADR-0002-index-persistence.md): why SQLite is the truth and BM25
  rebuilds at open.
- [ADR-0005](../adr/ADR-0005-fusion-and-rerank-scoring.md): rank-based RRF, and why rerank
  scores are sigmoid-normalized.
- [ADR-0007](../adr/ADR-0007-default-retrieval-mode.md): why BM25 is still the default
  even though hybrid measures better.
- [ADR-0008](../adr/ADR-0008-dense-search-requires-a-dense-collection.md): why a hybrid
  search against a vector-less collection is an error rather than a silent fallback.
