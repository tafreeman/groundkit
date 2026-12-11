# groundkit

Point an AI assistant at a folder of documents and it will answer confidently
whether or not the documents support the answer. It might summarize them
faithfully. It might also invent a detail or attribute a claim to a document that
does not contain it, and nothing about how the answer sounds tells you which.

groundkit is a retrieval system built to close that gap: find the right passage,
and prove it is the right passage. Every result names the exact source file and
character range it came from. That pointer is a **citation**, and it works
because groundkit first splits every document into small, bounded passages
(**chunks**).

Search returns the indexed text quickly and does not re-read the source for every
hit. Before you rely on a result, `fetch_chunk` (over MCP or REST) or
`verify_citation` (in Python) re-reads the source and confirms the cited text is
still there. That checks the passage against its source. It does not check
whether an AI's answer is supported by the passage.

**Who this is for:** engineers and technical evaluators looking for a retrieval
component to sit under an AI assistant, a support tool or a search feature,
including one that connects an assistant like Claude over **MCP** (Model Context
Protocol, the standard AI assistants use to call external tools). Today you can
point it at a folder of Markdown or text files, or a URL, and get verifiable
search results. Ingesting local PDF or HTML files is not built; see
[Known limitations](limitations.md).

## What it does

Grounded, citation-verifiable hybrid retrieval: a persisted BM25 + dense index, a
named MCP server and a retrieval eval harness, local by default.

- **Hybrid retrieval.** **BM25** (keyword search) and **dense embeddings**
  (matching by meaning, so "car" can match "automobile") merged by
  **reciprocal-rank fusion (RRF)**, over an index that survives restarts. An
  optional local **cross-encoder reranker** adds a slower, more accurate second
  pass over the top results.
- **Verifiable citations.** Every passage carries a document ID, chunk ID and
  character offsets that resolve back to the source, plus a function that checks
  them.
- **A retrieval eval harness.** A fixed set of questions with known-correct
  answers, scored against a labelled golden corpus by deterministic, unit-tested
  metric code. BM25-only is the baseline every feature reports a delta against,
  including when the delta is negative. It also scores any corpus and judgment
  set, including a public BEIR benchmark, and can put a confidence interval
  around a delta.
- **Local by default.** Ollama embeddings and a file-based index. `grk` works end
  to end with no cloud credentials.

## Status

!!! note "v0.2.1 is on PyPI, with one first-use defect"

    All seven phases in
    [SPEC.md](https://github.com/tafreeman/groundkit/blob/main/SPEC.md) §9 are
    done, and `pip install groundkit` works. In 0.2.1, leaving `--index-dir` at its
    default (a relative path) makes every command after the first crash. It is
    fixed on `main` but not yet released: install from source or pass an absolute
    `--index-dir` (see [Installation](getting-started/installation.md)).
    [Known limitations](limitations.md) is the authoritative list of what does not
    work.

!!! note "Inbound DNS rebinding is closed since v0.2.0"

    v0.2.0 added `Host` validation
    ([ADR-0024](adr/ADR-0024-host-header-validation-on-both-transports.md)), which
    the v0.1.0 wheel does not have. See [Security](security.md#version-scope) and
    the `[0.2.0]` section of
    [CHANGELOG.md](https://github.com/tafreeman/groundkit/blob/main/CHANGELOG.md).

## What makes it different from a RAG demo

**The core is deterministic.** No model runs in the retrieval path. Scoring,
fusion and citation resolution are pure typed functions, so retrieval quality is a
measurement rather than an impression.

**The harness came before the features.** The eval harness and golden corpus
landed ahead of hybrid retrieval and rerank, so every retrieval feature since has
arrived with a measured delta against the BM25 baseline.

**It fails closed.** An unknown config key stops startup. An unconfigured provider
raises a typed error. Hybrid search against a collection with no vectors is
refused, not silently answered with lexical results
([ADR-0008](adr/ADR-0008-dense-search-requires-a-dense-collection.md)). There is
no cross-provider embedding fallback anywhere, because mixing semantic spaces
corrupts an index quietly.

## Start here

<div class="grid cards" markdown>

- **[Installation](getting-started/installation.md)**: install, and what the
  optional extras cost you.
- **[Quickstart](getting-started/quickstart.md)**: index a file, search it and
  check a citation.
- **[MCP clients](guides/mcp-clients.md)**: connect Claude Desktop or Claude Code
  to a running collection.
- **[Retrieval modes](guides/retrieval-modes.md)**: which mode to use, and the one
  thing hybrid cannot do.
- **[The LLM boundary](architecture/llm-boundary.md)**: where text can leave the
  process, and what is redacted.

</div>

## No numbers here

You will not find a recall or nDCG figure written into this site. A number
appears in a doc only when a generated eval artifact or a live badge produced it
(SPEC.md §2). The [eval harness guide](guides/evals.md) shows how to generate the
report yourself in two commands from a clean clone.

## Provenance

groundkit is a standalone successor to the RAG library inside
[agentic-runtime-platform](https://github.com/tafreeman/agentic-runtime-platform),
built to close its verified production gaps. [ADR-0001](adr/ADR-0001-promote-vs-rewrite.md)
records the per-module promote-vs-rewrite decision, the gap audit and the
port-time hazard list. Each named hazard is a spec obligation with a fix and a
regression test.

groundkit composes with the rest of the portfolio without importing into it. It may
consume [executionkit](https://github.com/tafreeman/executionkit) for LLM call
patterns at the synthesis boundary, and
[agentic-evalkit](https://github.com/tafreeman/agentic-evalkit) can grade it
through that project's HTTP/MCP `ExecutionTarget` boundary.
