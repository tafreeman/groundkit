# groundkit

Point an AI assistant at a folder of documents and it will answer confidently
whether or not the documents support the answer. It might summarize them
faithfully, or it might invent a detail or attribute a claim to a document that
does not contain it, and nothing about how the answer sounds tells you which.

groundkit is a retrieval system built to narrow that gap. It finds the passages
that match a query, and every result names the exact source file and character
range it came from. That pointer is a **citation**, and it works because groundkit
first splits every document into small, bounded passages called **chunks**.

Search returns the indexed text without re-reading the source for every hit, so it
stays fast. Before you rely on a result, call `fetch_chunk` (over MCP or REST) or
`verify_citation` (in Python), which re-reads the source and confirms the cited
text is still there. That checks the passage against its source. It does not check
whether an AI's answer is supported by the passage.

groundkit is for engineers who need a retrieval component under an AI assistant, a
support tool or a search feature, including one that connects an assistant like
Claude over **MCP** (Model Context Protocol, the standard AI assistants use to call
external tools). Today you can point it at a folder of Markdown or text files, or
at a URL, and get verifiable search results. Ingesting local PDF or HTML files is
not built yet; see [Known limitations](limitations.md).

## What it does

- **Hybrid retrieval.** BM25 keyword search and dense embeddings (matching by
  meaning, so "car" can match "automobile") are merged by reciprocal-rank fusion
  (RRF) over an index that survives restarts. An optional local cross-encoder
  reranker adds a slower, more accurate second pass over the top results.
- **Verifiable citations.** Every passage carries a document ID, chunk ID and
  character offsets that resolve back to the source, plus a function that checks
  them.
- **A retrieval eval harness.** A fixed set of questions with known-correct
  answers is scored against a labelled golden corpus by deterministic, unit-tested
  metric code. BM25-only is the baseline that every feature reports a delta
  against, including when the delta is negative. The harness can also score your
  own corpus and judgments or a public BEIR benchmark, and put a confidence
  interval around a delta.
- **Local by default.** Embeddings come from a local Ollama server and the index is
  a set of files, so `grk` works end to end with no cloud credentials.

## Status

!!! note "v0.2.1 is on PyPI, with one first-use defect"

    Every phase in
    [SPEC.md](https://github.com/tafreeman/groundkit/blob/main/SPEC.md) §9 is
    marked done, and `pip install groundkit` works. In 0.2.1, leaving `--index-dir`
    at its default (a relative path) makes every command after the first crash. It
    is fixed on `main` but not yet released, so install from source or pass an
    absolute `--index-dir` (see [Installation](getting-started/installation.md)).
    [Known limitations](limitations.md) is the authoritative list of what does not
    work.

!!! note "Inbound DNS rebinding is closed since v0.2.0"

    v0.2.0 added `Host` header validation
    ([ADR-0024](adr/ADR-0024-host-header-validation-on-both-transports.md)), which
    the v0.1.0 wheel does not have. See [Security](security.md#version-scope) and
    the `[0.2.0]` section of
    [CHANGELOG.md](https://github.com/tafreeman/groundkit/blob/main/CHANGELOG.md).

## What makes it different from a RAG demo

**No LLM runs in the retrieval path.** BM25 scoring, fusion and citation resolution
are plain typed functions, and the only models involved are the embedding model and
the optional cross-encoder, so retrieval quality is something you measure rather
than judge by impression.

**The harness came before the features.** The eval harness and golden corpus landed
before hybrid retrieval and rerank, so every retrieval feature since then arrived
with a measured delta against the BM25 baseline.

**It fails closed.** An unknown config key stops startup, and an unconfigured
provider raises a typed error. Hybrid search against a collection with no vectors
is refused instead of being answered with lexical results
([ADR-0008](adr/ADR-0008-dense-search-requires-a-dense-collection.md)). There is no
cross-provider embedding fallback, because mixing two models' vectors in one index
corrupts it without any visible error.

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

You will not find a recall or nDCG figure written into this site. A number appears
in a doc only when a generated eval artifact or a live badge produced it (SPEC.md
§2). The [eval harness guide](guides/evals.md) shows how to generate the report
yourself, offline, from a clean clone.

## Provenance

groundkit is a standalone successor to the RAG library inside
[agentic-runtime-platform](https://github.com/tafreeman/agentic-runtime-platform).
An audit of that library confirmed eight gaps, among them no persistence across
processes, no retrieval-quality metrics and no service or MCP surface.
[ADR-0001](adr/ADR-0001-promote-vs-rewrite.md) records which modules were ported and
which were rewritten to close them, along with the seven defects that were not
allowed to survive the port.

groundkit imports nothing from the other projects in this portfolio. It does not
depend on [executionkit](https://github.com/tafreeman/executionkit) for LLM calls
(ADR-0017 decision 6), and
[agentic-evalkit](https://github.com/tafreeman/agentic-evalkit) can grade its
retrieval from outside, through that project's HTTP and MCP targets.
