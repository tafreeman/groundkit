# Installation

This page explains how to install groundkit and helps you decide which optional
components you need. The base installation does not require any accounts, API keys or
other running services.

groundkit targets Python 3.11+ and uses [uv](https://docs.astral.sh/uv/), a Python
package and environment manager, to create environments and lock dependencies.

## Which install gets which fixes

The current PyPI release is 0.2.1, and it has one defect that matters on first use.
If you leave `--index-dir` at its default, which is the relative path `.groundkit`,
every command after the first one fails with `ValueError: relative path can't be
expressed as a file URI`. The fix is already on `main` but has not been published in
a PyPI release yet, so until the next release you should do one of the following:

- Install from source to get the fix:

    ```bash
    pip install "git+https://github.com/tafreeman/groundkit.git"
    ```

- Install 0.2.1 from PyPI (below) and always pass an absolute `--index-dir`, as the
  [Quickstart](quickstart.md) does.

A clone of the repository (see [From a clone](#from-a-clone)) also runs `main`, so it
includes the fix as well. You can check which one you have with `grk --version`.
A source install or clone reports a development version while a PyPI install reports
`0.2.1`.

## From PyPI

```bash
pip install groundkit
```

The base installation gives you BM25 keyword retrieval, a persisted index that
survives restarts, citation-resolving search and the `grk` command-line interface. It
installs `pydantic`, `httpx`, `fastapi`, `uvicorn`, `mcp` (the SDK for the Model
Context Protocol, see [MCP clients](../guides/mcp-clients.md)) and `opentelemetry-api`,
which provides tracing hooks that stay inactive until you configure a destination.
The base installation needs no credentials.

## From a clone

You need a clone if you want to develop against groundkit (see
[Development install](#development-install)) or to run the evaluation harness on
version 0.2.1. The 0.2.1 wheel does not include the golden corpus that `grk eval`
scores, while `main` does include it in the wheel (see `CHANGELOG.md`, Unreleased).

```bash
git clone https://github.com/tafreeman/groundkit
cd groundkit
uv sync
```

After `uv sync` finishes, you have the same base installation plus the evaluation
harness (see [Eval harness](../guides/evals.md)).

## Extras

Extras are optional add-on packages that are expensive enough that the default
installation should not include them. You request one by naming it in brackets, for
example `pip install "groundkit[dense]"`, or from a clone with `uv sync --extra <name>`.

=== "Dense retrieval"

    ```bash
    uv sync --extra dense
    ```

    This extra adds LanceDB, the vector store behind `--mode dense` and `--mode hybrid`.
    Dense retrieval matches by meaning rather than exact words, so a query for "car" can
    find a passage about "automobile". Because each chunk has to be converted into its
    meaning representation ahead of time, you also need an embedding provider, which is
    described below. [Retrieval modes](../guides/retrieval-modes.md) covers the
    tradeoff.

=== "Cross-encoder rerank"

    ```bash
    uv sync --extra rerank
    ```

    This extra adds `sentence-transformers`, which also installs torch and makes it a
    multi-gigabyte installation. It enables the optional reranker, which is a slower
    but more accurate second pass over the top few results. The extra is not part of
    the development dependency group, and the default CI job never installs it, so a
    separate gated workflow verifies the backend instead.

=== "Tracing"

    ```bash
    uv sync --extra otel
    ```

    This extra adds the OpenTelemetry SDK and the OTLP exporters that send your trace
    data to a destination. See [Deployment](../guides/deployment.md).

=== "PDF and HTML"

    ```bash
    uv sync --extra pdf --extra html
    ```

    These extras add `pypdf` and `beautifulsoup4`, which support citation verification
    for PDF and HTML sources. Note that `grk ingest` does not yet read local `.pdf` or
    `.html` files; see [Known limitations](../limitations.md) and
    [Extracted and remote source loaders](../specs/loaders-extracted-and-remote-sources.md).
    The `html` extra is also what allows `grk ingest <url>` to ingest a page that returns
    HTML, because the same extractor strips the tags. Without it, ingestion refuses an
    HTML response with an error, while plain-text responses do not need any extra.

## An embedding provider

Dense and hybrid retrieval both need embeddings, which by default come from a local
Ollama instance. Pull an embedding model with the following command:

```bash
ollama pull nomic-embed-text
```

groundkit connects to `http://127.0.0.1:11434` unless you configure a different
address, and nothing leaves your machine on this path.

You can opt into an OpenAI-compatible endpoint as an alternative. Before you enable
it, read [The LLM boundary](../architecture/llm-boundary.md), because your full
document text and every query are sent to that endpoint. The redaction pass
(`providers/redaction.py`) only covers chat egress. The embedding boundary
deliberately has no redaction, which is a recorded deviation
([ADR-0017](../adr/ADR-0017-chat-seam-and-redaction-boundary.md) decision 5).

## Development install

```bash
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov && uv run coverage report
```

CI enforces the 80% coverage floor twice, once on the whole package and once on the
SPEC.md §8 core subset, so a well-tested peripheral module cannot compensate for an
under-tested core module. The core subset is defined by the list in the
`[tool.groundkit.coverage]` table of `pyproject.toml`. See [CONTRIBUTING.md](https://github.com/tafreeman/groundkit/blob/main/CONTRIBUTING.md)
for the full gate list.

To build the docs site locally:

```bash
uv sync --group docs --extra dense
uv run mkdocs serve
```

The documentation build requires the `dense` extra, because the API reference imports
groundkit in order to render it. CI builds the site with `--strict`, so a broken link,
a missing anchor or a page that is absent from the navigation will fail the build.

## Next

Continue with the [Quickstart](quickstart.md), which takes you from an empty folder
to a working search and shows you how to check a citation.
