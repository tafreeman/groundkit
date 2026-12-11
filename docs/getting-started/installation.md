# Installation

This page gets groundkit onto your machine and tells you which optional pieces you
need. The base install needs no accounts, no API keys and no other service running.

groundkit targets Python 3.11+ and uses [uv](https://docs.astral.sh/uv/), a Python
package and environment manager, for environments and locking.

## Which install gets which fixes

The current PyPI release is 0.2.1. It has one defect that matters on first use: if
you leave `--index-dir` at its default (the relative path `.groundkit`), every
command after the first fails with `ValueError: relative path can't be expressed
as a file URI`. The fix is on `main` but not in a PyPI release yet. Until the next
release, do one of these:

- Install from source to get the fix:

    ```bash
    pip install "git+https://github.com/tafreeman/groundkit.git"
    ```

- Install 0.2.1 from PyPI (below) and always pass an absolute `--index-dir`, as the
  [Quickstart](quickstart.md) does.

A clone (see [From a clone](#from-a-clone)) also runs `main` and has the fix. A
source install or clone reports a development version (`grk --version`); a PyPI
install reports `0.2.1`.

## From PyPI

```bash
pip install groundkit
```

This is the base install: BM25 keyword retrieval, a persisted index that survives
restarts, citation-resolving search and the `grk` CLI. It pulls in `pydantic`,
`httpx`, `fastapi`, `uvicorn`, `mcp` (the SDK for the Model Context Protocol, see
[MCP clients](../guides/mcp-clients.md)) and `opentelemetry-api` (tracing hooks,
inert until you configure a destination). It needs no credentials.

## From a clone

Use a clone to develop against groundkit (see
[Development install](#development-install)) or to run the eval harness on 0.2.1,
whose wheel does not include the golden corpus that `grk eval` scores. `main`
includes it in the wheel (see `CHANGELOG.md`, Unreleased).

```bash
git clone https://github.com/tafreeman/groundkit
cd groundkit
uv sync
```

That gives you the same base install plus the eval harness (see
[Eval harness](../guides/evals.md)).

## Extras

Extras are optional add-on packages whose cost is real enough that a default
install should not pay it. Name one in brackets, for example `pip install
"groundkit[dense]"`. From a clone, use `uv sync --extra <name>`.

=== "Dense retrieval"

    ```bash
    uv sync --extra dense
    ```

    Adds LanceDB, the vector store behind `--mode dense` and `--mode hybrid`. Dense
    retrieval matches by meaning rather than exact words, so a query for "car" can
    find a passage about "automobile". Each chunk has to be converted to its
    meaning representation ahead of time, so this extra also needs an embedding
    provider (below). [Retrieval modes](../guides/retrieval-modes.md) covers the
    tradeoff.

=== "Cross-encoder rerank"

    ```bash
    uv sync --extra rerank
    ```

    Adds `sentence-transformers`, and through it torch, a multi-gigabyte install.
    It enables the optional reranker, a slower, more accurate second pass over the
    top few results. The extra is not in the dev group and CI's default job never
    installs it; a separate gated workflow proves the backend instead.

=== "Tracing"

    ```bash
    uv sync --extra otel
    ```

    Adds the OpenTelemetry SDK and OTLP exporters that ship trace data somewhere.
    See [Deployment](../guides/deployment.md).

=== "PDF and HTML"

    ```bash
    uv sync --extra pdf --extra html
    ```

    Adds `pypdf` and `beautifulsoup4`, which back PDF and HTML citation
    verification. `grk ingest` does not yet read local `.pdf` or `.html` files; see
    [Known limitations](../limitations.md) and
    [Extracted and remote source loaders](../specs/loaders-extracted-and-remote-sources.md).
    The `html` extra is also what lets `grk ingest <url>` ingest a page that
    returns HTML, because the same extractor strips its tags. Without it, ingest
    refuses an HTML response with an error. Plain-text responses need no extra.

## An embedding provider

Dense and hybrid retrieval need embeddings. The default provider is a local Ollama
instance:

```bash
ollama pull nomic-embed-text
```

groundkit talks to `http://127.0.0.1:11434` unless you configure otherwise, and
nothing leaves the machine on this path.

An OpenAI-compatible endpoint is an opt-in alternative. Before you enable it, read
[The LLM boundary](../architecture/llm-boundary.md): your full document text and
every query go to that endpoint. The redaction pass (`providers/redaction.py`)
covers chat egress only, and the embedding boundary deliberately has none, a
recorded deviation
([ADR-0017](../adr/ADR-0017-chat-seam-and-redaction-boundary.md) decision 5).

## Development install

```bash
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov && uv run coverage report
```

CI enforces the 80% coverage floor twice, on the whole package and on the SPEC.md §8
core subset, so a well-covered peripheral module cannot offset an under-tested core
one. The core subset is the list in `pyproject.toml`'s `[tool.groundkit.coverage]`
table. See [CONTRIBUTING.md](https://github.com/tafreeman/groundkit/blob/main/CONTRIBUTING.md)
for the full gate list.

To build the docs site locally:

```bash
uv sync --group docs --extra dense
uv run mkdocs serve
```

The `dense` extra is required for the docs build, because the API reference imports
groundkit to render it. CI builds with `--strict`, so a broken link, a missing
anchor or a page absent from the nav fails the build.

## Next

[Quickstart](quickstart.md) takes you from an empty folder to a working search and
shows how to check a citation.
