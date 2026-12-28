# Installation

This page gets groundkit onto your machine and tells you which optional pieces you
need. The base installation does not require any accounts, API keys or
other running services.

You need Python 3.11.5 or later. Release 0.2.2 also installs on 3.11.0 to 3.11.4, but
`main` does not. Development uses [uv](https://docs.astral.sh/uv/), a Python package and
environment manager, to create environments and lock dependencies.

## From PyPI

```bash
pip install groundkit
```

The base installation gives you BM25 keyword retrieval, a persisted index that survives
restarts, citation-resolving search, the REST and MCP servers, the eval harness and the
`grk` command-line interface. It installs `pydantic`, `httpx`, `fastapi`, `uvicorn`,
`mcp` (the SDK for the Model Context Protocol, see
[MCP clients](../guides/mcp-clients.md)) and `opentelemetry-api`, which provides tracing
hooks that stay inactive until you configure a destination.

## From a clone

Use a clone if you want to change groundkit itself, and see
[Development install](#development-install) for the checks to run on your changes.

```bash
git clone https://github.com/tafreeman/groundkit
cd groundkit
uv sync
```

After `uv sync` finishes, you have the base installation plus the `dev` group, which uv
installs by default. That group holds the test and lint tools and the packages behind
the `dense`, `otel`, `pdf` and `html` extras. Put `uv run` in front of each `grk`
command.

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

    This extra adds `sentence-transformers`, and through it torch, a multi-gigabyte
    install. It enables the optional reranker, which is a slower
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

    These extras add `pypdf` and `beautifulsoup4`, which `grk ingest` uses to read local
    `.pdf`, `.html` and `.htm` files, and which re-extract the same text when a citation
    into one of them is checked. Without the extra, a folder ingest skips those files and
    logs a warning, while naming one directly stops with an error that gives the install
    command. A scanned PDF with no text layer is skipped, because groundkit does no OCR.
    The `html` extra is also what allows `grk ingest <url>` to ingest a page that returns
    HTML, because the same extractor strips the tags. Without it, ingestion refuses an
    HTML response with an error, while plain-text responses do not need any extra.

## An embedding provider

Dense and hybrid retrieval both need embeddings, which by default come from a local
Ollama instance. Pull an embedding model:

```bash
ollama pull nomic-embed-text
```

groundkit connects to `http://127.0.0.1:11434` unless you configure a different
address, and nothing leaves your machine on this path.

You can opt into an OpenAI-compatible endpoint as an alternative, with
`--embed-provider openai_compatible`, `--embed-base-url` (without the `/v1` part) and
the API key in `GROUNDKIT_OPENAI_API_KEY`. groundkit refuses such an endpoint on
`localhost` or a private address. Before you enable it, read
[The LLM boundary](../architecture/llm-boundary.md), because your full document text and every
query are sent to that endpoint. The redaction pass (`providers/redaction.py`) only
covers chat prompts. The embedding boundary deliberately has no redaction, which is a
recorded deviation ([ADR-0017](../adr/ADR-0017-chat-seam-and-redaction-boundary.md)
decision 5).

## Development install

```bash
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov && uv run coverage report
```

CI enforces two coverage floors, 94% on the whole package and 80% on the
SPEC.md §8 core subset, so a well-covered peripheral module cannot offset an
under-tested core one. The core subset is defined by the list in the
`[tool.groundkit.coverage]` table of `pyproject.toml`. See [CONTRIBUTING.md](https://github.com/tafreeman/groundkit/blob/main/CONTRIBUTING.md)
for the full gate list.

To build the docs site locally:

```bash
uv sync --group docs --extra dense
uv run mkdocs serve
```

The documentation build requires the `dense` extra, because the API reference imports
groundkit to render it. CI builds the site with `--strict`, so a broken link,
a missing anchor or a page that is absent from the navigation will fail the build.

## Next

Continue with the [Quickstart](quickstart.md), which takes you from an empty folder
to a working search and shows you how to check a citation.
