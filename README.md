# groundkit

groundkit is a search tool for your own documents that you run on your own
machine. Every result comes with a **citation**: the source file (or URL) and
the exact character range the text came from, so you can check it.

<!-- Badges are live endpoints only, never hand-written values (SPEC.md §2:
     "Real data only ... numbers come from generated eval artifacts or dynamic
     badges, or are omitted"). A badge showing a stale value is the failure the
     policy exists to prevent, so nothing here is a literal — every badge below
     resolves against a live endpoint (GitHub Actions, PyPI, shields' license
     lookup), never a hard-coded version, package-index string, or license name.
     Apply the same rule to any badge added later.
     Links are absolute because PyPI shows this file too and does not resolve
     relative links. -->

[![ci](https://github.com/tafreeman/groundkit/actions/workflows/ci.yml/badge.svg)](https://github.com/tafreeman/groundkit/actions/workflows/ci.yml)
[![docs](https://github.com/tafreeman/groundkit/actions/workflows/docs.yml/badge.svg)](https://tafreeman.github.io/groundkit/)
[![PyPI](https://img.shields.io/pypi/v/groundkit)](https://pypi.org/project/groundkit/)
[![Python versions](https://img.shields.io/pypi/pyversions/groundkit)](https://pypi.org/project/groundkit/)
[![License](https://img.shields.io/github/license/tafreeman/groundkit)](https://github.com/tafreeman/groundkit/blob/main/LICENSE)

**Full documentation:** <https://tafreeman.github.io/groundkit/>

## Why it exists

AI tools that answer questions from your documents can sound sure and still be
wrong. They may invent a detail, or point at a source that does not say what
they claim. groundkit handles the first step of the fix: finding the right
passage and saying exactly where it is, so a person or a program can check it.

groundkit is the search ("retrieval") part only. It does not decide whether an
AI's answer is true. It gives you passages and a way to confirm that each
passage still matches its source.

## Who it is for

- Engineers who need search over a known set of documents (internal docs, a
  support knowledge base, a project's docs) and need to show where each result
  came from.
- People who want an AI assistant such as Claude Desktop or Claude Code to
  search their documents through **MCP** (Model Context Protocol, the standard
  way AI assistants call outside tools).
- Teams who want to **measure** whether a search change helped, instead of
  guessing.

**When not to use it:** groundkit is a command-line tool, a Python library and
a server you run yourself. It is not a hosted service and has no chat screen.
It reads Markdown, plain text and web pages (http/https URLs). It does not yet
read PDF or HTML files from disk.

## Key terms

| Term | Meaning |
|---|---|
| Chunk | A short passage cut from a document. Search results are chunks. |
| Citation | Where a chunk came from: document ID, chunk ID, source path or URL, and start and end character offsets. |
| Collection | A named index. The default name is `default`. |
| BM25 | Keyword search. It ranks chunks by the words they share with your query. The default mode. |
| Dense search | Search by meaning, using **embeddings** (lists of numbers made by a model). A query for "car" can find "automobile". |
| Hybrid search | BM25 and dense results merged into one list with **RRF** (reciprocal-rank fusion). |
| Rerank | An optional second pass where a slower local **cross-encoder** model re-scores the top results. |
| Eval harness | A fixed set of test questions with known answers, used to score search quality. |

## What it does

- **Ingests** files, folders and http(s) URLs into a local index. Default file
  types are `.md`, `.markdown` and `.txt`. Re-running ingest skips unchanged
  files. A fetched URL is saved as a local copy so its citations can be
  checked later.
- **Keeps the index on disk** (SQLite for text and metadata, LanceDB for
  vectors), so it survives restarts.
- **Searches** in three modes: `bm25` (default), `dense` and `hybrid`.
- **Returns a citation with every result.**
- **Checks citations.** `fetch_chunk` (server) and `verify_citation` (Python)
  re-read the source and compare it with the indexed text.
- **Answers questions with citations** (`grk answer`). A chat model writes an
  answer that may cite only the passages that were retrieved.
- **Serves an MCP server and a REST API**, both read-only, for AI assistants
  and other programs.
- **Scores search quality** with an eval harness (`grk eval`). BM25 is the
  baseline that every other mode is compared against.
- **Runs locally by default.** No cloud account or API key is needed. Cloud
  model providers are opt-in.

## Quick start

### 1. Install

You need Python 3.11.5 or later. CI tests 3.11, 3.12 and 3.13. Release 0.2.2
also installs on 3.11.0 to 3.11.4, but `main` does not.

```bash
python -m pip install groundkit
```

To work on groundkit itself, clone it and use [uv](https://docs.astral.sh/uv/)
(a Python package manager). Then put `uv run` in front of each `grk` command.

```bash
git clone https://github.com/tafreeman/groundkit
cd groundkit
uv sync
```

### 2. Index a file and search it

Run these in an empty folder. No model server or credentials are needed.

```bash
python -c "from pathlib import Path; Path('notes.md').write_text('GroundKit citation offsets identify exact source spans.', encoding='utf-8')"
grk ingest notes.md
grk search "citation offsets" --json > results.json
```

`grk ingest` splits `notes.md` into chunks and saves them under `.groundkit/`
in the current folder. Pass `--index-dir` to keep the index somewhere else.
`grk search` returns the matching chunks. With `--json` you get the full
response, including each result's `content` and `citation`. Without it you get
a short text listing.

### 3. Check a citation

Run this from the same folder, with the same Python environment:

```python
import asyncio
import json
from pathlib import Path

from groundkit.contracts import Citation
from groundkit.retrieval import verify_citation

result = json.loads(Path("results.json").read_text(encoding="utf-8"))["results"][0]
ok = asyncio.run(verify_citation(Citation(**result["citation"]), result["content"], Path.cwd()))
print(ok)  # True
```

`verify_citation` re-reads the source and compares the cited range with the
text you pass in. It returns `True` if they match and `False` if the text in
that range has changed. It **raises** `RetrievalError` when it cannot check at
all: the file is missing or unreadable, the file is now shorter than the cited
range, or the file is outside the folder you allow (the third argument). For
a citation from a URL, also pass `snapshot_dir=` (the collection's saved-copy
folder, `<index-dir>/<collection>.snapshots`), or it raises.

## Usage

### Commands

Run `grk <command> --help` to see every flag.

| Command | What it does |
|---|---|
| `grk ingest PATH` | Add a file, folder or http(s) URL to a collection. `--dense` also stores embeddings. |
| `grk search "QUERY"` | Search a collection. `--mode bm25\|dense\|hybrid`, `--top-k` (1 to 50, default 5), `--json`. |
| `grk answer "QUESTION"` | Search, then have a chat model write a cited answer. `--rewrite` rewrites the query first. `--judge` adds an advisory check of the answer. |
| `grk eval` | Score search quality against a test set. See [Eval harness](#eval-harness). |
| `grk serve --base-dir DIR` | Start the REST API and MCP-over-HTTP server on `127.0.0.1:8765`. |
| `grk serve-mcp --base-dir DIR` | Start the MCP server over stdio, for Claude Desktop or Claude Code. |

`ingest`, `search` and `answer` take `--index-dir` (default `.groundkit`) and
`--collection` (default `default`). `serve` and `serve-mcp` take `--index-dir`
only: the caller names the collection in each request. `eval` takes neither,
because it builds its own index from the test documents.

### Choosing a search mode

`grk search` uses `bm25` unless you ask for another mode. This is on purpose
([ADR-0007](https://github.com/tafreeman/groundkit/blob/main/docs/adr/ADR-0007-default-retrieval-mode.md)).

- **`bm25`** needs nothing else running. If no chunk shares a word with your
  query, it returns nothing. That "nothing found" answer is useful.
- **`hybrid`** scored better than BM25 on the project's test set, but it has
  two costs. It always returns results, even for a question your documents
  cannot answer. It also needs a running embedding model and is slower.
- **`dense`** uses embeddings only.

Use `hybrid` if you have an embedding model and can accept an answer to every
question. Stay on `bm25` if "nothing found" must be a possible answer.

This README does not list scores. To see them, run the eval with
[Ollama](https://ollama.com) running and the model pulled:

```bash
ollama pull nomic-embed-text
grk eval --dense --embed-model nomic-embed-text
```

### Dense and hybrid search: start a fresh collection

Dense and hybrid search only work on a collection that was ingested with
`--dense` from the start. You cannot add vectors to an existing BM25-only
collection, because ingest skips unchanged files before it embeds them.
Running `grk ingest --dense` on it later reports `0 vectors written`, and a
hybrid search fails with an error saying the collection has no
embedding-identity manifest
([ADR-0008](https://github.com/tafreeman/groundkit/blob/main/docs/adr/ADR-0008-dense-search-requires-a-dense-collection.md)).

Do this instead. It needs the `dense` extra and [Ollama](https://ollama.com):

```bash
ollama pull nomic-embed-text
grk ingest ./docs --collection dense --dense
grk search "your query" --collection dense --mode hybrid
```

To convert an existing collection, delete `.groundkit/<collection>.sqlite3`
and `.groundkit/<collection>.lance`, then run the `--dense` ingest again.

### What citation checks do and do not cover

- `search` returns the **indexed** text. It does not re-read the source for
  each result, because that would cost one file read per result.
- `fetch_chunk` (MCP or REST) re-reads the source and compares it with the
  indexed chunk. It reports `verified`, `drifted` or `unresolvable`. Call it
  before you quote a result.
- `verify_citation` (Python) does the same comparison for one citation.
- None of these check whether an AI's answer is supported by the passage. They
  check the passage against its source.

### Connect Claude (MCP)

Ingest first, because the server never creates a collection. Then point the
client at `grk serve-mcp`, using absolute paths. Example for Claude Code:

```bash
claude mcp add groundkit --scope project -- \
  /absolute/path/to/grk serve-mcp \
  --index-dir /absolute/path/to/.groundkit \
  --base-dir /absolute/path/to/docs
```

`--base-dir` is required. It is the folder every citation must sit inside when
`fetch_chunk` re-checks it. The MCP server offers four read-only tools:
`search`, `fetch_chunk`, `list_collections` and `index_status`. Add `--dense`
to let clients ask for dense or hybrid search, and `--rerank` to let them ask
for reranking. Without those flags the server refuses such a request. The
[MCP clients guide](https://github.com/tafreeman/groundkit/blob/main/docs/guides/mcp-clients.md)
has the Claude Desktop setup.

### REST API

`grk serve` offers the same four operations as HTTP endpoints, plus MCP over
HTTP at `/mcp`. It takes the same `--dense` and `--rerank` flags.

| Method and path | Operation |
|---|---|
| `POST /v1/search` | `search` |
| `GET /v1/collections/{collection}/chunks/{chunk_id}` | `fetch_chunk` |
| `GET /v1/collections` | `list_collections` |
| `GET /v1/collections/{collection}` | `index_status` |

It also has `GET /healthz` and `GET /readyz` health checks, added in 0.2.2.

The server has **no authentication**. It binds to `127.0.0.1` by default and
refuses any other address unless you pass `--allow-remote-access`. Anyone who
can reach the port can read your indexed text and file paths. See
[SECURITY.md](https://github.com/tafreeman/groundkit/blob/main/SECURITY.md).

### Eval harness

```bash
grk eval
```

This scores BM25 search against a small set of test documents with known
answers, and writes a report to `evals/results/latest.json` in the current
folder. It works offline, with no credentials. The test set comes with the
package from 0.2.2 on. In a clone, the command reads `evals/corpus/` and
`evals/judgments.jsonl` instead. Scores include recall@k, MRR and nDCG@k
(standard measures of how well a ranked list puts the right answers near the
top).

Optional flags add more stages to the same report, each compared with BM25:
`--dense` (dense and hybrid), `--rerank` (cross-encoder rerank), and
`--synthesis` with `--judge` (answer checks that need a chat model). Use
`--corpus-dir` and `--judgments` to score your own test set.

Two library modules extend the harness:

- `groundkit.evals.beir` converts a BEIR benchmark dataset you already have on
  disk into the harness format. The scores are **not** comparable to published
  BEIR numbers, because BEIR ranks whole documents and groundkit ranks chunks.
- `groundkit.evals.significance` gives a confidence interval for the
  difference between two runs.

See the [eval guide](https://github.com/tafreeman/groundkit/blob/main/docs/guides/evals.md).

## Optional extras

The base install covers BM25 search, the index, citations, the CLI, the MCP
server and the REST API. Add extras only for what you need:

| Extra | Adds | Needed for |
|---|---|---|
| `dense` | LanceDB | `--dense` on `ingest`, `serve` and `serve-mcp`; `--mode dense` and `--mode hybrid` |
| `rerank` | sentence-transformers (and torch, a multi-gigabyte install) | `--rerank` on `eval`, `serve` and `serve-mcp` |
| `html` | beautifulsoup4 | Ingesting web pages that return HTML, and re-checking HTML citations |
| `pdf` | pypdf | Re-checking PDF citations (PDF ingest is not built yet) |
| `otel` | OpenTelemetry SDK and exporters | Sending traces to a collector |

```bash
python -m pip install "groundkit[dense,html]"   # in a clone: uv sync --extra dense --extra html
```

## How it fits with other tools

- **Embedding models:** a local [Ollama](https://ollama.com) server by default
  (`http://127.0.0.1:11434`, model `nomic-embed-text`).
- **Chat models** (for `grk answer` and answer evals): Ollama by default
  (`llama3.2:3b`).
- **Cloud models:** an OpenAI-compatible endpoint is the opt-in alternative for
  both. Pass `--embed-provider openai_compatible` with `--embed-base-url`, or
  `--chat-provider openai_compatible` with `--chat-base-url`. Leave `/v1` off
  the URL, and put the API key in the `GROUNDKIT_OPENAI_API_KEY` environment
  variable. groundkit refuses such an endpoint on `localhost` or a private
  address.
- **AI assistants:** Claude Desktop and Claude Code, over MCP.
- **Deployment:** a Dockerfile, Docker Compose (with an OpenTelemetry collector
  and Jaeger), Kubernetes manifests and a Terraform module for AWS, all in
  [`infra/`](https://github.com/tafreeman/groundkit/blob/main/infra/README.md).
  No prebuilt image is published.
- **Related projects:**
  [agentic-evalkit](https://github.com/tafreeman/agentic-evalkit) can test
  groundkit's search over HTTP or MCP. groundkit does not import it, and it does
  not use [executionkit](https://github.com/tafreeman/executionkit) for its LLM
  calls.

### Where your text can leave your machine

With the defaults, nothing leaves your machine. If you choose a cloud chat
provider, or an Ollama chat server on another machine, groundkit always runs a
redaction pass on what it sends, and you cannot turn that off. The pass
replaces patterns such as email addresses and phone numbers. It does not find
names. If you choose a cloud **embedding** provider, or an Ollama embedding
server on another machine, your full document text and every query go to it
with **no** redaction. Read
[the LLM boundary](https://github.com/tafreeman/groundkit/blob/main/docs/architecture/llm-boundary.md)
before you do that.

## Limitations

The main ones are below. The full, current list is in
[KNOWN_LIMITATIONS.md](https://github.com/tafreeman/groundkit/blob/main/KNOWN_LIMITATIONS.md).

- `grk ingest` does not read `.pdf` or `.html` files from disk yet.
- Hybrid search cannot answer "nothing found".
- Adding `--dense` to an existing collection does nothing. Start a new one.
- A change to how documents are split does not re-split an existing
  collection. Delete and re-ingest it to pick up the change.
- The server has no authentication and no write operations.
- `search` results are not re-checked against the source. Use `fetch_chunk`
  or `verify_citation`.
- Rerank is available in `grk eval` and the server, not in `grk search`.
- The `--judge` check is advisory only. It has not been compared with human
  ratings.

## Project status

- Latest release: **0.2.2** (2026-12-26). Changes since then are on `main` and
  listed under "Unreleased" in [CHANGELOG.md](https://github.com/tafreeman/groundkit/blob/main/CHANGELOG.md).
- All seven planned build phases are done. See [SPEC.md](https://github.com/tafreeman/groundkit/blob/main/SPEC.md) section 9.
- CI runs lint, type checks, tests on Python 3.11 to 3.13, a strict docs build
  and dependency audits. The CI badge above shows the current result.

## Development

```bash
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov && uv run coverage report
```

CI requires at least 94% test coverage for the whole package and at least 80%
for the core files listed in `pyproject.toml` under
`[tool.groundkit.coverage]`. See [CONTRIBUTING.md](https://github.com/tafreeman/groundkit/blob/main/CONTRIBUTING.md).

To build the docs site:

```bash
uv sync --group docs --extra dense
uv run mkdocs serve            # or: uv run mkdocs build --strict
```

Note: a separate, private evaluation project also uses the `groundkit` import
name. It is not a release of this service. If you have both, keep them in
separate virtual environments.

## More documentation

- [Docs site](https://tafreeman.github.io/groundkit/): installation,
  quickstart, guides and API reference
- [Retrieval modes guide](https://github.com/tafreeman/groundkit/blob/main/docs/guides/retrieval-modes.md)
- [MCP clients guide](https://github.com/tafreeman/groundkit/blob/main/docs/guides/mcp-clients.md)
- [Deployment guide](https://github.com/tafreeman/groundkit/blob/main/docs/guides/deployment.md)
- [Architecture decision records (ADRs)](https://github.com/tafreeman/groundkit/blob/main/docs/adr/index.md)
- [KNOWN_LIMITATIONS.md](https://github.com/tafreeman/groundkit/blob/main/KNOWN_LIMITATIONS.md), [SECURITY.md](https://github.com/tafreeman/groundkit/blob/main/SECURITY.md),
  [CHANGELOG.md](https://github.com/tafreeman/groundkit/blob/main/CHANGELOG.md), [SPEC.md](https://github.com/tafreeman/groundkit/blob/main/SPEC.md)

## Background

groundkit replaces the document-search library inside
[agentic-runtime-platform](https://github.com/tafreeman/agentic-runtime-platform).
It became its own project to add a saved index, folder-scale ingest, quality
evals, a server and deployment files.
[ADR-0001](https://github.com/tafreeman/groundkit/blob/main/docs/adr/ADR-0001-promote-vs-rewrite.md) records what was kept and
what was rewritten.

## License

MIT. See [LICENSE](https://github.com/tafreeman/groundkit/blob/main/LICENSE).
