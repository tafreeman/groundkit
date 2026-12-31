# groundkit

groundkit searches your own documents on your own machine, and every result comes
with a **citation**, which is the source file (or URL) and the exact character
range the text came from, so you can check a passage against its source.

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
wrong, because they may invent a detail or point at a source that does not say
what they claim. groundkit handles the first step of the fix, which is finding
the right passage and recording exactly where it is, so a person or a program
can check it.

groundkit is the search ("retrieval") part only, so it gives you passages and a
way to confirm that each one still matches its source, but it does not decide
whether an AI's answer is true.

## Who it is for

- Engineers who need search over a known set of documents, such as internal docs,
  a support knowledge base or a project's docs, and need to show where each
  result came from.
- People who want an AI assistant such as Claude Desktop or Claude Code to
  search their documents through **MCP** (Model Context Protocol, the standard
  way AI assistants call outside tools).
- Teams who want to measure whether a change to their search helped, instead of
  guessing.

**When not to use it:** groundkit is a command-line tool, a Python library and a
server you run yourself, not a hosted service, and it has no chat screen. It
reads Markdown, plain text, web pages (http/https URLs), and local PDF and HTML
files (with the optional `pdf` and `html` extras), but it does not perform OCR
on scanned image-only PDFs or read `.docx` files.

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

- **Ingest:** `grk ingest` reads files, folders and http(s) URLs into a local
  index, taking `.md`, `.markdown` and `.txt` files by default — plus local
  `.pdf` and `.html`/`.htm` files when the `pdf` and `html` extras are
  installed — and skipping unchanged files when you run it again. A fetched URL
  is saved as a local copy, so its citations can still be checked later.
- **Storage:** the index lives on disk, with SQLite for text and metadata and
  LanceDB for vectors, so it survives restarts.
- **Search:** there are three modes, `bm25` (the default), `dense` and `hybrid`,
  and all of them return a citation with every result.
- **Citation checks:** `fetch_chunk` (server) and `verify_citation` (Python)
  re-read the source and compare it with the indexed text.
- **Answers:** `grk answer` has a chat model write an answer that may cite only
  the passages that were retrieved.
- **Serving:** an MCP server and a REST API, both read-only, make the index
  available to AI assistants and other programs.
- **Quality scores:** `grk eval` scores search quality with the eval harness and
  compares every other mode against BM25 as the baseline.

All of this runs locally by default, so you need no cloud account or API key
unless you opt into a cloud model provider.

## Quick start

These three steps install groundkit, index one small file and check the citation
on a search result, all of it without a model server or credentials.

### 1. Install

You need Python 3.11.5 or later, and continuous integration (CI) tests 3.11, 3.12
and 3.13. Release 0.2.2 also installs on 3.11.0 to 3.11.4, but `main` does not.

```bash
python -m pip install groundkit
```

To work on groundkit itself, clone it and set it up with
[uv](https://docs.astral.sh/uv/), a Python package manager, and then put
`uv run` in front of each `grk` command.

```bash
git clone https://github.com/tafreeman/groundkit
cd groundkit
uv sync
```

### 2. Index a file and search it

Run these in an empty folder, where the first command writes a one-line document
for the other two to index and search.

```bash
python -c "from pathlib import Path; Path('notes.md').write_text('GroundKit citation offsets identify exact source spans.', encoding='utf-8')"
grk ingest notes.md
grk search "citation offsets" --json > results.json
```

`grk ingest` splits `notes.md` into chunks and saves them under `.groundkit/`
in the current folder, unless you pass `--index-dir` to keep the index somewhere
else. `grk search` then returns the matching chunks. With `--json` you get the
full response, including each result's `content` and `citation`, and without it
you get a short text listing.

### 3. Check a citation

This script takes the first result from `results.json` and checks it against
`notes.md`, so run it from the same folder, with the same Python environment:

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
text you pass in, returning `True` if they match and `False` if the text in that
range has changed. It **raises** `RetrievalError` when it cannot check at all,
which happens if the file is missing or unreadable, is now shorter than the
cited range, or sits outside the folder you allow (the third argument). For a
citation from a URL, also pass `snapshot_dir=` (the collection's saved-copy
folder, `<index-dir>/<collection>.snapshots`), or it raises.

## Usage

### Commands

The table lists the flags you are most likely to need, and
`grk <command> --help` shows all of them.

| Command | What it does |
|---|---|
| `grk ingest PATH` | Add a file, folder or http(s) URL to a collection. `--dense` also stores embeddings. `--meta KEY=VALUE` tags what you add, and `--frontmatter` reads the tags from Markdown files. |
| `grk search "QUERY"` | Search a collection. `--mode bm25\|dense\|hybrid`, `--top-k` (1 to 50, default 5), `--json`. `--filter KEY=VALUE` or `--filter-json` narrows it by tag. |
| `grk answer "QUESTION"` | Search, then have a chat model write a cited answer. `--rewrite` rewrites the query first. `--judge` adds an advisory check of the answer. |
| `grk collections` | List the collections in the index folder. `--json`. |
| `grk status` | Show a collection's document and chunk counts and its embedding model. `--documents` lists each document's id and source. |
| `grk eval` | Score search quality against a test set. See [Eval harness](#eval-harness). |
| `grk serve --base-dir DIR` | Start the REST API and MCP-over-HTTP server on `127.0.0.1:8765`. |
| `grk serve-mcp --base-dir DIR` | Start the MCP server over stdio, for Claude Desktop or Claude Code. |

`ingest`, `search`, `answer` and `status` take `--index-dir` (default `.groundkit`) and
`--collection` (default `default`). `collections` takes only `--index-dir`. So do
`serve` and `serve-mcp`, because the caller names the collection in each request.
`eval` takes neither, because it builds its own index from the test documents.

### Choosing a search mode

`grk search` uses `bm25` unless you ask for another mode, because the default has
to work on a machine with no model server running
([ADR-0007](https://github.com/tafreeman/groundkit/blob/main/docs/adr/ADR-0007-default-retrieval-mode.md)).

- **`bm25`** needs nothing else running, and it returns nothing if no chunk shares
  a word with your query. That "nothing found" answer is useful.
- **`hybrid`** scored better than BM25 on the project's test set, but it is
  slower, needs a running embedding model and always returns results, even for a
  question your documents cannot answer.
- **`dense`** uses embeddings only, so it needs the same embedding model running.

Use `hybrid` if you have an embedding model and can accept an answer to every
question, and stay on `bm25` if "nothing found" must be a possible answer.

This README does not list scores, because project policy allows a number in the
docs only when a generated report or a live badge produced it. To see them, run
the evaluation yourself with [Ollama](https://ollama.com) running and the model
pulled:

```bash
ollama pull nomic-embed-text
grk eval --dense --embed-model nomic-embed-text
```

### Dense and hybrid search: start a fresh collection

Dense and hybrid search only work on a collection that was ingested with
`--dense` from the start. You cannot add vectors to an existing BM25-only
collection, because ingest skips unchanged files before it embeds them, so
running `grk ingest --dense` on it later reports `0 vectors written`, and a
hybrid search fails with an error saying the collection has no
embedding-identity manifest
([ADR-0008](https://github.com/tafreeman/groundkit/blob/main/docs/adr/ADR-0008-dense-search-requires-a-dense-collection.md)).

Ingest into a new collection with `--dense` from the first run instead, which
needs the `dense` extra and [Ollama](https://ollama.com):

```bash
ollama pull nomic-embed-text
grk ingest ./docs --collection dense --dense
grk search "your query" --collection dense --mode hybrid
```

To convert an existing collection, drop it with `grk delete` and re-ingest with
`--dense`:

```bash
grk delete --collection <name> --drop-collection --yes
grk ingest ./docs --collection <name> --dense
```

You can also remove a single indexed file or URL document with
`grk delete <source> --collection <name>` (or `--document-id <id>`), or
programmatically via `Indexer.delete_source` / `Indexer.delete_document` and
`delete_collection`.

### What citation checks do and do not cover

- `search` returns the **indexed** text without re-reading the source, because
  checking every hit would cost one file read per result.
- `fetch_chunk` (MCP or REST) re-reads the source, compares it with the indexed
  chunk and reports `verified`, `drifted` or `unresolvable`, so call it before
  you quote a result.
- `verify_citation` does the same comparison from Python, for one citation at a
  time.

Both checks compare the passage with its source, and neither tells you whether
the passage supports an AI's answer.

### Connect Claude (MCP)

Ingest first, because the server never creates a collection, and then point the
client at `grk serve-mcp` using absolute paths, as in this example for Claude
Code:

```bash
claude mcp add groundkit --scope project -- \
  /absolute/path/to/grk serve-mcp \
  --index-dir /absolute/path/to/.groundkit \
  --base-dir /absolute/path/to/docs
```

`--base-dir` is required, because it is the folder every citation must sit inside
when `fetch_chunk` re-checks it. The server then offers the assistant four
read-only tools: `search`, `fetch_chunk`, `list_collections` and `index_status`.
Add `--dense` to let clients ask for dense or hybrid search, and `--rerank` to
let them ask for reranking, since the server refuses those requests without the
matching flag. The
[MCP clients guide](https://github.com/tafreeman/groundkit/blob/main/docs/guides/mcp-clients.md)
has the Claude Desktop setup.

### REST API

`grk serve` offers the same four operations as HTTP endpoints for programs that
do not speak MCP, serves MCP over HTTP at `/mcp`, and takes the same `--dense`
and `--rerank` flags.

| Method and path | Operation |
|---|---|
| `POST /v1/search` | `search` |
| `GET /v1/collections/{collection}/chunks/{chunk_id}` | `fetch_chunk` |
| `GET /v1/collections` | `list_collections` |
| `GET /v1/collections/{collection}` | `index_status` |

From 0.2.2 on, `GET /healthz` and `GET /readyz` answer health checks as well.

The server has **no authentication**, so anyone who can reach the port can read
your indexed text and file paths. It binds to `127.0.0.1` by default and refuses
any address that is not a loopback IP unless you pass `--allow-remote-access`. Read
[SECURITY.md](https://github.com/tafreeman/groundkit/blob/main/SECURITY.md)
before you pass that flag.

### Eval harness

```bash
grk eval
```

This tells you whether a change made search better or only different, and it
works offline with no credentials. It scores BM25 search against a small set of
test documents with known answers and writes a report to
`evals/results/latest.json` in the current folder. The test set comes with the
package from 0.2.2 on, and in a clone the command reads `evals/corpus/` and
`evals/judgments.jsonl` instead. Scores include recall@k, MRR and nDCG@k, which
are standard measures of how well a ranked list puts the right answers near the
top.

Optional flags add more stages to the same report, each compared with BM25. Pass
`--dense` for dense and hybrid search or `--rerank` for the cross-encoder rerank,
and pass `--synthesis` with `--judge` for answer checks that need a chat model. To
score your own test set, pass `--corpus-dir` and `--judgments`.

Two library modules extend the harness:

- `groundkit.evals.beir` converts a BEIR benchmark dataset you already have on
  disk into the harness format. The scores are **not** comparable to published
  BEIR numbers, because BEIR ranks whole documents and groundkit ranks chunks.
- `groundkit.evals.significance` gives a confidence interval for the
  difference between two runs.

The [eval guide](https://github.com/tafreeman/groundkit/blob/main/docs/guides/evals.md)
explains the metrics and how far to trust a small difference.

## Optional extras

The base install covers BM25 search, the index, citations, the CLI, the MCP
server and the REST API. Everything else is an optional extra, so add only
the ones you need:

| Extra | Adds | Needed for |
|---|---|---|
| `dense` | LanceDB | `--dense` on `ingest`, `serve` and `serve-mcp`; `--mode dense` and `--mode hybrid` |
| `rerank` | sentence-transformers (and torch, a multi-gigabyte install) | `--rerank` on `eval`, `serve` and `serve-mcp` |
| `html` | beautifulsoup4 | Ingesting local `.html`/`.htm` files and HTML web pages, and re-checking HTML citations |
| `pdf` | pypdf | Ingesting local `.pdf` files and re-checking PDF citations |
| `otel` | OpenTelemetry SDK and exporters | Sending traces to a collector |

```bash
python -m pip install "groundkit[dense,html]"   # in a clone: uv sync --extra dense --extra html
```

## How it fits with other tools

- **Embedding models** come from a local [Ollama](https://ollama.com) server by
  default (`http://127.0.0.1:11434`, model `nomic-embed-text`).
- **Chat models**, which `grk answer` and the answer evals need, also come from
  Ollama by default (`llama3.2:3b`).
- **Cloud models** are the opt-in alternative for both, through an
  OpenAI-compatible endpoint. Pass `--embed-provider openai_compatible` with
  `--embed-base-url`, or `--chat-provider openai_compatible` with
  `--chat-base-url`, leaving `/v1` off the URL, and put the API key in the
  `GROUNDKIT_OPENAI_API_KEY` environment variable. groundkit refuses such an
  endpoint on `localhost` or a private address.
- **AI assistants** such as Claude Desktop and Claude Code connect over MCP.
- **Deployment** uses the files in
  [`infra/`](https://github.com/tafreeman/groundkit/blob/main/infra/README.md),
  which are a Dockerfile, Docker Compose (with an OpenTelemetry collector and
  Jaeger), Kubernetes manifests and a Terraform module for AWS. No prebuilt image
  is published, so you build it yourself.
- **Related projects:**
  [agentic-evalkit](https://github.com/tafreeman/agentic-evalkit) can test
  groundkit's search over HTTP or MCP. groundkit does not import it, and it does
  not use [executionkit](https://github.com/tafreeman/executionkit) for its LLM
  calls.

### Where your text can leave your machine

With the defaults, nothing leaves your machine. That changes when you point
groundkit at a model somewhere else, and only chat text is redacted.

- **Chat:** with a cloud chat provider, or an Ollama chat server on another
  machine, groundkit always runs a redaction pass on what it sends, and you
  cannot turn that off. The pass replaces patterns such as email addresses and
  phone numbers, but it does not find names.
- **Embeddings:** with a cloud embedding provider, or an Ollama embedding server
  on another machine, your full document text and every query go to it with
  **no** redaction. Read
  [the LLM boundary](https://github.com/tafreeman/groundkit/blob/main/docs/architecture/llm-boundary.md)
  before you do that.

## Limitations

These are the ones most likely to affect you, and the full, current list is in
[KNOWN_LIMITATIONS.md](https://github.com/tafreeman/groundkit/blob/main/KNOWN_LIMITATIONS.md).

- Local `.pdf` and `.html`/`.htm` ingest requires the optional `pdf` and `html`
  extras; scanned image-only PDFs without embedded text (OCR) are not supported.
- Hybrid search cannot answer "nothing found", so it returns its top results
  even when none of them is relevant.
- Adding `--dense` to an existing BM25-only collection does not add vectors for
  the documents already in it, so start a new collection instead.
- A change to how documents are split does not re-split an existing
  collection, so delete and re-ingest it to pick up the change.
- The server has no authentication and no write operations.
- `search` results are not re-checked against the source, so use `fetch_chunk`
  or `verify_citation` before you rely on one.
- Rerank is available in `grk eval` and through the server, but not in
  `grk search`.
- The `--judge` check is advisory only, because it has not been compared with
  human ratings.

## Project status

- Latest release: **0.2.2** (2026-12-26). Changes since then are on `main` and
  listed under "Unreleased" in [CHANGELOG.md](https://github.com/tafreeman/groundkit/blob/main/CHANGELOG.md).
- All seven planned build phases are done, and [SPEC.md](https://github.com/tafreeman/groundkit/blob/main/SPEC.md) section 9
  lists them.
- CI runs lint, type checks, tests on Python 3.11 to 3.13, a strict docs build
  and dependency audits, and the CI badge above shows the current result.

## Development

```bash
uv sync --group dev
uv run ruff check . && uv run ruff format --check .
uv run mypy
uv run pytest --cov && uv run coverage report
```

CI requires at least 94% test coverage for the whole package and at least 80%
for the core files listed in `pyproject.toml` under
`[tool.groundkit.coverage]`. [CONTRIBUTING.md](https://github.com/tafreeman/groundkit/blob/main/CONTRIBUTING.md)
covers the rest.

To build the docs site:

```bash
uv sync --group docs --extra dense
uv run mkdocs serve            # or: uv run mkdocs build --strict
```

Note: a separate, private evaluation project also uses the `groundkit` import
name, and it is not a release of this service. If you have both, keep them in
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
evals, a server and deployment files, and
[ADR-0001](https://github.com/tafreeman/groundkit/blob/main/docs/adr/ADR-0001-promote-vs-rewrite.md) records what was kept and
what was rewritten.

## License

MIT. See [LICENSE](https://github.com/tafreeman/groundkit/blob/main/LICENSE).
