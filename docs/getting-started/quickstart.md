# Quickstart

This page indexes a small document, searches it and checks a result against its
source. It picks up after [Installation](installation.md). Run it in a new working
directory. No credentials or model server are needed.

```bash
python -m pip install groundkit
python -c "from pathlib import Path; Path('notes.md').write_text('GroundKit citation offsets identify exact source spans.', encoding='utf-8')"
grk ingest notes.md --index-dir "$PWD/.groundkit"
grk search "citation offsets" --index-dir "$PWD/.groundkit" --json > results.json
```

The absolute `--index-dir` matters on 0.2.1, the current PyPI release. With the
default relative `.groundkit`, every command after the first fails with
`ValueError: relative path can't be expressed as a file URI`. `main` fixes this, but
it is not released yet; see
[Installation](installation.md#which-install-gets-which-fixes). From a clone, use
`uv sync` instead of installing from PyPI, and prefix each `grk` command with
`uv run`.

## What just happened

`grk ingest` loaded `notes.md`, split it into chunks (passages short enough to point
at precisely) and kept each chunk's exact character offsets within the file. It
wrote documents, chunks and BM25 statistics into a persisted collection under
`.groundkit/`. BM25 is the keyword-matching algorithm behind the default search: it
ranks a chunk by how many words it shares with your query. Ingestion is
incremental: re-run it and unchanged files are skipped by content hash.

`grk search` rebuilt the index from disk, scored your query with BM25 and returned
results that each carry a citation: the source path plus character offsets pointing
at the exact span the result came from.

## Verifying a citation

The offsets resolve:

```python
import asyncio
import json
from pathlib import Path

from groundkit.contracts import Citation
from groundkit.retrieval import verify_citation

result = json.loads(Path("results.json").read_text(encoding="utf-8"))["results"][0]
verified = asyncio.run(
    verify_citation(Citation(**result["citation"]), result["content"], Path.cwd())
)
print(verified)  # True
```

Run this in the same Python environment and directory as the commands above.

`verify_citation` re-reads the source file and compares the cited span with the text
you pass in. It returns `True` when they match and `False` when the text in that span
has changed. It raises `RetrievalError` when it cannot check at all: the file is
missing or unreadable, it is now shorter than the cited span, or it is outside the
folder you pass as the third argument. A citation for an ingested URL also needs
`snapshot_dir=` (the collection's `<index-dir>/<collection>.snapshots` folder).

`grk search` itself does not run this check on every hit. Over MCP or REST, the
`fetch_chunk` operation does the same comparison for one chunk and reports
`verified`, `drifted` or `unresolvable`.

## Adding dense and hybrid retrieval

BM25 matches literal words, so it cannot connect "cars" to a chunk about
"automobiles". Dense retrieval matches on meaning: an embedding model turns text
into a vector, and nearby vectors mean similar things. Hybrid runs BM25 and dense
search and merges the two ranked lists.

Hybrid needs those vectors from the first ingest. **You cannot add the dense path to
a collection built BM25-only.** It needs the `dense` extra (`pip install
"groundkit[dense]"`; a clone's `uv sync` includes it through the dev group) and a
running [Ollama](https://ollama.com):

```bash
ollama pull nomic-embed-text
uv run grk ingest ./docs --collection dense --dense
uv run grk search "citation offsets" --collection dense --mode hybrid
```

A `--dense` ingest over an existing BM25 collection backfills nothing and reports
`0 vectors written`, because the content-hash skip runs before embedding.
[Retrieval modes](../guides/retrieval-modes.md) covers this, and
[ADR-0008](../adr/ADR-0008-dense-search-requires-a-dense-collection.md) records why
the mismatched search is a loud error instead of a quiet fallback.

## Running the eval harness

An eval harness is a fixed set of questions with known-correct answers, scored
automatically. It is how you tell whether a change made search better rather than
just different. From a clone:

```bash
uv run grk eval
```

This scores the committed golden corpus with the same deterministic BM25 path
`grk search` uses and writes a full report to `evals/results/latest.json`. It is
offline, credential-free and reproducible from a clean clone. See the
[eval harness guide](../guides/evals.md).

## Next

[Retrieval modes](../guides/retrieval-modes.md) explains when hybrid is worth its
extra cost. [MCP clients](../guides/mcp-clients.md) connects this index to Claude
Desktop or Claude Code so an assistant can search it directly.
