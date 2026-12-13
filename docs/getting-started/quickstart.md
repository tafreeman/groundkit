# Quickstart

This page walks you through indexing a small document, searching it and checking a
result against its original source. It continues from
[Installation](installation.md), so run the commands below in a new working
directory. You do not need any credentials or a model server.

```bash
python -m pip install groundkit
python -c "from pathlib import Path; Path('notes.md').write_text('GroundKit citation offsets identify exact source spans.', encoding='utf-8')"
grk ingest notes.md --index-dir "$PWD/.groundkit"
grk search "citation offsets" --index-dir "$PWD/.groundkit" --json > results.json
```

The absolute `--index-dir` matters on version 0.2.1, which is the current PyPI
release. With the default relative path `.groundkit`, every command after the first
one fails with `ValueError: relative path can't be expressed as a file URI`. The
`main` branch fixes this defect, but the fix is not released yet; see
[Installation](installation.md#which-install-gets-which-fixes). If you are working
from a clone, run `uv sync` instead of installing from PyPI, and prefix each `grk`
command with `uv run`.

## What just happened

`grk ingest` loaded `notes.md`, split it into chunks, which are passages short enough
to point at precisely, and recorded each chunk's exact character offsets within the
file. It then wrote the documents, chunks and BM25 statistics into a persisted
collection under `.groundkit/`. BM25 is the keyword-matching algorithm behind the
default search, and it ranks a chunk by how many words it shares with your query.
Ingestion is also incremental, so if you run it again, unchanged files are skipped
based on their content hash.

`grk search` then rebuilt the index from disk, scored your query with BM25 and
returned results that each carry a citation. A citation consists of the source path
plus character offsets that point at the exact span the result came from.

## Verifying a citation

You can confirm that the offsets in a result really resolve to the cited text with a
short script:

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
that you pass in. It returns `True` when the two match and `False` when the text in
that span has changed. It raises `RetrievalError` when it cannot perform the check at
all. That happens if the file is missing or unreadable, if it is now shorter than the
cited span, or if it is outside the folder you pass as the third argument. A citation
for an ingested URL also needs `snapshot_dir=`, which is the collection's
`<index-dir>/<collection>.snapshots` folder.

`grk search` does not run this verification on every result. Over MCP or REST, the
`fetch_chunk` operation performs the same comparison for a single chunk and reports
`verified`, `drifted` or `unresolvable`.

## Adding dense and hybrid retrieval

BM25 matches literal words, so it cannot connect a query about "cars" to a chunk
about "automobiles". Dense retrieval matches on meaning instead, because an embedding
model turns text into a vector, and vectors that are close together represent similar
meanings. Hybrid retrieval runs both BM25 and dense search and then merges the two
ranked lists.

Hybrid retrieval needs those vectors from the first ingest. **You cannot add the
dense path to a collection that was built BM25-only.** You need a running
[Ollama](https://ollama.com) and the `dense` extra, which you install with
`pip install "groundkit[dense]"`. In a clone, `uv sync` already includes the extra
through the dev group.

```bash
ollama pull nomic-embed-text
uv run grk ingest ./docs --collection dense --dense
uv run grk search "citation offsets" --collection dense --mode hybrid
```

If you run a `--dense` ingest over an existing BM25 collection, it backfills nothing
and reports `0 vectors written`, because unchanged files are skipped by content hash
before any embedding happens.
[Retrieval modes](../guides/retrieval-modes.md) covers this, and
[ADR-0008](../adr/ADR-0008-dense-search-requires-a-dense-collection.md) records why
the mismatched search is a loud error instead of a quiet fallback.

## Running the eval harness

An evaluation (eval) harness is a fixed set of questions with known-correct answers
that is scored automatically, and it is how you can tell whether a change made search
better or only different. From a clone, run it with:

```bash
uv run grk eval
```

This command scores the committed golden corpus using the same deterministic BM25
path that `grk search` uses, and it writes a full report to
`evals/results/latest.json`. The run works offline without any credentials and is
reproducible from a clean clone. See the
[eval harness guide](../guides/evals.md).

## Next

[Retrieval modes](../guides/retrieval-modes.md) explains when hybrid is worth its
extra cost. [MCP clients](../guides/mcp-clients.md) connects this index to Claude
Desktop or Claude Code so an assistant can search it directly.
