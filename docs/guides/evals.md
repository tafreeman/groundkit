# Eval harness

This page shows what groundkit measures, how to regenerate any number it reports,
how far one of those numbers can be trusted, and which checks are advisory only. An
evaluation (eval) harness is a fixed, checked-in set of test questions with
known-correct answers that is scored automatically, which turns "I think this is
better" into a number that anyone can reproduce.

The harness was built before hybrid retrieval and rerank. As a result, every retrieval feature
added since then has arrived with a **delta**, meaning the measured difference against
a baseline, positive or negative, rather than with an argument for itself.

```bash
uv run grk eval
```

This command runs offline, needs no credentials and is reproducible from a clean
clone. It builds a temporary index over the committed golden corpus, scores it with the
same deterministic BM25 path that `grk search` uses and writes a full report to
`evals/results/latest.json`.

The commands on this page run from a clone, so drop `uv run` if you installed with
`pip install groundkit`.
From 0.2.2 on, the package includes the golden corpus and judgments, and `grk eval` uses
them when the current directory has no `evals/corpus` and `evals/judgments.jsonl`.

In the repository, `evals/results/` is gitignored. Reports are regenerated rather than
committed, because a report stored in git only records a number that was true once (SPEC.md §2). Two
directories, `evals/perf/` and `evals/beir/`, do hold committed artifacts as a narrow
exception, because each is dated evidence for one argument: a performance baseline that
a refactor is judged against, and one external-benchmark validation run. No number from
either directory is quoted on this site or in the README, so read them in the file,
beside the commit and corpus hash they came from.

## What is measured

- **recall@k** at k = 1, 5, 10: of the top *k* results, did at least one contain a
  correct answer?
- **MRR** (Mean Reciprocal Rank): on average, how near the top did the first correct
  answer land?
- **nDCG@10**: a score that rewards a correct result more for ranking higher.
- **Latency percentiles per stage:** BM25, dense, fusion (merging the two) and rerank.

The metric code is deterministic and has its own unit tests.
[ADR-0003](../adr/ADR-0003-eval-corpus-and-metrics.md) records the corpus and metric
design: quote-anchored judgments, hit-rate recall, threshold-free abstention, JSONL.

## The corpus

`evals/corpus/` plus `evals/judgments.jsonl`, both committed, authored against the
contract in `evals/README.md`. It includes ambiguous cases, no-answer cases and
adversarial ones: documents containing planted prompt-injection text (wording that
tries to make an AI reader treat content as an instruction) that must never surface
as instructions.

The normal offline CI job checks the integrity of the corpus, including schema validity,
unique IDs, category coverage and a minimum size. That minimum is asserted in the test
rather than in a document, so prose that drifts out of date cannot weaken the gate.

## Running the harness over another corpus

The golden corpus is the default but not the only option. The `--corpus-dir`
and `--judgments` options point `grk eval` at any directory of documents together with
a judgments file that satisfies the contract in `evals/README.md`.

`groundkit.evals.beir` converts a **BEIR** dataset (the standard public collection of
retrieval benchmarks, each with documents, queries and relevance labels) into that
shape:

```python
from pathlib import Path

from groundkit.evals.beir import adapt_beir_dataset

report = adapt_beir_dataset(Path("./scifact"), Path("./scifact-gk"))
```

It writes `<output>/corpus/` and `<output>/judgments.jsonl`, which `grk eval` then
scores:

```bash
uv run grk eval \
  --corpus-dir ./scifact-gk/corpus \
  --judgments ./scifact-gk/judgments.jsonl
```

The adapter downloads nothing, so you supply the BEIR directory yourself. It also has
no `grk` verb, because adapting a dataset *writes* a corpus while the CLI's evaluation
surface only reads one. It resolves three mismatches in the open:

- **BEIR relevance is per document; a groundkit judgment is a verbatim quote.** Each
  adapted gold quote is the document's *entire* text, so the harness resolves it at
  offset zero and counts every chunk of that document relevant. That is
  document-level relevance in the span vocabulary, not invented span annotations.
- **BEIR has no judgment categories**, so every adapted row is `normal` and the
  category breakdown collapses to one bucket. The golden corpus's no-answer,
  ambiguous and adversarial coverage does not come along, and `no_answer` would need
  queries with no relevant document.
- **A BEIR corpus is an untrusted third-party download.** Every document id, query id
  and split name is validated as a single path component, each written path is
  containment-checked against the output directory, and the whole dataset is
  validated *before* a byte is written. Adapting into a directory that already holds
  files is refused, so two datasets are never silently merged.

!!! warning "A chunk-level score is not a document-level score"

    BEIR's published numbers rank **documents**. `grk eval` ranks **chunks**, and on
    an adapted set it computes the ideal ranking over every gold chunk, so retrieving
    the right document and returning one chunk of it is scored as though the rest
    were missed. The figure is a valid measurement of groundkit against itself across
    configurations and is **not** comparable to a published BEIR number. Making them
    comparable needs collapsing the chunk ranking to first-seen distinct documents
    before scoring, which the harness deliberately does not do for you.

## Baseline discipline

BM25-only retrieval is the baseline. Every retrieval feature reports its delta against
that baseline, and a feature that does not beat it is reported as not beating it. To
measure the dense and hybrid paths, you need a real embedding model:

```bash
uv run grk eval --dense --embed-model nomic-embed-text
```

!!! warning "The in-memory embedder is a labelled test double"

    `InMemoryEmbedder` is a stand-in that lets retrieval plumbing run offline. It
    hash-expands text into vectors with **zero semantic signal**: it cannot tell "car"
    from "banana", only that they are different strings. **A retrieval-quality number
    produced with it is noise formatted as a number.** The runner warns on it and the
    CLI stamps a caveat onto any report generated with it.

## Is a delta real?

A delta is the difference between two point estimates over one fixed set of queries.
Over a few dozen queries, a small delta and "which queries happen to be in the set"
cannot be told apart by looking at the number, and the report does not claim
otherwise.

`groundkit.evals.significance` separates them with a **paired bootstrap**: resample
the queries with replacement, recompute the candidate-minus-baseline difference on
each resample and read an interval off the distribution.

```python
from groundkit.evals.significance import compare_report_stages

result = compare_report_stages(report, baseline="bm25", candidate="fusion", metric="ndcg_at_10")
result.significant  # does the 95% confidence interval exclude zero?
```

Four properties are decisions rather than implementation details:

- **The unit of resampling is a query, not a retrieved hit.** Pairing is checked by
  query id, so a missing or reordered query raises rather than becoming an unpaired
  comparison.
- **`significant` is decided by the confidence interval, never by the p-value.** The
  two are computed independently.
- **The p-value is an achieved significance level** (Smucker/Allan/Carterette): the
  resamples come from the observed deltas, not a null-centred distribution, so it is
  not a null-hypothesis p-value. It carries a `(r + 1) / (B + 1)` finite-sample
  correction and so has a floor. A reported zero would be a precision claim the
  method cannot make.
- **A result is reproducible and order-independent.** The generator is seeded and
  built per call.

`compare_report_stages` reads two stages from one eval artifact and refuses a report
with two stages of the same name. `paired_bootstrap` takes two `{query_id: score}`
mappings directly, for systems that are not two stages of one report.

## Rerank, synthesis, and the judge

Three more flags extend the same report:

- **`--rerank`** adds a cross-encoder reranking stage on top of the preceding
  retrieval stage, scored as a delta against the BM25 baseline within one report.
- **`--synthesis`** runs the planted-marker citation-echo check (SPEC.md §2): a known
  snippet is planted in a source document, a chat model is asked a question that
  should cite it, and the check confirms the citation echoes the planted text rather
  than a plausible but wrong one. It runs against a real chat provider and writes its
  own artifact (`evals/results/echo-latest.json`). There is no offline double, because
  an echo number from a scripted provider would be noise presented as a measurement.
- **`--judge`** (requires `--synthesis`) synthesizes an answer for every golden-corpus
  query against the run's best retrieval stage, runs the advisory faithfulness judge
  over each (see below) and folds the outcome counts into the report's `synthesis`
  field.

```bash
uv run grk eval --rerank --rerank-model <cross-encoder-model>
uv run grk eval --synthesis --judge --chat-model <chat-model>
```

## The gated workflows

Offline CI jobs run on every change and use only what is already on the CI machine. One
of them, `bm25-floor.yml`, scores BM25 on the golden corpus and fails if a metric drops
below its floor in `evals/bm25-floor.json`. Two code paths cannot be verified that way,
so each of them has a **gated** workflow, which runs weekly and on an opt-in pull
request label because of what it costs:

| Workflow | Proves | Why it is separate |
|---|---|---|
| `eval-gated.yml` | The real-model dense/fusion delta, and, with a chat model from the same Ollama service, the `--synthesis --judge` echo check and faithfulness judge | Needs a running Ollama and pulls an embedding model and a chat model |
| `rerank-gated.yml` | That a real cross-encoder emits raw unbounded logits, the premise the sigmoid exists for | Pulls torch, a multi-gigabyte install CI's default job must never carry |

Neither workflow is set to `continue-on-error`, because each one is the only proof that
its backend works (SPEC.md §3). `rerank-gated` also fails if its tests *skip*, since a
gate that silently skips is indistinguishable from a gate that passed.

## The faithfulness judge

"LLM-as-judge" means that a second AI model grades the answer produced by the first one.
This approach scales where human review does not, but the grader can be wrong, which is
why its result is only advisory. The judge checks whether an answer's content matches
what its citations say, returning a schema-validated verdict through an injectable model
call so that unit tests never touch the network. `grk eval --judge` runs it across the
golden corpus, while `grk answer --judge` runs the same judge on a single query outside
the harness.

**It is advisory only. It exits 0 and gates nothing until it has been calibrated
against human labels.** An uncalibrated judge that blocks a merge is a coin flip with
authority.

## Next

[Retrieval modes](retrieval-modes.md) is where these numbers get used to decide
something. [Installation](../getting-started/installation.md) covers the `dense` and
`rerank` extras. The [eval harness reference](../reference/evals.md) documents the two
modules on this page that you call from Python rather than through `grk eval`.
