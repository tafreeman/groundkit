# Backlog

Remediation backlog opened 2026-08-18, after the v0.1.0 release, from a nine-dimension
review of `c9647eb` (the commit tag `v0.1.0` points at). Every item below is therefore a
**shipped** defect or gap, not a release gate.

This file is a working backlog, not a report: it is edited in place as items land. It
lives at the repo root rather than under `docs/` deliberately — `mkdocs.yml` sets
`validation.omitted_files: warn` and CI builds `--strict`, so any new page under `docs/`
that is not also added to `nav` fails the build. Root-level documents
(`SPEC.md`, `KNOWN_LIMITATIONS.md`, `CHANGELOG.md`) sit outside `docs_dir` and carry no
such obligation.

`SPEC.md` remains the contract and `KNOWN_LIMITATIONS.md` remains the honest record of
what is presently broken. This file records only what is **planned to change**, and each
item is deleted from here — not marked done and left forever — once it has landed and its
consequence is reflected in whichever of those two documents owns it.

---

## How to work an item

1. Pick the lowest-numbered `todo` item whose `Depends on` are all `done`.
2. Set its status to `wip` and branch: `fix/gk-NNN-<slug>` (or `docs/`, `chore/`, `test/`
   to match the change type).
3. **Write the regression test and watch it fail first.** This is not optional here —
   `SPEC.md` §8 requires it, and every defect in Phase A/B below is on a path where a
   green suite cannot distinguish a real regression test from a decorative one:

   ```bash
   git stash push <the source file(s) you fixed>
   uv run pytest -k <your new test> -v      # MUST fail
   git stash pop
   uv run pytest -k <your new test> -v      # MUST pass
   ```

   Record both directions in the PR body. A test that passes against the unfixed code is
   testing something other than the defect.
4. Run the gates before opening the PR — all of them, not a subset:

   ```bash
   uv run ruff check . && uv run ruff format --check .
   uv run mypy
   uv run pytest --cov && uv run coverage report
   ```

   The core-subset gate is a second, separate `coverage report --include=...` step in
   `ci.yml`, parsed from `pyproject.toml`'s `[tool.groundkit.coverage].core_subset` at run
   time. Check it too if you touched anything in that list.
5. Update `KNOWN_LIMITATIONS.md` if the item changes what is broken, and **delete the item
   from this file**. Do not edit `CHANGELOG.md` in the PR (concurrent PRs all conflicted on
   `[Unreleased]`): give it a clear `type(scope): subject` title instead. Release notes are
   generated from those titles (`.github/release.yml`) and the changelog is written at release.

### Rules that apply to every item

- **An ADR is required before deviating from `SPEC.md`.** Items below marked `ADR: yes`
  need one first. Filename is `docs/adr/ADR-NNNN-<slug>.md`, four digits, one decision,
  alternatives recorded — and it must be added to **both** `docs/adr/index.md` and
  `mkdocs.yml`'s `nav`, or the strict docs build fails. Claim the number by checking
  `git status --untracked-files=all docs/adr/` as well as `origin`, since a number can be
  held by an uncommitted file.
- **No ungenerated numbers in any document.** Metrics come from generated eval artifacts
  or live badges, or are omitted. This applies to anything you add to `README.md`,
  `SPEC.md` or the docs site while closing an item.
- Effort is a coarse bucket, never an estimate presented as a measurement:
  **XS** under an hour · **S** a few hours · **M** a day or two · **L** about a week.
- `Verified` marks findings re-confirmed first-hand against source, the live GitHub API,
  the installed SDK, or by executing the code — as opposed to reported by a review agent
  and not independently checked.

### Status values

`todo` · `wip` · `blocked` · `done` (delete on next pass) · `wontfix` (move to the
Declined section with the reason)

---

## Index

| ID | Item | Sev | Phase | Effort | Status | Depends on |
|---|---|---|---|---|---|---|
| GK-033 | Decide whether to adopt ADR-0002's persisted postings | MED | G | L | todo | — |
| GK-031 | Published eval figures are known-stale and need regenerating | LOW | — | S | todo | — |
| GK-034 | Partial vector loss is undetected; dense search returns incomplete results as success | MED | — | M | todo | — |
| GK-035 | Split `LanceDBVectorStore` out of `index/dense.py` | LOW | — | S | todo | — |

---

## Phases A, B and C — closed 2026-08-18

All six items (GK-001, GK-003, GK-004, GK-005, GK-006, GK-007) landed together on
`fix/backlog-phase-abc` and are deleted from this file per the rule above. Their
consequences now live where those documents own them: ADR-0024 and `SECURITY.md` for the
`Host` validation that closed GK-001, `CHANGELOG.md` under `[Unreleased]` for every
behaviour change, `KNOWN_LIMITATIONS.md` for the five residuals the work exposed, and
`SPEC.md` §9 for the Phase 7 status GK-005 corrected.

Two of the three exit criteria were met as written. The third — Phase A's "`SECURITY.md`
accurate about what the bind does and does not protect" — was met only after adversarial
re-verification: the first `Host` fix branched on *is a loopback literal* while its own ADR
and `SECURITY.md` justified the unrestricted branch with *once the socket is routable*, so
`grk serve --host localhost --allow-remote-access` bound a non-routable socket with
validation disabled, reinstating the CRITICAL on the one bind where it is exploitable. The
predicate now resolves the host and fails closed. Recorded here because the lesson is
reusable and outlives the items: a security control whose stated premise and actual
predicate differ passes every test written against the predicate.

---

## Phase D — closed 2026-08-18

GK-008, GK-009 and GK-010 landed together on `fix/backlog-phase-d` and are deleted from
this file per the rule above. Their consequences live in `CHANGELOG.md` under
`[Unreleased]`, `KNOWN_LIMITATIONS.md` for the residuals each leaves standing,
`SECURITY.md` for the concurrency cap's scope, and `infra/k8s/deployment.yaml`, whose
memory-limit comment depended on the cap that did not exist.

Both exit criteria were met, one of them differently than expected. "No single request can
stall every other" holds: BM25's whole-corpus scan and `InMemoryVectorStore`'s were the
last CPU-bound steps still running on the loop, and both now dispatch to a worker. "A
concurrent writer waits rather than failing" was **already true** — GK-010 asserted
SQLite's own `busy_timeout` default of 0 was in force, but `sqlite3.connect` passes
`timeout=5.0` unless told otherwise and `_connect` never told it otherwise. Measured, a
contending write waited five seconds and then raised. The real defect was provenance, not
behaviour: the value was inherited from a stdlib default, named nowhere, tested nowhere,
and one keyword away from being replaced by an unrelated edit. It is now a module constant
with an injection test. What still does not exist is a retry, and that is recorded in
`KNOWN_LIMITATIONS.md` rather than quietly closed.

The reusable lesson repeats Phase A's, from the other direction: there, a fix's predicate
disagreed with its own stated premise; here, a finding's premise disagreed with the running
code. Both were only visible by executing the thing rather than reading about it.

---

## Phase E — closed 2026-08-19

GK-011, GK-012, GK-013 and GK-014 landed together on `fix/backlog-phase-e` and are deleted
from this file per the rule above. All four were coverage-only: the code each one covers
was already correct, so none of the four changes production behaviour, and neither
`CHANGELOG.md` nor `KNOWN_LIMITATIONS.md` owns any consequence of this phase. Each new test
was instead demonstrated the way `tests/test_service_api.py` and `tests/test_service_errors.py`
already demonstrate a guard with no pre-fix version to revert to: by injecting the exact
violation it exists to catch and watching it fail for that reason, then restoring. GK-011's
"three resources closed" criterion narrowed under execution to two: when `build_chat` is
what raises, `chat` itself was never built, so `_maybe_aclose(None)` is a no-op by
construction rather than a third closeable resource — what the test proves for `chat` is
that the `finally` block still reaches that no-op rather than being skipped entirely.

Both exit criteria were met. Every CLI verb is now driven through `main()` at least once,
and the dark surface named by all four items — the `--chat-*` path end to end, the
unauthenticated 500 boundary, and `add_chunks`' orphaned guard copy — is dark no longer.

---

## Phase F — closed 2026-08-19

GK-015, GK-016, GK-017 and GK-029 landed together on `fix/backlog-phase-f` and are
deleted from this file per the rule above. GK-016's consequence is structural (`Retriever`
now depends on `LexicalIndexProtocol`, unblocking Phase G); GK-029's lives in ADR-0025,
`SECURITY.md` and `KNOWN_LIMITATIONS.md` (one of the four `Host` residuals closed); GK-015
and GK-017 change no behaviour a doc describes.

Both exit criteria were met. One item grew in scope under execution: `assert_signature_parity`
(`tests/test_protocol_conformance.py`) could not see a classmethod member at all —
`inspect.isfunction` is `False` for a raw `classmethod` object, the same blind spot
`__call__` once was before PR #23 — so `LexicalIndexProtocol.from_store` would have passed
conformance vacuously. The helper itself was extended first (classmethod unwrapping, a
kind-mismatch check, a return-annotation exemption specific to construction factories) and
proven against the unfixed helper before `LexicalIndexProtocol` was written, mirroring the
same helper's own `__call__` fix in PR #23.

GK-017's fix was adversarially reviewed (as instructed) and the review found three real gaps
the initial fix missed: `json.dumps`'s stdlib default accepts `NaN`/`Infinity` and would have
let a non-finite metadata float pass construction as "JSON-serializable" while still breaking
the REST/MCP read surface; a sufficiently deep metadata value overflows `json.dumps`'s
recursion rather than raising `TypeError`, and pydantic does not auto-wrap a bare
`RecursionError` the way it does `ValueError`, so it would have escaped every typed-error
boundary a caller has. Both are fixed (`allow_nan=False`; `RecursionError` caught
alongside `TypeError`/`ValueError`) and regression-tested. A third, informational finding —
`copy.deepcopy` preserves a tuple as a tuple where a real JSON round-trip would return a
list — has no live caller today and is left as a documented comment rather than fixed
pre-emptively.

GK-029 surfaced its own regression during verification, caught by re-running the full suite
rather than only the newly-touched test file: `tests/test_service_api.py`'s six `create_app(...)`
call sites relied on the old unrestricted default while testing unrelated REST-surface
behaviour, and `TestClient`'s default `Host: testserver` does not satisfy the new
`LOOPBACK_HOST_ALLOW_LIST` default. Fixed by passing `host_allow_list=UNRESTRICTED_HOST_ALLOW_LIST`
explicitly at each site — that file tests the REST surface, not `Host` validation, which is
`tests/test_service_host_validation.py`'s job and the one file that varies the argument.

**`fix/backlog-phase-e` was still open, unmerged, when this branch was cut from `main`.**
This file therefore still shows GK-011..014 as `todo` above — accurate as of this branch's
base commit, not current. Merging both PRs will conflict on this file; resolve by rebasing
whichever merges second, not by discarding either closure note.

---

## Phase G — closed in part 2026-08-20; GK-020 remains open

**Goal:** remove the complexity-class limits, not just their symptoms.
**Exit:** query cost is proportional to matching chunks, not corpus size.

The measurement prerequisite is **done** and is no longer a gate:
`scripts/measure_retriever_open.py` now times `search`, the document read and a
warm-vs-rebuild acquire, plus an ingest window with and without a concurrent
acquire loop. ADR-0002's revisit trigger asked for a measurement rather than a
guess, and the ordering that measurement produced - GK-019 first, because its
waste ratio is `documents / top_k` and no corpus or query shape makes it small,
where GK-018's win is bounded by the candidate fraction the script prints - is
recorded here rather than left in an agent's report.

GK-018 and GK-019 are **closed** and deleted from this file per the rule above.
GK-018's consequence is an erratum on ADR-0002 decision 2, which named three
structures where the code had two; GK-019's is the optional
`DocumentRecordStoreProtocol` widening plus `tests/metadata_store_doubles.py`,
the shared base that actually removes the test-maintenance constraint the
`isinstance` fork was built around.

The exit criterion is **partly** met, and saying so is the point of having one.
A query no longer materializes the `documents` table, and no longer scores
chunks holding none of its terms. It is still not proportional to matching
chunks in two ways, both recorded in `KNOWN_LIMITATIONS.md`: an unselective
query has most of the corpus in its postings union, and `BM25Index.from_store`
still rebuilds in O(corpus) at open.

## GK-020 — closed 2026-08-27, as measured rather than as built

Deleted per the rule above. Its consequences live in ADR-0026 (the counters),
ADR-0027 (the reading and the decision), and `KNOWN_LIMITATIONS.md`, whose rebuild-cliff
entry this work corrected.

ADR-0026 gated criteria 2-3 behind a trigger — a reading of `index_status`'s counters
from a real corpus under a real workload — and made that reading *choose* between two
remedies rather than merely unblock one. Taking it was the work the item owed; the
reading selected ADR-0002's persisted postings, so criteria 2-3 were **withdrawn, not
deferred**. They attack the invalidation rate, and the rate is not the binding cost.

**The reusable lesson is about instruments, and it is the third of its kind in this
file.** GK-020's premise — "during an ingest the hit rate approaches zero" — was read
off `measure_retriever_open.py --sections acquire`, which commits back to back with no
intervening work and therefore reports a contention *floor*. Its own docstring said so.
A real ingest interleaves loading and chunking between commits, and measured that way the
hit rate stayed high while the rebuild count ignored the number of changed documents
entirely. Both measurements were correct; only one answered the question the decision
table branches on. That script now says which is which, so the next reader cannot repeat
it. Phase A's lesson was a fix whose predicate disagreed with its own premise; Phase D's
was a finding whose premise disagreed with the running code; this one is a premise that
disagreed with the instrument it came from — all three visible only by executing
something rather than reading about it.

## Net-new from the eval-testbed branch (BEIR adapter, significance, benchmarks)

### GK-031 — Published eval figures are known-stale and need regenerating

- **Severity** LOW · **Effort** S · **ADR** no · **Verified**
- **Where** `evals/perf/README.md` (the `db MB` column); `evals/beir/RESULTS-scifact-2026-08-21.md`
  (every MRR figure)

Both documents already flag their own numbers as unreliable, and this branch fixed the two
measurement defects that produced them: `evals/perf/bench_pipeline.py` now stats the SQLite file
*after* `close()` instead of while pages are still outstanding in the WAL, and the BEIR scorers
now cap MRR at `k` (`SCORING_VERSION` 3) instead of searching the whole distinct-document list.
Nobody has re-run either script to produce a corrected artifact — the published numbers are still
the pre-fix ones, correctly labelled as such in-place.

**Acceptance criteria**

- [ ] `evals/perf/bench_pipeline.py` re-run (local, no external data) and the three `db MB`
      values in `evals/perf/README.md`'s pipeline-cost table replaced with post-checkpoint
      measurements, dated.
- [ ] The BEIR SciFact corpus re-adapted (the one behind the current figures lived in a
      temporary directory and no longer exists) and `evals/beir/scifact_sweep.py` /
      `scifact_doclevel.py` / `embed_bakeoff.py` re-run under `SCORING_VERSION` 3, with every
      MRR figure in `evals/beir/RESULTS-scifact-2026-08-21.md` — the headline table, the sweep,
      and the chunker-fix table — replaced, or the document superseded by a new dated file. The
      nDCG@10/R@10/R@1 figures in that document are unaffected by the MRR bug and do not need to
      move.

## Declined

Nothing yet. Items moved here keep their ID and gain a one-line reason.

---

## Corrections carried in from the prior audit

Recorded so the earlier work order is not re-followed as written.

- **M6 is closed, not open.** `ADR-0023` (Accepted 2026-08-17) decides snapshot retention:
  lifetime bound to the document row, cleanup in the `Indexer`, implemented. What remains
  is narrower and is GK-025-adjacent: there is no `delete_collection` anywhere, so nothing
  removes a collection's `.snapshots/` directory or its `.lance` sibling. `SPEC.md` §7
  names all three artifacts.
- **M2 is fixed.** `README.md`'s core-subset list matches `pyproject.toml` exactly,
  including `runtime.py`.
- **The `# pragma: no cover` count is two, not thirteen.** Both are `AssertionError`
  guards on exhaustive `Literal` matches that mypy already proves unreachable. The rest
  live under `tests/`, which `[tool.coverage.run] source` never measures.
- **The version-parity gap is not real.** It is closed twice: by
  `tests/test_smoke.py::test_version_matches_pyproject` per PR, and again at release by
  `release-gates.yml`'s clean-wheel install step, which asserts the built distribution's
  metadata equals `groundkit.__version__`. See GK-028.
- **Six of the nine documentation-drift claims were already repaired** before this review.
  The egress inventory, the deployment guide's Jaeger paragraph, `KNOWN_LIMITATIONS.md`'s
  internal contradiction, and the installation dependency list are all current. What
  survives is GK-005, GK-006 and GK-007.


### GK-033 — Decide whether to adopt ADR-0002's persisted postings

- **Severity** MEDIUM · **Effort** L · **ADR** required (reverses ADR-0002) ·
  **Indicated by** ADR-0027's reading
- **Where** `src/groundkit/index/bm25.py` (`from_store`); ADR-0002 decision 2

ADR-0027 established which remedy the rebuild cliff calls for and deliberately stopped
short of adopting it: rebuild *count* is low and flat in write volume, rebuild *cost*
grows with the corpus, and at the larger corpus measured the ingest window's rebuilds
outlasted the ingest itself. Persisted postings is what that indicates.

It is a genuine reversal, not an optimisation, which is why it needs its own record.
ADR-0002 chose rebuild-at-open precisely so that no second on-disk structure could drift
from the chunk set it derives from — the guard against repeating ARP's `memory.py`
`_key_map` drift. Any adoption has to say how a persisted postings table is kept
honest, and "pure function of the persisted chunk set" (ADR-0002 decision 2) has to
survive it, tie-break included.

**Acceptance criteria**

- [ ] Re-take ADR-0027's reading first. It is one machine and two corpus sizes, and
      ADR-0027 says re-taking should precede any postings work. Cheap now that the
      counters exist.
- [ ] An ADR that either adopts persisted postings — with drift, tie-break identity and
      the schema question argued — or records that at the corpus sizes this project
      targets neither remedy earns its complexity. ADR-0026 explicitly permits the
      second outcome: "that is a result, not a failure."
- [ ] If adopted: score-identical to a full rebuild over the golden corpus, including
      the insertion-order tie-break, demonstrated by test rather than asserted.
- [ ] `KNOWN_LIMITATIONS.md` and the `acquire` section's docstring updated to match
      whichever way it goes.

### GK-034 — Partial vector loss is undetected; dense search returns incomplete results as success

- **Severity** MEDIUM · **Effort** M · **ADR** required (interacts with ADR-0008) ·
  **Verified** by execution on `fada5a2` (GK-1 audit, finding GK1-06)
- **Where** `src/groundkit/index/dense.py` (`verify_dense_side_present`),
  `src/groundkit/indexer.py` (the unchanged-document skip gate)

`verify_dense_side_present` treats one probe hit as proof that the dense side exists. When a
manifest-bound collection loses some but not all of its vectors, re-ingest skips every
unchanged document (so nothing is re-embedded), dense search returns the surviving subset as
a successful result, and `index_status` reports full document and chunk counts. Reproduced
with two documents and one document's vectors deleted: re-ingest exited 0 with
`0 indexed, 2 skipped, 0 vectors written`; dense search exited 0 with one result; the vector
table held one row.

`KNOWN_LIMITATIONS.md` already records the same gap for the BM25-to-dense upgrade path
("manifest-bound but only partially embedded … is still not detected"). Vector loss reaches
it by a second route. Total loss is detected and refused; partial loss is not.

It needs a decision before a patch, because the obvious check, reconciling the vector count
with the chunk count, would also refuse the half-dense upgrade collection that ADR-0008
deliberately tolerates (its delete reconciliation warns rather than fails for the same
reason).

**Acceptance criteria**

- [ ] An ADR that chooses between, at least: refusing on a vector/chunk count mismatch
      (and what that does to the tolerated half-dense upgrade); reporting the mismatch in
      `index_status` without refusing; and a re-ingest mode that backfills only missing
      vectors without the implicit full re-embed ADR-0008 declined.
- [ ] Whatever is chosen has a regression test that deletes a subset of vectors and is
      shown to fail against the reverted source per SPEC.md §8.
- [ ] `KNOWN_LIMITATIONS.md` names the vector-loss route next to the upgrade route until
      this lands, and is updated to match when it does.

**Recommended design (2026-12-17, input to the ADR, not a decision)**

A count check fails here because SQLite records whether a document's *content*
changed and never whether its *vectors* were written. The half-dense upgrade and
partial loss therefore look the same to every check that reads only totals. The seam
that separates them is a per-document dense marker, written in the same transaction
as the chunks it describes:

1. **Schema.** Add a nullable `documents.dense_identity` column that holds the
   manifest's identity key when the indexer wrote vectors for that document.
   `replace_document` takes it as a keyword and writes it inside its existing
   one-commit transaction. The class ordering invariant already runs
   `vector_store.add` first, so the marker can only ever describe vectors that were
   written. A BM25-only write leaves it `NULL`. This bumps `SCHEMA_VERSION`, and a
   legacy store reads every row as `NULL`, which is the half-dense reading and so
   the safe default.
2. **Protocol.** Add `count_by_document() -> dict[str, int]` to
   `VectorStoreProtocol` and wire it through `assert_signature_parity`. LanceDB
   answers it from one scan of the `document_id` column and `InMemoryVectorStore`
   from its rows. Both cost O(vectors), the same order as the BM25 rebuild that
   `open()` already pays.
3. **Detection.** `verify_dense_side_present` compares vector count with chunk count
   for every document whose marker is set. A shortfall there is loss, not an upgrade,
   so it raises `StorageError` exactly as total loss does today. A document with a
   `NULL` marker belongs to the tolerated half-dense set and never trips the check.
4. **Reporting.** `index_status` gains `documents_embedded` and
   `documents_missing_vectors`, so the half-dense state is visible without being
   refused.
5. **Repair.** `grk ingest --dense --repair-dense` re-embeds the stored chunks of
   every document whose marker is `NULL` or whose count fell short, without
   re-chunking. An explicit flag rather than a change to the skip key keeps
   ADR-0009's fingerprint and ADR-0008's refusal of an implicit re-embed intact.

This design takes the first option above for marked documents, the second for
unmarked ones and the third behind a flag, so the ADR does not have to choose one
exclusively. It also closes the no-backfill limitation for the BM25-to-dense
upgrade. Effort moves toward L: a schema migration, a protocol member, a CLI flag
and the regression test that deletes a subset of vectors.

### GK-035 — Split `LanceDBVectorStore` out of `index/dense.py`

- **Severity** LOW · **Effort** S · **ADR** required (note 1 above `core_subset` in
  `pyproject.toml` defers the split to its own record) · **Verified**
- **Where** `src/groundkit/index/dense.py`; `[tool.groundkit.coverage].core_subset`

`dense.py` mixes two things the `core_subset` gate should measure apart. The shared
scoring helpers and `InMemoryVectorStore` are core, and `LanceDBVectorStore` sits
behind the optional `dense` extra. Gated as one file, well-covered LanceDB lines can
mask a thin in-memory path, or the reverse, and the gate cannot tell. Note 1 records
that cost and names the split as the clean fix. The safeguard today is a convention:
`lancedb` is pinned in the `dev` group.

**Recommended layout**

- `index/vector_scoring.py` (new, gated): `_validate_add_shapes`,
  `_dimension_mismatch_error`, `_clamp_score`, `_cosine_similarity`,
  `_matches_filter`, `_sort_by_score`, `_validate_document_id` and
  `_build_delete_predicate`. All are pure, and together they hold both ADR-0001
  hazard guards, so the hazard-5 predicate builder stays gated even though only
  LanceDB calls it.
- `index/dense.py` (gated): `InMemoryVectorStore` and `verify_dense_side_present`,
  plus re-exports of `LanceDBVectorStore`, `VectorIndexFallbackError` and
  `assert_search_uses_vector_index`. Every current `from groundkit.index.dense
  import ...` keeps working, across `src/`, `scripts/`, `evals/` and the test
  suite.
- `index/lance_store.py` (new, outside `core_subset`, argued in a new note like
  `telemetry.py`'s): `_import_lancedb`, the schema and row helpers,
  `LanceDBVectorStore` and the ANN-plan check. The whole-package gate and
  `tests/test_dense.py`'s LanceDB classes cover it.

Imports run one way. `dense.py` imports from `lance_store.py`, and `lance_store.py`
imports the shared helpers from `vector_scoring.py`, never from `dense.py`, so no
cycle forms. `lancedb` stays a lazy import inside `_import_lancedb`, so
`import groundkit.index.dense` still needs no extra. `dense.py` binds the shared
helpers as module globals, so `tests/test_dense.py`'s monkeypatch of
`dense_module._cosine_similarity` keeps reaching the in-memory path.

**Acceptance criteria**

- [ ] An ADR records the split and the `core_subset` change, and note 1 in
      `pyproject.toml` is rewritten to match.
- [ ] Public imports are unchanged: the existing suite passes with no import edits
      outside `index/`, and `docs/reference/indexing.md` renders the new modules.
- [ ] `assert_signature_parity(VectorStoreProtocol, LanceDBVectorStore)` still passes.
- [ ] Both gates hold, with `index/vector_scoring.py` and `index/dense.py` each
      clearing the core-subset floor on their own.
