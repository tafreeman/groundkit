# Contributing to groundkit

groundkit is spec-driven, so [`SPEC.md`](SPEC.md) is the contract, and its §9 is the
authority on which phases are done. Deviating from it needs a proposal first, written
as an architecture decision record (ADR, see [ADRs](#adrs)). This page lists the
conventions that CI or a test enforces, so you do not learn them by breaking a gate.

## Setup

You need Python 3.11.5+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --group dev
```

The `dev` group already includes `lancedb`, the OpenTelemetry SDK and both OTLP
exporters, `pypdf` and `beautifulsoup4`. They are optional extras for end users
(`dense`, `otel`, `pdf`, `html`), pinned into `dev` so a local test run
exercises the same backends CI does. `rerank` (`sentence-transformers`, which
pulls in torch) is the exception; see [Gated workflows](#gated-workflows).

**Gotcha: `uv sync` fails with `os error 32` while a `grk serve-mcp` server runs
against this checkout.** The server (for example from a Claude Desktop or Claude
Code MCP client) holds a lock on `.venv/Scripts/grk.exe`, and `uv sync` cannot
relink it. Stop the server if it is yours to stop. If it is not, what to do depends on
why you were running the sync:

- **Re-running a sync you already did:** skip it with
  `uv run --no-sync pytest ...`.
- **Installing a group or extra you do not have yet** (for example `docs` on a
  fresh clone): `--no-sync` cannot help, and `uv sync ... --no-install-project`
  still relinks the entry point. Update the lockfile, then install only the
  dependencies through `uv pip`, which never touches the project's script:

  ```bash
  uv lock
  uv export --no-emit-project --group docs --extra dense --format requirements-txt -o /tmp/reqs.txt
  uv pip install -r /tmp/reqs.txt
  ```

## Before you open a PR

`.github/workflows/ci.yml` runs these jobs, and none is `continue-on-error`.
`pre-commit` (installed by the `dev` group; run `pre-commit install` once) covers
`ruff check --fix`, `ruff format`, `gitleaks`, and `mypy` as a local hook through
the project venv, so it checks the same file set CI does.

```bash
uv sync --locked --group dev          # lint / typecheck / test jobs
uv run ruff check .
uv run ruff format --check .
uv run mypy                           # strict; files = src/groundkit + tests
uv run pytest --cov --cov-report=term
uv run coverage report                # whole-package 94% gate
```

- **lint:** `ruff check .` then `ruff format --check .`. Line length is 100 and
  the rule set is in `pyproject.toml`'s `[tool.ruff.lint]`. `tests/**` is exempt
  from `S101` (bare `assert`) and `ARG002`/`ARG003` (a test fake must keep the
  protocol's exact parameter names).
- **typecheck:** strict `mypy` over `src/groundkit` and `tests` together.
  `mypy_path` includes `tests` so helper imports such as
  `assert_signature_parity` resolve the way pytest resolves them.
- **test:** the full suite on Python 3.11, 3.12 and 3.13, plus two coverage gates
  (see [below](#two-coverage-gates-and-why-both-exist)).
- **docs:** `uv sync --locked --group docs --extra dense && uv run mkdocs build
  --strict`. `--strict` fails the build on a relative link to a missing page, a
  `#fragment` no heading produces, and a new page under `docs/` that is not in
  `nav` in `mkdocs.yml` (the usual cause is a new ADR). The `dense` extra is
  required because `mkdocstrings` imports groundkit to render the API reference.
  If the first `uv sync` hits the `os error 32` lock, use the `uv lock` and
  `uv pip install` route above, then `uv run --no-sync mkdocs build --strict`.

  `--strict` does **not** protect you from two things:

  1. **Non-Markdown files.** MkDocs copies them from `docs/` into the site
     unchecked, so a PDF dropped there is published. Review output and working
     artifacts belong in the gitignored `_audit/` at the repo root.
  2. **The deploy path.** GitHub Pages must have its source set to "GitHub
     Actions" (`build_type: workflow`), because `docs.yml` publishes with
     `actions/deploy-pages`. If it is set to a branch, the build job passes and
     the deploy job fails with a bare `HttpError: Not Found`. If only the
     `deploy` job fails, check `gh api repos/tafreeman/groundkit/pages --jq
     .build_type`.
- **infra:** checks that the Dockerfile builds and runs as uid 10001, that the
  Kubernetes manifests render with `kubectl kustomize`, and that the Terraform
  module is formatted and validates. Reproducing it needs Docker, `kubectl` and
  Terraform, so most contributors only meet it when changing `infra/`.
- **audit:** `pip-audit` checks a lockfile-derived `requirements-audit.txt` for known
  vulnerabilities, and on a PR it runs only when `uv.lock` or `pyproject.toml` changes.
- **secrets:** `gitleaks` over the PR's commits, with `.gitleaks.toml` allowlisting
  known planted test sentinels only.

Four more workflows check every PR:

- **`bm25-floor.yml`** fails when BM25 search quality on the golden corpus drops
  below `evals/bm25-floor.json`, and you can reproduce it with
  `uv run python scripts/check_bm25_floor.py`.
- **`codeql.yml`** runs CodeQL's `security-extended` queries.
- **`workflow-lint.yml`** runs actionlint and zizmor when a workflow changes. Its
  findings are only warnings until 2027-01-11, and they fail the job from that date.
- **`weakened-checks.yml`** asks for a reason when a PR weakens a check; see
  [Commits and PRs](#commits-and-prs).

`mutation.yml` never runs on a PR. Once a month it plants small bugs in
`index/bm25.py` with mutmut and fails if the tests catch fewer than the floor in
`pyproject.toml`'s `[tool.mutation-floors]`.

### Gated workflows

`eval-gated.yml` (`EVAL_GATED=1 uv run pytest tests/test_eval_gated.py -v`) and
`rerank-gated.yml` (`RERANK_GATED=1 uv run pytest tests/test_rerank_gated.py -v`,
plus `tests/test_eval_rerank_gated.py`) run real-model paths: a live Ollama for
the first, `sentence-transformers` and torch for the second. They run weekly or
when a PR carries the `eval-gated` or `rerank-gated` label. Each is the sole
proof of its backend, so neither is `continue-on-error`, but neither blocks a
normal PR, because pulling a model or a torch wheel on every push is the wrong
cost. Label your PR if your change touches the path one of them proves.

## Two coverage gates, and why both exist

CI's `test` job runs `coverage report` for the whole package (`fail_under = 94`,
`precision = 2`, so 93.99% fails) **and** a narrower gate over the core modules,
whose 80% floor is the one SPEC.md §8 sets.
The second gate parses its include pattern out of `pyproject.toml` at run time.
Run it the same way rather than pasting today's module list:

```bash
PATTERN=$(uv run python -c "import tomllib; print(','.join(tomllib.load(open('pyproject.toml', 'rb'))['tool']['groundkit']['coverage']['core_subset']))")
uv run coverage report --include="$PATTERN" --fail-under=80
```

The whole-package gate cannot see a well-covered peripheral module (such as the
optional `providers/embeddings.py`) offsetting an under-tested core one. A core
module can sit at 60% while overall coverage still passes.

The comment above the `core_subset` table in `pyproject.toml` argues each module
in or out, rather than just listing it. If you add a root-level module like
`runtime.py` (it decides whether an answer is correct or current) or like
`telemetry.py` (its absence changes nothing about what a response contains),
extend that comment with a per-file argument. `index/dense.py`'s entry is the
model: it says why the module is in and what that costs.

## Every regression test must be shown to fail first

This rule (SPEC.md §8) applies to any test that closes a named defect, such as an
ADR-0001 port hazard, a review finding or a bug fix.

1. Revert only the source fix, not the test: `git stash push -- <the files your
   fix touches>`.
2. Run the new test and watch it fail.
3. Restore the fix: `git stash pop`.
4. Run the test again and watch it pass.
5. Report both directions ("fails without the fix, passes with it"), not just the
   final green run.

This repo's recurring defect classes (crash windows, cancellation paths,
cross-run reproducibility) are unreachable on a non-failing path. A test that
never exercises the broken branch passes against buggy and fixed code alike, and
coverage cannot tell them apart.

## ADRs

Files are `docs/adr/ADR-NNNN-<slug>.md`, with a four-digit zero-padded number,
one decision per record, and the alternatives considered as well as the one
taken. List every new one in both [`docs/adr/index.md`](docs/adr/index.md) and
`mkdocs.yml`'s `nav`. Deviating from `SPEC.md` needs an ADR proposal first. Do
not copy another repo's ADR numbering or directory; follow the files under
`docs/adr/`.

## Protocol seams use `assert_signature_parity`, not `isinstance`

Component boundaries are `typing.Protocol` classes (`ingestion/protocols.py`,
`index/protocols.py`, `retrieval/protocols.py`, `providers/protocols.py`).
`isinstance` against a `@runtime_checkable` Protocol checks only that members of
the same name exist, not parameter names, order, defaults, sync-versus-async or
types. Renaming `query` to `_query` on an implementation (ADR-0001 hazard 4)
passes every `isinstance` check and breaks every real caller.

`assert_signature_parity(protocol, implementation)` in
`tests/test_protocol_conformance.py` checks, for every public member the Protocol
declares, the method-or-property kind, sync-versus-async, parameter
names/order/kinds/defaults and resolved type hints. Wire any new Protocol seam
through it.

## No hand-written numbers in docs

Do not write a recall, nDCG, latency or coverage figure into a Markdown file.
SPEC.md §2 allows a number in a doc only when a generated eval artifact
(`evals/results/*.json`, gitignored, regenerated by `grk eval`) or a live badge
produced it. Corpus-size floors work the same way: they are literal numbers in
`tests/test_corpus_integrity.py`, and that test, not `evals/README.md`, is the
authority.

## Commits and PRs

Use conventional commits:

```
<type>(<scope>): <subject>
```

The types seen in the log are `feat`, `fix`, `refactor`, `test`, `docs`, `ci`, `perf`
and `chore`. Write the subject in the imperative with no trailing period. The scope is
usually a package or concern (`ingestion`, `evals`, `index`, `providers`, `terraform`,
`secrets`, `limitations`), not a file name. Examples from `git log`:

```
fix(ingestion): refuse a credential in a URL query string
feat(ingestion): fetch http(s) URLs into verifiable local snapshots
perf(evals): reuse the scoring pass's retrieval for synthesis
fix(index): refuse a foreign SQLite file instead of writing schema into it
ci(secrets): allowlist the planted test sentinels via .gitleaks.toml
```

SPEC.md §8 asks for small changesets: each PR ends with CI green and any docs it
touches updated in the same change. Branch off `main` and open a PR back to it.

Add a line that starts with `Weakened check:` and states the reason when the
change lowers a floor, skips a test, adds an exemption such as `# noqa`, or edits
a workflow or other check configuration. `weakened-checks.yml` finds these pull
requests and applies the `weakens-check` label. A missing reason warns until
2027-01-11 and fails the job from that date.

### What `main` enforces

A repository ruleset enforces these rules:

- **No direct pushes, no force-pushes, no deletion.** Changes reach `main`
  through a pull request.
- **Required status checks**, all from `ci.yml`: `lint`, `typecheck`,
  `test (3.11)`, `test (3.12)`, `test (3.13)`, `docs`, `audit` and `secrets`.
  `infra` runs on every PR but is not in that list, so check it yourself when you
  change `infra/`. The gated suites (`gated-eval`, `gated-rerank`) are deliberately not
  required: they skip by design without their env gate, and a required check
  that normally skips makes a branch unmergeable.
- **Resolved review threads.** Every review thread must be resolved before merge.
- **Zero required approvals.** GitHub does not let you approve your own pull
  request, so any higher number locks out the only maintainer. Raise it when
  there is a second reviewer.
- **No bypass actors**, administrators included.

Two consequences. Adding, renaming or removing a job in `ci.yml` means updating
the required-checks list in the same change, or nothing can merge. And the
ruleset targets `~DEFAULT_BRANCH` only, so any other long-lived branch is
unprotected.

## Where things live

- `src/groundkit/`: the package (src layout). Subpackages are `ingestion/`,
  `index/`, `retrieval/`, `providers/`, `service/` and `evals/`, plus root
  modules `contracts.py`, `config.py`, `errors.py`, `runtime.py`, `identity.py`,
  `indexer.py`, `answer.py`, `extraction.py`, `snapshots.py`, `telemetry.py`,
  `serve.py` and `cli.py`. `docs/reference/*.md` renders the API surface with mkdocstrings.
- `tests/`: flat `tests/*.py`, no subdirectories.
- `evals/`: the golden corpus and its authoring contract (`evals/README.md`;
  never `evals/corpus/README.md`, which would become an indexed, retrievable
  corpus document), `judgments.jsonl` and the gitignored `results/`.
  `evals/baseline/`, `evals/beir/` and `evals/perf/` hold benchmark tooling
  against external datasets and a synthetic corpus. Those three are **tracked**,
  artifacts included, because each dated report is the evidence behind a claim
  made elsewhere. `results/` is gitignored because an eval delta is never meant
  to be compared across runs. Do not cite anything under the three tracked
  directories as a retrieval-quality number unless a real provider produced it;
  `InMemoryEmbedder` numbers are hash-derived noise (SPEC.md §2).
- `infra/`: Dockerfile, compose stack, Kubernetes manifests and Terraform module.
  CI's `infra` job or a hand verification recorded in `infra/README.md` covers
  each path.
- `docs/`: the MkDocs site. `docs/adr/` holds the ADRs and `docs/specs/` the
  feature specs that still describe open work. `SPEC.md` is the living contract
  for what is done.
