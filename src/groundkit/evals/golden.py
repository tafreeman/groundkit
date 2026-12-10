"""Where ``grk eval`` finds the golden corpus when no path is given.

The golden corpus (``evals/corpus/``) and its judgments
(``evals/judgments.jsonl``) live at the repository root, and ``grk eval`` used
to default to those repo-relative paths. That only worked from a clone: after
``pip install groundkit`` the command failed with "judgments file not found".

The wheel now carries a copy of both under ``groundkit/_golden/`` (see
``[tool.hatch.build.targets.wheel.force-include]`` in ``pyproject.toml``), and
these helpers pick the first location that exists:

1. ``evals/...`` under the current directory, so a clone keeps evaluating the
   files it is editing;
2. the copy shipped inside the installed package;
3. ``evals/...`` next to the source tree, for an editable install run from
   another directory (editable installs do not get the force-included copy).

An explicit ``--corpus-dir`` / ``--judgments`` always wins; this module is only
consulted when the flag is omitted.
"""

from __future__ import annotations

from pathlib import Path

REPO_CORPUS_DIR = Path("evals") / "corpus"
REPO_JUDGMENTS = Path("evals") / "judgments.jsonl"

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
PACKAGED_CORPUS_DIR = _PACKAGE_ROOT / "_golden" / "corpus"
PACKAGED_JUDGMENTS = _PACKAGE_ROOT / "_golden" / "judgments.jsonl"

# src/groundkit/evals/golden.py -> repository root is three levels up from
# the package directory (src/groundkit -> src -> repo).
_SOURCE_REPO_ROOT = _PACKAGE_ROOT.parent.parent


def _first_existing(candidates: list[Path], *, is_dir: bool) -> Path:
    for candidate in candidates:
        if candidate.is_dir() if is_dir else candidate.is_file():
            return candidate
    # Nothing found: return the repo-relative path so the caller's existing
    # "not found" error names the path a clone user expects.
    return candidates[0]


def default_corpus_dir(cwd: Path | None = None) -> Path:
    """Return the golden corpus directory ``grk eval`` should use by default."""
    base = cwd if cwd is not None else Path.cwd()
    return _first_existing(
        [base / REPO_CORPUS_DIR, PACKAGED_CORPUS_DIR, _SOURCE_REPO_ROOT / REPO_CORPUS_DIR],
        is_dir=True,
    )


def default_judgments(cwd: Path | None = None) -> Path:
    """Return the judgments file ``grk eval`` should use by default."""
    base = cwd if cwd is not None else Path.cwd()
    return _first_existing(
        [base / REPO_JUDGMENTS, PACKAGED_JUDGMENTS, _SOURCE_REPO_ROOT / REPO_JUDGMENTS],
        is_dir=False,
    )
