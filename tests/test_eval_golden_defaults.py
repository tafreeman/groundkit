"""``grk eval`` must find its golden corpus outside a repository checkout.

The defaults used to be the repo-relative ``evals/corpus`` and
``evals/judgments.jsonl``, so after ``pip install groundkit`` the command
failed with "judgments file not found". The wheel now ships a copy and
:mod:`groundkit.evals.golden` resolves cwd, then the packaged copy, then the
source tree.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from groundkit.cli import main
from groundkit.evals import golden

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cwd_copy_wins_when_present(tmp_path: Path) -> None:
    (tmp_path / "evals" / "corpus").mkdir(parents=True)
    (tmp_path / "evals" / "judgments.jsonl").write_text("", encoding="utf-8")
    assert golden.default_corpus_dir(tmp_path) == tmp_path / "evals" / "corpus"
    assert golden.default_judgments(tmp_path) == tmp_path / "evals" / "judgments.jsonl"


def test_packaged_copy_is_used_outside_a_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    packaged = tmp_path / "site" / "groundkit" / "_golden"
    (packaged / "corpus").mkdir(parents=True)
    (packaged / "judgments.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(golden, "PACKAGED_CORPUS_DIR", packaged / "corpus")
    monkeypatch.setattr(golden, "PACKAGED_JUDGMENTS", packaged / "judgments.jsonl")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    assert golden.default_corpus_dir(elsewhere) == packaged / "corpus"
    assert golden.default_judgments(elsewhere) == packaged / "judgments.jsonl"


def test_missing_everywhere_reports_the_repo_relative_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(golden, "PACKAGED_CORPUS_DIR", tmp_path / "none" / "corpus")
    monkeypatch.setattr(golden, "PACKAGED_JUDGMENTS", tmp_path / "none" / "j.jsonl")
    monkeypatch.setattr(golden, "_SOURCE_REPO_ROOT", tmp_path / "none")
    assert golden.default_judgments(tmp_path) == tmp_path / "evals" / "judgments.jsonl"


def test_wheel_force_includes_the_golden_data() -> None:
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    force = config["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]
    assert force["evals/corpus"] == "groundkit/_golden/corpus"
    assert force["evals/judgments.jsonl"] == "groundkit/_golden/judgments.jsonl"
    # The packaged path the resolver reads must match where the wheel puts it.
    assert golden.PACKAGED_CORPUS_DIR.parts[-3:] == ("groundkit", "_golden", "corpus")
    assert golden.PACKAGED_JUDGMENTS.parts[-3:] == ("groundkit", "_golden", "judgments.jsonl")


def test_grk_eval_runs_with_no_paths_from_another_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "latest.json"

    assert main(["eval", "--output", str(output)]) == 0

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["stages"][0]["stage"] == "bm25"
