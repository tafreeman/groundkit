"""End-to-end CLI tests: grk ingest -> grk search / grk answer on a real temp index."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, ClassVar

import pytest

from groundkit import snapshots
from groundkit.cli import (
    _build_parser,
    _is_url_source,
    _print_eval_summary,
    _validate_eval_flags,
    main,
)
from groundkit.config import ChatConfig, EmbeddingConfig
from groundkit.contracts import Document
from groundkit.errors import ChatError, ConfigurationError, EvalError, GroundkitError, StorageError
from groundkit.evals.schema import (
    EvalReport,
    MetricSet,
    RunConfig,
    RunMetadata,
    StageName,
    StageResult,
)
from groundkit.index.metadata import SCHEMA_VERSION, SQLiteMetadataStore
from groundkit.providers import embeddings as embeddings_module
from groundkit.providers.protocols import ChatProtocol, EmbeddingProtocol
from groundkit.retrieval.search import MAX_TOP_K
from groundkit.runtime import AcquiredRetriever, CollectionRuntime


@pytest.fixture
def corpus(tmp_path: Path) -> Path:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "notes.md").write_text(
        "Reciprocal rank fusion combines lexical and dense rankings.", encoding="utf-8"
    )
    (docs / "other.txt").write_text("Unrelated text about gardening.", encoding="utf-8")
    return docs


def test_ingest_then_search_end_to_end(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    assert main(["ingest", str(corpus), "--index-dir", idx]) == 0
    out = capsys.readouterr().out
    assert "2 indexed" in out

    assert main(["search", "reciprocal rank fusion", "--index-dir", idx]) == 0
    out = capsys.readouterr().out
    assert "notes.md" in out
    assert "#0-" in out  # offsets shown

    # Re-ingest: everything unchanged.
    assert main(["ingest", str(corpus), "--index-dir", idx]) == 0
    assert "2 unchanged" in capsys.readouterr().out


def test_search_json_output(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx])
    capsys.readouterr()

    assert main(["search", "gardening", "--index-dir", idx, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "gardening"
    assert payload["total_results"] == 1
    result = payload["results"][0]
    assert result["citation"]["source"].endswith("other.txt")
    assert result["start_offset"] == 0


def test_search_no_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """An existing-but-empty collection is a real collection: success, no results."""
    idx = tmp_path / "idx"
    asyncio.run(_create_empty_collection(idx, "default"))
    assert main(["search", "anything", "--index-dir", str(idx)]) == 0
    assert "no results" in capsys.readouterr().out
    assert main(["search", "anything", "--index-dir", str(idx), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["results"] == []


async def _create_empty_collection(idx: Path, collection: str) -> None:
    store = await SQLiteMetadataStore.open(idx, collection)
    await store.close()


def _tree(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else []


@pytest.mark.parametrize("command", ["search", "answer"])
@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_read_of_missing_index_dir_fails_and_creates_nothing(
    command: str, mode: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reading a collection that was never ingested must not create it (P2).

    Previously ``SQLiteMetadataStore.open`` made the directory and an empty
    ``typo.sqlite3`` and the command exited 0 with ``results: []``. The
    dense/hybrid and ``answer`` legs also prove the refusal precedes any
    provider: no chat flags are given, and none is needed.
    """
    idx = tmp_path / "absent"
    argv = [command, "x", "--index-dir", str(idx), "--collection", "typo", "--mode", mode]
    if mode != "bm25":
        argv += ["--embed-provider", "inmemory", "--embed-dimensions", "16"]
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "'typo'" in err
    assert str(idx) in err
    assert "grk ingest" in err
    assert not idx.exists()


@pytest.mark.parametrize("command", ["search", "answer"])
def test_read_of_an_unlistable_index_dir_is_an_error_not_a_traceback(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An index dir that cannot be listed exits 1 with ``error:`` (P2 review finding).

    ``collection_store_exists`` lists the directory, and the CLI calls it
    outside ``SQLiteMetadataStore.open``'s ``OSError`` -> ``StorageError``
    conversion, so a ``PermissionError`` used to escape ``main()`` as a raw
    traceback. Simulated by patching ``os.scandir`` for this one path: chmod
    cannot deny root, which is what CI and containers run as.
    """
    idx = tmp_path / "idx"
    idx.mkdir()
    real_scandir = os.scandir

    def _deny(path: Any, *args: Any, **kwargs: Any) -> Any:
        if Path(path) == idx:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_scandir(path, *args, **kwargs)

    monkeypatch.setattr("groundkit.index.metadata.os.scandir", _deny)

    assert main([command, "x", "--index-dir", str(idx), "--collection", "docs"]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert str(idx) in err
    assert "Permission denied" in err
    assert _tree(idx) == []


@pytest.mark.parametrize("command", ["search", "answer"])
def test_read_of_missing_collection_in_existing_dir_fails_and_creates_nothing(
    command: str, corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx)]) == 0
    capsys.readouterr()
    before = _tree(idx)

    assert main([command, "x", "--index-dir", str(idx), "--collection", "typo"]) == 1
    err = capsys.readouterr().err
    assert "'typo'" in err
    assert "grk ingest" in err
    assert _tree(idx) == before


def test_ingest_still_creates_a_new_collection(corpus: Path, tmp_path: Path) -> None:
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx), "--collection", "fresh"]) == 0
    assert (idx / "fresh.sqlite3").is_file()


def test_case_only_collection_spelling_is_refused_by_ingest_and_search(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``Alpha`` then ``alpha`` must not alias one store (P1).

    On Windows/macOS both spellings named the same files, so a search in one
    returned the other's documents. Refused on every filesystem, so this
    asserts the same thing on case-sensitive Linux CI.
    """
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("alpha only document", encoding="utf-8")
    idx = tmp_path / "idx"
    assert main(["ingest", str(docs), "--index-dir", str(idx), "--collection", "Alpha"]) == 0
    capsys.readouterr()
    before = _tree(idx)

    assert main(["ingest", str(docs), "--index-dir", str(idx), "--collection", "alpha"]) == 1
    err = capsys.readouterr().err
    assert "'alpha'" in err
    assert "'Alpha'" in err
    assert str(idx) in err
    assert main(["search", "alpha", "--index-dir", str(idx), "--collection", "alpha"]) == 1
    capsys.readouterr()
    assert _tree(idx) == before

    # The original spelling keeps working, and a distinct name coexists.
    assert main(["search", "alpha", "--index-dir", str(idx), "--collection", "Alpha"]) == 0
    assert "a.txt" in capsys.readouterr().out
    assert main(["ingest", str(docs), "--index-dir", str(idx), "--collection", "beta"]) == 0


def test_error_paths_exit_nonzero(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    assert main(["ingest", str(corpus / "missing.md"), "--index-dir", idx]) == 1
    assert "error:" in capsys.readouterr().err

    main(["ingest", str(corpus), "--index-dir", idx])
    capsys.readouterr()
    assert main(["search", "x", "--index-dir", idx, "--top-k", "0"]) == 1
    assert "top_k" in capsys.readouterr().err


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage: grk" in capsys.readouterr().out


def test_ingest_dense_writes_vectors_and_lance_store(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    assert (
        main(
            [
                "ingest",
                str(corpus),
                "--index-dir",
                idx,
                "--dense",
                "--embed-provider",
                "inmemory",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert out == (
        "ingested: 2 files seen, 2 indexed, 0 unchanged, 2 chunks written, "
        "2 vectors written, 0 vectors deleted\n"
    )
    assert (Path(idx) / "default.lance").is_dir()


def test_ingest_without_dense_output_format_unchanged(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    assert main(["ingest", str(corpus), "--index-dir", idx]) == 0
    out = capsys.readouterr().out
    assert out == "ingested: 2 files seen, 2 indexed, 0 unchanged, 2 chunks written\n"


def test_search_mode_dense_over_dense_ingested_collection(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx, "--dense", "--embed-provider", "inmemory"])
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--mode",
                "dense",
                "--embed-provider",
                "inmemory",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "no results" not in out
    assert "1. [" in out

    assert (
        main(
            [
                "search",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--mode",
                "dense",
                "--embed-provider",
                "inmemory",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["metadata"]["stage"] == "dense"


def test_search_mode_hybrid_over_dense_ingested_collection_reports_fusion_stage(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx, "--dense", "--embed-provider", "inmemory"])
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--mode",
                "hybrid",
                "--embed-provider",
                "inmemory",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["metadata"]["stage"] == "fusion"


def test_search_default_mode_stays_bm25_over_dense_ingested_collection(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Q1 is decided (ADR-0007): the default mode stays "bm25" even over a
    # collection that also carries a dense index. Wave E measured the delta
    # and hybrid won it on quality — the default did not move, because
    # hybrid cannot abstain and would require an embedding provider the
    # default install does not ship. If this test ever fails because the
    # default changed, that change needs an accepted ADR superseding
    # ADR-0007, not a larger delta and not a CLI-wiring tweak.
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx, "--dense", "--embed-provider", "inmemory"])
    capsys.readouterr()

    assert main(["search", "reciprocal rank fusion", "--index-dir", idx, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metadata"]["stage"] == "bm25"


def test_ingest_embed_flag_without_dense_fails_closed(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    assert main(["ingest", str(corpus), "--index-dir", idx, "--embed-model", "some-model"]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--dense" in err


def test_search_embed_flag_without_dense_mode_fails_closed(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx])
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--embed-model",
                "some-model",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--mode" in err


@pytest.mark.parametrize("bad_dimensions", ["0", "-1"])
def test_invalid_embed_dimensions_fails_cleanly_not_with_a_traceback(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], bad_dimensions: str
) -> None:
    """A bad ``--embed-dimensions`` must exit 1 with ``error:``, not raise.

    ``EmbeddingConfig.dimensions`` is ``Field(gt=0)``, and the CLI's only
    construction site passed argparse's already-int-converted value straight
    in. Pydantic's ``ValidationError`` is not a ``GroundkitError``, so
    ``main``'s handler never saw it and the command died on a raw traceback
    — every other rejected flag on the same command prints one ``error:``
    line. Asserted through ``main`` rather than the helper, since the escape
    was the exception crossing ``main``'s boundary.
    """
    idx = str(tmp_path / "idx")

    assert (
        main(
            [
                "ingest",
                str(corpus),
                "--index-dir",
                idx,
                "--dense",
                "--embed-provider",
                "inmemory",
                "--embed-dimensions",
                bad_dimensions,
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "dimensions" in err
    assert "Traceback" not in err


def test_invalid_embed_dimensions_on_search_and_eval_fail_cleanly_too(
    corpus: Path,
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The same guard covers every command sharing the ``--embed-*`` flags.

    All three route through one ``_resolve_embedding_config``, so this pins
    that the translation lives at that shared site rather than in whichever
    command happened to be tested first.
    """
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx])
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--mode",
                "dense",
                "--embed-provider",
                "inmemory",
                "--embed-dimensions",
                "0",
            ]
        )
        == 1
    )
    assert "error:" in capsys.readouterr().err

    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(tmp_path / "out.json"),
                "--dense",
                "--embed-provider",
                "inmemory",
                "--embed-dimensions",
                "0",
            ]
        )
        == 1
    )
    assert "error:" in capsys.readouterr().err


def test_search_dense_identity_mismatch_fails_closed(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = str(tmp_path / "idx")
    main(
        [
            "ingest",
            str(corpus),
            "--index-dir",
            idx,
            "--dense",
            "--embed-provider",
            "inmemory",
            "--embed-dimensions",
            "384",
        ]
    )
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--mode",
                "dense",
                "--embed-provider",
                "inmemory",
                "--embed-dimensions",
                "512",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "identity" in err


@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_search_dense_or_hybrid_over_never_dense_collection_fails_cleanly(
    mode: str, corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """ADR-0008 at the CLI: the operator gets an error, not plausible results.

    Previously this exited 0 — ``dense`` printed "no results" and ``hybrid``
    printed BM25's ranking labelled as fusion. Both are the trap the README
    documents; the CLI now refuses rather than relying on the operator having
    read it.
    """
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx])  # BM25-only: no --dense
    capsys.readouterr()

    assert (
        main(
            [
                "search",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--mode",
                mode,
                "--embed-provider",
                "inmemory",
            ]
        )
        == 1
    )
    captured = capsys.readouterr()
    assert "error:" in captured.err
    assert "no embedding-identity manifest" in captured.err
    # The remedy that actually works, not the one that silently no-ops.
    assert "grk ingest --dense" in captured.err
    assert "no results" not in captured.out


@pytest.fixture
def eval_corpus(tmp_path: Path) -> Path:
    """A tiny two-document golden corpus for ``grk eval``."""
    root = tmp_path / "corpus"
    root.mkdir()
    (root / "alpha.md").write_text(
        "The quokka expedition documented burrow temperatures across the reserve.",
        encoding="utf-8",
    )
    (root / "beta.md").write_text(
        "Citations resolve back to character offsets in the original source file.",
        encoding="utf-8",
    )
    return root


@pytest.fixture
def eval_judgments(tmp_path: Path) -> Path:
    """A minimal judgments JSONL matching ``eval_corpus``."""
    judgments_path = tmp_path / "judgments.jsonl"
    lines = [
        json.dumps(
            {
                "query_id": "citation-offsets",
                "query": "citations resolve character offsets",
                "category": "normal",
                "gold": [{"doc": "beta.md", "quote": "character offsets"}],
            }
        ),
        json.dumps(
            {
                "query_id": "quokka-burrow",
                "query": "quokka expedition burrow temperatures",
                "category": "normal",
                "gold": [{"doc": "alpha.md", "quote": "quokka expedition"}],
            }
        ),
    ]
    judgments_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return judgments_path


def test_eval_writes_artifact_and_returns_zero(
    eval_corpus: Path, eval_judgments: Path, tmp_path: Path
) -> None:
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.is_file()
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["stages"][0]["stage"] == "bm25"


def test_eval_json_prints_valid_eval_report(
    eval_corpus: Path, eval_judgments: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["run"]["judgment_count"] == 2
    assert payload["stages"][0]["is_baseline"] is True
    assert "aggregate" in payload["stages"][0]


def test_eval_top_k_below_ten_fails_cleanly(
    eval_corpus: Path, eval_judgments: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
                "--top-k",
                "9",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--top-k" in err


def test_eval_top_k_above_the_cap_fails_before_writing_a_report(
    eval_corpus: Path, eval_judgments: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An out-of-range cutoff is rejected up front, not after a full embed pass.

    Without the upper bound, ``Retriever.search`` rejects it instead — but
    only inside the stage loop, after a dense run has embedded the whole
    corpus. Against a hosted provider that is billable work for an
    invocation that could never have produced a report. Asserting the report
    file was never created pins "failed before doing the work", not merely
    "failed".
    """
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
                "--top-k",
                str(MAX_TOP_K + 1),
                "--dense",
                "--embed-provider",
                "inmemory",
                "--embed-dimensions",
                "32",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--top-k" in err
    assert not output.exists()
    assert not output.exists()


@pytest.mark.parametrize("top_k", [1, 5])
def test_eval_top_k_other_sub_ten_values_fail_cleanly(
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    top_k: int,
) -> None:
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
                "--top-k",
                str(top_k),
            ]
        )
        == 1
    )
    assert "error:" in capsys.readouterr().err


def test_eval_missing_judgments_file_exits_nonzero(
    eval_corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "results" / "latest.json"
    missing = tmp_path / "does-not-exist.jsonl"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(missing),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert not output.exists()


def test_eval_human_summary_reports_metrics_and_output_path(
    eval_corpus: Path, eval_judgments: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "recall@1=" in out
    assert "recall@5=" in out
    assert "recall@10=" in out
    assert "mrr=" in out
    assert "ndcg@10=" in out
    assert "no_answer:" in out
    assert "p50=" in out
    assert "p95=" in out
    assert str(output) in out


def _run_dense_eval(
    eval_corpus: Path, eval_judgments: Path, output: Path, *, extra: list[str] | None = None
) -> int:
    """Run ``grk eval --dense`` with the offline embedder against a temp corpus."""
    return main(
        [
            "eval",
            "--corpus-dir",
            str(eval_corpus),
            "--judgments",
            str(eval_judgments),
            "--output",
            str(output),
            "--dense",
            "--embed-provider",
            "inmemory",
            "--embed-dimensions",
            "32",
            *(extra or []),
        ]
    )


def test_eval_dense_writes_all_three_stages(
    eval_corpus: Path, eval_judgments: Path, tmp_path: Path
) -> None:
    output = tmp_path / "results" / "latest.json"
    assert _run_dense_eval(eval_corpus, eval_judgments, output) == 0

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert [stage["stage"] for stage in payload["stages"]] == ["bm25", "dense", "fusion"]
    assert payload["run"]["config"]["embedding"]["provider"] == "inmemory"
    assert payload["run"]["config"]["rrf_k"] is not None


def test_eval_dense_summary_prints_a_signed_delta_per_stage(
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "results" / "latest.json"
    assert _run_dense_eval(eval_corpus, eval_judgments, output) == 0

    out = capsys.readouterr().out
    assert "delta[dense vs bm25]:" in out
    assert "delta[fusion vs bm25]:" in out
    # Signs are always explicit, so a reader never has to infer direction.
    assert "recall_at_1=+" in out or "recall_at_1=-" in out


def test_eval_dense_summary_warns_that_inmemory_numbers_are_not_a_measurement(
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """SPEC.md §2: hash-derived vectors must never be presented as a quality number."""
    output = tmp_path / "results" / "latest.json"
    assert _run_dense_eval(eval_corpus, eval_judgments, output) == 0

    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "NOT a retrieval-quality measurement" in out
    assert "provider=inmemory" in out


def test_eval_baseline_only_prints_no_delta_and_no_embedding_line(
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A BM25-only run has nothing to diff and no semantic space to name."""
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
            ]
        )
        == 0
    )

    out = capsys.readouterr().out
    assert "delta[" not in out
    assert "embedding:" not in out


def test_eval_embed_flags_without_dense_fail_cleanly(
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A flag that would be silently ignored is an error, matching ingest/search."""
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
                "--embed-provider",
                "inmemory",
            ]
        )
        == 1
    )
    assert "require --dense" in capsys.readouterr().err


def test_eval_dense_verdict_matches_the_artifact_it_describes(
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """SPEC.md §6 at the CLI boundary: the printed verdict must reach the operator.

    The expected verdict is *derived from the artifact* rather than assumed.
    Asserting "REGRESSION" outright would bake in which way this embedder's
    hashes happen to fall — deterministic, but an arbitrary fact about the
    fixture rather than a property of the code. Reading the stage's own
    numbers back and requiring the printed line to agree with them tests the
    thing that actually matters: the summary cannot describe a loss as
    anything else.
    """
    output = tmp_path / "results" / "latest.json"
    assert _run_dense_eval(eval_corpus, eval_judgments, output) == 0

    out = capsys.readouterr().out
    payload = json.loads(output.read_text(encoding="utf-8"))
    stages = {stage["stage"]: stage["aggregate"] for stage in payload["stages"]}
    assert "dense" in stages, "the losing stage must stay in the artifact, not be dropped"

    metric_names = ("recall_at_1", "recall_at_5", "recall_at_10", "mrr", "ndcg_at_10")
    regressed = any(stages["dense"][name] < stages["bm25"][name] for name in metric_names)
    improved = any(stages["dense"][name] > stages["bm25"][name] for name in metric_names)

    if regressed and improved:
        assert "MIXED vs baseline" in out
    elif regressed:
        assert "REGRESSION vs baseline" in out
    elif improved:
        assert "improvement vs baseline" in out
    else:
        assert "no change vs baseline" in out


# --- --rerank / --rerank-model: argument validation, mirroring --embed-* ---


def test_eval_rerank_flag_defaults_to_false_and_parses_when_supplied() -> None:
    """The parser accepts --rerank and it defaults to False when absent."""
    assert _build_parser().parse_args(["eval"]).rerank is False
    assert _build_parser().parse_args(["eval", "--rerank"]).rerank is True


def test_eval_rerank_model_without_rerank_fails_closed(
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A --rerank-model without --rerank is an error, mirroring the --embed-* rule.

    Same fail-closed shape as ``test_eval_embed_flags_without_dense_fail_cleanly``:
    a flag that would configure a path the run never takes is a mistake to
    name, not one to silently ignore.
    """
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
                "--rerank-model",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--rerank" in err
    assert "requires --rerank" in err


def test_eval_rerank_model_without_rerank_fails_before_touching_corpus_or_judgments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Flag validation runs before any corpus read or judgments load.

    Both the corpus dir and the judgments path are nonexistent. If the CLI
    did any real work before validating ``--rerank-model``, this would fail
    with the missing-judgments ``EvalError`` instead — the same ordering
    ``test_eval_top_k_above_the_cap_fails_before_writing_a_report`` pins for
    ``--top-k``.
    """
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(tmp_path / "no-such-corpus"),
                "--judgments",
                str(tmp_path / "no-such-judgments.jsonl"),
                "--output",
                str(output),
                "--rerank-model",
                "cross-encoder/ms-marco-MiniLM-L-6-v2",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "requires --rerank" in err
    assert "judgments file not found" not in err
    assert not output.exists()


# --- --judge: argument validation. No end-to-end run through main() here —
# --judge (like --synthesis) needs a live chat provider, and build_chat only
# ever constructs "ollama" or "openai_compatible" (ScriptedChatProvider is
# deliberately unreachable through it), so an end-to-end run would need a
# real or reachable provider. The judge/synthesis LOGIC itself is exercised
# directly, bypassing the CLI, in tests/test_synthesis_eval.py and
# tests/test_runner.py's TestSynthesisPass.


def test_eval_judge_flag_defaults_to_false_and_parses_when_supplied() -> None:
    """The parser accepts --judge and it defaults to False when absent."""
    assert _build_parser().parse_args(["eval"]).judge is False
    assert _build_parser().parse_args(["eval", "--judge"]).judge is True


def test_eval_judge_without_synthesis_fails_closed(
    eval_corpus: Path,
    eval_judgments: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--judge without --synthesis is an error, mirroring the --rerank-model rule.

    SynthesisReport's docstring (evals/schema.py) states this exact
    requirement literally: a report with half a judge record would describe
    a run that could not have happened.
    """
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(eval_corpus),
                "--judgments",
                str(eval_judgments),
                "--output",
                str(output),
                "--judge",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--judge" in err
    assert "requires --synthesis" in err


def test_eval_judge_without_synthesis_fails_before_touching_corpus_or_judgments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Flag validation runs before any corpus read, judgments load, or chat build.

    Both the corpus dir and the judgments path are nonexistent, and no
    --chat-* flags are supplied (so build_chat would fall back to its
    Ollama default and could hang on a real connection attempt if this
    check did not run first).
    """
    output = tmp_path / "results" / "latest.json"
    assert (
        main(
            [
                "eval",
                "--corpus-dir",
                str(tmp_path / "no-such-corpus"),
                "--judgments",
                str(tmp_path / "no-such-judgments.jsonl"),
                "--output",
                str(output),
                "--judge",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "requires --synthesis" in err
    assert "judgments file not found" not in err
    assert not output.exists()


# --- Rerank provenance and attribution printing, driven by a hand-built
# EvalReport rather than a real CrossEncoderReranker. The 'rerank' extra
# (torch, multi-gigabyte) is deliberately absent from the dev group, so these
# tests build a valid report directly instead of running --rerank end to end.


def _metric_set() -> MetricSet:
    """A structurally valid MetricSet; the specific values are not asserted on."""
    return MetricSet(
        query_count=2,
        recall_at_1=0.5,
        recall_at_5=0.5,
        recall_at_10=0.5,
        mrr=0.5,
        ndcg_at_10=0.5,
    )


def _stage_result(stage: StageName, *, is_baseline: bool) -> StageResult:
    """A structurally valid, empty-queries StageResult for the given stage name."""
    return StageResult(
        stage=stage,
        is_baseline=is_baseline,
        aggregate=_metric_set(),
        by_category={},
        no_answer_query_count=0,
        no_answer_abstained_count=0,
        latency_p50_ms=1.0,
        latency_p95_ms=2.0,
        latency_p99_ms=3.0,
        queries=[],
    )


def _rerank_report(
    *,
    stage_names: list[StageName],
    top_k: int,
    rerank_input: StageName,
    rerank_candidates: int,
    rerank_model: str,
) -> EvalReport:
    """A hand-built, schema-valid EvalReport carrying a rerank stage.

    No retrieval, no index, no model — every field is either fixed or taken
    from the caller, which is what lets this exercise ``_print_eval_summary``
    and ``_print_rerank_provenance`` without the optional 'rerank' extra.
    """
    stages = [_stage_result(name, is_baseline=(i == 0)) for i, name in enumerate(stage_names)]
    config = RunConfig(
        chunk_size=512,
        chunk_overlap=64,
        top_k=top_k,
        bm25_k1=1.5,
        bm25_b=0.75,
        score_threshold=None,
        rerank_input=rerank_input,
        rerank_candidates=rerank_candidates,
        rerank_model=rerank_model,
    )
    run = RunMetadata(
        started_at="2026-08-15T00:00:00+00:00",
        groundkit_version="0.1.0.dev0",
        corpus_hash="deadbeef",
        judgments_hash="cafebabe",
        document_count=2,
        chunk_count=2,
        judgment_count=2,
        config=config,
    )
    return EvalReport(run=run, stages=stages)


def test_eval_rerank_provenance_line_reports_input_model_candidates(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _rerank_report(
        stage_names=["bm25", "rerank"],
        top_k=10,
        rerank_input="bm25",
        rerank_candidates=MAX_TOP_K,
        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    _print_eval_summary(report, tmp_path / "out.json")
    out = capsys.readouterr().out
    assert (
        "rerank: input=bm25 model=cross-encoder/ms-marco-MiniLM-L-6-v2 "
        f"candidates={MAX_TOP_K} truncated_to=10"
    ) in out
    assert "WARNING" not in out


def test_eval_rerank_provenance_warns_when_candidates_equal_top_k(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _rerank_report(
        stage_names=["bm25", "rerank"],
        top_k=10,
        rerank_input="bm25",
        rerank_candidates=10,
        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    _print_eval_summary(report, tmp_path / "out.json")
    out = capsys.readouterr().out
    assert "WARNING" in out
    assert "candidate depth equals top_k" in out


def test_eval_rerank_provenance_warning_absent_when_candidates_exceed_top_k(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = _rerank_report(
        stage_names=["bm25", "rerank"],
        top_k=10,
        rerank_input="bm25",
        rerank_candidates=MAX_TOP_K,
        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    _print_eval_summary(report, tmp_path / "out.json")
    assert "WARNING" not in capsys.readouterr().out


def test_eval_rerank_attribution_delta_not_duplicated_on_bm25_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """On a BM25-only run, the attribution would be byte-identical to the
    baseline delta already printed for 'rerank' — so it must not repeat."""
    report = _rerank_report(
        stage_names=["bm25", "rerank"],
        top_k=10,
        rerank_input="bm25",
        rerank_candidates=MAX_TOP_K,
        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    _print_eval_summary(report, tmp_path / "out.json")
    out = capsys.readouterr().out
    assert out.count("delta[rerank vs bm25]:") == 1


def test_eval_rerank_attribution_delta_printed_on_fusion_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """On a dense run, both the baseline delta and the reranker's own
    contribution against 'fusion' must be printed — two different facts."""
    report = _rerank_report(
        stage_names=["bm25", "dense", "fusion", "rerank"],
        top_k=10,
        rerank_input="fusion",
        rerank_candidates=MAX_TOP_K,
        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    _print_eval_summary(report, tmp_path / "out.json")
    out = capsys.readouterr().out
    assert "delta[rerank vs bm25]:" in out
    assert "delta[rerank vs fusion]:" in out


def test_answer_citation_labels_preserve_source_numbers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The printed citation list must reuse the answer's own [n] source numbers.

    An answer citing only source 3 must print a "[3]" entry — renumbering the
    deduplicated citation list from 1 would leave the answer's "[3]" marker
    unresolved and falsely associate "[1]" with the third retrieved result
    (PR #14 review finding, shown to fail against the renumbering printer).
    """
    from groundkit.answer import AnswerReport
    from groundkit.cli import _print_answer_report
    from groundkit.contracts import RetrievalResult

    results = tuple(
        RetrievalResult(
            content=f"source text {n}",
            score=1.0,
            document_id=f"doc-{n}",
            chunk_id=f"chunk-{n}",
            source=f"doc-{n}.txt",
            start_offset=0,
            end_offset=len(f"source text {n}"),
        )
        for n in (1, 2, 3)
    )
    report = AnswerReport(
        query="which source?",
        rewritten_query=None,
        answer="Only the third source answers this [3].",
        citations=(results[2].citation,),
        results=results,
        verdict=None,
    )
    _print_answer_report(report)
    out = capsys.readouterr().out
    assert "[3] doc-3.txt#0-13" in out
    assert "[1] doc-3.txt" not in out


def test_print_synthesis_summary_without_judge(capsys: pytest.CaptureFixture[str]) -> None:
    """No live chat provider needed: this drives the printer directly with a
    hand-built ``SynthesisReport``, the same way
    ``test_answer_citation_labels_preserve_source_numbers`` drives
    ``_print_answer_report`` directly rather than through ``main()``.
    """
    from groundkit.cli import _print_synthesis_summary
    from groundkit.evals.schema import SynthesisReport

    report = SynthesisReport(
        input_stage="bm25",
        synthesis_provider="ollama",
        synthesis_model="llama3",
        synthesis_prompt_hash="a" * 64,
        redacted=False,
        answered_count=2,
        abstained_count=1,
        rejected_count=0,
    )
    _print_synthesis_summary(report)
    out = capsys.readouterr().out
    assert "synthesis (bm25): answered=2 abstained=1 rejected=0" in out
    assert "provider=ollama model=llama3" in out
    assert "judge" not in out


def test_print_synthesis_summary_with_judge_labels_it_advisory(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from groundkit.cli import _print_synthesis_summary
    from groundkit.evals.schema import SynthesisReport

    report = SynthesisReport(
        input_stage="fusion",
        synthesis_provider="ollama",
        synthesis_model="llama3",
        synthesis_prompt_hash="a" * 64,
        redacted=True,
        answered_count=1,
        abstained_count=0,
        rejected_count=0,
        judge_provider="ollama",
        judge_model="llama3",
        judge_prompt_hash="b" * 64,
        judged_count=1,
        faithful_count=1,
        unfaithful_count=0,
        judge_error_count=0,
    )
    _print_synthesis_summary(report)
    out = capsys.readouterr().out
    assert "synthesis (fusion): answered=1 abstained=0 rejected=0" in out
    assert "judge (advisory, uncalibrated): judged=1 faithful=1 unfaithful=0 errors=0" in out


# --- URL ingestion: classification, dispatch, and snapshot_dir wiring -------
#
# ADR-0016 decision 4 / spec §10. Before this section, `cli.py`'s
# `_is_url_source`, its routing inside `_cmd_ingest`, and `_cmd_ingest_url`
# itself had zero test coverage — this is the command a user actually runs
# to ingest a URL, and the only place that wires `index_dir`/`collection`
# into `snapshots.snapshot_dir_for(...)` for the WRITE side, mirroring how
# `handle_fetch_chunk` (service/tools.py) independently computes the same
# directory for the READ side. If the two ever disagreed, every URL
# citation would resolve as unresolvable and nothing else in this suite
# would catch it — `tests/test_snapshot_integration.py` constructs the
# pieces directly and never goes through `cli.py`.
#
# No test below makes a real network call. `groundkit.cli.UrlLoader` (the
# name `cli.py` imports and calls) is monkeypatched to a fake that never
# touches httpx, following this file's existing style of driving `main()`
# end-to-end and asserting on its observable effects.


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("http://example.com/doc", True),
        ("https://example.com/doc", True),
        ("HTTPS://Example.com/Doc", True),  # scheme comparison is case-insensitive
        ("ftp://example.com/doc", False),  # a URL, but not one of the two schemes accepted
        ("file:///C:/Users/x/file.txt", False),
        ("www.example.com/doc", False),  # no scheme at all, despite looking URL-ish
        ("docs/notes.md", False),
        ("/home/user/file.txt", False),
        (r"C:\Users\tandf\file.txt", False),  # a Windows drive letter, not a one-letter scheme
        ("./relative/path.md", False),
    ],
)
def test_is_url_source_classifies_by_scheme_only(source: str, expected: bool) -> None:
    """Pins `_is_url_source`'s exact classification rule: membership in
    {"http", "https"}, nothing broader and nothing narrower. Would FAIL if
    the check were loosened to "has any scheme" (which would misroute
    `file://` and a Windows drive letter — `urlsplit(r"C:\\Users\\...")`
    parses the leading `C` as a one-letter scheme, per the function's own
    docstring) or narrowed to reject a valid but differently-cased scheme.
    """
    assert _is_url_source(source) is expected


class _RecordingUrlLoader:
    """Stand-in for `UrlLoader` that records its `snapshot_dir` and returns
    one canned Document, with no httpx and no network I/O. Used to prove
    `_cmd_ingest_url` actually constructs the real `UrlLoader` (via the name
    `groundkit.cli.UrlLoader`) with the containment root `_cmd_ingest`
    computed, rather than some other path.
    """

    last_snapshot_dir: ClassVar[Path | None] = None

    def __init__(self, snapshot_dir: Path, **_kwargs: object) -> None:
        self.snapshot_dir = snapshot_dir
        _RecordingUrlLoader.last_snapshot_dir = snapshot_dir

    @property
    def supported_extensions(self) -> list[str]:
        return []

    async def load(self, source: str) -> list[Document]:
        return [Document(source=source, content="fetched body", source_class="snapshot")]


class _ExplodingUrlLoader:
    """Stand-in for `UrlLoader` that fails the test the instant it is
    constructed — used to prove a code path never reaches `UrlLoader` at all
    (a plain path source, or a URL source whose `--base-dir` rejection must
    fire before any loader is built).
    """

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise AssertionError(
            "UrlLoader must not have been constructed on this path — "
            f"got args={args!r} kwargs={kwargs!r}"
        )


@pytest.mark.parametrize("collection", ["default", "custom-collection"])
def test_ingest_url_source_dispatches_with_matching_snapshot_dir(
    collection: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A URL `path` argument is routed to the URL ingestion path, and the
    `snapshot_dir` it is given is exactly what
    `snapshots.snapshot_dir_for(index_dir, collection)` produces for the
    SAME `--index-dir`/`--collection` the command was given — parametrized
    over both the default and an explicit collection so this cannot pass by
    `_cmd_ingest_url` merely hardcoding `"default"`.

    Would FAIL if `_is_url_source` stopped routing `https://...` to
    `_cmd_ingest_url` at all (`_RecordingUrlLoader.last_snapshot_dir` would
    stay `None` and the ingest report would never show "1 indexed"), or if
    `_cmd_ingest_url` computed `snapshot_dir` from the wrong collection, or
    stopped calling `snapshots.snapshot_dir_for` and hand-built the path
    some other way that happened to disagree with it.
    """
    monkeypatch.setattr("groundkit.cli.UrlLoader", _RecordingUrlLoader)

    idx = str(tmp_path / "idx")
    args = ["ingest", "https://example.com/doc", "--index-dir", idx]
    if collection != "default":
        args += ["--collection", collection]

    assert main(args) == 0
    out = capsys.readouterr().out
    assert "1 indexed" in out

    expected = snapshots.snapshot_dir_for(Path(idx), collection)
    assert _RecordingUrlLoader.last_snapshot_dir == expected


def test_ingest_path_source_never_constructs_url_loader(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The inverse of the dispatch test above: an ordinary filesystem path
    must never reach `UrlLoader`. `groundkit.cli.UrlLoader` is replaced with
    a stand-in that raises `AssertionError` the instant it is constructed,
    so this would FAIL if `_is_url_source` (or the branch reading it) ever
    misclassified a plain path as a URL and routed it to the URL path.
    """
    monkeypatch.setattr("groundkit.cli.UrlLoader", _ExplodingUrlLoader)

    idx = str(tmp_path / "idx")
    assert main(["ingest", str(corpus), "--index-dir", idx]) == 0
    assert "2 indexed" in capsys.readouterr().out


def test_ingest_url_source_rejects_base_dir_before_constructing_url_loader(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--base-dir` has no meaning for a URL source (there is no local file
    for it to bound — the fetched snapshot is contained under `--index-dir`
    instead) and the reviewer flagged this as unverified: check what the
    code actually does rather than assume. `groundkit.cli.UrlLoader` is
    replaced with a stand-in that raises if constructed, so this pins BOTH
    that the combination is rejected AND that the rejection happens before
    any loader (real or otherwise) is built — a rejection that fired only
    after already constructing `UrlLoader` would still raise
    `ConfigurationError` here, but `_ExplodingUrlLoader.__init__` would have
    fired first with its own `AssertionError`, which this test would also
    report as a failure, just for the wrong reason. Would FAIL if the
    `--base-dir`-for-a-URL check were removed, reordered to after
    `UrlLoader` construction, or its message stopped naming `--base-dir`.
    """
    monkeypatch.setattr("groundkit.cli.UrlLoader", _ExplodingUrlLoader)

    idx = str(tmp_path / "idx")
    assert (
        main(
            [
                "ingest",
                "https://example.com/doc",
                "--index-dir",
                idx,
                "--base-dir",
                str(tmp_path),
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "error:" in err
    assert "--base-dir" in err


# --- answer (GK-011) --------------------------------------------------------
#
# `build_chat` only ever constructs "ollama" or "openai_compatible"
# (`_add_chat_args`'s docstring), so the answer path has no offline provider
# double reachable through it the way `--embed-provider inmemory` gives the
# dense path one (mirrored by the eval `--judge`/`--synthesis` comment
# above: those are left untested through `main()` for the same reason).
# `_CliScriptedChat` stands in for the missing double, the same way
# `tests/test_answer.py`'s `_AnswerScriptedChat` stands in for the pipeline
# layer beneath it.


class _CliScriptedChat:
    """A minimal ``ChatProtocol`` double returning a fixed completion."""

    def __init__(self, completion: str) -> None:
        self._completion = completion

    @property
    def provider(self) -> str:
        return "cli-scripted"

    @property
    def model_name(self) -> str:
        return "cli-scripted-v1"

    async def complete(self, prompt: str, *, system: str | None = None) -> str:
        del prompt, system
        return self._completion


def test_answer_end_to_end_text_output(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A happy-path ``main(["answer", ...])`` run through the real store,
    retriever, and pipeline wiring -- only ``build_chat`` is substituted, the
    one collaborator with no offline double. Exercises the mode/embed-flag
    guard's pass-through, the store -> retriever -> chat wiring, and the
    text-output branch ``_print_answer_report`` drives, none of which
    ``tests/test_answer.py``'s pure-pipeline tests reach.
    """
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx])
    capsys.readouterr()

    def _scripted_build_chat(config: ChatConfig) -> ChatProtocol:
        del config
        return _CliScriptedChat("[1] Reciprocal rank fusion combines rankings.")

    monkeypatch.setattr("groundkit.cli.build_chat", _scripted_build_chat)

    assert main(["answer", "reciprocal rank fusion", "--index-dir", idx]) == 0
    out = capsys.readouterr().out
    assert "Reciprocal rank fusion combines rankings." in out
    assert "[1] " in out
    assert "notes.md" in out


def test_answer_json_output(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``--json`` branch renders the full ``AnswerReport``, not just the answer text."""
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx])
    capsys.readouterr()

    def _scripted_build_chat(config: ChatConfig) -> ChatProtocol:
        del config
        return _CliScriptedChat("[1] Reciprocal rank fusion combines rankings.")

    monkeypatch.setattr("groundkit.cli.build_chat", _scripted_build_chat)

    assert main(["answer", "reciprocal rank fusion", "--index-dir", idx, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["query"] == "reciprocal rank fusion"
    assert payload["answer"] == "[1] Reciprocal rank fusion combines rankings."
    assert len(payload["citations"]) == 1
    assert payload["verdict"] is None


def test_answer_bm25_mode_with_embed_flags_fails_closed_before_touching_store(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The same ``--mode bm25`` + ``--embed-*`` guard ``_cmd_search`` enforces
    (``test_search_embed_flag_without_dense_mode_fails_closed``), for
    ``answer``. ``--index-dir`` names a directory that has never been
    created, and the guard runs before ``SQLiteMetadataStore.open`` -- which
    itself creates the directory -- so its continued absence is the proof
    the guard fired first rather than after a wasted store open.
    """
    idx = tmp_path / "never-created"

    assert main(["answer", "a query", "--index-dir", str(idx), "--embed-provider", "inmemory"]) == 1
    err = capsys.readouterr().err
    assert "require --mode dense or --mode hybrid" in err
    assert not idx.exists()


def test_answer_closes_store_and_embedder_when_build_chat_raises(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``build_chat`` failure must not leave the store or embedder open.

    ``--mode dense`` puts a real embedder in play; ``--embed-provider
    inmemory`` needs no dense ingest first, because a collection with no
    embedding-identity manifest yet passes ``verify_manifest`` trivially
    (its own docstring), so the plain bm25 ingest above is enough to reach
    ``build_chat``. ``chat`` itself is never built here -- ``build_chat`` is
    what raises -- so the third resource the ``finally`` block names is
    proven by the absence of a second, masking exception: ``chat`` stays at
    its pre-``try`` ``None`` and ``_maybe_aclose(None)`` is a no-op, which
    only holds if that line runs at all rather than the whole ``finally``
    block being skipped.

    ``InMemoryEmbedder`` holds no resource to release (``_maybe_aclose``'s
    own docstring), so wrapping it below proves ``_maybe_aclose`` reaches
    and invokes ``aclose`` on whatever ``_open_read_runtime`` built -- the
    ordering claim this test is actually about -- not that any I/O was
    released. ``store``'s closed connection is the one real resource here,
    checked directly through its own post-close behaviour (``StorageError``
    from a query against a closed connection) rather than a recorded flag.

    The store is captured at ``groundkit.runtime``'s import of it, not
    ``groundkit.cli``'s: since GK-026 the read commands no longer open a
    store themselves, they hand the collection to
    :meth:`CollectionRuntime.open` and let ``aclose()`` close it. That
    relocation is precisely what this test still has to prove happens, so
    the patch follows the ownership rather than the command.
    """
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx])
    capsys.readouterr()

    captured_stores: list[SQLiteMetadataStore] = []

    class _CapturingMetadataStore:
        @staticmethod
        async def open(index_dir: Path, collection: str) -> SQLiteMetadataStore:
            store = await SQLiteMetadataStore.open(index_dir, collection)
            captured_stores.append(store)
            return store

    monkeypatch.setattr("groundkit.runtime.SQLiteMetadataStore", _CapturingMetadataStore)

    class _RecordingEmbedder:
        def __init__(self, real: EmbeddingProtocol) -> None:
            self._real = real
            self.closed = False

        @property
        def provider(self) -> str:
            return self._real.provider

        @property
        def model_name(self) -> str:
            return self._real.model_name

        @property
        def dimensions(self) -> int:
            return self._real.dimensions

        async def embed(self, texts: list[str]) -> list[list[float]]:
            return await self._real.embed(texts)

        async def aclose(self) -> None:
            self.closed = True

    built_embedders: list[_RecordingEmbedder] = []
    real_build_embedder = embeddings_module.build_embedder

    def _capturing_build_embedder(config: EmbeddingConfig) -> _RecordingEmbedder:
        wrapped = _RecordingEmbedder(real_build_embedder(config))
        built_embedders.append(wrapped)
        return wrapped

    monkeypatch.setattr("groundkit.cli.build_embedder", _capturing_build_embedder)

    def _exploding_build_chat(config: ChatConfig) -> ChatProtocol:
        del config
        raise ChatError("synthesis provider exploded")

    monkeypatch.setattr("groundkit.cli.build_chat", _exploding_build_chat)

    assert (
        main(
            [
                "answer",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--mode",
                "dense",
                "--embed-provider",
                "inmemory",
            ]
        )
        == 1
    )
    err = capsys.readouterr().err
    assert "synthesis provider exploded" in err

    assert len(captured_stores) == 1
    with pytest.raises(StorageError):
        asyncio.run(captured_stores[0].count_documents())

    assert len(built_embedders) == 1
    assert built_embedders[0].closed is True


# --- ADR-0013 decision 7 / GK-026 -------------------------------------------
#
# ADR-0013 (Accepted) recorded that the CLI's read lifecycle is absorbed into
# `CollectionRuntime` -- "three prospective new copies collapse into one" --
# and claimed the resulting benefit that "the default suite then exercises the
# runtime's open path on every CLI test". Neither was implemented: `cli.py`
# imported only `CollectionRegistry`, `_cmd_search` opened its own
# `Retriever`, and Phase 5's `_cmd_answer` added a fourth `Retriever.open`
# lifecycle the ADR never counted.
#
# These tests are that claim made checkable. Every observation below exists
# only on the runtime path, so none of them can be satisfied by a `cli.py`
# that opens a retriever directly -- the recorded acquires stay empty, and a
# refusing `acquire` is simply never consulted.


def _record_runtime_acquires(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record the collection db path behind every ``CollectionRuntime.acquire``.

    Patches the method on the class rather than rebinding a name inside
    ``groundkit.cli``, so it observes the real collaborator regardless of how
    the command under test reached it, and delegates to the real
    implementation so the command's own result is still produced by it.
    """
    acquired: list[Path] = []
    real_acquire = CollectionRuntime.acquire

    async def _recording_acquire(self: CollectionRuntime) -> AcquiredRetriever:
        acquired.append(self.db_path)
        return await real_acquire(self)

    monkeypatch.setattr(CollectionRuntime, "acquire", _recording_acquire)
    return acquired


def _refuse_runtime_acquire(monkeypatch: pytest.MonkeyPatch, message: str) -> None:
    """Make ``CollectionRuntime.acquire`` fail.

    A command that reads through it then cannot produce a result; a command
    that does not is unaffected, which is the whole discriminating power here.
    """

    async def _failing_acquire(self: CollectionRuntime) -> AcquiredRetriever:
        del self
        raise StorageError(message)

    monkeypatch.setattr(CollectionRuntime, "acquire", _failing_acquire)


def test_search_reads_through_the_collection_runtime(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``grk search`` acquires exactly one retriever, from the runtime."""
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx)]) == 0
    capsys.readouterr()

    acquired = _record_runtime_acquires(monkeypatch)

    assert main(["search", "reciprocal rank fusion", "--index-dir", str(idx)]) == 0
    out = capsys.readouterr().out

    # One acquire, against this collection's own store: the single lifecycle
    # decision 7 describes, not a second one opened alongside it.
    assert acquired == [idx / "default.sqlite3"]
    # And the results are still the real ones, so the runtime is the path the
    # answer came down rather than an extra call bolted beside the old one.
    assert "notes.md" in out


def test_search_cannot_answer_when_the_runtime_refuses_a_retriever(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A refusing ``acquire`` must abort the search, not be routed around.

    The sharper half of the pair above: recording a call proves the runtime
    was *consulted*, while this proves the printed results could only have
    come *through* it. A ``_cmd_search`` holding its own ``Retriever`` would
    print the ranking below regardless of what ``acquire`` does.
    """
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx)]) == 0
    capsys.readouterr()

    _refuse_runtime_acquire(monkeypatch, "collection is unreadable")

    assert main(["search", "reciprocal rank fusion", "--index-dir", str(idx)]) == 1
    captured = capsys.readouterr()
    assert "error: collection is unreadable" in captured.err
    assert "notes.md" not in captured.out


def test_answer_reads_through_the_collection_runtime(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``grk answer`` -- the fourth lifecycle ADR-0013 never counted -- too."""
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx)]) == 0
    capsys.readouterr()

    def _scripted_build_chat(config: ChatConfig) -> ChatProtocol:
        del config
        return _CliScriptedChat("[1] Reciprocal rank fusion combines rankings.")

    monkeypatch.setattr("groundkit.cli.build_chat", _scripted_build_chat)
    acquired = _record_runtime_acquires(monkeypatch)

    assert main(["answer", "reciprocal rank fusion", "--index-dir", str(idx)]) == 0
    out = capsys.readouterr().out

    assert acquired == [idx / "default.sqlite3"]
    # The citation resolved, so the pipeline was driven by the acquired
    # retriever's own search rather than by a second retriever's.
    assert "notes.md" in out


def test_answer_builds_no_chat_provider_when_the_runtime_refuses(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The read lifecycle is reached before any provider is built.

    Two properties in one observation. That ``answer`` fails at all proves
    its retriever comes from ``acquire``; that ``build_chat`` was never
    called proves the acquire happens first, so a collection this process
    cannot read costs no provider construction -- and, on a cloud provider,
    no billable call.
    """
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx)]) == 0
    capsys.readouterr()

    built: list[str] = []

    def _tracking_build_chat(config: ChatConfig) -> ChatProtocol:
        del config
        built.append("build_chat")
        return _CliScriptedChat("[1] never reached")

    monkeypatch.setattr("groundkit.cli.build_chat", _tracking_build_chat)
    _refuse_runtime_acquire(monkeypatch, "collection is unreadable")

    assert main(["answer", "reciprocal rank fusion", "--index-dir", str(idx)]) == 1
    assert "error: collection is unreadable" in capsys.readouterr().err
    assert built == []


def test_ingest_reports_a_pruned_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """GK-3 F-GK3-6: a prune deletes indexed content, and the report line
    never mentioned it. It appears only when nonzero, so the usual line
    (pinned by the tests above) is unchanged."""
    doc = tmp_path / "a.md"
    doc.write_text("# alpha\n\nsome text\n", encoding="utf-8")
    idx = str(tmp_path / "idx")
    assert main(["ingest", str(doc), "--index-dir", idx]) == 0
    capsys.readouterr()

    doc.write_text("   \n", encoding="utf-8")
    assert main(["ingest", str(doc), "--index-dir", idx]) == 0
    out = capsys.readouterr().out
    assert out == (
        "ingested: 1 files seen, 0 indexed, 0 unchanged, 0 chunks written, "
        "1 removed (source now empty or gone)\n"
    )


_EVAL_FLAG_REJECTIONS: list[tuple[list[str], type[GroundkitError], str]] = [
    (
        ["--top-k", "9"],
        EvalError,
        "--top-k must be at least 10 (recall@10 cannot be computed "
        "from fewer than 10 retrieved results), got 9",
    ),
    (
        ["--top-k", str(MAX_TOP_K + 1)],
        EvalError,
        f"--top-k must be at most {MAX_TOP_K} (the retrieval cap enforced by "
        f"Retriever.search), got {MAX_TOP_K + 1}",
    ),
    (
        ["--embed-model", "m"],
        ConfigurationError,
        "--embed-provider/--embed-model/--embed-dimensions/--embed-base-url require "
        "--dense; without --dense the eval runs the BM25 baseline stage only",
    ),
    (
        ["--rerank-model", "m"],
        ConfigurationError,
        "--rerank-model requires --rerank; without --rerank there is no rerank "
        "stage for it to configure",
    ),
    (
        ["--chat-model", "m"],
        ConfigurationError,
        "--chat-provider/--chat-model/--chat-base-url/--chat-api-key-env require "
        "--synthesis; without --synthesis the eval never touches a chat provider",
    ),
    (
        ["--judge"],
        ConfigurationError,
        "--judge requires --synthesis; without --synthesis there is no "
        "synthesized answer for the judge to evaluate",
    ),
]


@pytest.mark.parametrize(
    ("argv", "error_type", "message"),
    _EVAL_FLAG_REJECTIONS,
    ids=["top-k-low", "top-k-high", "embed", "rerank-model", "chat", "judge"],
)
def test_validate_eval_flags_rejects_with_exact_message(
    argv: list[str], error_type: type[GroundkitError], message: str
) -> None:
    args = _build_parser().parse_args(["eval", *argv])
    with pytest.raises(error_type) as excinfo:
        _validate_eval_flags(args)
    assert type(excinfo.value) is error_type
    assert str(excinfo.value) == message


def test_validate_eval_flags_checks_top_k_before_the_flag_pairings() -> None:
    args = _build_parser().parse_args(["eval", "--top-k", "9", "--judge", "--embed-model", "m"])
    with pytest.raises(EvalError):
        _validate_eval_flags(args)


def test_validate_eval_flags_accepts_consistent_flags() -> None:
    args = _build_parser().parse_args(
        ["eval", "--dense", "--embed-model", "m", "--synthesis", "--judge", "--chat-model", "c"]
    )
    _validate_eval_flags(args)


# ── Local PDF & HTML ingest via CompositeLoader ────────────────────────────


def test_ingest_single_pdf_html_and_htm_with_citation_verification(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib.metadata

    from groundkit.contracts import Citation
    from groundkit.retrieval.citations import resolve_citation
    from test_extraction import _minimal_pdf

    docs = tmp_path / "docs"
    docs.mkdir()
    pdf_file = docs / "report.pdf"
    pdf_file.write_bytes(_minimal_pdf("Quarterly revenue grew significantly"))
    html_file = docs / "guide.html"
    html_file.write_text(
        "<html><body><h1>Setup Guide</h1><p>Configure groundkit locally</p></body></html>",
        encoding="utf-8",
    )
    htm_file = docs / "faq.htm"
    htm_file.write_text(
        "<html><body><p>Deterministic extraction preserves offsets</p></body></html>",
        encoding="utf-8",
    )

    idx = str(tmp_path / "idx")
    for target in (pdf_file, html_file, htm_file):
        assert main(["ingest", str(target), "--index-dir", idx]) == 0
        assert "1 indexed" in capsys.readouterr().out

    expected_pdf_extractor = f"pypdf/{importlib.metadata.version('pypdf')}"
    expected_html_extractor = f"beautifulsoup4/{importlib.metadata.version('beautifulsoup4')}"

    for query, expected_name, expected_extractor in (
        ("Quarterly revenue", "report.pdf", expected_pdf_extractor),
        ("Configure groundkit", "guide.html", expected_html_extractor),
        ("Deterministic extraction", "faq.htm", expected_html_extractor),
    ):
        assert main(["search", query, "--index-dir", idx, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["total_results"] >= 1
        result = payload["results"][0]
        citation_data = result["citation"]
        assert citation_data["source"].endswith(expected_name)
        assert citation_data["source_class"] == "extracted"
        assert citation_data["extractor"] == expected_extractor

        citation = Citation(**citation_data)
        resolved = asyncio.run(resolve_citation(citation, allowed_base_dir=docs))
        assert resolved == result["content"]


def test_ingest_mixed_directory_indexes_all_formats_and_skips_on_reingest(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from groundkit.contracts import Citation
    from groundkit.retrieval.citations import resolve_citation
    from test_extraction import _minimal_pdf

    docs = tmp_path / "mixed"
    docs.mkdir()
    (docs / "readme.md").write_text("# Mixed Docs\n\nMarkdown content.", encoding="utf-8")
    (docs / "notes.txt").write_text("Plain text notes about indexing.", encoding="utf-8")
    (docs / "manual.pdf").write_bytes(_minimal_pdf("PDF manual section on retrieval"))
    (docs / "reference.html").write_text(
        "<html><body><h2>API Reference</h2><p>HTML reference details</p></body></html>",
        encoding="utf-8",
    )

    idx = str(tmp_path / "idx")
    assert main(["ingest", str(docs), "--index-dir", idx]) == 0
    out = capsys.readouterr().out
    assert "4 files seen" in out
    assert "4 indexed" in out

    # Re-ingest skips all four unchanged files via processing fingerprint.
    assert main(["ingest", str(docs), "--index-dir", idx]) == 0
    reingest_out = capsys.readouterr().out
    assert "4 unchanged" in reingest_out
    assert "0 indexed" in reingest_out

    # Citations for both extracted formats verify against disk.
    for query in ("PDF manual section", "HTML reference details"):
        assert main(["search", query, "--index-dir", idx, "--json"]) == 0
        payload = json.loads(capsys.readouterr().out)
        result = payload["results"][0]
        citation = Citation(**result["citation"])
        assert citation.source_class == "extracted"
        assert asyncio.run(resolve_citation(citation, allowed_base_dir=docs)) == result["content"]


@pytest.mark.parametrize(
    ("filename", "extra_cmd", "patch_target"),
    [
        ("report.pdf", "pip install groundkit[pdf]", "pdf_extractor"),
        ("guide.html", "pip install groundkit[html]", "html_extractor"),
        ("legacy.htm", "pip install groundkit[html]", "html_extractor"),
    ],
)
def test_ingest_single_pdf_or_html_without_extra_exits_nonzero_with_hint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    extra_cmd: str,
    patch_target: str,
) -> None:
    target = tmp_path / filename
    target.write_bytes(b"placeholder")
    idx = tmp_path / "idx"

    def _missing() -> object:
        raise ConfigurationError(f"Extraction requires optional extra: `{extra_cmd}`")

    monkeypatch.setattr(f"groundkit.ingestion.loaders.{patch_target}", _missing)
    monkeypatch.setattr(f"groundkit.cli.{patch_target}", _missing)

    assert main(["ingest", str(target), "--index-dir", str(idx)]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert extra_cmd in err
    assert not idx.exists()


def test_ingest_mixed_directory_without_extras_succeeds_for_text_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Markdown content", encoding="utf-8")
    (docs / "b.txt").write_text("Plain text content", encoding="utf-8")
    (docs / "c.pdf").write_bytes(b"%PDF-1.4")
    (docs / "d.html").write_text("<p>html</p>", encoding="utf-8")

    def _missing_pdf() -> object:
        raise ConfigurationError("pip install groundkit[pdf]")

    def _missing_html() -> object:
        raise ConfigurationError("pip install groundkit[html]")

    monkeypatch.setattr("groundkit.ingestion.loaders.pdf_extractor", _missing_pdf)
    monkeypatch.setattr("groundkit.ingestion.loaders.html_extractor", _missing_html)

    idx = str(tmp_path / "idx")
    with caplog.at_level(logging.WARNING, logger="groundkit.cli"):
        assert main(["ingest", str(docs), "--index-dir", idx]) == 0

    out = capsys.readouterr().out
    assert "2 files seen" in out
    assert "2 indexed" in out
    messages = [rec.message for rec in caplog.records]
    assert any("pip install groundkit[pdf]" in msg for msg in messages)
    assert any("pip install groundkit[html]" in msg for msg in messages)


def test_ingest_markdown_only_directory_without_extras_emits_no_warning(
    corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    def _missing_pdf() -> object:
        raise ConfigurationError("pip install groundkit[pdf]")

    def _missing_html() -> object:
        raise ConfigurationError("pip install groundkit[html]")

    monkeypatch.setattr("groundkit.ingestion.loaders.pdf_extractor", _missing_pdf)
    monkeypatch.setattr("groundkit.ingestion.loaders.html_extractor", _missing_html)

    idx = str(tmp_path / "idx")
    with caplog.at_level(logging.WARNING, logger="groundkit.cli"):
        assert main(["ingest", str(corpus), "--index-dir", idx]) == 0

    assert "2 indexed" in capsys.readouterr().out
    assert caplog.records == []


# --- grk search --rerank / grk answer --rerank ---


class _StubReranker:
    """Deterministic RerankerProtocol double that reverses candidate order."""

    def __init__(self, model_name: str = "stub/cross-encoder") -> None:
        self.model_name = model_name
        self.calls: list[tuple[str, list[str], int]] = []

    async def rerank(
        self,
        query: str,
        results: list[Any],
        *,
        top_k: int = 5,
    ) -> list[Any]:
        self.calls.append((query, [r.chunk_id for r in results], top_k))
        reversed_results = list(reversed(results))[:top_k]
        return [
            r.model_copy(update={"score": round(0.95 - idx * 0.05, 4)})
            for idx, r in enumerate(reversed_results)
        ]


class _UnnamedStubReranker:
    """Minimal RerankerProtocol double without a ``model_name`` attribute."""

    async def rerank(
        self,
        query: str,
        results: list[Any],
        *,
        top_k: int = 5,
    ) -> list[Any]:
        del query
        return list(reversed(results))[:top_k]


@pytest.mark.parametrize("command", ["search", "answer"])
def test_search_and_answer_rerank_flags_default_and_parse(command: str) -> None:
    parser = _build_parser()
    defaults = parser.parse_args([command, "hello"])
    assert defaults.rerank is False
    assert defaults.rerank_model is None

    parsed = parser.parse_args([command, "hello", "--rerank", "--rerank-model", "custom/model"])
    assert parsed.rerank is True
    assert parsed.rerank_model == "custom/model"


@pytest.mark.parametrize("command", ["search", "answer"])
def test_search_and_answer_rerank_model_without_rerank_fails_closed(
    command: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    idx = tmp_path / "never-opened"
    chat_built = False

    def _fail_if_called(config: ChatConfig) -> ChatProtocol:
        nonlocal chat_built
        del config
        chat_built = True
        raise AssertionError("build_chat must not be called on invalid flags")

    monkeypatch.setattr("groundkit.cli.build_chat", _fail_if_called)

    assert main([command, "query", "--index-dir", str(idx), "--rerank-model", "custom/m"]) == 1
    err = capsys.readouterr().err
    assert "--rerank-model requires --rerank" in err
    assert not idx.exists()
    assert not chat_built


@pytest.mark.parametrize("command", ["search", "answer"])
@pytest.mark.parametrize("bad_top_k", ["0", "-1", str(MAX_TOP_K + 1)])
def test_search_and_answer_rerank_invalid_top_k_fails_closed(
    command: str,
    bad_top_k: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    idx = tmp_path / "never-opened"
    chat_built = False

    def _fail_if_called(config: ChatConfig) -> ChatProtocol:
        nonlocal chat_built
        del config
        chat_built = True
        raise AssertionError("build_chat must not be called on invalid --top-k")

    monkeypatch.setattr("groundkit.cli.build_chat", _fail_if_called)

    assert main([command, "query", "--index-dir", str(idx), "--rerank", "--top-k", bad_top_k]) == 1
    err = capsys.readouterr().err
    assert f"--top-k must be between 1 and {MAX_TOP_K}" in err
    assert not idx.exists()
    assert not chat_built


def test_search_rerank_overfetches_max_top_k_reranks_and_stamps_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("alpha alpha alpha retrieval topic", encoding="utf-8")
    (docs / "b.md").write_text("alpha retrieval topic second doc", encoding="utf-8")
    (docs / "c.md").write_text("alpha third doc", encoding="utf-8")
    idx = str(tmp_path / "idx")
    assert main(["ingest", str(docs), "--index-dir", idx]) == 0
    capsys.readouterr()

    stub = _StubReranker("custom/cross-encoder")
    constructed_models: list[str] = []

    def _make_stub(model_name: str = "") -> _StubReranker:
        constructed_models.append(model_name)
        stub.model_name = model_name
        return stub

    monkeypatch.setattr("groundkit._cli_common.CrossEncoderReranker", _make_stub)

    from groundkit.retrieval.search import Retriever

    seen_top_ks: list[int | None] = []
    real_search = Retriever.search

    async def _spy_search(
        self: Retriever,
        query: str,
        top_k: int | None = None,
        *,
        mode: Any = "bm25",
        metadata_filter: Any = None,
    ) -> Any:
        seen_top_ks.append(top_k)
        return await real_search(
            self, query, top_k=top_k, mode=mode, metadata_filter=metadata_filter
        )

    monkeypatch.setattr(Retriever, "search", _spy_search)

    assert (
        main(
            [
                "search",
                "alpha",
                "--index-dir",
                idx,
                "--top-k",
                "1",
                "--rerank",
                "--rerank-model",
                "custom/cross-encoder",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert constructed_models == ["custom/cross-encoder"]
    assert seen_top_ks == [MAX_TOP_K]
    assert len(stub.calls) == 1
    rerank_query, candidate_ids, rerank_top_k = stub.calls[0]
    assert rerank_query == "alpha"
    assert len(candidate_ids) == 3
    assert rerank_top_k == 1

    assert payload["total_results"] == 1
    assert len(payload["results"]) == 1
    # Stub reversed the candidates, so the last upstream candidate is now first.
    assert payload["results"][0]["chunk_id"] == candidate_ids[-1]
    assert payload["metadata"]["reranked"] is True
    assert payload["metadata"]["rerank_model"] == "custom/cross-encoder"
    assert payload["metadata"]["rerank_input_depth"] == MAX_TOP_K


def test_search_rerank_hybrid_mode_uses_default_top_k_and_default_model(
    corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from groundkit.config import RetrievalConfig
    from groundkit.retrieval.rerank import DEFAULT_RERANK_MODEL

    idx = str(tmp_path / "idx")
    assert (
        main(
            [
                "ingest",
                str(corpus),
                "--index-dir",
                idx,
                "--dense",
                "--embed-provider",
                "inmemory",
                "--embed-dimensions",
                "16",
            ]
        )
        == 0
    )
    capsys.readouterr()

    stub = _StubReranker()

    def _make_stub(model_name: str = DEFAULT_RERANK_MODEL) -> _StubReranker:
        stub.model_name = model_name
        return stub

    monkeypatch.setattr("groundkit._cli_common.CrossEncoderReranker", _make_stub)

    assert (
        main(
            [
                "search",
                "reciprocal rank fusion",
                "--index-dir",
                idx,
                "--mode",
                "hybrid",
                "--embed-provider",
                "inmemory",
                "--embed-dimensions",
                "16",
                "--rerank",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert len(stub.calls) == 1
    assert stub.calls[0][2] == RetrievalConfig().top_k
    assert payload["metadata"]["reranked"] is True
    assert payload["metadata"]["rerank_model"] == DEFAULT_RERANK_MODEL
    assert payload["metadata"]["rerank_input_depth"] == MAX_TOP_K


def test_search_without_rerank_preserves_metadata(
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    idx = str(tmp_path / "idx")
    main(["ingest", str(corpus), "--index-dir", idx])
    capsys.readouterr()

    assert main(["search", "gardening", "--index-dir", idx, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "reranked" not in payload["metadata"]


def test_wrap_search_with_reranker_class_name_fallback_and_top_k_validation() -> None:
    from groundkit.cli import _wrap_search_with_reranker
    from groundkit.contracts import RetrievalResult, SearchResponse
    from groundkit.errors import RetrievalError

    r1 = RetrievalResult(
        chunk_id="c1",
        document_id="d1",
        content="first",
        score=0.8,
        source="a.md",
        start_offset=0,
        end_offset=5,
    )
    r2 = RetrievalResult(
        chunk_id="c2",
        document_id="d2",
        content="second",
        score=0.4,
        source="b.md",
        start_offset=0,
        end_offset=6,
    )

    async def _fake_search(
        query: str,
        top_k: int | None = None,
        *,
        mode: Any = "bm25",
        metadata_filter: Any = None,
    ) -> SearchResponse:
        del mode, metadata_filter
        assert top_k == MAX_TOP_K
        return SearchResponse(query=query, results=[r1, r2], total_results=2, metadata={})

    wrapped = _wrap_search_with_reranker(_fake_search, _UnnamedStubReranker())
    response = asyncio.run(wrapped("q", top_k=1))
    assert [r.chunk_id for r in response.results] == ["c2"]
    assert response.metadata["reranked"] is True
    assert response.metadata["rerank_model"] == "_UnnamedStubReranker"
    assert response.metadata["rerank_input_depth"] == MAX_TOP_K

    with pytest.raises(RetrievalError, match="top_k must be between"):
        asyncio.run(wrapped("q", top_k=0))


def test_answer_rerank_composes_with_rewrite_filter_and_judge(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "first.md").write_text("alpha alpha alpha first passage", encoding="utf-8")
    (docs / "second.md").write_text("alpha second passage", encoding="utf-8")
    (docs / "ignored.txt").write_text("alpha txt passage", encoding="utf-8")
    idx = str(tmp_path / "idx")
    assert main(["ingest", str(docs), "--index-dir", idx]) == 0
    capsys.readouterr()

    stub = _StubReranker("stub/answer-reranker")
    monkeypatch.setattr(
        "groundkit._cli_common.CrossEncoderReranker",
        lambda _model_name="": stub,
    )

    from groundkit.retrieval.search import Retriever

    search_calls: list[tuple[str, int | None, Any]] = []
    real_search = Retriever.search

    async def _spy_search(
        self: Retriever,
        query: str,
        top_k: int | None = None,
        *,
        mode: Any = "bm25",
        metadata_filter: Any = None,
    ) -> Any:
        search_calls.append((query, top_k, metadata_filter))
        return await real_search(
            self, query, top_k=top_k, mode=mode, metadata_filter=metadata_filter
        )

    monkeypatch.setattr(Retriever, "search", _spy_search)

    class _MultiStepChat:
        def __init__(self) -> None:
            self.prompts: list[str] = []
            self._responses = [
                "alpha",  # QueryRewriter
                "[1] The reranked passage answers the question.",  # Synthesizer
                (
                    '{"faithful": true, "unsupported_claims": [], '
                    '"reasoning": "Supported by passage."}'
                ),  # FaithfulnessJudge
            ]

        @property
        def provider(self) -> str:
            return "test-scripted"

        @property
        def model_name(self) -> str:
            return "multi-step-v1"

        async def complete(self, prompt: str, *, system: str | None = None) -> str:
            del system
            self.prompts.append(prompt)
            return self._responses.pop(0)

    chat_double = _MultiStepChat()
    monkeypatch.setattr("groundkit.cli.build_chat", lambda _config: chat_double)

    assert (
        main(
            [
                "answer",
                "original question",
                "--index-dir",
                idx,
                "--top-k",
                "1",
                "--rerank",
                "--rewrite",
                "--judge",
                "--filter",
                "file_extension=.md",
                "--json",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)

    assert search_calls == [("alpha", MAX_TOP_K, {"file_extension": ".md"})]
    assert len(stub.calls) == 1
    assert stub.calls[0][0] == "alpha"
    assert stub.calls[0][2] == 1
    assert len(stub.calls[0][1]) == 2  # ignored.txt filtered out

    assert payload["query"] == "original question"
    assert payload["rewritten_query"] == "alpha"
    assert len(payload["results"]) == 1
    # Stub reversed the two .md results, so second.md (ranked 2nd by BM25) won.
    assert payload["results"][0]["source"].endswith("second.md")
    assert len(payload["citations"]) == 1
    assert payload["citations"][0]["source"].endswith("second.md")
    assert payload["verdict"] is not None
    assert payload["verdict"]["faithful"] is True
    # Synthesizer and judge both saw the reranked passage, not first.md.
    assert "second passage" in chat_double.prompts[1]
    assert "first passage" not in chat_double.prompts[1]
    assert "second passage" in chat_double.prompts[2]
    assert "first passage" not in chat_double.prompts[2]


@pytest.mark.parametrize("command", ["search", "answer"])
def test_search_and_answer_rerank_missing_extra_fails_closed(
    command: str,
    corpus: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from groundkit.errors import RerankerNotConfiguredError

    idx = str(tmp_path / "idx")
    assert main(["ingest", str(corpus), "--index-dir", idx]) == 0
    capsys.readouterr()

    def _missing_extra() -> Any:
        raise RerankerNotConfiguredError(
            "CrossEncoderReranker requires the optional 'rerank' extra: "
            "install with `pip install groundkit[rerank]`."
        )

    monkeypatch.setattr("groundkit.retrieval.rerank._import_cross_encoder", _missing_extra)
    if command == "answer":
        monkeypatch.setattr(
            "groundkit.cli.build_chat",
            lambda _config: _CliScriptedChat("[1] Should never run."),
        )

    assert main([command, "reciprocal rank fusion", "--index-dir", idx, "--rerank"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err
    assert "groundkit[rerank]" in captured.err


# -- grk collections & grk status -------------------------------------------


def test_collections_missing_index_dir_returns_empty_and_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "missing-idx"
    assert main(["collections", "--index-dir", str(idx)]) == 0
    assert capsys.readouterr().out.strip() == "no collections"
    assert not idx.exists()

    assert main(["collections", "--index-dir", str(idx), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"collections": []}
    assert not idx.exists()


def test_collections_empty_index_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    idx = tmp_path / "empty-idx"
    idx.mkdir()

    assert main(["collections", "--index-dir", str(idx)]) == 0
    assert capsys.readouterr().out.strip() == "no collections"
    assert _tree(idx) == []

    assert main(["collections", "--index-dir", str(idx), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"collections": []}
    assert _tree(idx) == []


def test_collections_multi_collection_sorted_and_write_free(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx), "--collection", "zeta"]) == 0
    assert main(["ingest", str(corpus), "--index-dir", str(idx), "--collection", "alpha"]) == 0
    capsys.readouterr()
    before = _tree(idx)

    assert main(["collections", "--index-dir", str(idx)]) == 0
    assert capsys.readouterr().out.splitlines() == ["alpha", "zeta"]
    assert _tree(idx) == before

    assert main(["collections", "--index-dir", str(idx), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"collections": ["alpha", "zeta"]}
    assert _tree(idx) == before


def test_collections_skips_escaping_symlink_and_foreign_sqlite(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx), "--collection", "real"]) == 0
    capsys.readouterr()

    # Foreign SQLite database inside index_dir.
    foreign = idx / "foreign.sqlite3"
    conn = sqlite3.connect(str(foreign))
    try:
        conn.execute("CREATE TABLE journal (id INTEGER PRIMARY KEY, body TEXT)")
        conn.commit()
    finally:
        conn.close()

    # Symlink pointing to a valid groundkit store outside index_dir.
    outside_idx = tmp_path / "outside"
    assert (
        main(["ingest", str(corpus), "--index-dir", str(outside_idx), "--collection", "escaped"])
        == 0
    )
    capsys.readouterr()
    (idx / "escaped.sqlite3").symlink_to(outside_idx / "escaped.sqlite3")

    before = _tree(idx)
    assert main(["collections", "--index-dir", str(idx), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"collections": ["real"]}
    assert _tree(idx) == before


def test_status_bm25_text_and_json_without_and_with_documents(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx)]) == 0
    capsys.readouterr()

    # Text output without --documents
    assert main(["status", "--index-dir", str(idx)]) == 0
    out = capsys.readouterr().out
    assert "collection: default" in out
    assert "documents: 2" in out
    assert "chunks: 2" in out
    assert "embedding: none (bm25 only)" in out
    assert f"schema_version: {SCHEMA_VERSION}" in out
    assert "indexed documents:" not in out

    # JSON output without --documents
    assert main(["status", "--index-dir", str(idx), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["collection"] == "default"
    assert payload["document_count"] == 2
    assert payload["chunk_count"] == 2
    assert payload["embedding"] is None
    assert isinstance(payload["generation"], int)
    assert payload["schema_version"] == SCHEMA_VERSION
    assert "documents" not in payload

    # Text output with --documents
    assert main(["status", "--index-dir", str(idx), "--documents"]) == 0
    out_docs = capsys.readouterr().out
    assert "indexed documents:" in out_docs
    assert "notes.md" in out_docs
    assert "other.txt" in out_docs

    # JSON output with --documents
    assert main(["status", "--index-dir", str(idx), "--documents", "--json"]) == 0
    payload_docs = json.loads(capsys.readouterr().out)
    assert len(payload_docs["documents"]) == 2
    sources = [doc["source"] for doc in payload_docs["documents"]]
    assert sources[0].endswith("notes.md")
    assert sources[1].endswith("other.txt")
    assert all(doc["document_id"] for doc in payload_docs["documents"])


def test_status_dense_collection_reports_embedding_manifest(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "idx"
    assert (
        main(
            [
                "ingest",
                str(corpus),
                "--index-dir",
                str(idx),
                "--collection",
                "densecol",
                "--dense",
                "--embed-provider",
                "inmemory",
                "--embed-dimensions",
                "16",
            ]
        )
        == 0
    )
    capsys.readouterr()

    assert main(["status", "--index-dir", str(idx), "--collection", "densecol"]) == 0
    out = capsys.readouterr().out
    assert "collection: densecol" in out
    assert "embedding: provider=inmemory" in out
    assert "dimensions=16" in out

    assert main(["status", "--index-dir", str(idx), "--collection", "densecol", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["collection"] == "densecol"
    assert payload["document_count"] == 2
    assert payload["embedding"] is not None
    assert payload["embedding"]["provider"] == "inmemory"
    assert payload["embedding"]["dimensions"] == 16
    assert payload["embedding"]["created_at"]


def test_status_empty_collection_with_documents(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    idx = tmp_path / "idx"
    asyncio.run(_create_empty_collection(idx, "empty"))

    assert main(["status", "--index-dir", str(idx), "--collection", "empty", "--documents"]) == 0
    out = capsys.readouterr().out
    assert "documents: 0" in out
    assert "chunks: 0" in out
    assert "indexed documents: none" in out

    assert (
        main(["status", "--index-dir", str(idx), "--collection", "empty", "--documents", "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["document_count"] == 0
    assert payload["chunk_count"] == 0
    assert payload["documents"] == []


def test_status_missing_collection_and_case_alias_fail_closed(
    corpus: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing index dir creates nothing.
    missing_idx = tmp_path / "absent"
    assert main(["status", "--index-dir", str(missing_idx), "--collection", "nope"]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "'nope'" in err
    assert not missing_idx.exists()

    # Missing collection in existing index dir leaves filesystem untouched.
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx), "--collection", "Alpha"]) == 0
    capsys.readouterr()
    before = _tree(idx)

    assert main(["status", "--index-dir", str(idx), "--collection", "other"]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "'other'" in err
    assert _tree(idx) == before

    # Case-only alias fails closed with ConfigurationError and leaves filesystem untouched.
    assert main(["status", "--index-dir", str(idx), "--collection", "alpha"]) == 1
    err = capsys.readouterr().err
    assert "error:" in err
    assert "letter case" in err
    assert _tree(idx) == before


def test_ingest_help_documents_chunking_flags(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        _build_parser().parse_args(["ingest", "--help"])
    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    assert "--chunk-size" in help_text
    assert "--chunk-overlap" in help_text
    assert "--chunk-strategy" in help_text
    for choice in ("recursive", "markdown", "auto"):
        assert choice in help_text


@pytest.mark.parametrize(
    "bad_flags",
    [
        ["--chunk-size", "0"],
        ["--chunk-overlap", "-1"],
        ["--chunk-size", "100", "--chunk-overlap", "100"],
        ["--chunk-size", "32"],
    ],
)
def test_ingest_invalid_chunking_flags_fail_closed(
    bad_flags: list[str],
    corpus: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    idx = tmp_path / "idx"
    assert main(["ingest", str(corpus), "--index-dir", str(idx), *bad_flags]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error:")
    assert len(err.strip().splitlines()) == 1
    assert not idx.exists()


def test_ingest_markdown_and_auto_strategies_and_reindexing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text(
        "# Guide\n\nOverview text.\n\n## Install\n\nInstall groundkit.\n",
        encoding="utf-8",
    )
    (docs / "plain.txt").write_text("# Plain Title\n\nPlain text body.\n", encoding="utf-8")
    idx = tmp_path / "idx"

    # 1. Default ingest (recursive, 512/64)
    assert main(["ingest", str(docs), "--index-dir", str(idx)]) == 0
    assert "2 indexed" in capsys.readouterr().out

    # 2. Re-ingest with default flags skips unchanged documents
    assert main(["ingest", str(docs), "--index-dir", str(idx)]) == 0
    out = capsys.readouterr().out
    assert "2 unchanged" in out
    assert "0 indexed" in out

    # 3. Changing --chunk-size triggers re-indexing via _processing_fingerprint
    assert main(["ingest", str(docs), "--index-dir", str(idx), "--chunk-size", "256"]) == 0
    out = capsys.readouterr().out
    assert "2 indexed" in out
    assert "0 unchanged" in out

    # 4. Changing --chunk-overlap triggers re-indexing
    assert (
        main(
            [
                "ingest",
                str(docs),
                "--index-dir",
                str(idx),
                "--chunk-size",
                "256",
                "--chunk-overlap",
                "32",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "2 indexed" in out

    # 5. Switching to --chunk-strategy auto routes .md to Markdown and .txt to Recursive
    assert (
        main(
            [
                "ingest",
                str(docs),
                "--index-dir",
                str(idx),
                "--chunk-strategy",
                "auto",
                "--chunk-size",
                "256",
                "--chunk-overlap",
                "32",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "2 indexed" in out

    async def _load_chunks() -> dict[str, list[dict[str, Any]]]:
        store = await SQLiteMetadataStore.open(idx, "default")
        try:
            by_name: dict[str, list[dict[str, Any]]] = {}
            for chunk in await store.get_chunks():
                name = Path(chunk.metadata["source"]).name
                by_name.setdefault(name, []).append(chunk.metadata)
            return by_name
        finally:
            await store.close()

    by_name = asyncio.run(_load_chunks())
    assert any(m.get("heading_path") == "Guide > Install" for m in by_name["guide.md"])
    assert all("heading_path" not in m for m in by_name["plain.txt"])

    # 6. Switching to --chunk-strategy markdown triggers re-indexing and splits .txt by headings
    assert (
        main(
            [
                "ingest",
                str(docs),
                "--index-dir",
                str(idx),
                "--chunk-strategy",
                "markdown",
                "--chunk-size",
                "256",
                "--chunk-overlap",
                "32",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "2 indexed" in out

    by_name_md = asyncio.run(_load_chunks())
    assert any(m.get("heading_path") == "Plain Title" for m in by_name_md["plain.txt"])

    # 7. Citation resolution succeeds on Markdown-chunked search results
    from groundkit.contracts import Citation
    from groundkit.retrieval.citations import resolve_citation

    assert main(["search", "Install groundkit", "--index-dir", str(idx), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_results"] >= 1
    first = payload["results"][0]
    citation = Citation.model_validate(first["citation"])
    resolved = asyncio.run(resolve_citation(citation, docs))
    assert resolved == first["content"]


def test_ingest_url_forwards_chunking_flags_to_indexer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from groundkit.indexer import IndexReport
    from groundkit.ingestion.chunking import MarkdownChunker

    captured: dict[str, Any] = {}

    class _CapturingIndexer:
        def __init__(self, store: Any, loader: Any, **kwargs: Any) -> None:
            captured["chunker"] = kwargs.get("chunker")
            captured["chunking_config"] = kwargs.get("chunking_config")

        async def index_source(self, source: str) -> IndexReport:
            captured["source"] = source
            return IndexReport(
                files_seen=1, documents_indexed=1, documents_skipped=0, chunks_written=1
            )

    monkeypatch.setattr("groundkit.cli.Indexer", _CapturingIndexer)

    idx = tmp_path / "idx"
    assert (
        main(
            [
                "ingest",
                "https://example.com/guide.md",
                "--index-dir",
                str(idx),
                "--chunk-strategy",
                "markdown",
                "--chunk-size",
                "1024",
                "--chunk-overlap",
                "128",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert isinstance(captured["chunker"], MarkdownChunker)
    assert captured["chunking_config"].chunk_size == 1024
    assert captured["chunking_config"].chunk_overlap == 128
    assert captured["source"] == "https://example.com/guide.md"
