"""Tests for CLI --meta flags, Markdown frontmatter parsing, loader callbacks,
and metadata-aware incremental indexing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from groundkit.cli import main
from groundkit.contracts import Citation, Document
from groundkit.errors import ConfigurationError, IngestionError
from groundkit.index.metadata import SQLiteMetadataStore
from groundkit.indexer import Indexer, _processing_fingerprint
from groundkit.ingestion import (
    FileLoader,
    HtmlLoader,
    PdfLoader,
    RecursiveChunker,
    default_local_loader,
)
from groundkit.ingestion.frontmatter import parse_frontmatter
from groundkit.ingestion.url_loader import UrlLoader
from groundkit.retrieval.citations import resolve_citation
from groundkit.service.schemas import (
    MAX_METADATA_FILTER_KEY_LEN,
    MAX_METADATA_FILTER_KEYS,
    MAX_METADATA_FILTER_VALUE_LEN,
)
from groundkit.utils import url_safety
from groundkit.utils.metadata import validate_custom_metadata
from test_extraction import _minimal_pdf


def _load(loader: Any, source: str) -> list[Document]:
    result: list[Document] = asyncio.run(loader.load(source))
    return result


class TestValidateCustomMetadata:
    def test_accepts_flat_scalars_and_returns_copy(self) -> None:
        raw: dict[str, Any] = {
            "team": "platform",
            "version": 2,
            "score": 1.5,
            "published": True,
            "a.b_c-1": "ok",
        }
        validated = validate_custom_metadata(raw)
        assert validated == raw
        raw["team"] = "mutated"
        assert validated["team"] == "platform"

    @pytest.mark.parametrize(
        ("bad_input", "match"),
        [
            (["not", "a", "mapping"], "must be a mapping"),
            ({123: "val"}, "keys must be strings"),
            ({"source": "fake"}, "reserved key 'source'"),
            ({"": "val"}, "key length"),
            ({"a" * (MAX_METADATA_FILTER_KEY_LEN + 1): "val"}, "key length"),
            ({"bad key": "val"}, "disallowed characters"),
            ({"bad/key": "val"}, "disallowed characters"),
            ({"nested": {"a": 1}}, "must be a flat scalar"),
            ({"tags": ["a", "b"]}, "must be a flat scalar"),
            ({"empty": None}, "must be a flat scalar"),
            ({"long": "x" * (MAX_METADATA_FILTER_VALUE_LEN + 1)}, "exceeds maximum length"),
            ({"nan": float("nan")}, "must be finite"),
            ({"inf": float("inf")}, "must be finite"),
            ({"ninf": float("-inf")}, "must be finite"),
        ],
    )
    def test_rejects_invalid_metadata_fail_closed(self, bad_input: Any, match: str) -> None:
        with pytest.raises(ValueError, match=match):
            validate_custom_metadata(bad_input)


class TestParseFrontmatter:
    def test_no_leading_delimiter_returns_empty_dict(self) -> None:
        content = "# Heading\n\n---\nkey: value\n---\n"
        assert parse_frontmatter(content) == {}

    def test_empty_frontmatter_block_returns_empty_dict(self) -> None:
        assert parse_frontmatter("---\n---\n# Body\n") == {}

    def test_parses_flat_scalars_comments_quotes_and_crlf(self) -> None:
        content = (
            "---\r\n"
            "# leading comment\r\n"
            "category: runbook\r\n"
            "version: 2 # inline comment\r\n"
            "ratio: 0.75\r\n"
            "published: true\r\n"
            "archived: False\r\n"
            'title: "C# Guide: \\"v2\\"" # trailing comment\r\n'
            "subtitle: 'It''s #1' # comment\r\n"
            "url: https://example.com/docs:v1#anchor\r\n"
            "zip_code: 02138\r\n"
            "\r\n"
            "...\r\n"
            "# Body\r\n"
        )
        parsed = parse_frontmatter(content, source="guide.md")
        assert parsed == {
            "category": "runbook",
            "version": 2,
            "ratio": 0.75,
            "published": True,
            "archived": False,
            "title": 'C# Guide: "v2"',
            "subtitle": "It's #1",
            "url": "https://example.com/docs:v1#anchor",
            "zip_code": "02138",
        }

    @pytest.mark.parametrize(
        ("content", "match"),
        [
            ("---\ncategory: runbook\n# no closing", "missing closing"),
            ("---\nparent:\n  child: val\n---\n", "missing scalar value"),
            ("---\n  indented: val\n---\n", "indented lines are not supported"),
            ("---\n- item\n---\n", "arrays are not supported"),
            ("---\ntags: [a, b]\n---\n", "nested objects and arrays"),
            ("---\nobj: {a: 1}\n---\n", "nested objects and arrays"),
            ("---\ndesc: |\n  hello\n---\n", "multiline block scalars"),
            ("---\ndesc: >-\n  hello\n---\n", "multiline block scalars"),
            ("---\nnot a key value line\n---\n", "expected 'key: value'"),
            ("---\nempty:   # only comment\n---\n", "missing scalar value"),
            ("---\nempty: null\n---\n", "null value is not supported"),
            ("---\nempty: ~\n---\n", "null value is not supported"),
            ("---\nscore: .inf\n---\n", "non-finite float"),
            ("---\nscore: .nan\n---\n", "non-finite float"),
            ("---\nscore: 1e999\n---\n", "must be finite"),
            ("---\nteam: a\nteam: b\n---\n", "duplicate key 'team'"),
            ("---\nsource: fake\n---\n", "reserved key 'source'"),
            ("---\nbad key: val\n---\n", "disallowed characters"),
            ('---\ntitle: "unterminated\n---\n', "unterminated double-quoted"),
            ('---\ntitle: "ok" trailing\n---\n', "unexpected trailing characters"),
            ('---\ntitle: "\\x"\n---\n', "invalid double-quoted string"),
            ("---\ntitle: 'unterminated\n---\n", "unterminated single-quoted"),
            ("---\ntitle: 'ok' trailing\n---\n", "unexpected trailing characters"),
        ],
    )
    def test_malformed_frontmatter_fails_closed(self, content: str, match: str) -> None:
        with pytest.raises(IngestionError, match=match):
            parse_frontmatter(content, source="bad.md")


class TestLocalLoaderMetadataAndCallbacks:
    def test_file_loader_merge_precedence_and_preserves_bytes(self, tmp_path: Path) -> None:
        md = tmp_path / "runbook.md"
        raw_content = (
            "---\n"
            "category: runbook\n"
            "owner: from-frontmatter\n"
            "env: from-frontmatter\n"
            "file_name: from-frontmatter.md\n"
            "---\n\n"
            "# Outage Playbook\n"
            "Check circuit breakers first.\n"
        )
        md.write_text(raw_content, encoding="utf-8")

        extra = {"env": "prod", "region": "us-west"}
        loader = FileLoader(
            allowed_base_dir=tmp_path,
            extract_frontmatter=True,
            extra_metadata=extra,
            file_metadata=lambda p: {
                "owner": f"dir:{p.parent.name}",
                "env": "from-callback",
                "stem": p.stem,
            },
        )
        # Mutating caller dict after construction must not affect loader state.
        extra["env"] = "mutated"

        docs = _load(loader, str(md))
        assert len(docs) == 1
        doc = docs[0]
        # Exact file bytes preserved for citation verification.
        assert doc.content == raw_content
        assert doc.metadata == {
            "file_name": "from-frontmatter.md",  # frontmatter overrides default
            "file_extension": ".md",  # default preserved
            "category": "runbook",  # from frontmatter
            "owner": f"dir:{tmp_path.name}",  # callback overrides frontmatter
            "stem": "runbook",  # from callback
            "env": "prod",  # extra_metadata overrides callback & frontmatter
            "region": "us-west",  # from extra_metadata
        }

    def test_extract_frontmatter_only_applies_to_markdown_extensions(self, tmp_path: Path) -> None:
        txt = tmp_path / "notes.txt"
        txt.write_text("---\nnot: frontmatter\n---\nBody text.\n", encoding="utf-8")
        md = tmp_path / "doc.markdown"
        md.write_text("---\ncategory: guide\n---\nBody text.\n", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path, extract_frontmatter=True)
        txt_docs = _load(loader, str(txt))
        md_docs = _load(loader, str(md))

        assert "not" not in txt_docs[0].metadata
        assert md_docs[0].metadata["category"] == "guide"

    def test_invalid_loader_config_raises_configuration_error(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="reserved key 'source'"):
            FileLoader(allowed_base_dir=tmp_path, extra_metadata={"source": "fake"})

        with pytest.raises(ConfigurationError, match="disallowed characters"):
            default_local_loader(allowed_base_dir=tmp_path, extra_metadata={"bad key": "val"})

        with pytest.raises(ConfigurationError, match="file_metadata must be callable"):
            FileLoader(allowed_base_dir=tmp_path, file_metadata="not-callable")  # type: ignore[arg-type]

    def test_invalid_file_metadata_callback_output_raises_ingestion_error(
        self, tmp_path: Path
    ) -> None:
        md = tmp_path / "doc.md"
        md.write_text("Hello world.", encoding="utf-8")

        loader_bad_key = FileLoader(
            allowed_base_dir=tmp_path,
            file_metadata=lambda _p: {"source": "override"},
        )
        with pytest.raises(IngestionError, match="reserved key 'source'"):
            _load(loader_bad_key, str(md))

        loader_bad_type = FileLoader(
            allowed_base_dir=tmp_path,
            file_metadata=lambda _p: "not-a-mapping",  # type: ignore[arg-type, return-value]
        )
        with pytest.raises(IngestionError, match="must be a mapping"):
            _load(loader_bad_type, str(md))

        def _boom(_p: Path) -> dict[str, str]:
            raise RuntimeError("callback exploded")

        loader_boom = FileLoader(allowed_base_dir=tmp_path, file_metadata=_boom)
        with pytest.raises(IngestionError, match="callback exploded"):
            _load(loader_boom, str(md))

    def test_pdf_html_and_default_local_loader_metadata(self, tmp_path: Path) -> None:
        pdf_file = tmp_path / "spec.pdf"
        pdf_file.write_bytes(_minimal_pdf("PDF technical specification text"))
        html_file = tmp_path / "page.html"
        html_file.write_text("<html><body><p>HTML body text.</p></body></html>", encoding="utf-8")
        md_file = tmp_path / "guide.md"
        md_file.write_text("---\nversion: 3\n---\n# Guide\n", encoding="utf-8")

        pdf_loader = PdfLoader(
            allowed_base_dir=tmp_path,
            extra_metadata={"team": "docs"},
            file_metadata=lambda p: {"kind": p.suffix.lstrip(".")},
        )
        pdf_docs = _load(pdf_loader, str(pdf_file))
        assert pdf_docs[0].metadata["team"] == "docs"
        assert pdf_docs[0].metadata["kind"] == "pdf"

        html_loader = HtmlLoader(
            allowed_base_dir=tmp_path,
            extra_metadata={"team": "web"},
            file_metadata=lambda p: {"kind": p.suffix.lstrip(".")},
        )
        html_docs = _load(html_loader, str(html_file))
        assert html_docs[0].metadata["team"] == "web"
        assert html_docs[0].metadata["kind"] == "html"

        composite = default_local_loader(
            allowed_base_dir=tmp_path,
            extract_frontmatter=True,
            extra_metadata={"env": "prod"},
            file_metadata=lambda p: {"stem": p.stem},
        )
        assert _load(composite, str(pdf_file))[0].metadata["env"] == "prod"
        assert _load(composite, str(html_file))[0].metadata["stem"] == "page"
        md_meta = _load(composite, str(md_file))[0].metadata
        assert md_meta["version"] == 3
        assert md_meta["stem"] == "guide"
        assert md_meta["env"] == "prod"


class TestUrlLoaderExtraMetadata:
    def test_extra_metadata_merges_over_content_type(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def _public_dns(_host: str) -> Sequence[str]:
            return ["93.184.216.34"]

        monkeypatch.setattr(url_safety, "_default_resolver", _public_dns)

        def _handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                text="Remote runbook content.",
                headers={"content-type": "text/plain; charset=utf-8"},
                request=request,
            )

        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        loader = UrlLoader(
            tmp_path / "snapshots",
            client=client,
            extra_metadata={"team": "platform", "env": "prod"},
        )
        try:
            docs = _load(loader, "https://example.com/runbook.txt")
        finally:
            asyncio.run(client.aclose())

        assert len(docs) == 1
        assert docs[0].metadata == {
            "content_type": "text/plain; charset=utf-8",
            "team": "platform",
            "env": "prod",
        }

    def test_invalid_extra_metadata_rejected_at_construction(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigurationError, match="reserved key 'source'"):
            UrlLoader(tmp_path / "snapshots", extra_metadata={"source": "https://evil.example"})


class TestProcessingFingerprintMetadata:
    def test_canonical_metadata_order_independent_and_change_sensitive(self) -> None:
        chunker = RecursiveChunker()
        doc_a = Document(source="a.md", content="hello", metadata={"a": 1, "b": "two"})
        doc_b = Document(source="a.md", content="hello", metadata={"b": "two", "a": 1})
        doc_c = Document(source="a.md", content="hello", metadata={"a": 2, "b": "two"})

        assert _processing_fingerprint(doc_a, chunker, None) == _processing_fingerprint(
            doc_b, chunker, None
        )
        assert _processing_fingerprint(doc_a, chunker, None) != _processing_fingerprint(
            doc_c, chunker, None
        )

    def test_loader_file_fields_leave_the_fingerprint_alone_until_overridden(self) -> None:
        chunker = RecursiveChunker()

        def _print(**metadata: Any) -> str:
            doc = Document(source="docs/a.md", content="hello", metadata=metadata)
            return _processing_fingerprint(doc, chunker, None)

        loaded = {"file_name": "a.md", "file_extension": ".md"}
        assert _print(**loaded) == _print()
        assert _print(**loaded | {"file_name": "other.md"}) != _print()
        assert _print(**loaded, team="infra") != _print()

    def test_indexer_reindexes_unchanged_file_when_metadata_changes(self, tmp_path: Path) -> None:
        doc_file = tmp_path / "doc.md"
        doc_file.write_text("Database failover steps for primary outage.", encoding="utf-8")

        async def _run() -> None:
            store = await SQLiteMetadataStore.open(tmp_path / "idx", "default")
            try:
                idx1 = Indexer(
                    store,
                    FileLoader(allowed_base_dir=tmp_path, extra_metadata={"env": "staging"}),
                )
                r1 = await idx1.index_source(str(doc_file))
                assert r1.documents_indexed == 1
                assert r1.documents_skipped == 0

                # Same metadata -> skipped.
                r2 = await idx1.index_source(str(doc_file))
                assert r2.documents_indexed == 0
                assert r2.documents_skipped == 1

                # Different metadata on unchanged file -> re-indexed.
                idx2 = Indexer(
                    store,
                    FileLoader(allowed_base_dir=tmp_path, extra_metadata={"env": "prod"}),
                )
                r3 = await idx2.index_source(str(doc_file))
                assert r3.documents_indexed == 1
                assert r3.documents_skipped == 0

                chunks = await store.get_chunks()
                assert len(chunks) == 1
                assert chunks[0].metadata["env"] == "prod"
                assert chunks[0].metadata["source"] == str(doc_file.resolve())
            finally:
                await store.close()

        asyncio.run(_run())


class TestCliIngestMetadataAndFrontmatter:
    def test_cli_ingest_meta_directory_and_search_filter(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "outage.md").write_text(
            "Outage runbook: restart the ingestion worker pool.", encoding="utf-8"
        )
        idx = str(tmp_path / "idx")

        assert (
            main(
                [
                    "ingest",
                    str(docs),
                    "--index-dir",
                    idx,
                    "--meta",
                    "team=platform",
                    "--meta",
                    "env=prod",
                ]
            )
            == 0
        )
        assert "1 indexed" in capsys.readouterr().out

        assert (
            main(
                [
                    "search",
                    "outage",
                    "--index-dir",
                    idx,
                    "--filter",
                    "team=platform",
                    "--filter",
                    "env=prod",
                    "--json",
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["total_results"] == 1
        assert payload["results"][0]["metadata"]["team"] == "platform"
        assert payload["results"][0]["metadata"]["env"] == "prod"

        assert (
            main(["search", "outage", "--index-dir", idx, "--filter", "team=other", "--json"]) == 0
        )
        assert json.loads(capsys.readouterr().out)["total_results"] == 0

        # Re-ingest unchanged file with updated --meta -> re-indexes and updates metadata.
        assert (
            main(
                [
                    "ingest",
                    str(docs),
                    "--index-dir",
                    idx,
                    "--meta",
                    "team=infra",
                    "--meta",
                    "env=prod",
                ]
            )
            == 0
        )
        assert "1 indexed" in capsys.readouterr().out

        assert (
            main(["search", "outage", "--index-dir", idx, "--filter", "team=infra", "--json"]) == 0
        )
        assert json.loads(capsys.readouterr().out)["total_results"] == 1
        assert (
            main(["search", "outage", "--index-dir", idx, "--filter", "team=platform", "--json"])
            == 0
        )
        assert json.loads(capsys.readouterr().out)["total_results"] == 0

    def test_cli_ingest_frontmatter_filters_and_verifies_citations(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        docs = tmp_path / "docs"
        docs.mkdir()
        md_file = docs / "playbook.md"
        md_file.write_text(
            "---\n"
            "category: runbook\n"
            "version: 2\n"
            "env: staging\n"
            "---\n\n"
            "# Incident Playbook\n\n"
            "Always drain traffic before restarting stateful nodes.\n",
            encoding="utf-8",
        )
        idx = str(tmp_path / "idx")

        assert (
            main(
                [
                    "ingest",
                    str(docs),
                    "--index-dir",
                    idx,
                    "--frontmatter",
                    "--meta",
                    "env=prod",
                ]
            )
            == 0
        )
        assert "1 indexed" in capsys.readouterr().out

        assert (
            main(
                [
                    "search",
                    "drain traffic",
                    "--index-dir",
                    idx,
                    "--filter",
                    "category=runbook",
                    "--filter",
                    "version=2",
                    "--filter",
                    "env=prod",
                    "--json",
                ]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["total_results"] == 1
        result = payload["results"][0]
        assert result["metadata"]["category"] == "runbook"
        assert result["metadata"]["version"] == 2
        assert result["metadata"]["env"] == "prod"

        # Verify citation offsets resolve cleanly against the original file on disk.
        citation = Citation.model_validate(result["citation"])
        resolved = asyncio.run(resolve_citation(citation, allowed_base_dir=docs))
        assert resolved == result["content"]

    def test_cli_ingest_url_with_meta_stores_and_filters(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        async def _public_dns(_host: str) -> Sequence[str]:
            return ["93.184.216.34"]

        monkeypatch.setattr(url_safety, "_default_resolver", _public_dns)

        def _handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                text="Remote status page describes latency recovery.",
                headers={"content-type": "text/plain"},
                request=request,
            )

        real_url_loader = UrlLoader

        def _injected_url_loader(snapshot_dir: Path, **kwargs: Any) -> UrlLoader:
            return real_url_loader(
                snapshot_dir,
                client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
                **kwargs,
            )

        monkeypatch.setattr("groundkit.cli.UrlLoader", _injected_url_loader)

        idx = str(tmp_path / "idx")
        assert (
            main(
                [
                    "ingest",
                    "https://example.com/status",
                    "--index-dir",
                    idx,
                    "--meta",
                    "team=sre",
                ]
            )
            == 0
        )
        assert "1 indexed" in capsys.readouterr().out

        assert (
            main(
                ["search", "latency recovery", "--index-dir", idx, "--filter", "team=sre", "--json"]
            )
            == 0
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["total_results"] == 1
        assert payload["results"][0]["metadata"]["team"] == "sre"

    @pytest.mark.parametrize(
        ("extra_args", "expected_err"),
        [
            (["--meta", "source=fake"], "reserved"),
            (["--meta", "team=a", "--meta", "team=b"], "Duplicate --meta key"),
            (["--meta", "noequals"], "expected KEY=VALUE"),
            (["--meta", "=val"], "key must not be empty"),
            (["--meta", "bad/key=val"], "disallowed characters"),
            (
                [arg for i in range(MAX_METADATA_FILTER_KEYS + 1) for arg in ("--meta", f"k{i}=v")],
                "at most",
            ),
            (
                ["--meta", f"k={'x' * (MAX_METADATA_FILTER_VALUE_LEN + 1)}"],
                "exceeds maximum length",
            ),
        ],
    )
    def test_cli_ingest_invalid_meta_fails_before_touching_index(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        extra_args: list[str],
        expected_err: str,
    ) -> None:
        doc = tmp_path / "doc.md"
        doc.write_text("Hello world.", encoding="utf-8")
        idx = tmp_path / "never_created_idx"

        assert main(["ingest", str(doc), "--index-dir", str(idx), *extra_args]) == 1
        err = capsys.readouterr().err
        assert expected_err in err
        assert not idx.exists()

    def test_cli_ingest_url_rejects_frontmatter_flag(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        idx = tmp_path / "never_created_idx"
        assert (
            main(
                [
                    "ingest",
                    "https://example.com/doc.md",
                    "--index-dir",
                    str(idx),
                    "--frontmatter",
                ]
            )
            == 1
        )
        assert "--frontmatter" in capsys.readouterr().err
        assert not idx.exists()
