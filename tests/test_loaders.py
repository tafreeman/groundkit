"""FileLoader tests — the single parametrized loader replacing ARP's
duplicated MarkdownLoader/TextLoader (ADR-0001, loaders.py row), including
the path-traversal test ARP never wrote."""

from __future__ import annotations

import asyncio
import importlib.metadata
import logging
from pathlib import Path

import pytest

from groundkit.contracts import Document
from groundkit.errors import ConfigurationError, IngestionError
from groundkit.extraction import html_extractor, pdf_extractor
from groundkit.ingestion import (
    DEFAULT_EXTENSIONS,
    HTML_EXTENSIONS,
    PDF_EXTENSIONS,
    CompositeLoader,
    FileLoader,
    HtmlLoader,
    LoaderProtocol,
    PdfLoader,
    default_local_loader,
)
from groundkit.ingestion.loaders import DEFAULT_MAX_BYTES
from test_extraction import _minimal_pdf


def _load(loader: LoaderProtocol, source: str) -> list[Document]:
    return asyncio.run(loader.load(source))


class TestFileLoaderBasics:
    def test_load_markdown_file(self, tmp_path: Path) -> None:
        md_file = tmp_path / "test.md"
        md_file.write_text("# Title\n\nSome content here.", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path)
        docs = _load(loader, str(md_file))

        assert len(docs) == 1
        assert docs[0].content == "# Title\n\nSome content here."
        assert docs[0].source == str(md_file.resolve())
        assert docs[0].metadata["file_name"] == "test.md"
        assert docs[0].metadata["file_extension"] == ".md"

    def test_load_text_file(self, tmp_path: Path) -> None:
        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("Plain text body.", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path)
        docs = _load(loader, str(txt_file))

        assert len(docs) == 1
        assert docs[0].content == "Plain text body."
        assert docs[0].metadata["file_extension"] == ".txt"

    def test_load_markdown_extension_variant(self, tmp_path: Path) -> None:
        md_file = tmp_path / "long.markdown"
        md_file.write_text("Body.", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path)
        docs = _load(loader, str(md_file))

        assert docs[0].content == "Body."

    def test_supported_extensions_defaults(self) -> None:
        loader = FileLoader()
        assert loader.supported_extensions == list(DEFAULT_EXTENSIONS)

    def test_custom_extensions(self, tmp_path: Path) -> None:
        rst_file = tmp_path / "doc.rst"
        rst_file.write_text("reStructuredText body", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path, extensions=(".rst",))
        docs = _load(loader, str(rst_file))

        assert loader.supported_extensions == [".rst"]
        assert docs[0].content == "reStructuredText body"

    def test_unsupported_extension_rejected(self, tmp_path: Path) -> None:
        bin_file = tmp_path / "data.bin"
        bin_file.write_bytes(b"\x00\x01")

        loader = FileLoader(allowed_base_dir=tmp_path)
        with pytest.raises(IngestionError, match="Unsupported extension"):
            _load(loader, str(bin_file))

    def test_allowed_base_dir_property_resolved(self, tmp_path: Path) -> None:
        loader = FileLoader(allowed_base_dir=tmp_path)
        assert loader.allowed_base_dir == tmp_path.resolve()
        assert loader.allowed_base_dir.is_absolute()

    def test_conforms_to_loader_protocol(self) -> None:
        assert isinstance(FileLoader(), LoaderProtocol)


class TestFileLoaderEmptyFileHandling:
    """Empty/whitespace-only files behave identically across every supported extension."""

    @pytest.mark.parametrize("suffix", [".md", ".markdown", ".txt"])
    def test_empty_file_returns_empty_list(
        self, tmp_path: Path, suffix: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        empty_file = tmp_path / f"empty{suffix}"
        empty_file.write_text("", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path)
        with caplog.at_level(logging.WARNING):
            docs = _load(loader, str(empty_file))

        assert docs == []
        assert any("Empty or whitespace-only" in rec.message for rec in caplog.records)

    @pytest.mark.parametrize("suffix", [".md", ".markdown", ".txt"])
    def test_whitespace_only_file_returns_empty_list(self, tmp_path: Path, suffix: str) -> None:
        blank_file = tmp_path / f"blank{suffix}"
        blank_file.write_text("   \n\t\n  ", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path)
        assert _load(loader, str(blank_file)) == []


class TestFileLoaderSizeCap:
    def test_oversized_file_rejected(self, tmp_path: Path) -> None:
        big_file = tmp_path / "big.txt"
        big_file.write_text("a" * 100, encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path, max_bytes=50)
        with pytest.raises(IngestionError, match="exceeds max size"):
            _load(loader, str(big_file))

    def test_file_at_exact_cap_is_accepted(self, tmp_path: Path) -> None:
        exact_file = tmp_path / "exact.txt"
        exact_file.write_text("a" * 50, encoding="utf-8")

        loader = FileLoader(allowed_base_dir=tmp_path, max_bytes=50)
        docs = _load(loader, str(exact_file))
        assert docs[0].content == "a" * 50


class TestFileLoaderErrors:
    def test_nonexistent_file_raises(self, tmp_path: Path) -> None:
        loader = FileLoader(allowed_base_dir=tmp_path)
        with pytest.raises(IngestionError, match="not found"):
            _load(loader, str(tmp_path / "missing.md"))

    def test_directory_path_raises(self, tmp_path: Path) -> None:
        subdir = tmp_path / "sub.md"
        subdir.mkdir()

        loader = FileLoader(allowed_base_dir=tmp_path)
        with pytest.raises(IngestionError, match="Not a file"):
            _load(loader, str(subdir))

    def test_path_traversal_rejected(self, tmp_path: Path) -> None:
        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        outside = tmp_path / "secret.md"
        outside.write_text("top secret", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=sandbox)
        escape_path = sandbox / ".." / "secret.md"
        with pytest.raises(IngestionError, match="escapes base"):
            _load(loader, str(escape_path))

    def test_absolute_path_outside_base_rejected(self, tmp_path: Path) -> None:
        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        outside = tmp_path / "outside.md"
        outside.write_text("nope", encoding="utf-8")

        loader = FileLoader(allowed_base_dir=sandbox)
        with pytest.raises(IngestionError, match="escapes base"):
            _load(loader, str(outside))


class TestFileLoaderInvalidUtf8:
    """A file that is not valid UTF-8 must raise the typed ``IngestionError``,
    not a raw ``UnicodeDecodeError`` — ``UnicodeDecodeError`` is a
    ``ValueError`` subclass, not an ``OSError``, so a naive ``except OSError``
    around the read lets it escape uncaught."""

    @pytest.mark.parametrize("suffix", [".md", ".txt"])
    def test_invalid_utf8_raises_ingestion_error(self, tmp_path: Path, suffix: str) -> None:
        bad_file = tmp_path / f"bad{suffix}"
        bad_file.write_bytes(b"\xff\xfe\x00invalid")

        loader = FileLoader(allowed_base_dir=tmp_path)
        with pytest.raises(IngestionError, match="not valid UTF-8") as exc_info:
            _load(loader, str(bad_file))
        assert isinstance(exc_info.value.__cause__, UnicodeDecodeError)


class TestPdfLoader:
    def test_load_pdf_extracts_text_and_sets_source_class(self, tmp_path: Path) -> None:
        pdf_file = tmp_path / "guide.pdf"
        pdf_file.write_bytes(_minimal_pdf("First page content", "Second page content"))

        loader = PdfLoader(allowed_base_dir=tmp_path)
        docs = _load(loader, str(pdf_file))

        assert len(docs) == 1
        assert docs[0].source == str(pdf_file.resolve())
        assert docs[0].source_class == "extracted"
        assert docs[0].extractor == f"pypdf/{importlib.metadata.version('pypdf')}"
        assert "First page content" in docs[0].content
        assert "Second page content" in docs[0].content
        assert docs[0].metadata == {"file_name": "guide.pdf", "file_extension": ".pdf"}

    def test_conforms_to_loader_protocol_and_exposes_properties(self, tmp_path: Path) -> None:
        loader = PdfLoader(allowed_base_dir=tmp_path)
        assert isinstance(loader, LoaderProtocol)
        assert loader.supported_extensions == list(PDF_EXTENSIONS)
        assert loader.allowed_base_dir == tmp_path.resolve()

    def test_empty_extracted_pdf_returns_empty_list_with_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        pdf_file = tmp_path / "blank.pdf"
        pdf_file.write_bytes(_minimal_pdf("   "))

        loader = PdfLoader(allowed_base_dir=tmp_path)
        with caplog.at_level(logging.WARNING):
            docs = _load(loader, str(pdf_file))

        assert docs == []
        assert any("Empty or whitespace-only" in rec.message for rec in caplog.records)

    def test_path_traversal_and_outside_base_rejected(self, tmp_path: Path) -> None:
        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        outside = tmp_path / "secret.pdf"
        outside.write_bytes(_minimal_pdf("secret"))

        loader = PdfLoader(allowed_base_dir=sandbox)
        with pytest.raises(IngestionError, match="escapes base"):
            _load(loader, str(sandbox / ".." / "secret.pdf"))
        with pytest.raises(IngestionError, match="escapes base"):
            _load(loader, str(outside))

    def test_oversized_pdf_rejected_without_truncation(self, tmp_path: Path) -> None:
        pdf_file = tmp_path / "large.pdf"
        data = _minimal_pdf("Some text")
        pdf_file.write_bytes(data)

        loader = PdfLoader(allowed_base_dir=tmp_path, max_bytes=len(data) - 1)
        with pytest.raises(IngestionError, match="exceeds max size"):
            _load(loader, str(pdf_file))

        exact_loader = PdfLoader(allowed_base_dir=tmp_path, max_bytes=len(data))
        assert len(_load(exact_loader, str(pdf_file))) == 1

    def test_missing_directory_and_wrong_extension_errors(self, tmp_path: Path) -> None:
        loader = PdfLoader(allowed_base_dir=tmp_path)

        with pytest.raises(IngestionError, match="not found"):
            _load(loader, str(tmp_path / "missing.pdf"))

        subdir = tmp_path / "dir.pdf"
        subdir.mkdir()
        with pytest.raises(IngestionError, match="Not a file"):
            _load(loader, str(subdir))

        txt_file = tmp_path / "notes.txt"
        txt_file.write_text("hello", encoding="utf-8")
        with pytest.raises(IngestionError, match="Unsupported extension"):
            _load(loader, str(txt_file))


class TestHtmlLoader:
    @pytest.mark.parametrize("suffix", [".html", ".htm"])
    def test_load_html_strips_scripts_and_sets_source_class(
        self, tmp_path: Path, suffix: str
    ) -> None:
        html_file = tmp_path / f"page{suffix}"
        html_file.write_text(
            "<html><head><style>.x{color:red}</style></head>"
            "<body><script>alert(1)</script><h1>Guide</h1><p>Hello world</p></body></html>",
            encoding="utf-8",
        )

        loader = HtmlLoader(allowed_base_dir=tmp_path)
        docs = _load(loader, str(html_file))

        assert len(docs) == 1
        assert docs[0].source == str(html_file.resolve())
        assert docs[0].source_class == "extracted"
        assert docs[0].extractor == f"beautifulsoup4/{importlib.metadata.version('beautifulsoup4')}"
        assert docs[0].content == "Guide Hello world"
        assert docs[0].metadata == {"file_name": f"page{suffix}", "file_extension": suffix}

    def test_conforms_to_loader_protocol_and_exposes_properties(self, tmp_path: Path) -> None:
        loader = HtmlLoader(allowed_base_dir=tmp_path)
        assert isinstance(loader, LoaderProtocol)
        assert loader.supported_extensions == list(HTML_EXTENSIONS)
        assert loader.allowed_base_dir == tmp_path.resolve()

    def test_empty_extracted_html_returns_empty_list_with_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        html_file = tmp_path / "empty.html"
        html_file.write_text("<html><body><script>onlyScript()</script></body></html>", "utf-8")

        loader = HtmlLoader(allowed_base_dir=tmp_path)
        with caplog.at_level(logging.WARNING):
            docs = _load(loader, str(html_file))

        assert docs == []
        assert any("Empty or whitespace-only" in rec.message for rec in caplog.records)

    def test_path_traversal_and_size_cap_enforced(self, tmp_path: Path) -> None:
        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        outside = tmp_path / "outside.html"
        outside.write_text("<p>outside</p>", encoding="utf-8")

        loader = HtmlLoader(allowed_base_dir=sandbox)
        with pytest.raises(IngestionError, match="escapes base"):
            _load(loader, str(outside))

        big_html = sandbox / "big.html"
        raw = "<p>" + ("x" * 100) + "</p>"
        big_html.write_text(raw, encoding="utf-8")
        capped = HtmlLoader(allowed_base_dir=sandbox, max_bytes=20)
        with pytest.raises(IngestionError, match="exceeds max size"):
            _load(capped, str(big_html))


class _CustomCsvLoader:
    """Minimal custom LoaderProtocol implementation for composition tests."""

    @property
    def supported_extensions(self) -> list[str]:
        return [".CSV"]

    async def load(self, source: str) -> list[Document]:
        return [Document(source=source, content="col1,col2")]


class TestCompositeLoader:
    def test_dispatches_by_lowercase_suffix_and_exposes_sorted_union(self, tmp_path: Path) -> None:
        md = tmp_path / "doc.md"
        md.write_text("markdown body", encoding="utf-8")
        pdf = tmp_path / "REPORT.PDF"
        pdf.write_bytes(_minimal_pdf("pdf body"))
        html = tmp_path / "INDEX.HTML"
        html.write_text("<p>html body</p>", encoding="utf-8")

        composite = CompositeLoader(
            [
                HtmlLoader(allowed_base_dir=tmp_path),
                FileLoader(allowed_base_dir=tmp_path),
                PdfLoader(allowed_base_dir=tmp_path),
                _CustomCsvLoader(),
            ]
        )

        assert isinstance(composite, LoaderProtocol)
        assert composite.supported_extensions == [
            ".csv",
            ".htm",
            ".html",
            ".markdown",
            ".md",
            ".pdf",
            ".txt",
        ]

        md_docs = _load(composite, str(md))
        assert md_docs[0].source_class == "text"
        assert md_docs[0].content == "markdown body"

        pdf_docs = _load(composite, str(pdf))
        assert pdf_docs[0].source_class == "extracted"
        assert "pdf body" in pdf_docs[0].content

        html_docs = _load(composite, str(html))
        assert html_docs[0].source_class == "extracted"
        assert html_docs[0].content == "html body"

        csv_docs = _load(composite, str(tmp_path / "data.csv"))
        assert csv_docs[0].content == "col1,col2"

    def test_rejects_duplicate_extensions_at_construction(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Duplicate extension"):
            CompositeLoader(
                [
                    FileLoader(allowed_base_dir=tmp_path, extensions=(".md",)),
                    FileLoader(allowed_base_dir=tmp_path, extensions=(".MD",)),
                ]
            )

    def test_unsupported_extension_raises_ingestion_error(self, tmp_path: Path) -> None:
        composite = CompositeLoader([FileLoader(allowed_base_dir=tmp_path)])
        with pytest.raises(IngestionError, match="Unsupported extension"):
            _load(composite, str(tmp_path / "archive.zip"))


class TestDefaultLocalLoader:
    def test_registers_all_available_loaders(self, tmp_path: Path) -> None:
        loader = default_local_loader(allowed_base_dir=tmp_path, max_bytes=DEFAULT_MAX_BYTES)
        assert isinstance(loader, CompositeLoader)
        assert isinstance(loader, LoaderProtocol)
        assert loader.supported_extensions == [
            ".htm",
            ".html",
            ".markdown",
            ".md",
            ".pdf",
            ".txt",
        ]

    def test_omits_pdf_and_html_when_extras_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _missing_pdf() -> object:
            raise ConfigurationError("pip install groundkit[pdf]")

        def _missing_html() -> object:
            raise ConfigurationError("pip install groundkit[html]")

        monkeypatch.setattr("groundkit.ingestion.loaders.pdf_extractor", _missing_pdf)
        monkeypatch.setattr("groundkit.ingestion.loaders.html_extractor", _missing_html)

        loader = default_local_loader(allowed_base_dir=tmp_path)
        assert loader.supported_extensions == [".markdown", ".md", ".txt"]

    def test_omits_only_missing_extra_and_keeps_installed_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _missing_pdf() -> object:
            raise ConfigurationError("pip install groundkit[pdf]")

        monkeypatch.setattr("groundkit.ingestion.loaders.pdf_extractor", _missing_pdf)

        loader = default_local_loader(allowed_base_dir=tmp_path)
        assert loader.supported_extensions == [".htm", ".html", ".markdown", ".md", ".txt"]

    def test_propagates_non_configuration_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _broken() -> object:
            raise RuntimeError("unexpected failure")

        monkeypatch.setattr("groundkit.ingestion.loaders.pdf_extractor", _broken)
        with pytest.raises(RuntimeError, match="unexpected failure"):
            default_local_loader(allowed_base_dir=tmp_path)

    def test_extractors_are_cached_singletons(self) -> None:
        assert pdf_extractor() is pdf_extractor()
        assert html_extractor() is html_extractor()
