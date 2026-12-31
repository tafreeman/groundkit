"""Ingestion: file loading, offset-preserving chunking, and pipeline orchestration.

Public API:

- :class:`FileLoader` — single parametrized loader for markdown/text files.
- :class:`PdfLoader`, :class:`HtmlLoader` — local extracted-format loaders
  backed by :mod:`groundkit.extraction` (behind the optional ``pdf`` and
  ``html`` extras).
- :class:`CompositeLoader` — extension-dispatching loader combining multiple
  :class:`LoaderProtocol` implementations.
- :func:`default_local_loader` — factory returning a :class:`CompositeLoader`
  with :class:`FileLoader` and any installed extracted-format loaders.
- :class:`RecursiveChunker` — offset-preserving recursive chunker.
- :class:`MarkdownChunker` — offset-preserving Markdown heading/code-fence chunker.
- :class:`AutoChunker` — extension-routing chunker (Markdown for ``.md``/``.markdown``,
  recursive otherwise).
- :class:`IngestionPipeline` — load -> chunk orchestration, single-source and
  directory-scale. Chunks only: it never writes to a collection, and it is
  deliberately *not* what ``grk ingest`` runs. Persisting to a collection is
  :class:`~groundkit.indexer.Indexer`'s job alone, and ADR-0010 records why
  the two stay separate.
- :class:`LoaderProtocol`, :class:`ChunkerProtocol` — the structural seams
  the above satisfy.
"""

from __future__ import annotations

from groundkit.ingestion.chunking import AutoChunker, MarkdownChunker, RecursiveChunker
from groundkit.ingestion.loaders import (
    DEFAULT_EXTENSIONS,
    DEFAULT_MAX_BYTES,
    HTML_EXTENSIONS,
    PDF_EXTENSIONS,
    CompositeLoader,
    FileLoader,
    FileMetadataCallback,
    HtmlLoader,
    PdfLoader,
    default_local_loader,
)
from groundkit.ingestion.pipeline import DEFAULT_MAX_CONCURRENT, IngestionPipeline
from groundkit.ingestion.protocols import ChunkerProtocol, LoaderProtocol

__all__ = [
    "DEFAULT_EXTENSIONS",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_CONCURRENT",
    "HTML_EXTENSIONS",
    "PDF_EXTENSIONS",
    "AutoChunker",
    "ChunkerProtocol",
    "CompositeLoader",
    "FileLoader",
    "FileMetadataCallback",
    "HtmlLoader",
    "IngestionPipeline",
    "LoaderProtocol",
    "MarkdownChunker",
    "PdfLoader",
    "RecursiveChunker",
    "default_local_loader",
]
