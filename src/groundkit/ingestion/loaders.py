"""File loading for ingestion: one parametrized loader for text-like formats.

Collapses ARP's ~90%-duplicated ``MarkdownLoader``/``TextLoader`` pair
(``agentic_v2/rag/loaders.py``) into a single class parametrized over
supported extensions (ADR-0001, loaders.py row). Directory- and URL-scale
ingestion are out of scope for this module: :class:`FileLoader` only ever
reads one file per call; walking a tree belongs to
:class:`~groundkit.ingestion.pipeline.IngestionPipeline`.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from groundkit.contracts import Document, SourceClass
from groundkit.errors import ConfigurationError, IngestionError
from groundkit.extraction import ExtractorProtocol, html_extractor, pdf_extractor
from groundkit.ingestion.frontmatter import FRONTMATTER_EXTENSIONS, parse_frontmatter
from groundkit.ingestion.protocols import LoaderProtocol
from groundkit.utils.metadata import MetadataFilterValue, validate_custom_metadata
from groundkit.utils.path_safety import ensure_within_base

#: Callback computing per-file custom metadata from a resolved file :class:`Path`.
FileMetadataCallback = Callable[[Path], Mapping[str, MetadataFilterValue]]

logger = logging.getLogger(__name__)

#: Extensions this loader accepts when the caller does not override them.
DEFAULT_EXTENSIONS: tuple[str, ...] = (".md", ".markdown", ".txt")

#: Default extensions handled by :class:`PdfLoader`.
PDF_EXTENSIONS: tuple[str, ...] = (".pdf",)

#: Default extensions handled by :class:`HtmlLoader`.
HTML_EXTENSIONS: tuple[str, ...] = (".html", ".htm")

#: Default per-file size cap (10 MiB) — guards against accidentally ingesting
#: a huge or misnamed-binary file that would blow up chunking/memory.
DEFAULT_MAX_BYTES: int = 10 * 1024 * 1024

#: Containment root used when the caller supplies none.
_DEFAULT_BASE_DIR: Path = Path(".")


class _LocalFileLoaderBase:
    """Shared base for local filesystem loaders.

    Centralizes containment-root configuration, extension normalization,
    path-traversal and extension checks (:func:`ensure_within_base`),
    synchronous file existence/type/size validation, and :class:`Document`
    metadata scaffolding so text and extracted-format loaders cannot drift.
    """

    def __init__(
        self,
        *,
        allowed_base_dir: Path | None = None,
        extensions: tuple[str, ...],
        max_bytes: int = DEFAULT_MAX_BYTES,
        extra_metadata: Mapping[str, MetadataFilterValue] | None = None,
        file_metadata: FileMetadataCallback | None = None,
    ) -> None:
        self._base_dir = (allowed_base_dir or _DEFAULT_BASE_DIR).resolve()
        self._extensions = tuple(ext.lower() for ext in extensions)
        self._max_bytes = max_bytes
        if extra_metadata is not None:
            try:
                self._extra_metadata: dict[str, MetadataFilterValue] = validate_custom_metadata(
                    extra_metadata, context="extra_metadata"
                )
            except ValueError as exc:
                raise ConfigurationError(str(exc)) from exc
        else:
            self._extra_metadata = {}
        if file_metadata is not None and not callable(file_metadata):
            raise ConfigurationError(
                f"file_metadata must be callable, got {type(file_metadata).__name__}"
            )
        self._file_metadata = file_metadata

    @property
    def supported_extensions(self) -> list[str]:
        """Lowercase, dot-prefixed extensions this loader accepts."""
        return list(self._extensions)

    @property
    def allowed_base_dir(self) -> Path:
        """Resolved containment root every loaded path must fall under."""
        return self._base_dir

    def _resolve_and_check_extension(self, source: str) -> Path:
        """Resolve ``source`` within ``allowed_base_dir`` and verify its suffix.

        Raises:
            IngestionError: If ``source`` escapes ``allowed_base_dir`` or has
                an extension not accepted by this loader.
        """
        try:
            path = ensure_within_base(source, self._base_dir)
        except ValueError as exc:
            raise IngestionError(str(exc)) from exc

        if path.suffix.lower() not in self._extensions:
            raise IngestionError(
                f"Unsupported extension {path.suffix!r} for {source!r} "
                f"(expected one of {self._extensions})"
            )
        return path

    def _validate_file(self, path: Path) -> None:
        """Validate existence, file type, and size cap synchronously.

        Never truncates oversized files: partial reads or extraction would
        corrupt character offsets for
        :func:`~groundkit.retrieval.citations.resolve_citation`.

        Raises:
            IngestionError: If the file is larger than ``max_bytes``.
            OSError: If the file is missing, is a directory, or unreadable.
        """
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if not path.is_file():
            raise IsADirectoryError(f"Not a file: {path}")
        size = path.stat().st_size
        if size > self._max_bytes:
            raise IngestionError(
                f"File exceeds max size ({size} > {self._max_bytes} bytes): {path}"
            )

    def _build_document(
        self,
        path: Path,
        content: str,
        *,
        source_class: SourceClass = "text",
        extractor: str | None = None,
        frontmatter: Mapping[str, MetadataFilterValue] | None = None,
    ) -> Document:
        """Construct a :class:`Document` with merged local-file metadata.

        Deterministic merge precedence from lowest to highest:
        1. Loader defaults (``file_name``, ``file_extension``)
        2. Extracted Markdown frontmatter (when enabled)
        3. ``file_metadata`` callback output
        4. Explicit ``extra_metadata`` (including CLI ``--meta`` tags)
        """
        metadata: dict[str, MetadataFilterValue] = {
            "file_name": path.name,
            "file_extension": path.suffix,
        }
        if frontmatter:
            metadata.update(frontmatter)
        if self._file_metadata is not None:
            try:
                callback_meta = self._file_metadata(path)
            except IngestionError:
                raise
            except Exception as exc:
                raise IngestionError(f"file_metadata callback failed for {path}: {exc}") from exc
            try:
                validated_callback = validate_custom_metadata(
                    callback_meta, context=f"file_metadata for {path}"
                )
            except ValueError as exc:
                raise IngestionError(str(exc)) from exc
            metadata.update(validated_callback)
        if self._extra_metadata:
            metadata.update(self._extra_metadata)
        return Document(
            source=str(path),
            content=content,
            source_class=source_class,
            extractor=extractor,
            metadata=metadata,
        )


class FileLoader(_LocalFileLoaderBase):
    """Load a single text-like file (markdown, plain text, ...) as a Document.

    Satisfies :class:`~groundkit.ingestion.protocols.LoaderProtocol`.

    Args:
        allowed_base_dir: Directory every loaded path must resolve within.
            Defaults to the current working directory. Checked via
            :func:`groundkit.utils.path_safety.ensure_within_base` before any
            filesystem access — including ``stat`` and existence checks.
        extensions: Lowercase, dot-prefixed extensions this loader accepts.
        max_bytes: Maximum file size in bytes; larger files raise
            :class:`IngestionError` instead of being read.
    """

    def __init__(
        self,
        allowed_base_dir: Path | None = None,
        extensions: tuple[str, ...] = DEFAULT_EXTENSIONS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        *,
        extract_frontmatter: bool = False,
        extra_metadata: Mapping[str, MetadataFilterValue] | None = None,
        file_metadata: FileMetadataCallback | None = None,
    ) -> None:
        super().__init__(
            allowed_base_dir=allowed_base_dir,
            extensions=extensions,
            max_bytes=max_bytes,
            extra_metadata=extra_metadata,
            file_metadata=file_metadata,
        )
        self._extract_frontmatter = extract_frontmatter

    async def load(self, source: str) -> list[Document]:
        """Load a single file and return it as zero or one Document.

        Empty and whitespace-only files return ``[]`` (logged as a warning)
        regardless of extension — ARP logged this only for markdown and
        silently dropped it for text; groundkit treats every extension the
        same way.

        Args:
            source: Path to the file, relative or absolute.

        Returns:
            A list containing zero or one :class:`Document`.

        Raises:
            IngestionError: ``source`` escapes ``allowed_base_dir``, has an
                extension this loader does not accept, does not exist, is not
                a regular file, exceeds ``max_bytes``, or cannot be decoded
                as UTF-8 text.
        """
        path = self._resolve_and_check_extension(source)

        try:
            content = await asyncio.to_thread(self._read_text, path)
        except IngestionError:
            raise
        except OSError as exc:
            raise IngestionError(f"Failed to read {source!r}: {exc}") from exc
        except UnicodeDecodeError as exc:
            raise IngestionError(f"{source!r} is not valid UTF-8: {exc}") from exc

        if not content.strip():
            logger.warning("Empty or whitespace-only file: %s", source)
            return []

        frontmatter: dict[str, MetadataFilterValue] | None = None
        if self._extract_frontmatter and path.suffix.lower() in FRONTMATTER_EXTENSIONS:
            frontmatter = parse_frontmatter(content, source=str(path))

        return [self._build_document(path, content, frontmatter=frontmatter)]

    def _read_text(self, path: Path) -> str:
        """Validate and read ``path`` synchronously (runs off the event loop).

        Raises:
            IngestionError: If the file is larger than ``max_bytes``.
            OSError: If the file is missing, is a directory, or unreadable.
            UnicodeDecodeError: If the file's bytes are not valid UTF-8.
        """
        self._validate_file(path)
        return path.read_text(encoding="utf-8")


class _ExtractedFileLoader(_LocalFileLoaderBase):
    """Shared base for local extracted-format loaders (PDF, HTML).

    Enforces path containment (:func:`ensure_within_base`) and the per-file
    size cap (``max_bytes``, never truncating) before delegating to a
    deterministic :class:`~groundkit.extraction.ExtractorProtocol`. Emits
    ``source_class="extracted"`` documents carrying the runtime extractor
    identity so :func:`~groundkit.retrieval.citations.resolve_citation` can
    re-derive offsets identically.
    """

    def __init__(
        self,
        extractor: ExtractorProtocol,
        *,
        allowed_base_dir: Path | None = None,
        extensions: tuple[str, ...],
        max_bytes: int = DEFAULT_MAX_BYTES,
        extra_metadata: Mapping[str, MetadataFilterValue] | None = None,
        file_metadata: FileMetadataCallback | None = None,
    ) -> None:
        super().__init__(
            allowed_base_dir=allowed_base_dir,
            extensions=extensions,
            max_bytes=max_bytes,
            extra_metadata=extra_metadata,
            file_metadata=file_metadata,
        )
        self._extractor = extractor

    async def load(self, source: str) -> list[Document]:
        """Load a single file through the configured extractor.

        Empty and whitespace-only extracted text returns ``[]`` with a warning.

        Args:
            source: Path to the file, relative or absolute.

        Returns:
            A list containing zero or one ``extracted``-class :class:`Document`.

        Raises:
            IngestionError: ``source`` escapes ``allowed_base_dir``, has an
                unsupported extension, does not exist, is not a regular file,
                exceeds ``max_bytes``, or fails extraction.
        """
        path = self._resolve_and_check_extension(source)

        try:
            await asyncio.to_thread(self._validate_file, path)
        except IngestionError:
            raise
        except OSError as exc:
            raise IngestionError(f"Failed to read {source!r}: {exc}") from exc

        content = await self._extractor.extract(path)
        if not content.strip():
            logger.warning("Empty or whitespace-only extracted text: %s", source)
            return []

        return [
            self._build_document(
                path,
                content,
                source_class="extracted",
                extractor=self._extractor.identity,
            )
        ]


class PdfLoader(_ExtractedFileLoader):
    """Load a single local ``.pdf`` file via :func:`~groundkit.extraction.pdf_extractor`.

    Satisfies :class:`~groundkit.ingestion.protocols.LoaderProtocol`.

    Raises:
        ConfigurationError: If the optional ``pdf`` extra is not installed.
    """

    def __init__(
        self,
        allowed_base_dir: Path | None = None,
        extensions: tuple[str, ...] = PDF_EXTENSIONS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        *,
        extra_metadata: Mapping[str, MetadataFilterValue] | None = None,
        file_metadata: FileMetadataCallback | None = None,
    ) -> None:
        super().__init__(
            pdf_extractor(),
            allowed_base_dir=allowed_base_dir,
            extensions=extensions,
            max_bytes=max_bytes,
            extra_metadata=extra_metadata,
            file_metadata=file_metadata,
        )


class HtmlLoader(_ExtractedFileLoader):
    """Load a single local ``.html`` or ``.htm`` file via
    :func:`~groundkit.extraction.html_extractor`.

    Satisfies :class:`~groundkit.ingestion.protocols.LoaderProtocol`.

    Raises:
        ConfigurationError: If the optional ``html`` extra is not installed.
    """

    def __init__(
        self,
        allowed_base_dir: Path | None = None,
        extensions: tuple[str, ...] = HTML_EXTENSIONS,
        max_bytes: int = DEFAULT_MAX_BYTES,
        *,
        extra_metadata: Mapping[str, MetadataFilterValue] | None = None,
        file_metadata: FileMetadataCallback | None = None,
    ) -> None:
        super().__init__(
            html_extractor(),
            allowed_base_dir=allowed_base_dir,
            extensions=extensions,
            max_bytes=max_bytes,
            extra_metadata=extra_metadata,
            file_metadata=file_metadata,
        )


class CompositeLoader:
    """Dispatch local file loads to child loaders by lowercase file suffix.

    Satisfies :class:`~groundkit.ingestion.protocols.LoaderProtocol`.

    Args:
        loaders: Child loaders to combine. Each child's
            ``supported_extensions`` must be disjoint (case-insensitively).

    Raises:
        ValueError: If two child loaders (or one child loader twice) claim the
            same extension.
    """

    def __init__(self, loaders: Sequence[LoaderProtocol]) -> None:
        by_extension: dict[str, LoaderProtocol] = {}
        for loader in loaders:
            for ext in loader.supported_extensions:
                normalized = ext.lower()
                if normalized in by_extension:
                    raise ValueError(
                        f"Duplicate extension {normalized!r} registered in CompositeLoader"
                    )
                by_extension[normalized] = loader
        self._by_extension = by_extension
        self._extensions = tuple(sorted(by_extension))

    @property
    def supported_extensions(self) -> list[str]:
        """Sorted union of lowercase extensions accepted by child loaders."""
        return list(self._extensions)

    async def load(self, source: str) -> list[Document]:
        """Dispatch ``source`` to the child loader registered for its suffix.

        Raises:
            IngestionError: If no child loader handles ``source``'s suffix, or
                if the selected child loader raises :class:`IngestionError`.
        """
        suffix = Path(source).suffix.lower()
        loader = self._by_extension.get(suffix)
        if loader is None:
            raise IngestionError(
                f"Unsupported extension {Path(source).suffix!r} for {source!r} "
                f"(expected one of {self._extensions})"
            )
        return await loader.load(source)


def default_local_loader(
    allowed_base_dir: Path | None = None,
    max_bytes: int = DEFAULT_MAX_BYTES,
    *,
    extract_frontmatter: bool = False,
    extra_metadata: Mapping[str, MetadataFilterValue] | None = None,
    file_metadata: FileMetadataCallback | None = None,
) -> CompositeLoader:
    """Build the default local-file :class:`CompositeLoader`.

    Always registers :class:`FileLoader` (``.md``, ``.markdown``, ``.txt``).
    Lazily probes :class:`PdfLoader` and :class:`HtmlLoader`, registering each
    when its optional extra is installed and catching only
    :class:`ConfigurationError`.
    """
    loaders: list[LoaderProtocol] = [
        FileLoader(
            allowed_base_dir=allowed_base_dir,
            max_bytes=max_bytes,
            extract_frontmatter=extract_frontmatter,
            extra_metadata=extra_metadata,
            file_metadata=file_metadata,
        ),
    ]
    for loader_cls in (PdfLoader, HtmlLoader):
        try:
            loaders.append(
                loader_cls(
                    allowed_base_dir=allowed_base_dir,
                    max_bytes=max_bytes,
                    extra_metadata=extra_metadata,
                    file_metadata=file_metadata,
                )
            )
        except ConfigurationError:
            continue
    return CompositeLoader(loaders)
