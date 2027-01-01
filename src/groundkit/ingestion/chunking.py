"""Offset-preserving document chunking.

:class:`RecursiveChunker` ports ARP's separator-cascade strategy
(``agentic_v2/rag/chunking.py``) — try paragraph, then line, then sentence,
then word, then character boundaries — but tracks **character offsets into
the original document** throughout the recursion instead of splitting and
rejoining strings. Every emitted :class:`~groundkit.contracts.Chunk` is
constructed as ``document.content[start:end]``, so the substring invariant
:class:`~groundkit.contracts.Chunk` itself enforces (``end - start ==
len(content)``) holds by construction, not by a downstream reassembly step
that could silently drift.

This also fixes ADR-0001 hazard 1: ARP's ``_hard_split`` recomputed
``start = end - overlap`` every iteration, which pins both ``start`` and
``end`` to the same values forever once ``end`` saturates at ``len(text)``
(``end - overlap < end`` is always true when ``overlap > 0``, so the
``start >= end`` guard never fires) — an infinite loop on any
separator-free text (base64, long URLs, minified code) once one exists.
Here the fallback advances by a fixed, strictly positive step
(``max(1, chunk_size - overlap)``) instead of recomputing from ``end``, so
progress is guaranteed regardless of overlap.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Final

from pydantic import ValidationError

from groundkit.config import ChunkingConfig
from groundkit.contracts import Chunk, Document
from groundkit.errors import ChunkingError

#: Hard-split always advances by at least this many characters per window,
#: even if ``chunk_size - overlap`` would otherwise be <= 0 — this is what
#: makes the fallback's progress strictly monotonic (ADR-0001 hazard 1).
_MIN_HARD_SPLIT_STEP: int = 1

#: File extensions routed to :class:`MarkdownChunker` by :class:`AutoChunker`.
MARKDOWN_EXTENSIONS: Final[tuple[str, ...]] = (".md", ".markdown")

_ATX_HEADING_RE: Final[re.Pattern[str]] = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*))?$")
_BACKTICK_FENCE_OPEN_RE: Final[re.Pattern[str]] = re.compile(r"^ {0,3}(`{3,})[^`]*$")
_TILDE_FENCE_OPEN_RE: Final[re.Pattern[str]] = re.compile(r"^ {0,3}(~{3,}).*$")


class RecursiveChunker:
    """Split documents into offset-addressed chunks via a separator cascade.

    Tries each separator in ``config.separators`` in order (default
    ``\\n\\n``, ``\\n``, ``. ``, `` ``, ``""``), merging split parts back into
    chunk-sized segments with overlap, and recursing with finer separators
    when a merged segment is still oversized. Falls back to a fixed-step
    character split when no separator is present in a segment at all.

    Satisfies :class:`~groundkit.ingestion.protocols.ChunkerProtocol`.
    """

    def chunk(self, document: Document, **kwargs: Any) -> list[Chunk]:
        """Split *document* into chunks.

        Args:
            document: Source document to split.
            **kwargs: Accepts an optional ``config`` keyword — a
                :class:`ChunkingConfig` (defaults are used when omitted or
                ``None``). Matches
                :class:`~groundkit.ingestion.protocols.ChunkerProtocol`'s
                ``**kwargs`` signature; no other keyword is recognized.

        Returns:
            Ordered list of :class:`Chunk` objects, ``chunk_index`` sequential
            from 0. Every chunk's ``content`` is exactly
            ``document.content[chunk.start_offset:chunk.end_offset]``.

        Raises:
            ChunkingError: If the ``config`` keyword is present but is not a
                :class:`ChunkingConfig`, or a computed chunk violates the
                offset/content invariant :class:`Chunk` enforces — the latter
                is a bug in this chunker, not a caller error, but reported as
                a typed error rather than a raw ``ValidationError`` (SPEC.md
                §2, fail closed).
        """
        cfg = self._resolve_config(kwargs)
        text = document.content
        spans = self._split_range(
            text, 0, len(text), cfg.separators, cfg.chunk_size, cfg.chunk_overlap
        )

        chunks: list[Chunk] = []
        for idx, (start, end) in enumerate(spans):
            try:
                chunks.append(
                    Chunk(
                        document_id=document.document_id,
                        chunk_index=idx,
                        content=text[start:end],
                        start_offset=start,
                        end_offset=end,
                        # `source` is seeded LAST so it always wins a key collision with
                        # caller-supplied metadata. `document.source` is the authoritative
                        # value used downstream (e.g. `metadata_filter={"source": ...}` on
                        # dense search); a caller-splatted `source` overwriting it here
                        # would make that filter, and any other metadata["source"] read,
                        # silently return wrong or zero results. Do not reorder this to
                        # `{"source": document.source, **document.metadata}` — that lets
                        # `Document.metadata` clobber the seeded value (GK-004).
                        metadata={**document.metadata, "source": document.source},
                    )
                )
            except ValidationError as exc:
                raise ChunkingError(
                    f"Invalid chunk span [{start}:{end}] for document {document.document_id}: {exc}"
                ) from exc
        return chunks

    @staticmethod
    def _resolve_config(kwargs: dict[str, Any]) -> ChunkingConfig:
        """Extract and validate the ``config`` keyword, defaulting when absent."""
        config = kwargs.get("config")
        if config is None:
            return ChunkingConfig()
        if not isinstance(config, ChunkingConfig):
            raise ChunkingError(
                f"chunk() 'config' keyword must be a ChunkingConfig, got {type(config).__name__}"
            )
        return config

    def _split_range(
        self,
        text: str,
        start: int,
        end: int,
        separators: list[str],
        chunk_size: int,
        overlap: int,
    ) -> list[tuple[int, int]]:
        """Return offset spans covering ``text[start:end]``.

        Each span is <= ``chunk_size`` characters except when a single
        indivisible unit (one separator-delimited part, or the un-splittable
        remainder after all separators are exhausted) is itself larger.
        Blank/whitespace-only spans are dropped.
        """
        if end <= start:
            return []
        if end - start <= chunk_size:
            return [(start, end)] if text[start:end].strip() else []

        for i, sep in enumerate(separators):
            if sep and text.find(sep, start, end) != -1:
                parts = self._part_offsets(text, start, end, sep)
                return self._merge_parts(
                    text, parts, len(sep), separators[i + 1 :], chunk_size, overlap
                )

        return self._hard_split(text, start, end, chunk_size, overlap)

    @staticmethod
    def _part_offsets(text: str, start: int, end: int, sep: str) -> list[tuple[int, int]]:
        """Return the offset span of each ``sep``-delimited part in ``[start, end)``.

        Equivalent to locating ``text[start:end].split(sep)`` positions
        without materializing the intermediate substring or the split parts:
        each returned span is contiguous with its neighbor separated only by
        ``sep``, so joining any consecutive run reconstructs the exact
        original substring.
        """
        parts: list[tuple[int, int]] = []
        pos = start
        sep_len = len(sep)
        while True:
            idx = text.find(sep, pos, end)
            if idx == -1:
                parts.append((pos, end))
                return parts
            parts.append((pos, idx))
            pos = idx + sep_len

    def _merge_parts(
        self,
        text: str,
        parts: list[tuple[int, int]],
        sep_len: int,
        next_separators: list[str],
        chunk_size: int,
        overlap: int,
    ) -> list[tuple[int, int]]:
        """Greedily merge consecutive parts into chunk_size-sized spans, with overlap.

        The oversized-neighbor branch below is not an optimization; without it a
        short leading part adjacent to a long one is stranded as its own chunk.
        For the ``heading\\n\\nlong body`` shape every markdown document has, the
        heading is a part of its own, the body exceeds ``chunk_size``, and the
        naive rule ("the incoming part would overflow, so flush what we have")
        emits the bare heading as a chunk. Measured on BEIR SciFact, that put
        21.8% of all chunks under 128 characters and cost 0.027 nDCG@10 against
        the same corpus indexed with this branch in place (paired bootstrap over
        300 queries, p = 0.0004) -- while also producing 19% *more* chunks to
        store, embed and hold in memory.
        """
        results: list[tuple[int, int]] = []
        current: list[tuple[int, int]] = []

        for part in parts:
            part_len = (part[1] - part[0]) + (sep_len if current else 0)
            if current and self._span_len(current) + part_len > chunk_size:
                carry = self._carry_overlap(current, sep_len, overlap)
                if not text[current[0][0] : current[-1][1]].strip():
                    # ``current`` is only separators and whitespace, which
                    # ``_part_offsets`` keeps as parts like any other. Both
                    # branches below are wrong for it: :meth:`_flush` would
                    # drop it (its own blank check), while folding it into
                    # ``part`` would *promote* it -- prepending the blank run
                    # to the part's first sub-chunk, so a leading indent or a
                    # run of newlines becomes a chunk whose only content is the
                    # punctuation that followed it, and every boundary after it
                    # shifts. Dropped instead, which is what happened before
                    # the fold existed.
                    current = []
                elif (part[1] - part[0]) > chunk_size or carry == current:
                    # Two ways flushing ``current`` alone would emit a chunk the
                    # next one wholly contains, which is duplication rather than
                    # chunking:
                    #
                    # 1. ``part`` overflows on its own, so :meth:`_flush`
                    #    re-splits it at a finer separator whatever we do.
                    #    Flushing first buys no smaller output; it only
                    #    guarantees ``current`` is emitted alone.
                    # 2. The overlap carry would retain *all* of ``current``, so
                    #    the next span starts exactly where this one does and the
                    #    chunk we are about to emit is its prefix.
                    #
                    # Folding ``part`` in instead lets the recursion place the
                    # accumulated text at the head of the first sub-chunk. The
                    # combined span always exceeds ``chunk_size`` here (that is
                    # what put us in this branch), so the flush below always
                    # recurses and ``_carry_after`` always clears.
                    current.append(part)
                    recursed = self._flush(
                        text, current, next_separators, chunk_size, overlap, results
                    )
                    current = self._carry_after(recursed, carry=[])
                    continue
                else:
                    # Reached only when ``current`` has content and neither
                    # fold condition applies. It must be an ``else``: the blank
                    # branch above leaves ``current`` empty, and ``_flush``
                    # indexes ``current[0]``.
                    recursed = self._flush(
                        text, current, next_separators, chunk_size, overlap, results
                    )
                    current = self._carry_after(recursed, carry=carry)
            current.append(part)

        if current:
            self._flush(text, current, next_separators, chunk_size, overlap, results)

        return results

    @staticmethod
    def _carry_after(recursed: bool, *, carry: list[tuple[int, int]]) -> list[tuple[int, int]]:
        """What to keep after a flush: ``carry``, or nothing if it recursed.

        **Overlap is applied once, by whoever emitted the chunks.** When
        :meth:`_flush` emits ``current`` directly, this loop owns the overlap
        and carries a tail forward. When ``current`` was oversized, ``_flush``
        recursed instead, and that recursion already applied overlap *within*
        the span it split -- so a tail carried on top of it re-emits text
        already covered. The next flush then begins inside the span just
        written, producing a chunk that runs backwards and contains one of its
        predecessors.

        This is one rule, and it was previously three guesses at it. The
        oversized branch cleared the carry by accident (a part larger than
        ``chunk_size`` also exceeds ``overlap``, so ``_carry_overlap`` returned
        nothing); the carry-retains-everything branch had to be taught to clear
        explicitly; and this branch -- the ordinary one, where ``current`` is
        merely oversized -- was still carrying across a recursion. Deciding
        from what ``_flush`` actually did, rather than from which branch called
        it, covers all three and anything shaped like them.
        """
        return [] if recursed else carry

    def _flush(
        self,
        text: str,
        current: list[tuple[int, int]],
        next_separators: list[str],
        chunk_size: int,
        overlap: int,
        results: list[tuple[int, int]],
    ) -> bool:
        """Emit the accumulated ``current`` span, recursing if still oversized.

        Returns:
            Whether it recursed. The caller needs this to decide the overlap
            carry: a recursion has already applied overlap inside the span it
            split, so carrying a tail on top of it re-emits covered text. See
            :meth:`_carry_after`, which is the only intended consumer.
        """
        seg_start, seg_end = current[0][0], current[-1][1]
        if seg_end - seg_start > chunk_size:
            results.extend(
                self._split_range(text, seg_start, seg_end, next_separators, chunk_size, overlap)
            )
            return True
        if text[seg_start:seg_end].strip():
            results.append((seg_start, seg_end))
        return False

    @staticmethod
    def _span_len(parts: list[tuple[int, int]]) -> int:
        """Length of the contiguous span covered by a run of adjacent parts."""
        return parts[-1][1] - parts[0][0]

    @staticmethod
    def _carry_overlap(
        current: list[tuple[int, int]], sep_len: int, overlap: int
    ) -> list[tuple[int, int]]:
        """Return the trailing parts of ``current`` to retain as overlap context."""
        if overlap <= 0 or not current:
            return []
        kept: list[tuple[int, int]] = []
        total = 0
        for part in reversed(current):
            total += (part[1] - part[0]) + sep_len
            if total > overlap:
                break
            kept.insert(0, part)
        return kept

    @staticmethod
    def _hard_split(
        text: str, start: int, end: int, chunk_size: int, overlap: int
    ) -> list[tuple[int, int]]:
        """Split ``text[start:end]`` by fixed-size windows when no separator applies.

        Advances by a strictly positive, fixed step
        (``max(1, chunk_size - overlap)``) each iteration instead of
        recomputing ``start`` from the previous window's ``end`` — the fix
        for ADR-0001 hazard 1 (see module docstring). This guarantees
        termination in ``O((end - start) / step)`` iterations regardless of
        ``overlap``, and covers ``[start, end)`` fully since ``step <=
        chunk_size`` leaves no gap between consecutive windows.
        """
        step = max(_MIN_HARD_SPLIT_STEP, chunk_size - overlap)
        spans: list[tuple[int, int]] = []
        pos = start
        while pos < end:
            window_end = min(pos + chunk_size, end)
            if text[pos:window_end].strip():
                spans.append((pos, window_end))
            if window_end >= end:
                break
            pos += step
        return spans


@dataclass(frozen=True)
class _MarkdownBlock:
    """A contiguous character span inside a Markdown section."""

    start: int
    end: int
    is_code: bool


@dataclass(frozen=True)
class _MarkdownSection:
    """One heading-delimited section parsed from a Markdown document."""

    start: int
    end: int
    heading_stack: tuple[tuple[int, str], ...]
    blocks: tuple[_MarkdownBlock, ...]


def _match_fence_open(line: str) -> tuple[str, int] | None:
    """Return ``(fence_char, fence_len)`` if *line* opens a fenced code block."""
    match = _BACKTICK_FENCE_OPEN_RE.match(line)
    if match is not None:
        fence = match.group(1)
        return ("`", len(fence))
    match = _TILDE_FENCE_OPEN_RE.match(line)
    if match is not None:
        fence = match.group(1)
        return ("~", len(fence))
    return None


def _is_fence_close(line: str, fence_char: str, min_len: int) -> bool:
    """Return ``True`` if *line* closes an active fenced code block."""
    idx = 0
    while idx < len(line) and idx < 3 and line[idx] == " ":
        idx += 1
    fence_start = idx
    while idx < len(line) and line[idx] == fence_char:
        idx += 1
    if idx - fence_start < min_len:
        return False
    return line[idx:].strip(" \t") == ""


def _match_atx_heading(line: str) -> tuple[int, str] | None:
    """Return ``(level, title)`` if *line* is an ATX heading (``#``..``######``)."""
    # Trailing blanks come off here, not in the pattern, which would backtrack over them.
    match = _ATX_HEADING_RE.match(line.rstrip(" \t"))
    if match is None:
        return None
    level = len(match.group(1))
    raw_title = match.group(2) or ""
    if not raw_title or all(ch == "#" for ch in raw_title):
        return (level, "")
    title = raw_title.strip(" \t")
    without_hashes = title.rstrip("#")
    if without_hashes.endswith((" ", "\t")):
        title = without_hashes.rstrip(" \t")
    return (level, title)


def _trim_line_breaks(text: str, start: int, end: int) -> tuple[int, int]:
    """Trim leading and trailing ``\\r``/``\\n`` from ``[start, end)``."""
    while start < end and text[start] in "\r\n":
        start += 1
    while end > start and text[end - 1] in "\r\n":
        end -= 1
    return start, end


def _parse_markdown_sections(text: str) -> list[_MarkdownSection]:
    """Parse ATX headings and fenced code blocks in a single line-offset pass.

    Never modifies *text*: every returned section and block carries exact
    character offsets into *text* for both LF and CRLF line endings.
    """
    sections: list[_MarkdownSection] = []
    heading_stack: list[tuple[int, str]] = []

    section_start: int | None = None
    section_stack: tuple[tuple[int, str], ...] = ()
    section_blocks: list[_MarkdownBlock] = []

    prose_start: int | None = None
    prose_end: int = 0

    in_fence = False
    fence_char = ""
    fence_len = 0
    fence_start = 0

    def _close_prose() -> None:
        nonlocal prose_start
        if prose_start is not None:
            section_blocks.append(_MarkdownBlock(prose_start, prose_end, is_code=False))
            prose_start = None

    def _flush_section(end_offset: int) -> None:
        nonlocal section_start, section_blocks
        _close_prose()
        if section_start is not None and end_offset > section_start:
            sections.append(
                _MarkdownSection(
                    start=section_start,
                    end=end_offset,
                    heading_stack=section_stack,
                    blocks=tuple(section_blocks),
                )
            )
        section_start = None
        section_blocks = []

    pos = 0
    for raw_line in text.splitlines(keepends=True):
        line_start = pos
        line_end = pos + len(raw_line)
        pos = line_end
        line = raw_line.rstrip("\r\n")

        if in_fence:
            if _is_fence_close(line, fence_char, fence_len):
                section_blocks.append(_MarkdownBlock(fence_start, line_end, is_code=True))
                in_fence = False
            continue

        fence_open = _match_fence_open(line)
        if fence_open is not None:
            if section_start is None:
                section_start = line_start
                section_stack = tuple(heading_stack)
            _close_prose()
            in_fence = True
            fence_char, fence_len = fence_open
            fence_start = line_start
            continue

        heading = _match_atx_heading(line)
        if heading is not None:
            _flush_section(line_start)
            level, title = heading
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            section_start = line_start
            section_stack = tuple(heading_stack)
            prose_start = line_start
            prose_end = line_end
            continue

        if section_start is None:
            section_start = line_start
            section_stack = tuple(heading_stack)
        if prose_start is None:
            prose_start = line_start
        prose_end = line_end

    if in_fence:
        section_blocks.append(_MarkdownBlock(fence_start, len(text), is_code=True))
    _flush_section(len(text))
    return sections


class MarkdownChunker:
    """Zero-dependency, offset-preserving Markdown chunker.

    Splits Markdown documents at ATX heading boundaries (``#`` through
    ``######``), keeps fenced code blocks (```` ``` ```` and ``~~~``) intact
    as atomic spans unless a single block exceeds ``config.chunk_size``, and
    delegates oversized sections or oversized code blocks to
    :class:`RecursiveChunker`.

    Each emitted chunk records the active heading hierarchy in its metadata
    (``heading_level`` and ``heading_path``) without mutating
    ``document.content`` or clobbering ``metadata["source"]``.

    Satisfies :class:`~groundkit.ingestion.protocols.ChunkerProtocol`.
    """

    def __init__(self) -> None:
        self._recursive = RecursiveChunker()

    def chunk(self, document: Document, **kwargs: Any) -> list[Chunk]:
        """Split *document* into heading-aware, offset-addressed chunks.

        Args:
            document: Source Markdown document to split.
            **kwargs: Accepts an optional ``config`` keyword — a
                :class:`ChunkingConfig` (defaults are used when omitted or
                ``None``).

        Returns:
            Ordered list of :class:`Chunk` objects, ``chunk_index`` sequential
            from 0. Every chunk's ``content`` is exactly
            ``document.content[chunk.start_offset:chunk.end_offset]``.

        Raises:
            ChunkingError: If ``config`` is not a :class:`ChunkingConfig` or a
                computed chunk violates :class:`Chunk` invariants.
        """
        cfg = RecursiveChunker._resolve_config(kwargs)
        text = document.content
        sections = _parse_markdown_sections(text)

        chunks: list[Chunk] = []
        chunk_idx = 0
        for section in sections:
            spans = self._split_section(text, section, cfg)
            for start, end in spans:
                chunk_metadata: dict[str, Any] = {**document.metadata}
                if section.heading_stack:
                    chunk_metadata["heading_level"] = section.heading_stack[-1][0]
                    path_parts = [title for _, title in section.heading_stack if title]
                    if path_parts:
                        chunk_metadata["heading_path"] = " > ".join(path_parts)
                # `source` is seeded LAST so it always wins a key collision (GK-004).
                chunk_metadata["source"] = document.source
                try:
                    chunks.append(
                        Chunk(
                            document_id=document.document_id,
                            chunk_index=chunk_idx,
                            content=text[start:end],
                            start_offset=start,
                            end_offset=end,
                            metadata=chunk_metadata,
                        )
                    )
                except ValidationError as exc:
                    raise ChunkingError(
                        f"Invalid chunk span [{start}:{end}] for document "
                        f"{document.document_id}: {exc}"
                    ) from exc
                chunk_idx += 1
        return chunks

    def _split_section(
        self,
        text: str,
        section: _MarkdownSection,
        cfg: ChunkingConfig,
    ) -> list[tuple[int, int]]:
        """Return offset spans for one Markdown section respecting atomic code blocks."""
        sec_start, sec_end = _trim_line_breaks(text, section.start, section.end)
        if sec_end <= sec_start or not text[sec_start:sec_end].strip():
            return []
        if sec_end - sec_start <= cfg.chunk_size:
            return [(sec_start, sec_end)]

        has_code = any(block.is_code for block in section.blocks)
        if not has_code:
            return self._recursive._split_range(
                text, sec_start, sec_end, cfg.separators, cfg.chunk_size, cfg.chunk_overlap
            )

        spans: list[tuple[int, int]] = []
        acc_start: int | None = None
        acc_end: int = 0

        def _flush_acc() -> None:
            nonlocal acc_start
            if acc_start is not None:
                if text[acc_start:acc_end].strip():
                    spans.append((acc_start, acc_end))
                acc_start = None

        for block in section.blocks:
            b_start, b_end = _trim_line_breaks(text, block.start, block.end)
            if b_end <= b_start or not text[b_start:b_end].strip():
                continue

            if acc_start is not None:
                if b_end - acc_start <= cfg.chunk_size:
                    acc_end = b_end
                    continue
                _flush_acc()

            if b_end - b_start <= cfg.chunk_size:
                acc_start = b_start
                acc_end = b_end
            else:
                spans.extend(
                    self._recursive._split_range(
                        text, b_start, b_end, cfg.separators, cfg.chunk_size, cfg.chunk_overlap
                    )
                )

        _flush_acc()
        return spans


class AutoChunker:
    """Route Markdown documents to :class:`MarkdownChunker` and others to :class:`RecursiveChunker`.

    Inspection uses ``document.metadata.get("file_extension")`` (case-insensitive
    match against :data:`MARKDOWN_EXTENSIONS`). Distinct type identity ensures
    ADR-0009 processing fingerprints distinguish ``auto``, ``markdown``, and
    ``recursive`` strategies.

    Satisfies :class:`~groundkit.ingestion.protocols.ChunkerProtocol`.
    """

    def __init__(self) -> None:
        self._markdown = MarkdownChunker()
        self._recursive = RecursiveChunker()

    def chunk(self, document: Document, **kwargs: Any) -> list[Chunk]:
        """Split *document* using Markdown or recursive chunking based on ``file_extension``."""
        ext = document.metadata.get("file_extension")
        if isinstance(ext, str) and ext.lower() in MARKDOWN_EXTENSIONS:
            return self._markdown.chunk(document, **kwargs)
        return self._recursive.chunk(document, **kwargs)
