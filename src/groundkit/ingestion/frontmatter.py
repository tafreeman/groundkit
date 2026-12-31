"""Zero-dependency flat scalar YAML frontmatter parser for Markdown documents.

Extracts leading ``---`` frontmatter key-value pairs into document metadata
without modifying or stripping ``document.content`` so character offsets in
``source_class="text"`` documents remain exact for citation verification.
"""

from __future__ import annotations

import json
import math
import re
from typing import Final

from groundkit.errors import IngestionError
from groundkit.utils.metadata import MetadataFilterValue, validate_custom_metadata

#: File extensions eligible for Markdown frontmatter extraction.
FRONTMATTER_EXTENSIONS: Final[tuple[str, ...]] = (".md", ".markdown")

_INT_RE: Final[re.Pattern[str]] = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_FLOAT_RE: Final[re.Pattern[str]] = re.compile(
    r"^[+-]?(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|[0-9]+[eE][+-]?[0-9]+)$"
)
_BOOL_TRUE: Final[frozenset[str]] = frozenset({"true", "True", "TRUE"})
_BOOL_FALSE: Final[frozenset[str]] = frozenset({"false", "False", "FALSE"})
_NULL_LITERALS: Final[frozenset[str]] = frozenset({"null", "Null", "NULL", "~"})
_NON_FINITE_LITERALS: Final[frozenset[str]] = frozenset(
    {".inf", "+.inf", "-.inf", ".nan", "inf", "+inf", "-inf", "nan"}
)
_BLOCK_SCALAR_INDICATORS: Final[frozenset[str]] = frozenset({"|", ">", "|-", ">-", "|+", ">+"})


def _parse_double_quoted(raw: str, *, source: str, line_no: int) -> str:
    """Parse a double-quoted YAML scalar, rejecting trailing garbage."""
    idx = 1
    escaped = False
    while idx < len(raw):
        ch = raw[idx]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            quoted = raw[: idx + 1]
            trailing = raw[idx + 1 :].strip()
            if trailing and not trailing.startswith("#"):
                raise IngestionError(
                    f"Malformed frontmatter in {source} line {line_no}: "
                    "unexpected trailing characters after closing quote"
                )
            try:
                decoded = json.loads(quoted)
            except json.JSONDecodeError as exc:
                raise IngestionError(
                    f"Malformed frontmatter in {source} line {line_no}: "
                    f"invalid double-quoted string ({exc.msg})"
                ) from exc
            if not isinstance(decoded, str):
                raise IngestionError(
                    f"Malformed frontmatter in {source} line {line_no}: expected string value"
                )
            return decoded
        idx += 1
    raise IngestionError(
        f"Malformed frontmatter in {source} line {line_no}: unterminated double-quoted string"
    )


def _parse_single_quoted(raw: str, *, source: str, line_no: int) -> str:
    """Parse a single-quoted YAML scalar (``''`` escapes a literal quote)."""
    idx = 1
    chars: list[str] = []
    while idx < len(raw):
        ch = raw[idx]
        if ch == "'":
            if idx + 1 < len(raw) and raw[idx + 1] == "'":
                chars.append("'")
                idx += 2
                continue
            trailing = raw[idx + 1 :].strip()
            if trailing and not trailing.startswith("#"):
                raise IngestionError(
                    f"Malformed frontmatter in {source} line {line_no}: "
                    "unexpected trailing characters after closing quote"
                )
            return "".join(chars)
        chars.append(ch)
        idx += 1
    raise IngestionError(
        f"Malformed frontmatter in {source} line {line_no}: unterminated single-quoted string"
    )


def _strip_unquoted_inline_comment(raw: str) -> str:
    """Remove an inline ``# ...`` comment preceded by horizontal whitespace."""
    for idx, ch in enumerate(raw):
        if ch == "#" and idx > 0 and raw[idx - 1] in {" ", "\t"}:
            return raw[:idx].rstrip(" \t")
    return raw.rstrip(" \t")


def _parse_scalar(raw_val: str, *, key: str, source: str, line_no: int) -> MetadataFilterValue:
    """Parse a single flat YAML scalar value, failing closed on unsupported forms."""
    val = raw_val.strip(" \t")
    if not val:
        raise IngestionError(
            f"Malformed frontmatter in {source} line {line_no}: "
            f"missing scalar value for key {key!r}"
        )
    if val[0] == '"':
        return _parse_double_quoted(val, source=source, line_no=line_no)
    if val[0] == "'":
        return _parse_single_quoted(val, source=source, line_no=line_no)

    val = _strip_unquoted_inline_comment(raw_val).strip(" \t")
    if not val:
        raise IngestionError(
            f"Malformed frontmatter in {source} line {line_no}: "
            f"missing scalar value for key {key!r}"
        )
    if val[0] in {"[", "{"}:
        raise IngestionError(
            f"Malformed frontmatter in {source} line {line_no}: "
            f"nested objects and arrays are not supported for key {key!r}"
        )
    if val in _BLOCK_SCALAR_INDICATORS:
        raise IngestionError(
            f"Malformed frontmatter in {source} line {line_no}: "
            f"multiline block scalars are not supported for key {key!r}"
        )
    if val in _NULL_LITERALS:
        raise IngestionError(
            f"Malformed frontmatter in {source} line {line_no}: "
            f"null value is not supported for key {key!r}"
        )
    if val.lower() in _NON_FINITE_LITERALS:
        raise IngestionError(
            f"Malformed frontmatter in {source} line {line_no}: "
            f"non-finite float value is not supported for key {key!r}"
        )
    if val in _BOOL_TRUE:
        return True
    if val in _BOOL_FALSE:
        return False
    if _INT_RE.fullmatch(val):
        return int(val)
    if _FLOAT_RE.fullmatch(val):
        parsed_float = float(val)
        if not math.isfinite(parsed_float):
            raise IngestionError(
                f"Malformed frontmatter in {source} line {line_no}: "
                f"float value for key {key!r} must be finite"
            )
        return parsed_float
    return val


def parse_frontmatter(
    content: str,
    *,
    source: str = "<string>",
) -> dict[str, MetadataFilterValue]:
    """Parse flat scalar key-value pairs from a leading ``---`` YAML block.

    Never mutates or strips *content*. Returns ``{}`` when *content* does not
    begin with a ``---`` delimiter line.

    Args:
        content: Raw decoded text of a Markdown file.
        source: Source identifier used in error messages.

    Returns:
        Validated dictionary of flat scalar metadata entries.

    Raises:
        IngestionError: If the frontmatter block is unterminated, contains
            malformed syntax, nested objects/arrays, duplicate keys, invalid
            metadata keys, reserved keys (``source``), or unsupported values.
    """
    lines = content.splitlines()
    if not lines or lines[0].rstrip(" \t") != "---":
        return {}

    closing_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].rstrip(" \t") in {"---", "..."}:
            closing_idx = idx
            break
    if closing_idx is None:
        raise IngestionError(f"Malformed frontmatter in {source}: missing closing '---' delimiter")

    parsed: dict[str, MetadataFilterValue] = {}
    for offset, line in enumerate(lines[1:closing_idx], start=2):
        stripped = line.strip(" \t")
        if not stripped or stripped.startswith("#"):
            continue
        if line[0] in {" ", "\t"}:
            raise IngestionError(
                f"Malformed frontmatter in {source} line {offset}: "
                "nested objects, arrays, and indented lines are not supported"
            )
        if stripped.startswith("- ") or stripped == "-":
            raise IngestionError(
                f"Malformed frontmatter in {source} line {offset}: "
                "arrays are not supported in frontmatter"
            )
        if ":" not in line:
            raise IngestionError(
                f"Malformed frontmatter in {source} line {offset}: expected 'key: value'"
            )
        raw_key, raw_val = line.split(":", 1)
        key = raw_key.strip(" \t")
        if key in parsed:
            raise IngestionError(
                f"Malformed frontmatter in {source} line {offset}: duplicate key {key!r}"
            )
        parsed[key] = _parse_scalar(raw_val, key=key, source=source, line_no=offset)

    try:
        return validate_custom_metadata(parsed, context=f"frontmatter in {source}")
    except ValueError as exc:
        raise IngestionError(str(exc)) from exc
