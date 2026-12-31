"""Shared metadata key/value validation helpers for ingestion, service, and CLI.

Lives in the ``kernel`` layer (stdlib-only) so both ``core`` ingestion loaders
and the ``service``/``cli`` surfaces enforce one identical fail-closed contract
without violating package layer boundaries.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any, Final

#: Maximum number of key/value pairs permitted in a single ``metadata_filter``.
MAX_METADATA_FILTER_KEYS: Final[int] = 16

#: Maximum character length of each key in metadata or ``metadata_filter``.
MAX_METADATA_FILTER_KEY_LEN: Final[int] = 64

#: Maximum character length of each string value in metadata or ``metadata_filter``.
MAX_METADATA_FILTER_VALUE_LEN: Final[int] = 256

#: Allowed characters for a metadata key — ASCII letters, digits,
#: and the conservative separators ``.``, ``_``, ``-``.
METADATA_FILTER_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")

#: Metadata keys owned by GroundKit that callers and frontmatter may never overwrite.
RESERVED_METADATA_KEYS: Final[frozenset[str]] = frozenset({"source"})

#: Flat scalar value types accepted by ``SearchRequest.metadata_filter`` and custom metadata.
MetadataFilterValue = str | int | float | bool


def validate_metadata_filter(
    value: dict[str, MetadataFilterValue] | None,
) -> dict[str, MetadataFilterValue] | None:
    """Validate bounds and key charset for an equality-only ``metadata_filter``.

    Shared between :class:`~groundkit.service.schemas.SearchRequest` and the CLI
    so both surfaces enforce one identical fail-closed contract before any index
    is touched.

    Raises:
        ValueError: On too many keys, an empty/oversized/disallowed key, an
            oversized string value, or a non-finite float value.
    """
    if value is None:
        return None
    if len(value) > MAX_METADATA_FILTER_KEYS:
        raise ValueError(
            f"metadata_filter may contain at most {MAX_METADATA_FILTER_KEYS} keys, got {len(value)}"
        )
    for key, item in value.items():
        if not key or len(key) > MAX_METADATA_FILTER_KEY_LEN:
            raise ValueError(
                f"metadata_filter key length must be between 1 and {MAX_METADATA_FILTER_KEY_LEN}"
            )
        if not METADATA_FILTER_KEY_RE.fullmatch(key):
            raise ValueError(
                f"metadata_filter key {key!r} contains disallowed characters; "
                "allowed: ASCII letters, digits, '.', '_', '-'"
            )
        if isinstance(item, str) and len(item) > MAX_METADATA_FILTER_VALUE_LEN:
            raise ValueError(
                f"metadata_filter value for key {key!r} exceeds maximum length "
                f"of {MAX_METADATA_FILTER_VALUE_LEN}"
            )
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"metadata_filter float value for key {key!r} must be finite")
    return value


def validate_custom_metadata(
    value: Mapping[str, Any],
    *,
    context: str = "metadata",
) -> dict[str, MetadataFilterValue]:
    """Validate a custom metadata mapping fail-closed and return a fresh copy.

    Enforces the same key charset, key length, string value length, and finite
    float bounds as :func:`validate_metadata_filter`, plus rejects reserved
    keys (``source``) and non-scalar values.

    Args:
        value: Mapping of custom metadata key-value pairs.
        context: Human-readable label included in error messages.

    Returns:
        A new ``dict[str, MetadataFilterValue]`` containing the validated entries.

    Raises:
        ValueError: If *value* is not a mapping, contains a reserved/invalid
            key, or contains a non-scalar, oversized, or non-finite value.
    """
    if not isinstance(value, Mapping):
        raise ValueError(f"{context} must be a mapping, got {type(value).__name__}")

    validated: dict[str, MetadataFilterValue] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError(f"{context} keys must be strings, got {type(key).__name__}")
        if key in RESERVED_METADATA_KEYS:
            raise ValueError(
                f"{context} cannot set reserved key {key!r}: 'source' is managed by GroundKit"
            )
        if not key or len(key) > MAX_METADATA_FILTER_KEY_LEN:
            raise ValueError(
                f"{context} key length must be between 1 and {MAX_METADATA_FILTER_KEY_LEN}"
            )
        if not METADATA_FILTER_KEY_RE.fullmatch(key):
            raise ValueError(
                f"{context} key {key!r} contains disallowed characters; "
                "allowed: ASCII letters, digits, '.', '_', '-'"
            )
        if not isinstance(item, (str, int, float, bool)):
            raise ValueError(
                f"{context} value for key {key!r} must be a flat scalar "
                f"(str, int, float, or bool), got {type(item).__name__}"
            )
        if isinstance(item, str) and len(item) > MAX_METADATA_FILTER_VALUE_LEN:
            raise ValueError(
                f"{context} value for key {key!r} exceeds maximum length "
                f"of {MAX_METADATA_FILTER_VALUE_LEN}"
            )
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError(f"{context} float value for key {key!r} must be finite")
        validated[key] = item
    return validated
