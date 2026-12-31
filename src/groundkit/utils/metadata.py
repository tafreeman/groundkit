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

#: Maximum number of keys permitted in a single filter object.
MAX_METADATA_FILTER_KEYS: Final[int] = 16

#: Maximum character length of each key in metadata or ``metadata_filter``.
MAX_METADATA_FILTER_KEY_LEN: Final[int] = 64

#: Maximum character length of each string value in metadata or ``metadata_filter``.
MAX_METADATA_FILTER_VALUE_LEN: Final[int] = 256

#: Maximum logical nesting depth (``$and`` / ``$or`` levels) in ``metadata_filter``.
MAX_METADATA_FILTER_DEPTH: Final[int] = 4

#: Maximum total expression/operator nodes permitted across a ``metadata_filter`` tree.
MAX_METADATA_FILTER_NODES: Final[int] = 32

#: Maximum number of elements permitted in a ``$in`` or ``$nin`` list.
MAX_METADATA_FILTER_SET_SIZE: Final[int] = 32

#: Allowed characters for a metadata key — ASCII letters, digits,
#: and the conservative separators ``.``, ``_``, ``-``.
METADATA_FILTER_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")

#: Metadata keys owned by GroundKit that callers and frontmatter may never overwrite.
RESERVED_METADATA_KEYS: Final[frozenset[str]] = frozenset({"source"})

#: Logical combinators accepted at filter-expression level.
LOGICAL_OPERATORS: Final[frozenset[str]] = frozenset({"$and", "$or"})

#: Equality and negation field operators.
EQUALITY_OPERATORS: Final[frozenset[str]] = frozenset({"$eq", "$ne"})

#: Ordered comparison field operators.
ORDERED_OPERATORS: Final[frozenset[str]] = frozenset({"$gt", "$gte", "$lt", "$lte"})

#: Set-membership field operators.
SET_OPERATORS: Final[frozenset[str]] = frozenset({"$in", "$nin"})

#: All supported field-level operators.
FIELD_OPERATORS: Final[frozenset[str]] = EQUALITY_OPERATORS | ORDERED_OPERATORS | SET_OPERATORS

#: Scalar value types accepted by ``SearchRequest.metadata_filter`` and custom metadata.
MetadataFilterValue = str | int | float | bool


def _validate_scalar_value(item: Any, *, context: str) -> None:
    """Validate one scalar operand (``str | int | float | bool``)."""
    if not isinstance(item, (str, int, float, bool)):
        raise ValueError(
            f"metadata_filter {context} must be a string, number, or boolean, "
            f"got {type(item).__name__}"
        )
    if isinstance(item, str) and len(item) > MAX_METADATA_FILTER_VALUE_LEN:
        raise ValueError(
            f"metadata_filter {context} exceeds maximum length of {MAX_METADATA_FILTER_VALUE_LEN}"
        )
    if isinstance(item, float) and not math.isfinite(item):
        raise ValueError(f"metadata_filter float {context} must be finite")


def _validate_ordered_value(item: Any, *, context: str) -> None:
    """Validate one ordered operand (``str`` or finite ``int``/``float``, not ``bool``)."""
    if isinstance(item, bool) or not isinstance(item, (str, int, float)):
        raise ValueError(
            f"metadata_filter {context} requires a string or numeric value (not bool), "
            f"got {type(item).__name__}"
        )
    _validate_scalar_value(item, context=context)


def _validate_field_key(key: Any) -> str:
    """Validate a metadata field name."""
    if not isinstance(key, str):
        raise ValueError("metadata_filter keys must be strings")
    if not key or len(key) > MAX_METADATA_FILTER_KEY_LEN:
        raise ValueError(
            f"metadata_filter key length must be between 1 and {MAX_METADATA_FILTER_KEY_LEN}"
        )
    if not METADATA_FILTER_KEY_RE.fullmatch(key):
        raise ValueError(
            f"metadata_filter key {key!r} contains disallowed characters; "
            "allowed: ASCII letters, digits, '.', '_', '-'"
        )
    return key


def _validate_expression(
    expr: Any,
    *,
    depth: int,
    node_count: list[int],
    allow_empty: bool,
) -> None:
    """Recursively validate a filter expression dict with depth and node bounds."""
    if not isinstance(expr, dict):
        raise ValueError(f"metadata_filter expression must be a dict, got {type(expr).__name__}")
    if depth > MAX_METADATA_FILTER_DEPTH:
        raise ValueError(
            f"metadata_filter exceeds maximum nesting depth of {MAX_METADATA_FILTER_DEPTH}"
        )
    if not expr:
        if allow_empty:
            return
        raise ValueError("metadata_filter nested expression must not be empty")
    if len(expr) > MAX_METADATA_FILTER_KEYS:
        raise ValueError(
            f"metadata_filter may contain at most {MAX_METADATA_FILTER_KEYS} keys per object, "
            f"got {len(expr)}"
        )

    for key, item in expr.items():
        if not isinstance(key, str):
            raise ValueError("metadata_filter keys must be strings")
        if key.startswith("$"):
            if key not in LOGICAL_OPERATORS:
                raise ValueError(f"metadata_filter unknown or misplaced operator {key!r}")
            node_count[0] += 1
            if node_count[0] > MAX_METADATA_FILTER_NODES:
                raise ValueError(
                    f"metadata_filter exceeds maximum node count of {MAX_METADATA_FILTER_NODES}"
                )
            if not isinstance(item, list) or not item:
                raise ValueError(
                    f"metadata_filter logical operator {key!r} requires a non-empty list"
                )
            for child in item:
                _validate_expression(
                    child,
                    depth=depth + 1,
                    node_count=node_count,
                    allow_empty=False,
                )
            continue

        _validate_field_key(key)
        if isinstance(item, dict):
            if not item:
                raise ValueError(f"metadata_filter operator dict for key {key!r} must not be empty")
            if len(item) > MAX_METADATA_FILTER_KEYS:
                raise ValueError(
                    f"metadata_filter operator dict for key {key!r} may contain at most "
                    f"{MAX_METADATA_FILTER_KEYS} operators, got {len(item)}"
                )
            for op, operand in item.items():
                if not isinstance(op, str) or op not in FIELD_OPERATORS:
                    raise ValueError(
                        f"metadata_filter unknown or invalid operator {op!r} for key {key!r}"
                    )
                node_count[0] += 1
                if node_count[0] > MAX_METADATA_FILTER_NODES:
                    raise ValueError(
                        f"metadata_filter exceeds maximum node count of {MAX_METADATA_FILTER_NODES}"
                    )
                if op in EQUALITY_OPERATORS:
                    _validate_scalar_value(operand, context=f"value for {key!r}.{op}")
                elif op in ORDERED_OPERATORS:
                    _validate_ordered_value(operand, context=f"value for {key!r}.{op}")
                elif op in SET_OPERATORS:
                    if not isinstance(operand, list) or not operand:
                        raise ValueError(
                            f"metadata_filter operator {op!r} for key {key!r} "
                            "requires a non-empty list"
                        )
                    if len(operand) > MAX_METADATA_FILTER_SET_SIZE:
                        raise ValueError(
                            f"metadata_filter operator {op!r} for key {key!r} may contain at most "
                            f"{MAX_METADATA_FILTER_SET_SIZE} items, got {len(operand)}"
                        )
                    for elem in operand:
                        _validate_scalar_value(elem, context=f"element for {key!r}.{op}")
        else:
            node_count[0] += 1
            if node_count[0] > MAX_METADATA_FILTER_NODES:
                raise ValueError(
                    f"metadata_filter exceeds maximum node count of {MAX_METADATA_FILTER_NODES}"
                )
            _validate_scalar_value(item, context=f"value for key {key!r}")


def validate_metadata_filter(
    value: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate structure, operators, bounds, and key charset for ``metadata_filter``.

    Shared between :class:`SearchRequest` and the CLI so both surfaces enforce
    one identical fail-closed contract before any index is touched.

    Raises:
        ValueError: On unknown operators, invalid types, empty operator/logical
            containers, oversized keys/strings, non-finite floats, or expressions
            exceeding depth, node count, key count, or set size bounds.
    """
    if value is None:
        return None
    _validate_expression(value, depth=0, node_count=[0], allow_empty=True)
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
