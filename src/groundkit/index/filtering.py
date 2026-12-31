"""Shared metadata filtering helper for lexical and dense indices.

Both :class:`~groundkit.index.bm25.BM25Index` and the vector stores in
:mod:`groundkit.index.dense` call :func:`matches_filter` so lexical, dense, and
hybrid retrieval enforce one identical matching rule.

Supports flat equality pairs (``{"key": value}``) as well as Chroma-compatible
field operators (``$eq``, ``$ne``, ``$gt``, ``$gte``, ``$lt``, ``$lte``,
``$in``, ``$nin``) and logical combinators (``$and``, ``$or``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any

from groundkit.utils.metadata import ORDERED_OPERATORS


def _is_number(value: Any) -> bool:
    """True for ``int`` or ``float`` values, strictly excluding ``bool``."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _strict_equal(actual: Any, expected: Any) -> bool:
    """Strict equality where ``bool`` never equals ``int`` or ``float``."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return isinstance(actual, bool) and isinstance(expected, bool) and actual is expected
    if _is_number(actual) and _is_number(expected):
        return bool(actual == expected)
    return type(actual) is type(expected) and bool(actual == expected)


def _matches_flat_value(stored: Any, wanted: Any) -> bool:
    """True if a stored value equals the one in a flat ``{"key": value}`` filter.

    A ``--filter`` value is always text, while frontmatter stores ``year: 2026``
    as a number and ``draft: true`` as a boolean. Text therefore also matches a
    stored number or boolean that is written the same way. ``$eq`` stays strict.
    """
    if _strict_equal(stored, wanted):
        return True
    return (
        isinstance(wanted, str)
        and isinstance(stored, bool | int | float)
        and json.dumps(stored) == wanted
    )


def _compare_ordered(actual: Any, expected: Any, op: str) -> bool:
    """Evaluate an ordered comparison (``$gt``, ``$gte``, ``$lt``, ``$lte``).

    Requires compatible numeric (``int``/``float``, excluding ``bool``) or
    ``str`` types. Non-finite ``NaN`` operands and incompatible types fail
    closed (return ``False``).
    """
    if _is_number(actual) and _is_number(expected):
        if (isinstance(actual, float) and math.isnan(actual)) or (
            isinstance(expected, float) and math.isnan(expected)
        ):
            return False
    elif not (isinstance(actual, str) and isinstance(expected, str)):
        return False

    if op == "$gt":
        return bool(actual > expected)
    if op == "$gte":
        return bool(actual >= expected)
    if op == "$lt":
        return bool(actual < expected)
    if op == "$lte":
        return bool(actual <= expected)
    return False


def _match_operator(metadata: Mapping[str, Any], key: str, op: str, target: Any) -> bool:
    """Evaluate one field operator against ``metadata[key]``."""
    if op == "$eq":
        return key in metadata and _strict_equal(metadata[key], target)
    if op == "$ne":
        return key not in metadata or not _strict_equal(metadata[key], target)
    if op == "$in":
        if key not in metadata or not isinstance(target, list):
            return False
        actual = metadata[key]
        return any(_strict_equal(actual, item) for item in target)
    if op == "$nin":
        if not isinstance(target, list):
            return False
        if key not in metadata:
            return True
        actual = metadata[key]
        return not any(_strict_equal(actual, item) for item in target)
    if op in ORDERED_OPERATORS:
        if key not in metadata:
            return False
        return _compare_ordered(metadata[key], target, op)
    return False


def _eval_expression(metadata: Mapping[str, Any], expr: Mapping[str, Any]) -> bool:
    """Evaluate a non-empty filter expression mapping against ``metadata``."""
    if not expr:
        return False
    for key, value in expr.items():
        if key == "$and":
            if not isinstance(value, list) or not value:
                return False
            if not all(
                isinstance(child, Mapping) and _eval_expression(metadata, child) for child in value
            ):
                return False
        elif key == "$or":
            if not isinstance(value, list) or not value:
                return False
            if not any(
                isinstance(child, Mapping) and _eval_expression(metadata, child) for child in value
            ):
                return False
        elif key.startswith("$"):
            return False
        elif isinstance(value, Mapping):
            if not value:
                return False
            for op, target in value.items():
                if not isinstance(op, str) or not _match_operator(metadata, key, op, target):
                    return False
        else:
            if key not in metadata or not _matches_flat_value(metadata[key], value):
                return False
    return True


def matches_filter(
    metadata: Mapping[str, Any],
    metadata_filter: Mapping[str, Any] | None,
) -> bool:
    """True if ``metadata`` satisfies ``metadata_filter``.

    The single filtering rule shared by lexical and vector indices:

    - ``None`` or ``{}`` matches everything (no-op).
    - Flat ``{"key": scalar}`` entries mean ``{"key": {"$eq": scalar}}``, except
      that text also matches a number or boolean written the same way.
    - Multiple keys in one mapping combine with logical AND.
    - Supported field operators: ``$eq``, ``$ne``, ``$gt``, ``$gte``, ``$lt``,
      ``$lte``, ``$in``, ``$nin``.
    - Supported logical combinators: ``$and``, ``$or`` (non-empty lists of
      filter expressions).
    - Strict type semantics: ``bool`` never compares equal to ``int``/``float``;
      ordered comparisons require compatible numeric or ``str`` types; missing
      keys fail closed on positive matches (``$eq``, ``$gt``, ``$gte``, ``$lt``,
      ``$lte``, ``$in``) and match negations (``$ne``, ``$nin``).

    Args:
        metadata: A chunk's metadata mapping.
        metadata_filter: Chroma-compatible filter expression, or ``None`` for no filter.

    Returns:
        Whether ``metadata`` satisfies ``metadata_filter``.
    """
    if not metadata_filter:
        return True
    return _eval_expression(metadata, metadata_filter)
