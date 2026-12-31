"""Shared equality-only metadata filtering helper for lexical and dense indices.

Both :class:`~groundkit.index.bm25.BM25Index` and the vector stores in
:mod:`groundkit.index.dense` call :func:`matches_filter` so lexical, dense, and
hybrid retrieval enforce one identical matching rule.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any


def _matches_value(stored: object, wanted: object) -> bool:
    """True if a stored metadata value equals the wanted one.

    A ``--filter`` value is always text, while frontmatter stores ``year: 2026``
    as a number and ``draft: true`` as a boolean. Text therefore also matches a
    stored number or boolean that is written the same way.
    """
    if stored == wanted:
        return True
    return (
        isinstance(wanted, str)
        and isinstance(stored, bool | int | float)
        and json.dumps(stored) == wanted
    )


def matches_filter(
    metadata: Mapping[str, Any],
    metadata_filter: Mapping[str, Any] | None,
) -> bool:
    """True if ``metadata`` contains every ``(key, value)`` pair in ``metadata_filter``.

    The single filtering rule shared by lexical and vector indices: a ``None``
    or empty filter matches everything (no-op), and a filter key absent from
    ``metadata`` never matches — there is no partial credit.

    Args:
        metadata: A chunk's metadata mapping.
        metadata_filter: Required key/value pairs, or ``None`` for no filter.

    Returns:
        Whether ``metadata`` satisfies ``metadata_filter``.
    """
    if not metadata_filter:
        return True
    return all(
        key in metadata and _matches_value(metadata[key], value)
        for key, value in metadata_filter.items()
    )
