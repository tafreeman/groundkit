"""Request and response models for the read-only service surface (ADR-0014).

Two rules govern this module, and both are load-bearing rather than stylistic.

**Reuse ``contracts.py`` wherever it already models the domain.** ``search``
returns the existing :class:`~groundkit.contracts.SearchResponse` unchanged, so
a client parsing ``grk search --json`` and one parsing the REST route parse the
same shape. Exactly two response wrappers are new, each because no contract
covers what it carries — see their docstrings, which record *why* rather than
asserting that it was necessary.

**No request model may carry provider or filesystem configuration.** There is
no ``base_url``, ``index_dir``, ``base_dir``, or ``embed_*`` field anywhere in
this module, and there must never be one: the service resolves all of that at
serve time, so a caller cannot reach it (ADR-0014 decision 6). Every model here
is frozen with ``extra="forbid"``, so an unknown field is a rejection rather
than a silently ignored one — the difference between a caller learning their
request was misunderstood and a caller believing a setting took effect.
"""

from __future__ import annotations

import math
import re
from typing import Final, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from groundkit.contracts import Citation, CollectionManifest
from groundkit.retrieval.search import MAX_QUERY_LEN, MAX_TOP_K, SearchMode

#: Maximum number of key/value pairs permitted in a single ``metadata_filter``.
MAX_METADATA_FILTER_KEYS: Final[int] = 16

#: Maximum character length of each key in ``metadata_filter``.
MAX_METADATA_FILTER_KEY_LEN: Final[int] = 64

#: Maximum character length of each string value in ``metadata_filter``.
MAX_METADATA_FILTER_VALUE_LEN: Final[int] = 256

#: Allowed characters for a ``metadata_filter`` key — ASCII letters, digits,
#: and the conservative separators ``.``, ``_``, ``-``.
METADATA_FILTER_KEY_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")

#: Flat scalar value types accepted by ``SearchRequest.metadata_filter``.
MetadataFilterValue = str | int | float | bool


def validate_metadata_filter(
    value: dict[str, MetadataFilterValue] | None,
) -> dict[str, MetadataFilterValue] | None:
    """Validate bounds and key charset for an equality-only ``metadata_filter``.

    Shared between :class:`SearchRequest` and the CLI so both surfaces enforce
    one identical fail-closed contract before any index is touched.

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


#: Outcome of re-reading a cited span from its source file.
#:
#: ``verified`` — the span read back from disk equals the indexed chunk.
#: ``drifted`` — the source resolved but no longer matches, or is now shorter
#: than the cited offsets.
#: ``unresolvable`` — the source escapes the containment root, cannot be read,
#: or is not valid UTF-8.
VerificationVerdict = Literal["verified", "drifted", "unresolvable"]


class SearchRequest(BaseModel):
    """A search over one collection.

    ``query`` and ``top_k`` carry real bounds rather than being validated in
    the handler, and that placement is what makes ADR-0014's error mapping
    correct. ``Retriever.search`` raises ``RetrievalError`` both for a caller
    error (empty query, out-of-range ``top_k``) and for a server-side index
    inconsistency, and the type does not distinguish them. Bounding here means
    the caller-error cases are rejected by schema validation before reaching
    the retriever, so the only ``RetrievalError`` that can surface from a
    handler is the inconsistency one — which is why it maps to a conflict
    rather than a bad request. Relax these bounds and that mapping silently
    becomes wrong.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(min_length=1, max_length=MAX_QUERY_LEN)
    collection: str = "default"
    top_k: int | None = Field(default=None, ge=1, le=MAX_TOP_K)
    mode: SearchMode = "bm25"
    rerank: bool = False
    metadata_filter: dict[str, MetadataFilterValue] | None = None

    @field_validator("metadata_filter")
    @classmethod
    def _check_metadata_filter(
        cls, value: dict[str, MetadataFilterValue] | None
    ) -> dict[str, MetadataFilterValue] | None:
        return validate_metadata_filter(value)


class FetchChunkRequest(BaseModel):
    """Fetch one chunk and re-verify its citation against the source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(min_length=1)
    collection: str = "default"


class IndexStatusRequest(BaseModel):
    """Report one collection's size and embedding identity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    collection: str = "default"


class ListCollectionsRequest(BaseModel):
    """No parameters.

    A model rather than ``None`` so every entry in the tool registry has a
    ``request_model`` to generate an MCP input schema from and to parse a REST
    body with. A uniform registry is what lets the parity tests compare sets
    instead of special-casing one operation, and ``extra="forbid"`` still
    means a caller who sends a field learns it was not understood.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)


class ChunkFetchResponse(BaseModel):
    """A chunk, its citation, and whether that citation still holds.

    New rather than reused, for a reason specific to each candidate.
    :class:`~groundkit.contracts.RetrievalResult` requires ``score`` with
    ``ge=0.0``; a fetch has no score, and supplying ``0.0`` would invent a
    number SPEC.md §2 forbids *and* drive ``is_high_confidence`` off a
    fabricated value. :class:`~groundkit.contracts.Chunk` carries no ``source``
    — only ``Document`` does (ADR-0006) — so it cannot express a citation. The
    real :class:`~groundkit.contracts.Citation` is therefore nested rather than
    restated field by field.

    ``content`` is the text read **from the source**, not the indexed copy, and
    is ``None`` unless the verdict is ``verified``. That is the point of the
    operation: ``search`` returns indexed text at speed, and this is the step a
    client performs on a hit it intends to quote. A non-``verified`` response
    is still HTTP 200 — a drifted source is an ordinary state of a live local
    corpus, and the verdict is the useful part of the answer — but it carries
    no text a caller could mistakenly attribute to the source.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str
    document_id: str
    chunk_index: int = Field(ge=0)
    citation: Citation
    verification: VerificationVerdict
    content: str | None = None
    detail: str | None = None


class IndexStatusResponse(BaseModel):
    """Collection size and embedding identity — never content or layout.

    Nests the real :class:`~groundkit.contracts.CollectionManifest` rather than
    projecting it: ``contracts.py`` already documents that model as identity
    minus operational settings, which is exactly the leak-safe subset a status
    surface needs, so reusing it means the safe subset is a contract instead of
    a hand-picked list that could drift.

    Deliberately absent: document sources, chunk content, queries, the index
    directory, the containment root, ``base_url``, and ``api_key_env``. SPEC.md
    §7 records that SQLite here is content-bearing data; a status endpoint that
    enumerated sources would be disclosing corpus layout to an unauthenticated
    reader.

    ``generation`` is ``None`` when the collection predates ADR-0013's marker,
    which is also when ``cache_enabled`` is ``False`` — surfaced so a degraded
    collection is visible directly rather than inferred from latency.

    The four ``retriever_*``/``rebuild_*`` fields are that same argument
    applied to the cache's *behaviour* rather than to its availability
    (ADR-0026). ``cache_enabled: true`` says the cache is switched on; it says
    nothing about whether it is hitting, and under a concurrent ``grk ingest``
    it can be on and hitting almost never. These counters make that visible
    instead of inferrable from latency. They describe this **process's** work
    against the collection, not the collection, so they reset when the
    registry evicts and reopens a runtime — see
    :class:`~groundkit.runtime.RebuildStats`.

    Adding them discloses nothing new. A rebuild happens exactly when the
    generation moved, and ``generation`` is already reported on this same
    response — a strictly finer-grained signal of the same write activity. No
    field here names a source, a query, a path, or a byte of content.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    collection: str
    document_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    embedding: CollectionManifest | None = None
    dense_search_available: bool = False
    generation: int | None = None
    cache_enabled: bool = True
    #: The selected collection's stamped ``PRAGMA user_version``, not the
    #: running build's constant. Below the build's current version (0 for a
    #: store that predates the stamp) the collection refuses writes until it
    #: is re-ingested into a fresh one.
    schema_version: int = Field(ge=0)
    #: Retriever acquires served by this process for this collection. The
    #: denominator: the cache-hit fraction is ``1 - retriever_rebuilds /
    #: retriever_acquires``, derived by the reader rather than stored here
    #: beside the two numbers that determine it.
    retriever_acquires: int = Field(default=0, ge=0)
    #: How many of those acquires had to rebuild the retriever — an O(corpus)
    #: BM25 rebuild holding the store lock the ingest writer also needs.
    retriever_rebuilds: int = Field(default=0, ge=0)
    #: Wall-clock seconds this process spent rebuilding, failed rebuilds
    #: included.
    rebuild_seconds_total: float = Field(default=0.0, ge=0.0)
    #: Duration of the most recent rebuild, or ``None`` if none has run.
    #: Reported next to the total because an average over the total hides the
    #: spike a single rebuild is.
    last_rebuild_seconds: float | None = Field(default=None, ge=0.0)
