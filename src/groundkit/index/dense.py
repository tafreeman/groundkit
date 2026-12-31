"""Dense vector index behind :class:`~groundkit.index.protocols.VectorStoreProtocol`
(Phase 3, ADR-0001, ADR-0004).

Two implementations land together, never separately (SPEC.md §5.3: "Metadata
filtering is implemented on both in-memory and LanceDB paths from the first
dense-store commit, with regression tests on both paths"):

- :class:`InMemoryVectorStore` — pure Python, no ``lancedb`` import. The
  dev/test double for offline work and CI where the optional ``dense``
  extra may be absent.
- :class:`LanceDBVectorStore` — persisted, backed by LanceDB. The
  ``lancedb``/``pyarrow`` import is lazy (see :func:`_import_lancedb`): a
  BM25-only install can still ``import groundkit.index.dense`` freely, and
  only *constructing* a :class:`LanceDBVectorStore` without the ``dense``
  extra installed raises a clear :class:`~groundkit.errors.StorageError`
  instead of a bare ``ImportError`` surfacing from deep inside this module.

Both implementations close two ported ARP defects (ADR-0001):

- **Hazard 3 — silent filter drop.** ARP's ``search`` accepted a filter
  argument via ``**kwargs`` and never read it; any call spelling, keyword or
  positional, silently returned unfiltered results. ``VectorStoreProtocol``
  already closes the spelling half of this (no ``**kwargs``, so a misspelled
  keyword is a ``TypeError`` at the call site) — the implementation half is
  this module's job: :func:`_matches_filter` is the single place a
  ``metadata_filter`` is ever applied, on both stores, with identical
  semantics (flat equality pairs and Chroma-compatible field/logical
  operators).
- **Hazard 5 — unescaped delete predicate.** LanceDB deletes through a SQL
  expression string built by the caller. ADR-0004 decision 6: a document ID
  is validated against a strict identifier pattern (:func:`_validate_document_id`,
  mirroring ``index/metadata.py``'s ``validate_collection_name`` in spirit) before
  it can reach :func:`_build_delete_predicate` — the single function that
  builds that string. Escaping is defence in depth, applied after
  validation, never the primary defence. Verified live against this repo's
  pinned LanceDB 0.37.1: ``t.delete("document_id = 'nope\\' OR \\'1\\'=\\'1'")``
  wipes every row in the table; the regression test in ``tests/test_dense.py``
  asserts that input cannot reach a predicate at all.

**Filter-then-truncate.** Filtering a vector search result *after* asking
the backend for ``top_k`` nearest neighbors returns fewer than ``top_k``
whenever some of those neighbors don't match the filter — a silently short
result set, which SPEC.md §5.3 and ADR-0001 hazard 3 both call a defect, not
a quirk. Both stores over-fetch instead: when ``metadata_filter`` is given,
every stored vector's similarity is scored (:class:`InMemoryVectorStore`
already does this — it is a linear scan by construction) and the filter is
applied *before* truncating to ``top_k``, so a ``top_k`` slice is only ever
short when fewer than ``top_k`` chunks actually match. This is the same
"correctness over cleverness, revisit if it's ever measured to matter"
tradeoff ``index/bm25.py`` already accepts for its O(corpus) rebuild
(ADR-0002) — filtered dense search costs O(corpus) instead of O(log corpus)
per query; unfiltered search stays a cheap top-k vector query.

**Score mapping.** LanceDB reports a *distance*, not a similarity, and
``RetrievalResult.score`` is ``Field(ge=0.0)`` (contracts.py). Both stores
compute cosine similarity and then floor it at zero via :func:`_clamp_score`
— similarity is queried from LanceDB as ``1 - cosine_distance`` (verified
live: an identical vector pair reports ``_distance == 0.0``, orthogonal
reports ``1.0``, opposite reports ``2.0``, matching ``distance = 1 -
similarity``), or computed directly in :func:`_cosine_similarity` for the
in-memory path. A negative similarity (near-opposite vectors) floors to
``0.0`` rather than crashing the contract or being silently coerced —
ranking order among genuinely relevant, positive-similarity results is
unaffected; only the below-zero tail collapses to a shared floor.

**Determinism.** Ties are broken by ascending ``Chunk.content_hash``, the
exact convention ``index/bm25.py`` already pins (its module docstring: tied
scores fall back to insertion order only for two byte-identical chunks,
which share a hash and can't be told apart by content alone). Both stores
reconstruct full :class:`~groundkit.contracts.Chunk` objects internally
(from stored rows, for LanceDB) specifically so this tie-break key and
Pydantic's own offset/length re-validation come "for free" at read time.

**No citation building here.** ``search`` returns ``(Chunk, score)`` pairs,
exactly as ``BM25Index.search`` does, and leaves the document-source join to
``retrieval/search.py``. This is a correctness requirement, not symmetry for
its own sake.

``ingestion/chunking.py`` does seed every chunk's metadata with its
document's source (``metadata={"source": document.source, ...}``), so a
store *could* read ``source`` from ``chunk.metadata``. It must not. That
value is a snapshot taken at chunk time, while ``documents.source`` in
SQLite is the durable truth (ADR-0002) that ``Retriever.search`` already
joins against and fails closed on. Re-ingest a document from a new path and
the two disagree — a dense hit would cite the stale path while a BM25 hit
for the same document cites the current one, in a single response. Routing
both seams through the same join makes that divergence unrepresentable.

It also keeps fusion simple: Wave C's RRF consumes two lists of the same
shape, and the source join happens once, after fusion, on the surviving
results.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
from collections.abc import Collection
from functools import partial
from pathlib import Path
from typing import Any, Final

from groundkit.contracts import Chunk, CollectionManifest
from groundkit.errors import StorageError
from groundkit.index.filtering import matches_filter as _matches_filter
from groundkit.index.protocols import MetadataStoreProtocol, VectorStoreProtocol

#: Score floor: cosine similarity is clamped to this before it ever reaches
#: RetrievalResult, which requires score >= 0.0 (contracts.py).
_MIN_SCORE: Final[float] = 0.0

#: LanceDB distance metric. Cosine, not the client default (L2) — see the
#: module docstring's "Score mapping" section for the verified distance
#: formula this choice implies.
_DISTANCE_METRIC: Final[str] = "cosine"

#: Fixed vector column name across the schema, row construction, and query.
_VECTOR_COLUMN: Final[str] = "vector"

#: Columns projected by :meth:`LanceDBVectorStore._build_query`.
#: Omits :data:`_VECTOR_COLUMN` so ``.to_list()`` never deserializes stored
#: embeddings that downstream filtering and :func:`_chunk_from_row` discard.
#: ``_distance`` is listed explicitly because LanceDB 0.42 deprecates implicit
#: auto-projection when ``.select()`` is used. Keep in sync with
#: :func:`_build_schema` and :func:`_chunk_from_row`.
_SEARCH_PROJECTION_COLUMNS: Final[tuple[str, ...]] = (
    "chunk_id",
    "document_id",
    "chunk_index",
    "content",
    "start_offset",
    "end_offset",
    "metadata",
    "_distance",
)

#: Default LanceDB table name when a caller doesn't pick one.
_DEFAULT_TABLE_NAME: Final[str] = "chunks"

#: Allowed characters for a document ID reaching a LanceDB delete predicate:
#: ASCII letters, digits, and the conservative separators ``-``, ``_``, ``.``
#: — the same character class ``index/metadata.py``'s ``_COLLECTION_NAME_PATTERN``
#: uses for collection names, applied here in the same spirit (ADR-0004
#: decision 6). The default ``Chunk.document_id`` (``uuid.uuid4().hex``)
#: always satisfies this; a caller-supplied custom document ID outside this
#: set is rejected before it can reach a predicate, in either store — see
#: the module docstring's "Hazard 5" section.
_DOCUMENT_ID_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_add_shapes(chunks: list[Chunk], embeddings: list[list[float]]) -> int | None:
    """Validate one ``add()`` call's shape; shared by both store implementations.

    Every chunk's ``document_id`` is validated here too, at the write
    boundary, because :meth:`delete` validates it as well
    (:func:`_validate_document_id`, ADR-0001 hazard 5) and the two must agree
    on what is storable. ``Chunk.document_id`` is a plain ``str``, so a
    custom loader supplying something outside ``_DOCUMENT_ID_PATTERN``
    (``tenant/doc``, say) used to ingest cleanly and only fail later, on the
    first replace or prune that tried to delete it — leaving a collection
    whose vectors could never be maintained or removed through the protocol.
    Rejecting it on the way in fails closed at the boundary that can still
    do something about it, and keeps the accepted-id set identical on both
    store implementations, which share this function.

    Args:
        chunks: Chunks passed to ``add()``.
        embeddings: Embeddings passed to ``add()``, expected one per chunk.

    Returns:
        The uniform embedding width for this call, or ``None`` if both lists
        are empty (a legal no-op ``add()``).

    Raises:
        StorageError: ``chunks`` and ``embeddings`` differ in length, the
            embeddings in this call are not all the same width, or a chunk
            carries a ``document_id`` that could never be deleted.
    """
    if len(chunks) != len(embeddings):
        raise StorageError(
            f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) must have the same length"
        )
    for chunk in chunks:
        _validate_document_id(chunk.document_id)
    if not embeddings:
        return None
    width = len(embeddings[0])
    for vector in embeddings:
        if len(vector) != width:
            raise StorageError(
                "all embeddings in one add() call must share one width; got widths "
                f"{width} and {len(vector)}"
            )
    return width


def _dimension_mismatch_error(what: str, got: int, expected: int) -> StorageError:
    """Build the (identically worded, across both stores) dimension-mismatch error."""
    return StorageError(
        f"{what} width {got} does not match this store's established width {expected}"
    )


def _clamp_score(similarity: float) -> float:
    """Floor a raw cosine similarity at 0.0 to satisfy ``RetrievalResult.score >= 0.0``.

    Args:
        similarity: Cosine similarity, mathematically in ``[-1.0, 1.0]``.

    Returns:
        ``similarity`` unchanged if non-negative, else ``0.0``.
    """
    return max(_MIN_SCORE, similarity)


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two equal-length vectors.

    Args:
        a: First vector.
        b: Second vector, same length as ``a``.

    Returns:
        The cosine similarity, or ``0.0`` (never a ``ZeroDivisionError``) if
        either vector has zero magnitude — an all-zero embedding carries no
        directional information, so "no similarity" is the only defensible
        answer.

    Note:
        Documented divergence from :class:`LanceDBVectorStore`, and one that
        depends on the installed LanceDB (verified live): on 0.18-0.27 a
        zero-magnitude stored vector is returned from a cosine-metric search
        at similarity 0.0, matching this function's guard; from 0.29 (0.28
        does not resolve) through the pinned 0.37.1 it is silently *excluded*
        from results entirely. The supported range spans both, so callers
        can rely only on the shared contract: a zero vector is never scored
        above 0.0, and when ``top_k`` covers every row it is returned last.
        It is NOT guaranteed to rank below real matches at small ``top_k``:
        on 0.18-0.27 LanceDB reports its distance as NaN, sorts NaN first and
        truncates to ``top_k`` before :func:`_sort_by_score` runs, so
        ``top_k=1`` returns the zero vector instead of the real match
        (verified on 0.18.0 and 0.27.0; 0.29+ return the real match). A
        genuinely all-zero embedding essentially never occurs from a real
        embedding model, so this is left as a documented backend-specific
        edge case rather than worked around by computing norms outside
        LanceDB to force parity.
    """
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _sort_by_score(scored: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    """Sort ``(chunk, score)`` pairs by descending score, ties broken content-first.

    Ties break on ``(content_hash, chunk_index)``, matching ADR-0005
    decision 3 and ``retrieval/fusion.py``. ``content_hash`` alone is not a
    total order — duplicate content shares a hash — and unlike
    ``index/bm25.py``, whose remaining ties fall back to a deterministic
    insertion order (its postings are rebuilt from SQLite in a fixed order),
    this sort is fed by LanceDB row order, which carries no such guarantee.
    Duplicate content could therefore rank backend-dependently here.
    ``chunk_index`` removes that, leaving unordered only genuinely identical
    content at the same position in different documents, where the choice is
    unobservable in the results.
    """
    return sorted(scored, key=lambda pair: (-pair[1], pair[0].content_hash, pair[0].chunk_index))


def _validate_document_id(document_id: str) -> None:
    """Validate that ``document_id`` is safe to interpolate into a delete predicate.

    Applied identically by both stores (ADR-0004 decision 6): even though
    :class:`InMemoryVectorStore` deletes by plain equality and builds no
    predicate at all, using the same strict validation on both paths keeps
    their behavior identical for the same input, and rejecting a malformed
    ID loudly surfaces a caller bug (this repo's own ID generation,
    ``uuid.uuid4().hex``, always satisfies this pattern) rather than
    silently no-op deleting.

    Args:
        document_id: Candidate document ID.

    Raises:
        StorageError: ``document_id`` is empty or whitespace-only, contains
            a null byte, or contains characters outside
            ``_DOCUMENT_ID_PATTERN`` (letters, digits, ``-``, ``_``, ``.``) —
            which, in particular, excludes quote characters, whitespace, and
            SQL operators, closing ADR-0001 hazard 5.
    """
    if "\0" in document_id:
        raise StorageError("document_id must not contain a null byte")
    if not document_id.strip():
        raise StorageError("document_id must not be empty or whitespace-only")
    if not _DOCUMENT_ID_PATTERN.fullmatch(document_id):
        raise StorageError(
            f"document_id {document_id!r} contains characters outside the allowed set "
            "(letters, digits, '-', '_', '.'); refusing to build a delete predicate from it"
        )


def _build_delete_predicate(document_id: str) -> str:
    """Build a LanceDB delete predicate for ``document_id`` — the ONE place this happens.

    Validation (:func:`_validate_document_id`) is the primary defence:
    called first, so a hostile ID never reaches the f-string below at all.
    The subsequent quote-doubling is defence in depth only, per ADR-0004's
    explicit rejection of "escape rather than validate" as the primary
    strategy — it is a no-op given the validated character set, which
    already excludes ``'``, but keeps this function safe even if the
    validation pattern is ever loosened without re-reading this docstring.

    Args:
        document_id: The document ID to delete.

    Returns:
        A SQL-expression predicate string, e.g. ``"document_id = 'abc123'"``.

    Raises:
        StorageError: Via :func:`_validate_document_id`.
    """
    _validate_document_id(document_id)
    escaped = document_id.replace("'", "''")
    return f"document_id = '{escaped}'"


def _build_delete_many_predicate(document_ids: list[str]) -> str:
    """Build a LanceDB delete predicate for multiple ``document_ids``.

    Every ID is validated via :func:`_validate_document_id` before reaching
    the SQL expression, deduplicated in input order.
    """
    unique_ids: list[str] = []
    seen: set[str] = set()
    for doc_id in document_ids:
        _validate_document_id(doc_id)
        if doc_id not in seen:
            seen.add(doc_id)
            unique_ids.append(doc_id)
    if len(unique_ids) == 1:
        escaped = unique_ids[0].replace("'", "''")
        return f"document_id = '{escaped}'"
    literals = ", ".join(f"'{doc_id.replace(chr(39), chr(39) * 2)}'" for doc_id in unique_ids)
    return f"document_id IN ({literals})"


class InMemoryVectorStore:
    """Pure-Python in-memory vector store — the dev/test double (ADR-0001 promote decision).

    No ``lancedb`` import anywhere in this class; safe to use in a BM25-only
    install. Every ``search`` is an exhaustive linear scan over all stored
    vectors — by construction, not an optimization to revisit, since that
    is what makes its filter-then-truncate behavior trivially correct (see
    the module docstring). Appropriate for the corpus sizes this repo
    targets pre-Phase-6 scale work, matching ``index/bm25.py``'s identical
    O(corpus) tradeoff.

    Satisfies :class:`~groundkit.index.protocols.VectorStoreProtocol`.
    """

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        self._dimensions: int | None = None

    async def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Store chunks with their embeddings.

        Args:
            chunks: Chunks to store.
            embeddings: One embedding per chunk, same order.

        Raises:
            StorageError: ``chunks``/``embeddings`` length mismatch, embeddings
                in this call are not all the same width, or that width
                disagrees with a width already established by an earlier
                ``add()`` call on this store.
        """
        width = _validate_add_shapes(chunks, embeddings)
        if width is None:
            return
        if self._dimensions is not None and width != self._dimensions:
            raise _dimension_mismatch_error("embedding", width, self._dimensions)
        self._dimensions = width
        self._chunks.extend(chunks)
        self._vectors.extend(embeddings)

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return the most similar chunks, most similar first.

        The exhaustive scan runs in a worker thread, not on the caller's
        event loop. This method was ``async def`` with no ``await`` in its
        body: an ``await`` on it therefore never yielded, and a pure-Python
        cosine over every stored vector ran to completion before any other
        coroutine got the loop back. That is the same defect
        :meth:`~groundkit.retrieval.search.Retriever._bm25_search` documents,
        on the other always-in-process store.

        The ``(chunk, vector)`` pairing is materialized *here*, on the
        calling thread, and only the scoring is dispatched. :meth:`add`
        extends the two backing lists in two separate statements, so a
        worker thread that zipped them itself could observe the first
        extended and the second not — turning a benign interleaving into a
        ``strict=True`` length mismatch. Pairing before dispatch keeps the
        snapshot exactly as consistent as the fully-inline version was,
        and it is cheap next to what moves: tuple construction per chunk
        versus a full-width dot product per chunk.

        Args:
            query_embedding: The query vector.
            top_k: Maximum number of results.
            metadata_filter: Keep only chunks whose metadata satisfies the
                Chroma-compatible filter expression; ``None`` means no filter.
                Applied before truncating to ``top_k`` (see the module
                docstring's "Filter-then-truncate" section) so a filtered
                search still returns ``top_k`` results whenever that many
                chunks match.

        Returns:
            Up to ``top_k`` ``(chunk, score)`` pairs,
            ranked by descending score, ties broken by ascending
            ``Chunk.content_hash``. ``top_k <= 0`` or an empty store
            returns ``[]``.

        Raises:
            StorageError: ``query_embedding``'s width disagrees with this
                store's established width.
        """
        if top_k <= 0 or not self._chunks:
            return []
        if self._dimensions is not None and len(query_embedding) != self._dimensions:
            raise _dimension_mismatch_error(
                "query embedding", len(query_embedding), self._dimensions
            )

        entries = list(zip(self._chunks, self._vectors, strict=True))
        return await asyncio.to_thread(
            self._score_sync, entries, query_embedding, top_k, metadata_filter
        )

    @staticmethod
    def _score_sync(
        entries: list[tuple[Chunk, list[float]]],
        query_embedding: list[float],
        top_k: int,
        metadata_filter: dict[str, Any] | None,
    ) -> list[tuple[Chunk, float]]:
        """Blocking filter-score-sort over a pre-paired snapshot.

        Run only via ``asyncio.to_thread`` from :meth:`search`, matching the
        ``_sync`` convention :class:`LanceDBVectorStore` uses below. Static
        and snapshot-taking rather than reading ``self``, so nothing it
        touches can be mutated by the loop thread while it runs.
        """
        scored: list[tuple[Chunk, float]] = []
        for chunk, vector in entries:
            if not _matches_filter(chunk.metadata, metadata_filter):
                continue
            scored.append((chunk, _clamp_score(_cosine_similarity(query_embedding, vector))))

        ranked = _sort_by_score(scored)
        return ranked[:top_k]

    async def delete(self, document_id: str) -> int:
        """Delete all vectors for ``document_id``.

        Args:
            document_id: The document whose chunks should be removed.

        Returns:
            The number of vectors actually removed (counted, not assumed).

        Raises:
            StorageError: ``document_id`` fails :func:`_validate_document_id`.
        """
        _validate_document_id(document_id)
        kept_chunks: list[Chunk] = []
        kept_vectors: list[list[float]] = []
        removed = 0
        for chunk, vector in zip(self._chunks, self._vectors, strict=True):
            if chunk.document_id == document_id:
                removed += 1
            else:
                kept_chunks.append(chunk)
                kept_vectors.append(vector)
        self._chunks = kept_chunks
        self._vectors = kept_vectors
        return removed

    async def delete_many(self, document_ids: list[str]) -> int:
        """Delete all vectors for every id in ``document_ids`` in one pass.

        Raises:
            StorageError: Any ID fails :func:`_validate_document_id`.
        """
        for doc_id in document_ids:
            _validate_document_id(doc_id)
        if not document_ids:
            return 0
        targets = set(document_ids)
        kept_chunks: list[Chunk] = []
        kept_vectors: list[list[float]] = []
        removed = 0
        for chunk, vector in zip(self._chunks, self._vectors, strict=True):
            if chunk.document_id in targets:
                removed += 1
            else:
                kept_chunks.append(chunk)
                kept_vectors.append(vector)
        self._chunks = kept_chunks
        self._vectors = kept_vectors
        return removed


def _import_lancedb() -> tuple[Any, Any]:
    """Import ``lancedb`` and ``pyarrow`` on demand.

    Never called at module import time — only when a :class:`LanceDBVectorStore`
    is actually opened — so ``import groundkit.index.dense`` never requires
    the optional ``dense`` extra.

    Returns:
        The ``lancedb`` and ``pyarrow`` modules.

    Raises:
        StorageError: Either dependency is not importable.
    """
    try:
        import lancedb
        import pyarrow as pa  # type: ignore[import-untyped]  # pyarrow ships no py.typed marker
    except ImportError as exc:
        raise StorageError(
            "LanceDBVectorStore requires the optional 'dense' extra: install with "
            "`pip install groundkit[dense]` (provides lancedb and pyarrow)"
        ) from exc
    return lancedb, pa


def _build_schema(pa_module: Any, dimensions: int) -> Any:
    """Build the fixed-width pyarrow schema for a fresh LanceDB table.

    Stores the full chunk shape, not just the vector — ``content``,
    offsets, and JSON-encoded ``metadata`` all round-trip so
    :func:`_chunk_from_row` can reconstruct a complete, re-validated
    :class:`~groundkit.contracts.Chunk` without a metadata-store join (see
    the module docstring's "No metadata-store join" section).
    """
    return pa_module.schema(
        [
            pa_module.field(_VECTOR_COLUMN, pa_module.list_(pa_module.float32(), dimensions)),
            pa_module.field("chunk_id", pa_module.string()),
            pa_module.field("document_id", pa_module.string()),
            pa_module.field("chunk_index", pa_module.int64()),
            pa_module.field("content", pa_module.string()),
            pa_module.field("start_offset", pa_module.int64()),
            pa_module.field("end_offset", pa_module.int64()),
            pa_module.field("metadata", pa_module.string()),
        ]
    )


def _infer_dimensions(table: Any) -> int:
    """Read the vector column's fixed width from an already-open table's schema."""
    field = table.schema.field(_VECTOR_COLUMN)
    return int(field.type.list_size)


def _row_from_chunk(chunk: Chunk, vector: list[float]) -> dict[str, Any]:
    """Build one LanceDB row dict from a chunk and its embedding."""
    return {
        _VECTOR_COLUMN: vector,
        "chunk_id": chunk.chunk_id,
        "document_id": chunk.document_id,
        "chunk_index": chunk.chunk_index,
        "content": chunk.content,
        "start_offset": chunk.start_offset,
        "end_offset": chunk.end_offset,
        "metadata": json.dumps(chunk.metadata),
    }


def _chunk_from_row(
    row: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
) -> Chunk:
    """Reconstruct a :class:`Chunk` from a persisted LanceDB row.

    Every field :func:`_row_from_chunk` writes round-trips exactly, so
    ``Chunk``'s own offset/length validators re-verify integrity on every
    read instead of trusting the stored bytes blindly (the same
    "verifiable, not asserted" spirit ``retrieval/citations.py`` applies to
    citations).

    Args:
        row: Raw row dictionary returned by LanceDB.
        metadata: Optional pre-parsed metadata dictionary. When provided,
            skips a redundant ``json.loads(row["metadata"])`` call while still
            running full ``Chunk`` metadata validation.
    """
    return Chunk(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        chunk_index=row["chunk_index"],
        content=row["content"],
        start_offset=row["start_offset"],
        end_offset=row["end_offset"],
        metadata=json.loads(row["metadata"]) if metadata is None else metadata,
    )


class LanceDBVectorStore:
    """Persisted vector store backed by LanceDB (ADR-0001 adapt decision).

    Construct via :meth:`open`, not directly — mirrors
    ``index/metadata.py``'s ``SQLiteMetadataStore.open()`` convention. All
    LanceDB calls are synchronous; every one is run via ``asyncio.to_thread``
    and serialized through one ``asyncio.Lock`` held across the awaited
    call, for the same reason ``SQLiteMetadataStore`` does this: concurrent
    coroutines can genuinely run these calls on different threads
    simultaneously, and the underlying table object is not documented as
    safe for that.

    Satisfies :class:`~groundkit.index.protocols.VectorStoreProtocol`.
    """

    def __init__(
        self,
        db: Any,
        pa_module: Any,
        table_name: str,
        table: Any,
        dimensions: int | None,
    ) -> None:
        self._db = db
        self._pa = pa_module
        self._table_name = table_name
        self._table = table
        self._dimensions = dimensions
        self._lock = asyncio.Lock()

    @classmethod
    async def open(
        cls, db_path: str | Path, table_name: str = _DEFAULT_TABLE_NAME
    ) -> LanceDBVectorStore:
        """Open (creating if absent) the LanceDB-backed store at ``db_path``.

        Args:
            db_path: Directory LanceDB should use for this collection's
                table(s). Created on first write if it does not exist.
            table_name: Table name within that directory.

        Returns:
            A ready-to-use store. If a table named ``table_name`` already
            exists at ``db_path`` (a prior session's data), it is opened
            and this store's dimensions are inferred from its schema;
            otherwise the table is created lazily on the first :meth:`add`.

        Raises:
            StorageError: The optional ``dense`` extra (``lancedb``,
                ``pyarrow``) is not installed, or the LanceDB connection
                could not be opened.
        """
        lancedb, pa = _import_lancedb()

        def _open_sync() -> tuple[Any, Any, int | None]:
            db = lancedb.connect(str(db_path))
            try:
                table = db.open_table(table_name)
            except ValueError:
                # LanceDB raises ValueError, not a missing-file OSError, for
                # "no table with this name yet" — verified live against the
                # pinned 0.37.1 client. Treated as "create lazily on add()",
                # not an error.
                table = None
            dimensions = _infer_dimensions(table) if table is not None else None
            return db, table, dimensions

        try:
            db, table, dimensions = await asyncio.to_thread(_open_sync)
        except OSError as exc:
            raise StorageError(f"failed to open LanceDB store at {db_path}") from exc
        return cls(db, pa, table_name, table, dimensions)

    def _create_table_sync(self, dimensions: int) -> Any:
        """Blocking table creation; run only via ``asyncio.to_thread``."""
        schema = _build_schema(self._pa, dimensions)
        return self._db.create_table(self._table_name, schema=schema)

    async def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Store chunks with their embeddings.

        Creates the backing table on the first call, with a schema fixed to
        this call's embedding width — LanceDB tables are fixed-width, so
        every later ``add()`` must agree with it.

        Args:
            chunks: Chunks to store.
            embeddings: One embedding per chunk, same order.

        Raises:
            StorageError: ``chunks``/``embeddings`` length mismatch, embeddings
                in this call are not all the same width, or that width
                disagrees with this store's already-established width.
        """
        width = _validate_add_shapes(chunks, embeddings)
        if width is None:
            return

        rows = [
            _row_from_chunk(chunk, vector) for chunk, vector in zip(chunks, embeddings, strict=True)
        ]
        async with self._lock:
            if self._table is None:
                self._table = await asyncio.to_thread(self._create_table_sync, width)
                self._dimensions = width
            elif self._dimensions is not None and width != self._dimensions:
                raise _dimension_mismatch_error("embedding", width, self._dimensions)
            await asyncio.to_thread(self._table.add, rows)

    def _build_query(self, query_embedding: list[float], limit: int, *, exhaustive: bool) -> Any:
        """Build the LanceDB query :meth:`search` runs — the ONE place it is built.

        :meth:`explain_search` calls this too, so a query-plan check inspects
        the query the app actually executes rather than a hand-written copy
        that could drift from it (a different metric, a missing limit).

        Args:
            query_embedding: The query vector.
            limit: Rows to request.
            exhaustive: Bypass any ANN index and score every row exactly.
                Set for filtered searches: an ANN index probes only some
                partitions, so ``limit=count_rows`` would return a *subset*
                of the table (a fraction that varies with the index's
                partitions and training run; see
                ``test_filtered_search_scores_every_row_even_with_an_index``),
                and filter-then-truncate would silently come back short. No
                index exists today, so this changes nothing now; it keeps
                that guarantee true once one does.
        """
        query = (
            self._table.search(query_embedding, vector_column_name=_VECTOR_COLUMN)
            .metric(_DISTANCE_METRIC)
            .select(list(_SEARCH_PROJECTION_COLUMNS))
            .limit(limit)
        )
        if exhaustive:
            query = query.bypass_vector_index()
        return query

    def _search_sync(
        self, query_embedding: list[float], limit: int, *, exhaustive: bool
    ) -> list[dict[str, Any]]:
        """Blocking LanceDB vector search; run only via ``asyncio.to_thread``."""
        rows: list[dict[str, Any]] = self._build_query(
            query_embedding, limit, exhaustive=exhaustive
        ).to_list()
        return rows

    async def _resolve_fetch_limit(
        self, top_k: int, metadata_filter: dict[str, Any] | None
    ) -> tuple[int, bool]:
        """Return ``(rows to request, exhaustive?)`` for a search; caller holds the lock.

        Shared by :meth:`search` and :meth:`explain_search` so the two can
        never disagree about which query shape a given call produces.
        """
        # `not metadata_filter`, not `is None`: _matches_filter treats an
        # empty dict as a no-op that matches everything, so treating {}
        # as "filtering enabled" here would pay the O(N) count_rows
        # over-fetch to apply a filter that cannot remove anything. The
        # two must agree on what counts as a filter.
        if not metadata_filter:
            return top_k, False
        return int(await asyncio.to_thread(self._table.count_rows)), True

    async def explain_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> str:
        """Return LanceDB's physical plan for exactly the query :meth:`search` would run.

        Built through :meth:`_resolve_fetch_limit` and :meth:`_build_query`,
        the same two calls :meth:`search` makes, so the plan cannot describe
        a different query than the app executes.

        Raises:
            StorageError: The table does not exist yet, ``query_embedding``'s
                width disagrees with this store's established width, or the
                call is one :meth:`search` answers with ``[]`` without running
                any query (``top_k <= 0``, or a filtered search on an empty
                table). There is no plan to report for those, and inventing
                one would describe a scan that never happens.
        """
        async with self._lock:
            if self._table is None:
                raise StorageError("cannot explain a search on a store with no table yet")
            if self._dimensions is not None and len(query_embedding) != self._dimensions:
                raise _dimension_mismatch_error(
                    "query embedding", len(query_embedding), self._dimensions
                )
            if top_k <= 0:
                raise StorageError(
                    f"top_k must be positive to explain a search; search(top_k={top_k}) "
                    "returns [] without running a query"
                )
            limit, exhaustive = await self._resolve_fetch_limit(top_k, metadata_filter)
            if limit <= 0:
                raise StorageError(
                    "search would return [] without running a query (empty table); "
                    "there is no plan to explain"
                )
            query = self._build_query(query_embedding, limit, exhaustive=exhaustive)
            plan: str = await asyncio.to_thread(query.explain_plan, True)
        return plan

    async def vector_index_stats(self, index_name: str | None = None) -> tuple[str, int] | None:
        """``(distance_type, unindexed_rows)`` for a vector-column index, or ``None``.

        ``distance_type`` is lower-cased (``"cosine"``, ``"l2"``, ...).
        ``unindexed_rows`` counts rows added after the index was built: they
        are scored by brute force and unioned with the ANN results — correct,
        but a growing flat-scanned tail. Incremental ingest produces exactly
        this.

        With ``index_name`` the stats are that index's, or ``None`` when no
        vector-column index has that name. Without it they are those of the
        *first-listed* vector index, which is arbitrary when several exist;
        callers that must judge the index a query actually used should name
        it (see :func:`assert_search_uses_vector_index`).
        """
        all_stats = await self.vector_index_stats_by_name()
        if index_name is not None:
            return all_stats.get(index_name)
        return next(iter(all_stats.values()), None)

    async def vector_index_stats_by_name(self) -> dict[str, tuple[str, int]]:
        """``{index_name: (distance_type, unindexed_rows)}`` for every vector-column index.

        Insertion order is ``list_indices()`` order. Empty when there is no
        table or no index on the vector column.
        """
        result: dict[str, tuple[str, int]] = {}
        async with self._lock:
            if self._table is None:
                return result
            indices = await asyncio.to_thread(self._table.list_indices)
            for index in indices:
                if _VECTOR_COLUMN in index.columns:
                    stats = await asyncio.to_thread(self._table.index_stats, index.name)
                    result[index.name] = (
                        str(stats.distance_type).lower(),
                        int(stats.num_unindexed_rows),
                    )
        return result

    async def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Return the most similar chunks, most similar first.

        Args:
            query_embedding: The query vector.
            top_k: Maximum number of results.
            metadata_filter: Keep only chunks whose metadata satisfies the
                Chroma-compatible filter expression; ``None`` means no filter.
                When set, every stored row is fetched and filtered in Python
                before truncating to ``top_k`` (see the module docstring's
                "Filter-then-truncate" section) — metadata is an opaque
                JSON blob column here, not structured columns, so pushing
                an arbitrary filter into a LanceDB ``WHERE`` predicate would
                mean building that predicate from caller-controlled values,
                the exact class of hazard ADR-0004 decision 6 exists to
                close for document IDs. Over-fetching and filtering in
                Python avoids ever constructing one.

        Returns:
            Up to ``top_k`` ``(chunk, score)`` pairs,
            ranked by descending score, ties broken by ascending
            ``Chunk.content_hash``. ``top_k <= 0`` or an empty/absent table
            returns ``[]``.

        Raises:
            StorageError: ``query_embedding``'s width disagrees with this
                store's established width.
        """
        if top_k <= 0:
            return []

        async with self._lock:
            if self._table is None:
                return []
            if self._dimensions is not None and len(query_embedding) != self._dimensions:
                raise _dimension_mismatch_error(
                    "query embedding", len(query_embedding), self._dimensions
                )
            fetch_limit, exhaustive = await self._resolve_fetch_limit(top_k, metadata_filter)
            if fetch_limit <= 0:
                return []
            rows = await asyncio.to_thread(
                partial(self._search_sync, exhaustive=exhaustive), query_embedding, fetch_limit
            )

        return await asyncio.to_thread(
            self._filter_and_rank_rows_sync, rows, top_k, metadata_filter
        )

    @staticmethod
    def _filter_and_rank_rows_sync(
        rows: list[dict[str, Any]],
        top_k: int,
        metadata_filter: dict[str, Any] | None,
    ) -> list[tuple[Chunk, float]]:
        """Blocking filter, score, rank, and top-k ``Chunk`` materialization.

        Run only via ``asyncio.to_thread`` from :meth:`search` after releasing
        ``self._lock``. Filters raw LanceDB rows before constructing validated
        :class:`~groundkit.contracts.Chunk` models so discarded rows never pay
        Pydantic's ``json.dumps``/``copy.deepcopy`` metadata isolation cost and
        the asyncio event loop stays unblocked.
        """
        if top_k <= 0 or not rows:
            return []

        candidates: list[tuple[dict[str, Any], dict[str, Any] | None, float, str, int]] = []
        for row in rows:
            parsed_metadata: dict[str, Any] | None = None
            if metadata_filter:
                parsed_metadata = json.loads(row["metadata"])
                if not _matches_filter(parsed_metadata, metadata_filter):
                    continue
            score = _clamp_score(1.0 - float(row["_distance"]))
            content_hash = hashlib.sha256(str(row["content"]).encode()).hexdigest()
            candidates.append((row, parsed_metadata, score, content_hash, int(row["chunk_index"])))

        candidates.sort(key=lambda item: (-item[2], item[3], item[4]))
        return [
            (_chunk_from_row(row, metadata=parsed_metadata), score)
            for row, parsed_metadata, score, _, _ in candidates[:top_k]
        ]

    async def delete(self, document_id: str) -> int:
        """Delete all vectors for ``document_id``.

        Args:
            document_id: The document whose chunks should be removed.

        Returns:
            The number of vectors actually removed, computed by counting
            rows before and after the delete (counted, not assumed) — never
            read off LanceDB's own delete-result object, which is not
            guaranteed present across this repo's supported ``lancedb``
            version range (``>=0.18,<1``).

        Raises:
            StorageError: ``document_id`` fails :func:`_validate_document_id`
                (ADR-0004 decision 6 — validated before it can reach
                :func:`_build_delete_predicate`).
        """
        predicate = _build_delete_predicate(document_id)
        async with self._lock:
            if self._table is None:
                return 0
            before = await asyncio.to_thread(self._table.count_rows)
            await asyncio.to_thread(self._table.delete, predicate)
            after = await asyncio.to_thread(self._table.count_rows)
        return int(before) - int(after)

    async def delete_many(self, document_ids: list[str]) -> int:
        """Delete all vectors for every id in ``document_ids`` in one table delete.

        Raises:
            StorageError: Any ID fails :func:`_validate_document_id`.
        """
        if not document_ids:
            return 0
        predicate = _build_delete_many_predicate(document_ids)
        async with self._lock:
            if self._table is None:
                return 0
            before = await asyncio.to_thread(self._table.count_rows)
            await asyncio.to_thread(self._table.delete, predicate)
            after = await asyncio.to_thread(self._table.count_rows)
        return int(before) - int(after)


async def verify_dense_side_present(
    store: MetadataStoreProtocol,
    vector_store: VectorStoreProtocol,
    dimensions: int,
    *,
    manifest: CollectionManifest | None,
) -> None:
    """Fail closed when a dense-bound collection has lost its vectors.

    The dense analogue of the incremental skip key's blind spot. SQLite is
    the durable truth for documents and chunks (ADR-0002) and its
    ``content_hash`` decides what gets re-indexed — but that hash records
    only whether the *content* changed, never whether the vectors derived
    from it still exist. A collection whose SQLite file persisted while its
    vectors did not therefore reports every document as unchanged, re-embeds
    nothing, and returns nothing from the dense side, permanently and with
    no error: exactly the silent-absence class SPEC.md §2 fails closed
    against.

    Two ways to reach that state. The library one is pairing an
    :class:`InMemoryVectorStore` with a file-backed
    :class:`~groundkit.index.metadata.SQLiteMetadataStore`, where the dense
    side empties on every restart by construction (the ``grk`` CLI cannot:
    it wires :class:`LanceDBVectorStore` unconditionally). The operational
    one, and the likelier one, is the collection's ``.lance`` directory
    being deleted, moved, or restored from a backup that omitted it.

    ADR-0004's manifest is what makes the check unambiguous: it is written
    on the collection's *first dense write*, so a bound manifest proves
    vectors once existed. Manifest bound + documents in SQLite + an empty
    vector store is a lost dense side, and is distinguishable from the
    legitimate cases — an unbound manifest means the collection was only
    ever BM25-only (whose upgrade path is the documented no-backfill
    limitation, not a defect), and no documents means an empty collection.

    Emptiness is probed with ``search(top_k=1)`` rather than a count: a
    dense search never drops zero-scored results, so an empty result means
    an empty store, and this needs no addition to
    :class:`~groundkit.index.protocols.VectorStoreProtocol`.

    Args:
        store: The collection's metadata store.
        vector_store: The dense store paired with it.
        dimensions: Embedding width, used to shape the probe vector.
        manifest: The collection's manifest as the caller last read it, or
            ``None`` if it has none — keyword-only, and deliberately passed
            in rather than read here. Every caller reaches this function
            immediately after ``store.verify_manifest``, which returns the
            manifest it checked; reusing that value keeps the whole
            open/ingest preamble reasoning about one manifest snapshot. A
            second read here could observe a *newly* bound manifest whose
            first vectors have not landed yet and report a healthy
            collection as a lost dense side.

    Raises:
        StorageError: The collection is manifest-bound and holds documents,
            but its vector store is empty.
    """
    if manifest is None:
        return
    sources = await store.get_document_sources()
    if not sources:
        return

    # A unit vector rather than zeros: cosine similarity is undefined
    # against a zero-magnitude query.
    probe = [1.0] + [0.0] * (dimensions - 1)
    if await vector_store.search(probe, top_k=1):
        return

    raise StorageError(
        f"Dense side is empty for a collection bound to an embedding identity with "
        f"{len(sources)} document(s) still in SQLite. The vectors were lost while the "
        "metadata store survived (an ephemeral vector store paired with a persisted "
        "SQLite store, or a deleted/moved LanceDB directory). Refusing to continue: "
        "the incremental skip gate would report every document unchanged, re-embed "
        "nothing, and return nothing from the dense side, silently. Rebuild the "
        "collection, or restore the vector store alongside its SQLite file."
    )


#: Plan operator LanceDB emits when a search is served by an ANN index.
#: Its absence means the whole table was brute-force scored.
_ANN_PLAN_MARKER: Final[str] = "ANNSubIndex"
#: The marker only counts as a plan *operator*: at the start of a plan line.
#: A bare substring match is fooled by the dataset URI the plan prints, so a
#: collection named ``ANNSubIndex`` would make an unindexed scan look healthy.
_ANN_OPERATOR_RE: Final[re.Pattern[str]] = re.compile(rf"^\s*{_ANN_PLAN_MARKER}:", re.MULTILINE)

#: One ANN operator line of a plan, e.g. ``ANNSubIndex: name=old, k=5, ...``
#: (LanceDB 0.40). The group is everything after ``name=`` -- or ``None`` when
#: the operator prints no name -- and is resolved against the table's actual
#: index names by :func:`_plan_index_names`, never cut at a delimiter: index
#: names may contain spaces or commas, and a cut-short ``old extra`` would
#: otherwise be read as a different index that happens to be named ``old``.
_ANN_OPERATOR_LINE_RE: Final[re.Pattern[str]] = re.compile(
    rf"^\s*{_ANN_PLAN_MARKER}:\s*(?:name=(.*))?$", re.MULTILINE
)


def _plan_index_names(plan: str, known: Collection[str]) -> tuple[set[str], list[str]]:
    """``(indexes the plan's ANN operators resolve to, operators that resolve to none)``.

    An operator resolves to a known index only when its ``name=`` text is that
    name exactly, followed by the end of the line or the next field's comma,
    and to *no other* known name: two candidates (``a`` and ``a, k=5``, say)
    is ambiguous, not a pick. An operator printing no name is unresolved
    here; the caller decides whether a sole index makes that unambiguous.
    """
    resolved: set[str] = set()
    unresolved: list[str] = []
    for match in _ANN_OPERATOR_LINE_RE.finditer(plan):
        text = match.group(1)
        if text is None:
            unresolved.append("<unnamed>")
            continue
        text = text.rstrip()
        candidates = [n for n in known if text == n or text.startswith(n + ",")]
        if len(candidates) == 1:
            resolved.add(candidates[0])
        else:
            unresolved.append(text)
    return resolved, unresolved


class VectorIndexFallbackError(StorageError):
    """An unfiltered dense search would not be served by the vector index.

    Raised by :func:`assert_search_uses_vector_index`. A flat scan returns
    correct results, so nothing else notices: latency grows with the corpus
    and no test or log line fails. This error is the loud version.
    """


async def assert_search_uses_vector_index(
    store: LanceDBVectorStore,
    query_embedding: list[float],
    top_k: int = 5,
    *,
    max_unindexed_rows: int = 0,
) -> str:
    """Fail loudly unless :meth:`LanceDBVectorStore.search` would use the ANN index.

    Checks the plan of the query the app actually runs (via
    :meth:`LanceDBVectorStore.explain_search`), not a hand-written one. Three
    conditions must hold:

    1. The vector index, if any, was built for the query's cosine metric.
       Checked from the index's own stats, not the plan, because a mismatch
       fails differently across the supported LanceDB range: 0.37 logs a
       warning and brute-force scans, but 0.18 *uses* an L2 index for a
       cosine query and ranks results by the wrong metric — verified live,
       and the plan line there does not name the metric at all.
    2. The plan contains an ANN index operator. It will not when no index
       exists, or on a metric mismatch under newer LanceDB.
    3. At most ``max_unindexed_rows`` rows sit outside the index. Rows added
       after the index was built are brute-force scored and unioned in, so
       a stale index degrades gradually rather than all at once.

    With several indexes on the vector column, metric and staleness are judged
    from the index the plan *names* (``ANNSubIndex: name=...``), not from the
    first one ``list_indices()`` returns: LanceDB serves a query from the
    first-created index but lists them alphabetically, so the two can differ.
    A plan that names no parseable index, several, or one the table does not
    list is refused rather than guessed at.

    Only the unfiltered path is checked. A filtered search is an exhaustive
    scan by design (see the module docstring's "Filter-then-truncate"
    section and :meth:`LanceDBVectorStore._build_query`).

    The plan and the index stats are read under separate lock acquisitions,
    so a concurrent ``add()`` can land between them and the two can describe
    slightly different table states. That is harmless for a diagnostic
    meant to run against a quiescent collection (CI, a deploy gate).

    Args:
        store: An opened LanceDB store with a populated table.
        query_embedding: A representative query vector of the store's width.
        top_k: The ``top_k`` the app searches with.
        max_unindexed_rows: Unindexed-row allowance before the check fails.

    Returns:
        The verified plan, for logging.

    Raises:
        VectorIndexFallbackError: Either condition above fails. The message
            carries the full plan.
        StorageError: The store has no table, the query width is wrong,
            ``top_k`` is not positive, or ``max_unindexed_rows`` is negative.
            These are invalid inputs, never a fallback verdict: a negative
            allowance would report zero unindexed rows as stale.
    """
    if max_unindexed_rows < 0:
        raise StorageError(f"max_unindexed_rows must be >= 0, got {max_unindexed_rows}")
    plan = await store.explain_search(query_embedding, top_k=top_k)
    all_stats = await store.vector_index_stats_by_name()
    if not all_stats:
        raise VectorIndexFallbackError(
            "Dense search would brute-force scan every row instead of using a vector "
            f"index: no index exists on the {_VECTOR_COLUMN!r} column. Plan:\n{plan}"
        )
    if _ANN_OPERATOR_RE.search(plan) is None:
        # No ANN operator, so no index served the query and no single index's
        # stats can be attributed to it. With several indexes, name them all.
        described = "; ".join(
            f"{name!r}: metric {metric!r}, {rows} unindexed row(s)"
            for name, (metric, rows) in all_stats.items()
        )
        wrong = [n for n, (metric, _) in all_stats.items() if metric != _DISTANCE_METRIC]
        if wrong:
            raise VectorIndexFallbackError(
                f"Vector index {wrong[0]!r} on {_VECTOR_COLUMN!r} was built for metric "
                f"{all_stats[wrong[0]][0]!r}, but search queries with {_DISTANCE_METRIC!r} "
                f"(all indexes: {described}). Depending on the LanceDB version this either "
                "brute-force scans every row or ranks results by the wrong metric. Rebuild "
                f"the index with {_DISTANCE_METRIC!r}. Plan:\n{plan}"
            )
        raise VectorIndexFallbackError(
            f"Vector index(es) exist on {_VECTOR_COLUMN!r} ({described}) but the query plan "
            f"has no {_ANN_PLAN_MARKER} operator, so search is not served by them. Plan:\n" + plan
        )
    # An ANN operator is present. Judge the index the plan names, never the
    # first-listed one: with several indexes on the column those can differ,
    # and a fresh bystander would vouch for a stale index actually in use.
    resolved, unresolved = _plan_index_names(plan, all_stats)
    if len(all_stats) == 1 and not resolved and unresolved == ["<unnamed>"] * len(unresolved):
        # A plan that prints no index name (older supported LanceDB releases
        # may not) is still unambiguous when the column has exactly one index:
        # that is the only index an ANN operator could have read. Refusing here
        # would fail every single-index deployment on such a release.
        resolved, unresolved = set(all_stats), []
    used = sorted(resolved)
    if unresolved or len(used) != 1:
        raise VectorIndexFallbackError(
            f"Cannot tell which vector index serves the query: the plan names "
            f"{used + unresolved or 'no parseable index'} while the column's indexes are "
            f"{sorted(all_stats)}. Refusing to judge metric and staleness from a "
            f"guessed index. Plan:\n{plan}"
        )
    stats = all_stats[used[0]]
    if stats[0] != _DISTANCE_METRIC:
        raise VectorIndexFallbackError(
            f"Vector index {used[0]!r} on {_VECTOR_COLUMN!r} was built for metric "
            f"{stats[0]!r}, but search queries with {_DISTANCE_METRIC!r}. Depending on "
            "the LanceDB version this either brute-force scans every row or ranks "
            f"results by the wrong metric. Rebuild the index with {_DISTANCE_METRIC!r}. "
            f"Plan:\n{plan}"
        )
    unindexed = stats[1]
    if unindexed > max_unindexed_rows:
        raise VectorIndexFallbackError(
            f"Vector index {used[0]!r} is stale: {unindexed} row(s) are outside it and are "
            f"brute-force scanned on every search (allowance: {max_unindexed_rows}). "
            f"Rebuild or optimize the index. Plan:\n{plan}"
        )
    return plan
