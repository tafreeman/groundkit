"""Persisted BM25 lexical index (Phase 1). Library choice justified in an ADR.

Ported from ARP's ``agentic_v2.rag.retrieval.BM25Index`` (ADR-0001: pure-Python
BM25, promoted near-verbatim — zero deps, already pinned by ARP's behavioral
tests). Two deliberate changes for groundkit's layering:

- :meth:`BM25Index.search` returns ``(Chunk, score)`` pairs instead of
  constructing ``RetrievalResult`` directly. ``RetrievalResult.source`` has
  no counterpart on ``Chunk`` (only ``Document`` carries the source path/URL),
  so assembling a citation-bearing result means joining against the metadata
  store — that join is the retrieval layer's job, not this module's.
- :meth:`BM25Index.from_store` rebuilds a fresh in-memory index from
  :class:`~groundkit.index.metadata.SQLiteMetadataStore` (ADR-0002): SQLite
  is the durable truth for chunks; BM25 postings are never pickled to disk.
"""

from __future__ import annotations

import asyncio
import heapq
import logging
import math
import re
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from groundkit.index.filtering import matches_filter

if TYPE_CHECKING:
    from groundkit.contracts import Chunk
    from groundkit.index.protocols import MetadataStoreProtocol

logger = logging.getLogger(__name__)

#: Precompiled word-character tokenizer pattern.
_TOKEN_RE: re.Pattern[str] = re.compile(r"\w+")

#: Okapi BM25's IDF smoothing term — keeps the ratio inside the log at or
#: above 1.0 so no query term ever contributes a negative score component,
#: matching the RetrievalResult ``score >= 0`` contract.
_IDF_SMOOTHING: float = 1.0

#: The postings list of a term the index has never seen. A module constant so
#: :meth:`BM25Index.search` can look a term up through ``dict.get`` and still
#: name what "absent" means: ``self._postings[token]`` reads identically on
#: the first call and then, the map being a ``defaultdict``, inserts an empty
#: list — an unbounded write driven by query content, on the read path of an
#: index :class:`BM25Index` documents as frozen while a search is running.
_NO_POSTINGS: tuple[tuple[int, int], ...] = ()


class BM25Index:
    """Pure-Python in-memory BM25 keyword index.

    Builds an inverted index from chunks — a ``term -> [(chunk index, tf)]``
    postings map (``_postings``) beside the document-frequency counter
    (``_doc_freqs``) and precomputed document length norms (``_doc_norms``) —
    tokenizes on lowercased word characters, and scores candidates
    term-at-a-time with Okapi BM25.

    ADR-0002 decision 2 named all three of those from its first version, and
    until GK-018 only two of them existed — so :meth:`search` scored every
    indexed chunk however selective the query was, making query cost a
    function of corpus size. The postings map closes that, recorded as an
    erratum on the decision itself rather than silently. What it buys is
    **score-identical, not an approximation**: a chunk holding no query term
    contributes ``0.0`` and was already dropped, so accumulating scores
    term-at-a-time over the query terms' postings removes work and never a
    result — the low-scoring-but-nonzero tail included, which is what an
    approximate candidate scheme would have cost and why none was taken.

    **Not safe to mutate while a search is running.**
    :class:`~groundkit.retrieval.search.Retriever` dispatches :meth:`search` to
    a worker thread, where it reads the parallel per-chunk lists and the
    postings map below live; :meth:`index_chunks` extends them in separate
    statements, so an append landing mid-scan would be observed torn — a
    posting, or ``len(self._chunks)``, past the matching ``_doc_norms`` or
    ``_tie_keys`` entry, raising ``IndexError`` from :meth:`search`. Build
    the index fully (normally via :meth:`from_store`) and treat it as frozen
    thereafter; rebuilding means constructing a new instance, which is what
    :class:`~groundkit.runtime.CollectionRuntime` does.

    Args:
        k1: Term-frequency saturation parameter.
        b: Length-normalization parameter.
    """

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self._k1 = k1
        self._b = b
        self._chunks: list[Chunk] = []
        self._tie_keys: list[str] = []
        self._doc_freqs: dict[str, int] = defaultdict(int)
        # term -> (doc_idx, term_frequency) pairs for every chunk holding the
        # term, in strictly ascending doc_idx order and duplicate-free (see
        # index_chunks). ``len(self._postings[term]) == self._doc_freqs[term]``
        # holds by construction because both are written from the same
        # per-unique-term loop.
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._doc_lengths: list[int] = []
        self._doc_norms: list[float] = []
        self._avg_doc_length: float = 0.0

    @property
    def size(self) -> int:
        """Number of chunks currently indexed."""
        return len(self._chunks)

    def index_chunks(self, chunks: list[Chunk]) -> None:
        """Incrementally add chunks to the BM25 index.

        Existing indexed chunks are preserved — this is an accumulation,
        not a replacement. Rebuilding from scratch means constructing a new
        :class:`BM25Index` (see :meth:`from_store`).

        A chunk's ``(doc_idx, tf)`` pair joins the postings list of every
        unique term it holds in the same loop that increments the
        document-frequency counter, so the two cannot disagree about which
        chunks hold a term. Appending in chunk order leaves each postings
        list strictly ascending by ``doc_idx`` and duplicate-free.

        Args:
            chunks: Chunks to add.
        """
        for chunk in chunks:
            doc_idx = len(self._chunks)
            self._chunks.append(chunk)
            self._tie_keys.append(chunk.content_hash)
            tokens = _tokenize(chunk.content)
            self._doc_lengths.append(len(tokens))

            term_freq: dict[str, int] = {}
            for token in tokens:
                term_freq[token] = term_freq.get(token, 0) + 1
            for token, tf in term_freq.items():
                self._doc_freqs[token] += 1
                self._postings[token].append((doc_idx, tf))

        total_length = sum(self._doc_lengths)
        self._avg_doc_length = total_length / len(self._chunks) if self._chunks else 0.0
        if self._avg_doc_length > 0.0:
            k1 = self._k1
            b = self._b
            avg_doc_len = self._avg_doc_length
            self._doc_norms = [
                k1 * (1.0 - b + b * doc_len / avg_doc_len) for doc_len in self._doc_lengths
            ]
        else:
            self._doc_norms = [0.0] * len(self._doc_lengths)
        logger.debug("BM25 index now holds %d chunks", len(self._chunks))

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        """Search the index with a BM25 query.

        Only chunks holding at least one query term are scored (GK-018), so
        the cost is proportional to the number of matching chunks rather than
        to the corpus. Scores are accumulated term-at-a-time over the query
        terms' postings and the top ``top_k`` results are selected with a heap.
        The returned list is exactly what scoring every chunk produced, ties
        included — see the class docstring for why that is an identity rather
        than an approximation.

        Args:
            query: The search query string.
            top_k: Maximum number of results to return.
            metadata_filter: Optional Chroma-compatible metadata filter keeping
                only matching chunks (flat equality pairs, ``$eq``/``$ne``/
                ``$gt``/``$gte``/``$lt``/``$lte``/``$in``/``$nin``, and
                ``$and``/``$or``). Applied before selecting ``top_k`` so
                filtering never truncates eligible matches.

        Returns:
            ``(chunk, score)`` pairs ranked by descending BM25 score, each
            score ``>= 0.0``. An empty query, ``top_k <= 0``, or an empty index
            returns ``[]``, as does a query whose terms match nothing. Ties are
            broken by ascending ``content_hash`` so that ranking is stable
            across re-ingestion of the same corpus. The one case this can't
            disambiguate: two byte-identical chunks share a ``content_hash``
            and fall back to insertion order (``doc_idx``) — no content-derived
            key can distinguish them.
        """
        if top_k <= 0 or not self._chunks:
            return []

        query_tokens = _tokenize(query)
        if not query_tokens:
            return []

        n_docs = len(self._chunks)
        k1_plus_1 = self._k1 + 1.0
        doc_norms = self._doc_norms
        postings_map = self._postings
        doc_freqs = self._doc_freqs

        idf_cache: dict[str, float] = {}
        scores: dict[int, float] = {}
        for token in query_tokens:
            postings = postings_map.get(token, _NO_POSTINGS)
            if not postings:
                continue

            idf = idf_cache.get(token)
            if idf is None:
                doc_frequency = doc_freqs.get(token, 0)
                idf = math.log(
                    (n_docs - doc_frequency + 0.5) / (doc_frequency + 0.5) + _IDF_SMOOTHING
                )
                idf_cache[token] = idf

            for doc_idx, tf in postings:
                term_score = idf * ((tf * k1_plus_1) / (tf + doc_norms[doc_idx]))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + term_score

        if not scores:
            return []

        # Tie-break on content_hash, not document_id/chunk_id (contracts.py:38,64):
        # both are uuid4, regenerated on every ingest, so using either as a
        # secondary key would make tied ordering just as unstable as no
        # secondary key at all. Negate the score so all sort keys are ascending,
        # and include doc_idx as the final tie-breaker so byte-identical chunks
        # keep ascending insertion order.
        tie_keys = self._tie_keys
        chunks = self._chunks
        top_items = heapq.nsmallest(
            top_k,
            (
                (doc_idx, score)
                for doc_idx, score in scores.items()
                if score > 0.0
                and (
                    not metadata_filter or matches_filter(chunks[doc_idx].metadata, metadata_filter)
                )
            ),
            key=lambda item: (-item[1], tie_keys[item[0]], item[0]),
        )
        return [(chunks[doc_idx], score) for doc_idx, score in top_items]

    @classmethod
    async def from_store(
        cls, store: MetadataStoreProtocol, *, k1: float = 1.5, b: float = 0.75
    ) -> BM25Index:
        """Rebuild a fresh in-memory BM25 index from persisted chunks.

        ADR-0002: BM25 postings are never pickled — SQLite is durable truth,
        and the in-memory index is reconstructed from it at process start.
        Cost is O(corpus size); acceptable for v1 and reconsidered if
        rebuild time is ever measured to be a problem.

        :meth:`index_chunks` is dispatched to a worker thread via
        :func:`asyncio.to_thread`, matching
        :meth:`~groundkit.retrieval.search.Retriever._bm25_search`: pure-Python
        tokenization, term counting, postings construction, and norm
        calculation are O(total tokens) and would otherwise stall the single
        ``grk serve`` event loop during cold opens and post-ingest rebuilds.
        Pure-Python indexing still contends for the GIL, so this keeps the
        event loop turning for concurrent requests rather than reducing total
        CPU time.

        Because ``index`` is a fresh local instance not shared until
        ``from_store`` returns, worker-thread mutation has no concurrent
        readers, and task cancellation leaks no locks or handles
        (:meth:`~groundkit.runtime.CollectionRuntime.acquire` also shields
        rebuilds).

        Args:
            store: The metadata store to read every persisted chunk from.
            k1: Term-frequency saturation parameter for the new index.
            b: Length-normalization parameter for the new index.

        Returns:
            A new :class:`BM25Index` populated with every chunk currently
            persisted in ``store``.
        """
        index = cls(k1=k1, b=b)
        chunks = await store.get_chunks()
        await asyncio.to_thread(index.index_chunks, chunks)
        return index


def _tokenize(text: str) -> list[str]:
    """Tokenize text by lowercasing and extracting word characters.

    Strips punctuation so that ``"Python."`` and ``"python"`` match.

    Args:
        text: The input text to tokenize.

    Returns:
        Lowercase word tokens with punctuation removed.
    """
    return _TOKEN_RE.findall(text.lower())
