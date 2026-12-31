"""Tests for BM25Index — ported behaviors from ARP's test_rag_retrieval.py
(ADR-0001) plus the persistence-rebuild guarantee ADR-0002 adds.

Async methods are driven with ``asyncio.run()`` inside sync test functions
(pytest-asyncio is not configured in this repo).
"""

from __future__ import annotations

import asyncio
import math
import threading
from pathlib import Path

import pytest

from groundkit.config import RetrievalConfig
from groundkit.contracts import Chunk
from groundkit.index.bm25 import BM25Index
from groundkit.index.metadata import SQLiteMetadataStore


def _make_chunk(
    content: str,
    *,
    chunk_id: str,
    document_id: str = "doc-1",
    chunk_index: int = 0,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=document_id,
        chunk_index=chunk_index,
        content=content,
        start_offset=0,
        end_offset=len(content),
    )


@pytest.fixture
def sample_chunks() -> list[Chunk]:
    """Three chunks with distinct vocabularies, mirroring ARP's fixture."""
    return [
        _make_chunk(
            "Python is a popular programming language for data science",
            chunk_id="c1",
            chunk_index=0,
        ),
        _make_chunk(
            "Rust is a systems programming language focused on safety",
            chunk_id="c2",
            chunk_index=1,
        ),
        _make_chunk(
            "Data science uses Python and R for statistical analysis",
            chunk_id="c3",
            chunk_index=2,
        ),
    ]


class TestBM25Index:
    """Behaviors ported from ARP's ``TestBM25Index``."""

    def test_single_chunk_search(self) -> None:
        chunk = _make_chunk("hello world", chunk_id="c1")
        index = BM25Index()
        index.index_chunks([chunk])

        results = index.search("hello", top_k=5)

        assert len(results) == 1
        result_chunk, score = results[0]
        assert result_chunk.chunk_id == "c1"
        assert score > 0.0

    def test_multiple_chunks_ranking(self, sample_chunks: list[Chunk]) -> None:
        index = BM25Index()
        index.index_chunks(sample_chunks)

        results = index.search("Python data science", top_k=3)

        result_ids = [chunk.chunk_id for chunk, _ in results]
        assert "c1" in result_ids
        assert "c3" in result_ids
        if "c2" in result_ids:
            scores = dict(zip(result_ids, (score for _, score in results), strict=True))
            assert scores["c1"] > scores["c2"]

    def test_term_frequency_scoring_order(self) -> None:
        """A chunk repeating a query term more often scores higher."""
        single = _make_chunk("python is great", chunk_id="single")
        triple = _make_chunk("python python python", chunk_id="triple")
        index = BM25Index()
        index.index_chunks([single, triple])

        results = index.search("python", top_k=2)

        assert len(results) == 2
        (top_chunk, top_score), (_, second_score) = results
        assert top_chunk.chunk_id == "triple"
        assert top_score > second_score

    def test_empty_query_returns_empty_list(self) -> None:
        chunk = _make_chunk("some content", chunk_id="c1")
        index = BM25Index()
        index.index_chunks([chunk])

        assert index.search("", top_k=5) == []

    def test_case_insensitive_tokenization(self) -> None:
        chunk = _make_chunk("Python PYTHON python", chunk_id="c1")
        index = BM25Index()
        index.index_chunks([chunk])

        results = index.search("PYTHON", top_k=5)

        assert len(results) == 1
        result_chunk, score = results[0]
        assert result_chunk.chunk_id == "c1"
        assert score > 0.0

    def test_no_matching_terms_returns_empty_list(self) -> None:
        chunk = _make_chunk("hello world", chunk_id="c1")
        index = BM25Index()
        index.index_chunks([chunk])

        assert index.search("xyzzy foobar", top_k=5) == []

    def test_empty_index_returns_empty_list(self) -> None:
        index = BM25Index()

        assert index.search("hello", top_k=5) == []

    def test_top_k_respected(self) -> None:
        chunks = [
            _make_chunk(f"word word chunk {i}", chunk_id=f"c{i}", chunk_index=i) for i in range(10)
        ]
        index = BM25Index()
        index.index_chunks(chunks)

        results = index.search("word", top_k=3)

        assert len(results) == 3

    def test_all_scores_non_negative(self, sample_chunks: list[Chunk]) -> None:
        index = BM25Index()
        index.index_chunks(sample_chunks)

        results = index.search("Python data science language", top_k=10)

        assert results
        assert all(score >= 0.0 for _, score in results)

    def test_custom_k1_b_change_scores_but_preserve_ranking(self) -> None:
        """Different k1/b values yield different scores for the same ranking."""
        chunks = [
            _make_chunk("python is great for scripting", chunk_id="low"),
            _make_chunk("python python python is the best python", chunk_id="high"),
        ]
        default_index = BM25Index()
        default_index.index_chunks(chunks)
        custom_index = BM25Index(k1=3.0, b=0.25)
        custom_index.index_chunks(chunks)

        default_results = default_index.search("python", top_k=2)
        custom_results = custom_index.search("python", top_k=2)

        assert [chunk.chunk_id for chunk, _ in default_results] == ["high", "low"]
        assert [chunk.chunk_id for chunk, _ in custom_results] == ["high", "low"]
        assert default_results[0][1] != custom_results[0][1]

    def test_incremental_indexing_preserves_prior_chunks(self) -> None:
        """index_chunks() accumulates rather than replacing."""
        index = BM25Index()
        index.index_chunks([_make_chunk("alpha beta", chunk_id="c1")])
        index.index_chunks([_make_chunk("gamma delta", chunk_id="c2")])

        assert index.size == 2
        results = index.search("alpha", top_k=5)
        assert [chunk.chunk_id for chunk, _ in results] == ["c1"]

    def test_tied_scores_sort_by_content_hash_not_insertion_order(self) -> None:
        """Two chunks with identical tf/idf/length inputs score exactly
        equal for "term"; the tie must resolve by ascending content_hash,
        not by the order they were appended in."""
        alpha = _make_chunk("alpha term term", chunk_id="alpha")
        beta = _make_chunk("beta term term", chunk_id="beta")
        assert alpha.content_hash < beta.content_hash  # pins the expected tie-break direction

        index = BM25Index()
        index.index_chunks([beta, alpha])  # insertion order is the opposite of hash order

        results = index.search("term", top_k=2)

        assert len(results) == 2
        (first_chunk, first_score), (second_chunk, second_score) = results
        assert first_score == pytest.approx(second_score)  # confirms a genuine tie, not luck
        assert first_chunk.chunk_id == "alpha"
        assert second_chunk.chunk_id == "beta"

    def test_tie_break_order_independent_of_insertion_order(self) -> None:
        """Regression pin: indexing the same tied chunks in either order
        must yield identical search-result ordering. A position-derived
        tie-break (e.g. the raw doc_idx) would fail this."""
        alpha = _make_chunk("alpha term term", chunk_id="alpha")
        beta = _make_chunk("beta term term", chunk_id="beta")

        forward_index = BM25Index()
        forward_index.index_chunks([alpha, beta])
        backward_index = BM25Index()
        backward_index.index_chunks([beta, alpha])

        forward_ids = [chunk.chunk_id for chunk, _ in forward_index.search("term", top_k=2)]
        backward_ids = [chunk.chunk_id for chunk, _ in backward_index.search("term", top_k=2)]

        assert forward_ids == backward_ids == ["alpha", "beta"]

    @pytest.mark.parametrize("top_k", [0, -1, -10])
    def test_non_positive_top_k_returns_empty_list(
        self, sample_chunks: list[Chunk], top_k: int
    ) -> None:
        index = BM25Index()
        index.index_chunks(sample_chunks)

        assert index.search("python", top_k=top_k) == []

    def test_duplicate_query_terms_accumulate_identically_to_okapi_bm25(self) -> None:
        """Duplicate query terms must contribute once per occurrence in query order."""
        index = BM25Index()
        index.index_chunks(_reference_chunks())

        results = index.search("apple apple cherry", top_k=5)
        expected_long = (
            math.log(8 / 5) * 40 / 49 + math.log(8 / 5) * 40 / 49 + math.log(8 / 3) * 40 / 27
        )
        expected_short = math.log(8 / 5) * 160 / 103 + math.log(8 / 5) * 160 / 103

        assert [chunk.chunk_id for chunk, _ in results] == ["long", "short"]
        assert results[0][1] == expected_long
        assert results[1][1] == expected_short

    def test_byte_identical_chunks_preserve_insertion_order_including_truncation(self) -> None:
        """Byte-identical chunks share score and content_hash, falling back to doc_idx."""
        twins = [_make_chunk("quorum twin", chunk_id=f"twin-{i}", chunk_index=i) for i in range(4)]
        index = BM25Index()
        index.index_chunks(twins)

        full = index.search("quorum", top_k=4)
        truncated = index.search("quorum", top_k=2)

        assert [chunk.chunk_id for chunk, _ in full] == ["twin-0", "twin-1", "twin-2", "twin-3"]
        assert [chunk.chunk_id for chunk, _ in truncated] == ["twin-0", "twin-1"]
        assert len({score for _, score in full}) == 1

    def test_empty_token_chunks_do_not_divide_by_zero(self) -> None:
        """Indexing only punctuation/whitespace chunks leaves avg_doc_length at 0.0 safely."""
        index = BM25Index()
        index.index_chunks(
            [_make_chunk("   ", chunk_id="c0"), _make_chunk("!!! ...", chunk_id="c1")]
        )

        assert index.size == 2
        assert index.search("anything", top_k=5) == []


# Reference values, worked by hand from the Okapi BM25 formula with k1=1.5 and
# b=0.75:
#
#   idf(t)   = ln((N - df + 0.5) / (df + 0.5) + 1)
#   score(d) = sum of idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg))
#
# The collection has N=3 chunks of 3, 6 and 3 tokens, so avg=4. The query is
# "apple cherry".
#
#   apple:  df=2, idf = ln(1.5 / 2.5 + 1) = ln(8/5)
#   cherry: df=1, idf = ln(2.5 / 1.5 + 1) = ln(8/3)
#
#   short (len 3): 1 - b + b * 3/4 = 13/16, so k1 * that = 39/32
#     apple tf=2:  2 * 5/2 / (2 + 39/32) = 160/103
#   long  (len 6): 1 - b + b * 6/4 = 11/8, so k1 * that = 33/16
#     apple tf=1:  5/2 / (1 + 33/16)     = 40/49
#     cherry tf=3: 3 * 5/2 / (3 + 33/16) = 40/27
#
# The third chunk holds neither term, so it is not returned.
_REFERENCE_QUERY = "apple cherry"
_REFERENCE_SCORES = [
    ("long", math.log(8 / 5) * 40 / 49 + math.log(8 / 3) * 40 / 27),
    ("short", math.log(8 / 5) * 160 / 103),
]


def _reference_chunks() -> list[Chunk]:
    return [
        _make_chunk("apple apple banana", chunk_id="short", chunk_index=0),
        _make_chunk("apple cherry cherry cherry date date", chunk_id="long", chunk_index=1),
        _make_chunk("banana date elderberry", chunk_id="neither", chunk_index=2),
    ]


def _assert_reference_scores(results: list[tuple[Chunk, float]]) -> None:
    assert [chunk.chunk_id for chunk, _ in results] == [name for name, _ in _REFERENCE_SCORES]
    assert [score for _, score in results] == pytest.approx(
        [score for _, score in _REFERENCE_SCORES]
    )


class TestBM25ReferenceValues:
    """Exact scores. Ordering and ``score > 0`` checks pass under a wrong formula."""

    def test_default_index_scores_match_hand_worked_values(self) -> None:
        index = BM25Index()
        index.index_chunks(_reference_chunks())

        _assert_reference_scores(index.search(_REFERENCE_QUERY))

    def test_a_term_the_chunk_lacks_does_not_hide_the_terms_after_it(self) -> None:
        """``short`` holds only the second word of the reversed query."""
        index = BM25Index()
        index.index_chunks(_reference_chunks())

        _assert_reference_scores(index.search(" ".join(reversed(_REFERENCE_QUERY.split()))))

    def test_from_store_defaults_match_hand_worked_values(self, tmp_path: Path) -> None:
        """``from_store`` declares its own ``k1``/``b`` defaults."""

        async def _search() -> list[tuple[Chunk, float]]:
            store = await SQLiteMetadataStore.open(tmp_path, "col")
            try:
                await store.upsert_document(source="doc.md", document_id="doc-1", content_hash="h1")
                await store.add_chunks(_reference_chunks(), source="doc.md")
                rebuilt = await BM25Index.from_store(store)
                return rebuilt.search(_REFERENCE_QUERY)
            finally:
                await store.close()

        _assert_reference_scores(asyncio.run(_search()))

    def test_retrieval_config_defaults_match_the_reference_parameters(self) -> None:
        """``Retriever`` passes these to ``from_store``, so they are what searches use."""
        config = RetrievalConfig()

        assert (config.bm25_k1, config.bm25_b) == (1.5, 0.75)


class TestBM25FromStore:
    """The ADR-0002 persistence-rebuild guarantee: rebuilding from SQLite
    reproduces the same ranking and scores as the original in-memory index."""

    def test_from_store_rebuild_matches_pre_restart_index(
        self, tmp_path: Path, sample_chunks: list[Chunk]
    ) -> None:
        original = BM25Index()
        original.index_chunks(sample_chunks)
        original_results = original.search("python data science", top_k=5)

        async def _persist_and_rebuild() -> list[tuple[Chunk, float]]:
            store = await SQLiteMetadataStore.open(tmp_path, "col")
            try:
                await store.upsert_document(source="doc.md", document_id="doc-1", content_hash="h1")
                await store.add_chunks(sample_chunks, source="doc.md")
                rebuilt = await BM25Index.from_store(store)
                return rebuilt.search("python data science", top_k=5)
            finally:
                await store.close()

        rebuilt_results = asyncio.run(_persist_and_rebuild())

        assert [chunk.chunk_id for chunk, _ in rebuilt_results] == [
            chunk.chunk_id for chunk, _ in original_results
        ]
        for (_, original_score), (_, rebuilt_score) in zip(
            original_results, rebuilt_results, strict=True
        ):
            assert rebuilt_score == pytest.approx(original_score)

    def test_from_store_scores_with_the_parameters_it_is_given(self, tmp_path: Path) -> None:
        async def _search() -> list[tuple[Chunk, float]]:
            store = await SQLiteMetadataStore.open(tmp_path, "col")
            try:
                await store.upsert_document(source="doc.md", document_id="doc-1", content_hash="h1")
                await store.add_chunks(_reference_chunks(), source="doc.md")
                rebuilt = await BM25Index.from_store(store, k1=0.5, b=0.25)
                return rebuilt.search(_REFERENCE_QUERY)
            finally:
                await store.close()

        direct = BM25Index(k1=0.5, b=0.25)
        direct.index_chunks(_reference_chunks())
        expected = [score for _, score in direct.search(_REFERENCE_QUERY)]

        assert [score for _, score in asyncio.run(_search())] == pytest.approx(expected)

    def test_from_store_empty_store_returns_empty_index(self, tmp_path: Path) -> None:
        async def _rebuild() -> BM25Index:
            store = await SQLiteMetadataStore.open(tmp_path, "col")
            try:
                return await BM25Index.from_store(store)
            finally:
                await store.close()

        rebuilt = asyncio.run(_rebuild())

        assert rebuilt.size == 0
        assert rebuilt.search("anything", top_k=5) == []

    def test_from_store_indexing_does_not_run_on_the_event_loop(
        self,
        tmp_path: Path,
        sample_chunks: list[Chunk],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``from_store`` must dispatch ``index_chunks`` to a worker thread.

        ``BM25Index.index_chunks`` executes O(total_tokens) pure-Python
        tokenization, term counting, postings construction, and norm
        calculation. Running it inline inside ``async def from_store`` stalls
        the single ``grk serve`` event loop during cold opens and post-ingest
        rebuilds.

        Asserts the thread identity directly (deterministic, not timing-based),
        mirroring ``test_retrieval.test_bm25_scoring_does_not_run_on_the_event_loop``.
        """
        indexing_threads: list[int] = []
        original = BM25Index.index_chunks

        def _recording_index_chunks(self: BM25Index, chunks: list[Chunk]) -> None:
            indexing_threads.append(threading.get_ident())
            original(self, chunks)

        monkeypatch.setattr(BM25Index, "index_chunks", _recording_index_chunks)

        async def _rebuild() -> tuple[int, BM25Index]:
            store = await SQLiteMetadataStore.open(tmp_path, "col")
            try:
                await store.upsert_document(source="doc.md", document_id="doc-1", content_hash="h1")
                await store.add_chunks(sample_chunks, source="doc.md")
                loop_thread = threading.get_ident()
                rebuilt = await BM25Index.from_store(store)
                return loop_thread, rebuilt
            finally:
                await store.close()

        loop_thread, rebuilt = asyncio.run(_rebuild())

        assert rebuilt.size == len(sample_chunks)
        assert len(indexing_threads) == 1, (
            f"expected BM25Index.index_chunks to be called once, got {len(indexing_threads)}"
        )
        offenders = [t for t in indexing_threads if t == loop_thread]
        assert not offenders, (
            f"BM25Index.from_store ran index_chunks on the event loop thread ({loop_thread})"
        )
