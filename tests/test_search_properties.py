"""Property-based tests for chunking, BM25 scoring and the outbound-address guard.

Each test states a rule and lets Hypothesis search for an input that breaks it.
The runs are derandomized, so a pull request fails only for what it changed.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence
from ipaddress import IPv4Address, IPv6Address

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from groundkit.config import ChunkingConfig
from groundkit.contracts import Chunk, Document
from groundkit.errors import ConfigurationError
from groundkit.index.bm25 import BM25Index
from groundkit.ingestion.chunking import RecursiveChunker
from groundkit.utils.url_safety import ensure_safe_endpoint

_PROPERTY = settings(derandomize=True, max_examples=200, deadline=None)

# ── Chunking ────────────────────────────────────────────────────────────

_PIECES = ["a", "word", "an-unbroken-token", "é", "😀", ".", ". ", " ", "   ", "\n", "\n\n", "\t"]
_TEXTS = st.lists(st.sampled_from(_PIECES), min_size=1, max_size=30).map("".join) | st.text(
    min_size=1, max_size=60
)


@st.composite
def _chunking_configs(draw: st.DrawFn) -> ChunkingConfig:
    size = draw(st.integers(min_value=1, max_value=40))
    return ChunkingConfig(
        chunk_size=size, chunk_overlap=draw(st.integers(min_value=0, max_value=size - 1))
    )


@_PROPERTY
@given(text=_TEXTS.filter(str.strip), config=_chunking_configs())
def test_chunks_cover_the_document_and_their_offsets_quote_it_exactly(
    text: str, config: ChunkingConfig
) -> None:
    """Only whitespace and separators may fall between chunks.

    A separator that marks a chunk boundary is consumed by the split, so the
    full stop of a ``". "`` boundary can be in no chunk. Everything else must be.
    """
    chunks = RecursiveChunker().chunk(Document(source="t.md", content=text), config=config)

    separators = "|".join(re.escape(sep) for sep in config.separators if sep)
    droppable = re.compile(rf"(?:{separators}|\s)*")
    covered = 0
    for chunk in chunks:
        assert chunk.content == text[chunk.start_offset : chunk.end_offset]
        assert droppable.fullmatch(text, covered, max(covered, chunk.start_offset))
        covered = max(covered, chunk.end_offset)
    assert droppable.fullmatch(text, covered)


# ── BM25 ────────────────────────────────────────────────────────────────
#
# "Repeating a term never lowers a score" is not true of a chunk and a query of
# several terms. The repeat makes the chunk longer, and length normalization then
# discounts its other matches: with the chunks "a b", "b" and "b", adding a second
# "b" to the first lowers its score for "a b". The three tests below are the forms
# that do hold.

_WORDS = st.sampled_from("abcde")
_CHUNK_WORDS = st.lists(_WORDS, min_size=1, max_size=20)
_CORPORA = st.lists(_CHUNK_WORDS, min_size=1, max_size=6)
_K1 = st.floats(min_value=0.0, max_value=3.0)
_B = st.floats(min_value=0.0, max_value=1.0)


def _scores(corpus: list[list[str]], query: list[str], k1: float, b: float) -> list[float]:
    """Every chunk's score for ``query``, 0.0 for a chunk the search left out."""
    index = BM25Index(k1=k1, b=b)
    contents = [" ".join(words) for words in corpus]
    index.index_chunks(
        [
            Chunk(
                chunk_id=str(number),
                document_id="doc",
                chunk_index=number,
                content=content,
                start_offset=0,
                end_offset=len(content),
            )
            for number, content in enumerate(contents)
        ]
    )
    found = {
        chunk.chunk_id: score for chunk, score in index.search(" ".join(query), top_k=len(corpus))
    }
    return [found.get(str(number), 0.0) for number in range(len(corpus))]


@_PROPERTY
@given(corpus=_CORPORA, query=_CHUNK_WORDS, term=_WORDS, k1=_K1, b=_B)
def test_repeating_a_query_term_never_lowers_a_score(
    corpus: list[list[str]], query: list[str], term: str, k1: float, b: float
) -> None:
    before = _scores(corpus, query, k1, b)
    after = _scores(corpus, [*query, term], k1, b)
    assert all(new >= old for old, new in zip(before, after, strict=True))


@_PROPERTY
@given(corpus=_CORPORA, term=_WORDS, k1=_K1, b=_B)
def test_repeating_a_term_in_a_chunk_never_lowers_its_score_for_that_term(
    corpus: list[list[str]], term: str, k1: float, b: float
) -> None:
    """Holds although the chunk grows: one more match outweighs one more word."""
    before = _scores(corpus, [term], k1, b)[0]
    after = _scores([[*corpus[0], term], *corpus[1:]], [term], k1, b)[0]
    assert after >= before


@_PROPERTY
@given(corpus=_CORPORA, query=_CHUNK_WORDS, term=_WORDS, k1=_K1, b=_B)
def test_repeating_a_term_at_the_same_chunk_length_never_lowers_a_score(
    corpus: list[list[str]], query: list[str], term: str, k1: float, b: float
) -> None:
    """The term replaces a word the query does not hold, so no length changes."""
    before = _scores([[*corpus[0], "filler"], *corpus[1:]], query, k1, b)[0]
    after = _scores([[*corpus[0], term], *corpus[1:]], query, k1, b)[0]
    assert after >= before


# ── Outbound-address guard ──────────────────────────────────────────────

_PRIVATE_IPV4 = st.sampled_from(
    ["10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "127.0.0.0/8", "169.254.0.0/16"]
).flatmap(lambda network: st.ip_addresses(v=4, network=network))
_PRIVATE_IPV6 = st.sampled_from(["::1/128", "fc00::/7", "fe80::/10"]).flatmap(
    lambda network: st.ip_addresses(v=6, network=network)
)


def _mapped(address: IPv4Address) -> IPv6Address:
    return IPv6Address(0xFFFF << 32 | int(address))


def _sixtofour(address: IPv4Address) -> IPv6Address:
    return IPv6Address(0x2002 << 112 | int(address) << 80 | 1)


def _teredo(address: IPv4Address) -> IPv6Address:
    """The client address sits in the low 32 bits with every bit flipped."""
    server = int(IPv4Address("8.8.8.8"))
    return IPv6Address(0x20010000 << 96 | server << 64 | int(address) ^ 0xFFFFFFFF)


def _nat64(address: IPv4Address) -> IPv6Address:
    return IPv6Address(int(IPv6Address("64:ff9b::")) | int(address))


_EMBEDDED_IPV4 = st.builds(
    lambda embed, address: embed(address),
    st.sampled_from([_mapped, _sixtofour, _teredo, _nat64]),
    _PRIVATE_IPV4,
)
_PRIVATE_LITERALS = _PRIVATE_IPV4.map(str) | (_PRIVATE_IPV6 | _EMBEDDED_IPV4).flatmap(
    lambda address: st.sampled_from([address.compressed, address.exploded.upper()])
)


def _check(url: str, answers: Sequence[str]) -> None:
    async def resolver(_host: str) -> Sequence[str]:
        return answers

    asyncio.run(ensure_safe_endpoint(url, resolver=resolver))


@_PROPERTY
@given(literal=_PRIVATE_LITERALS)
def test_no_private_address_passes_the_url_guard_as_a_literal_host(literal: str) -> None:
    host = f"[{literal}]" if ":" in literal else literal
    with pytest.raises(ConfigurationError, match="which is not permitted"):
        _check(f"http://{host}/v1", answers=[])


@_PROPERTY
@given(literal=_PRIVATE_LITERALS, position=st.integers(min_value=0, max_value=2))
def test_no_private_address_passes_the_url_guard_among_a_names_public_answers(
    literal: str, position: int
) -> None:
    answers = ["93.184.216.34", "2606:2800:220:1::1"]
    answers.insert(position, literal)
    with pytest.raises(ConfigurationError, match="which is not permitted"):
        _check("http://host.example/v1", answers=answers)
