# Retrieval

This package runs a search, fuses BM25 and dense rankings with reciprocal-rank
fusion, reranks with the optional cross-encoder and resolves citations. No LLM runs on
any path in it, and `tests/test_deterministic_core.py` fails if this package imports
one of the chat-model modules.

## Search

::: groundkit.retrieval.search

## Fusion

::: groundkit.retrieval.fusion

## Rerank

`rerank_by_logits` re-scores results without re-deriving them. Each reranked
`RetrievalResult` keeps the `source_class` and `extractor` of the result it replaces
instead of reverting to the contract's `"text"` and `None` defaults, so citation
verification (see [Citations](#citations)) still takes the right path for a snapshot
or extracted document after a rerank pass.

::: groundkit.retrieval.rerank

## Citations

::: groundkit.retrieval.citations
