# Retrieval

Search orchestration, reciprocal-rank fusion, cross-encoder rerank and citation
resolution. This is the deterministic core: no LLM runs on any path in this package.

## Search

::: groundkit.retrieval.search

## Fusion

::: groundkit.retrieval.fusion

## Rerank

`rerank_by_logits` re-scores results without re-deriving them: each reranked
`RetrievalResult` keeps the `source_class` and `extractor` of the result it replaces,
instead of reverting to the contract's `"text"`/`None` defaults. That keeps citation
verification (see [Citations](#citations)) correct for a snapshot or extracted document
after a rerank pass.

::: groundkit.retrieval.rerank

## Citations

::: groundkit.retrieval.citations
