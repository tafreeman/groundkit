# Index

A collection has two search backends and one store of record. SQLite
([`SQLiteMetadataStore`](#groundkit.index.metadata.SQLiteMetadataStore)) holds
documents and chunks and is the durable truth (ADR-0002). The BM25 index is never
written to disk: `BM25Index.from_store()` rebuilds it in memory from SQLite each
time a retriever opens. Dense vectors are the exception, because they live in their
own LanceDB store at `<index-dir>/<collection>.lance`. SQLite and LanceDB share no
transaction, so the two can disagree after a crash; [Known
limitations](../limitations.md) lists the cases and how each one shows up.

## Lexical (BM25)

`BM25Index` is ported almost unchanged from ARP (ADR-0001), in pure Python with no
dependencies. `BM25Index.search` returns `(Chunk, score)` pairs instead of building a
`RetrievalResult`, because joining a chunk to its document's source path is the
retrieval layer's job (see [Retrieval](retrieval.md)).

::: groundkit.index.bm25

## Dense (vector)

`InMemoryVectorStore` is the offline and test double, and you can import it with no
optional extra. `LanceDBVectorStore` is the persisted backend behind the `dense`
extra, and it imports `lancedb` and `pyarrow` lazily, so a BM25-only install pays for
neither. Both stores fix two defects from the ARP code (ADR-0001): hazard 3, a
metadata filter that was accepted through `**kwargs` and never applied, and hazard 5,
a document ID that reached a LanceDB delete predicate unescaped. A metadata filter is
applied before the results are cut to `top_k`, so a filtered query cannot lose real
matches to higher-scoring chunks the filter excludes.

::: groundkit.index.dense

## Metadata store

`SQLiteMetadataStore` keeps one SQLite connection per collection with
`foreign_keys=ON` and `journal_mode=WAL`, and it serializes every call through one
`asyncio.Lock` held across the awaited call. The lock, not a connection flag, is what
makes concurrent awaits safe given sqlite3's thread-safety limits. The store also
owns the ADR-0004 collection manifest, which binds a collection to the embedding
`(provider, model_name, dimensions)` triple it was built with (see
[Configuration](config.md)).

::: groundkit.index.metadata
