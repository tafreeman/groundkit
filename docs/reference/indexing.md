# Index

Two search backends, plus the store both are rebuilt from. Neither backend persists its
own on-disk form: `BM25Index.from_store()` and a freshly populated in-memory vector
index are both derived at open time from
[`SQLiteMetadataStore`](#groundkit.index.metadata.SQLiteMetadataStore), the durable
truth for documents and chunks (ADR-0002). No in-process index state may shadow
persisted state (SPEC.md §2), so postings and vectors cannot drift from what SQLite
holds.

## Lexical (BM25)

Ported near-verbatim from ARP (ADR-0001): pure Python, no dependencies.
`BM25Index.search` returns `(Chunk, score)` pairs rather than building a
`RetrievalResult`; joining a chunk to its document's source path is the retrieval
layer's job (see [Retrieval](retrieval.md)).

::: groundkit.index.bm25

## Dense (vector)

`InMemoryVectorStore` is the offline and dev double, importable with no optional extra.
`LanceDBVectorStore` is the persisted backend behind the `dense` extra, with
`lancedb` and `pyarrow` imported lazily so a BM25-only install pays for neither. Both
stores close two ported ARP defects (ADR-0001): hazard 3, a metadata filter accepted
through `**kwargs` and never applied, and hazard 5, a document ID reaching an
unescaped LanceDB delete predicate. Filtering happens *before* top-k truncation, so a
filtered query cannot lose real matches to higher-scoring unfiltered ones.

::: groundkit.index.dense

## Metadata store

The durable truth for documents and chunks (ADR-0002): one SQLite connection per
collection with `foreign_keys=ON` and `journal_mode=WAL`, and every call serialized
through one `asyncio.Lock` held across the awaited call. The lock, not the flag, makes
concurrent awaits safe against sqlite3's thread-safety limits. It also owns the ADR-0004
collection manifest, which binds a collection to the embedding `(provider, model_name,
dimensions)` triple it was built with (see [Configuration](config.md)).

::: groundkit.index.metadata
