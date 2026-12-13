# Contracts

These are the data models every other module passes around. Each one is a frozen
Pydantic v2 model with `extra="forbid"`, so an unknown key raises an error when the
model is built instead of being dropped without notice (SPEC.md §2, *fail closed*).

`Chunk` carries character offsets into its source document, and `Citation` carries
the document ID, chunk ID and offsets. Together they make a citation something you
can check:
[`verify_citation`](retrieval.md#groundkit.retrieval.citations.verify_citation)
re-reads the source file and confirms the span still says what the citation says.

`RetrievalResult` also carries `source_class` and `extractor` (ADR-0016), which send
citation verification down the right path for a plain text file, a URL snapshot or
extracted PDF or HTML text. Their defaults (`"text"` and `None`) exist for backward
compatibility, so pass both fields explicitly when you build a `RetrievalResult`.
Inside `src/groundkit/`, a test that parses the source enforces that for every
construction site outside `evals/`.

::: groundkit.contracts
