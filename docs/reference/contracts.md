# Contracts

The data model. Every model is a frozen Pydantic v2 model with `extra="forbid"`, so an
unknown key is a construction-time error, not a field that is quietly dropped (SPEC.md
§2, *fail closed*).

`Chunk` carries character offsets into its source document, and `Citation` carries
document ID, chunk ID and offsets. Together they make "citations are verifiable" a
checkable property:
[`verify_citation`](retrieval.md#groundkit.retrieval.citations.verify_citation)
re-reads the source file and confirms the span still says what the citation says.

`RetrievalResult` carries `source_class` and `extractor` (ADR-0016), which route
citation verification to the right re-derivation path. Their defaults (`"text"` and
`None`) exist for backward compatibility with a published contract, not as values a
construction site should take implicitly. An AST-level test asserts that every
`RetrievalResult(...)` in `src/groundkit/` passes both fields explicitly. `evals/` is
exempt, because its two construction sites build synthetic fixtures with no upstream
store record for a default to replace.

::: groundkit.contracts
