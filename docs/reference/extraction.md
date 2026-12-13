# Extraction & snapshots

These two leaf modules are shared by callers at opposite ends of a document's life
(ADR-0016). The extractor that built a document's content at ingest time is the one that
[`retrieval.citations.resolve_citation`](retrieval.md#groundkit.retrieval.citations.resolve_citation)
calls again to re-derive that text when it verifies a citation. Using one implementation
per format from both sides makes "the same extractor that produced it" (ADR-0016
decision 2) true by construction. Neither module imports the other. Both sit outside
`ingestion/` and `retrieval/`, following the precedent of `identity.py`, so sharing them
creates no dependency edge between those packages.

## Extraction

`PdfExtractor` and `HtmlExtractor` are used by the PDF/HTML loaders, to build
`Document.content` at ingest time, and by the citation resolver. Neither `pypdf` nor
`beautifulsoup4` is imported at module level, so importing `groundkit.extraction` never
needs either optional extra; only constructing the matching extractor does.

::: groundkit.extraction

## Snapshots

Pure path arithmetic with no I/O: where a URL-ingested document's local snapshot lives
on disk (ADR-0016 decision 4; [ADR-0023](../adr/ADR-0023-snapshot-lifecycle-is-bound-to-the-document-row.md)
covers when a snapshot is removed). The URL loader writes it and the citation resolver
reads it, so the naming convention linking a document ID to its snapshot path is
asserted in exactly one place.

::: groundkit.snapshots
