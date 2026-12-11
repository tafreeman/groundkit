# Telemetry

OpenTelemetry spans and structured JSON logging (ADR-0022). This is a leaf module: it
imports nothing from `groundkit`, because `retrieval.search` imports it to instrument its
`search` span and the reverse import would be circular. The `RetrievalMode` and stage
literal types below are therefore re-declared locally instead of imported from
`retrieval.search` or `evals.schema`.

`opentelemetry-api` is a **base** dependency (ADR-0022 decision 1), imported
unconditionally, with no guarded import and no hand-rolled no-op tracer. With no
`opentelemetry-sdk` installed and nothing configured, `get_tracer()` still returns a
tracer, but every span is non-recording: no export, no collector, no error. That is
documented `opentelemetry-api` behaviour, not a groundkit fallback.

This module is outside the core-subset coverage gate, for the same reason `runtime.py`
is inside it (see `CONTRIBUTING.md`): whether a module's absence changes what a response
*contains*. A tracer's absence never does. It changes only what is shipped to a
collector, so the whole-package 80% floor covers it, as it does `service/`.

The `otel` extra (not installed by default) turns a span into something a collector
receives. [ADR-0022](../adr/ADR-0022-observability-dependency-shape-and-span-attribute-allowlist.md)
records the dependency shape and the span attribute allowlist that keeps query text,
source paths and document content out of every exported span.

::: groundkit.telemetry
