# Telemetry

This module provides OpenTelemetry spans and structured JSON logging (ADR-0022). It
imports nothing from `groundkit`, because `retrieval.search` imports it to instrument
the `search` span and the reverse import would be circular. That is why the
`RetrievalMode` and `Stage` literal types below are declared here again instead of
being imported from `retrieval.search` or `evals.schema`.

`opentelemetry-api` is a base dependency (ADR-0022 decision 1), imported with no
guard and no hand-written no-op tracer. With no `opentelemetry-sdk` installed and
nothing configured, `get_tracer()` still returns a tracer, but every span is
non-recording, so nothing is exported and nothing fails. That is documented
`opentelemetry-api` behaviour, not a groundkit fallback.

To ship spans to a collector, install the `otel` extra, set `OTEL_EXPORTER_OTLP_ENDPOINT`
(or `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT`) and call `configure_tracing()`. The CLI calls it
for you, and a library caller has to call it too.
[ADR-0022](../adr/ADR-0022-observability-dependency-shape-and-span-attribute-allowlist.md)
records the dependency shape and the span attribute allowlist that keeps query text,
source paths and document content out of every exported span.

::: groundkit.telemetry
