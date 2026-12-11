# Answer

This module is the composition root behind `grk answer` (ADR-0019). It wires an
optional query rewrite, a retrieval search, cited synthesis and an optional advisory
faithfulness judge into one call and one report.

Every collaborator *instance* is injected. Resolving a chat config, constructing a chat
provider and opening a `Retriever` over a persisted collection are the caller's job, so
`AnswerPipeline` never imports `groundkit.config` or `groundkit.providers.llm`. The
*types* are concrete, though: only the search collaborator is a structural Protocol,
while the synthesizer, rewriter and judge are named classes that the module imports. All
three consume `ChatProtocol`, so a caller substitutes behaviour by injecting a different
chat provider into them.

`grk answer` does **not** reach the [service](service.md) surface (ADR-0019). The
read-only REST API and MCP server never run synthesis.

Abstention has one representation. `AnswerReport` has no `abstained` field: an empty
`citations` tuple on a synthesized answer already *is* abstention, and a second boolean
could disagree with it.

A judge, when injected, runs after synthesis on **everything retrieval returned**, not
only the chunks the answer cited, and its verdict is recorded even when the answer
abstained. If the judge itself raises, the error propagates out of
`AnswerPipeline.answer`: a requested component that breaks is a typed failure, not a
silently skipped opinion (ADR-0018 decision 5).

::: groundkit.answer
