# ADR-0028 — A remote Ollama chat provider is redacted by default

- **Status:** Accepted (owner, 2026-12-18)
- **Amends:** ADR-0017 decision 4 ("`build_chat` decides, and the operator does not")
- **Date:** 2026-12-18
- **Deciders:** Andy Freeman (owner)

## Context

ADR-0017 decision 4 returns a local Ollama chat provider unwrapped, for one reason:
"local mode sends nothing anywhere". `build_chat` applied that rule to the provider
name, not the address. An `ollama` config whose `base_url` points at another host sent
every rewrite, synthesis and judge prompt to that host verbatim.
`docs/architecture/llm-boundary.md` already warned about this ("the URL is the
boundary").

The reason in ADR-0017 holds only on loopback. Off loopback, Ollama is egress in the
same sense the `openai_compatible` path is.

## Decision

1. `build_chat` returns a bare `OllamaChat` only when `base_url` names this machine:
   the host is `localhost` or a loopback IP literal (`127.0.0.0/8`, `::1`).
2. Any other `base_url`, including a private address or a host name, gets
   `RedactingChat` with the default patterns. A host name counts as remote even if it
   resolves to loopback, so the decision does not depend on DNS at construction time.
3. A caller that passes `redaction` gets the wrapper with that config on either address.
   This is ADR-0017's opt-in, unchanged.
4. There is no flag to turn the remote wrapper off, for the reason ADR-0017 gives for
   the cloud path.

## Consequences

- Operators with Ollama on another host (a GPU box on the LAN, a container on a bridge
  network) now send redacted prompts. Tokens are restored in the answer, so citations
  and output text are unchanged, but the model sees `[EMAIL_1]` where it saw an address.
- `SynthesisReport.redacted` reads `True` for those runs, because it reads the wrapper.
- A container that reaches Ollama on the host through a bridge address is treated as
  remote. That is correct under ADR-0021, which moves the loopback guarantee outward
  in a container.
