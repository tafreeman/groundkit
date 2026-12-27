<!-- Transcluded from the repo-root SECURITY.md — GitHub reads that path for
     the repository's security policy, so it has to stay at the root, and a
     copy here would be a second source of truth for the disclosure contact.
     The included file supplies this page's H1. -->

--8<-- "SECURITY.md"

---

## Where text can leave the process

The security policy above covers vulnerability disclosure and operational scope. For the
data-flow question (which paths transmit your document text, to where, and what is
redacted first), see [The LLM boundary](architecture/llm-boundary.md). Redaction covers
**chat** prompts that leave the machine, and nothing else. The cloud **embedding** boundary
is deliberately unredacted (ADR-0017 decision 5), so a cloud embedding provider sees your
document and query text in the clear regardless of redaction configuration.
