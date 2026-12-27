# ADR-0029 — The MCP server moves to SDK version 2 and serves both protocol eras

- **Status:** Proposed. Merging the pull request that adds this record accepts it.
- **Builds on:** ADR-0014 (read-only surface), ADR-0022 (span attributes), ADR-0024 (`Host` validation)
- **Date:** 2026-12-27
- **Deciders:** Andy Freeman (owner)

## Context

The current MCP specification is
[revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28). It
removes the `initialize` handshake and the session. A client names its protocol
revision on every request instead, and it can ask what a server supports with
`server/discover`. The four older revisions, 2024-11-05 through 2025-11-25, all open
with the handshake.

groundkit pinned `mcp>=1.29,<2`. That version of the SDK speaks only the handshake
revisions, so a client that speaks only 2026-07-28 could not list a single tool. The
2.x line of the SDK speaks all five revisions, but it replaces the low-level `Server`
API that `service/mcp_server.py` is written against. Dependabot was told to ignore the
major version until that work was done.

## Decision

### 1. Depend on `mcp>=2.3,<3` and let the SDK choose the era

`build_mcp_server` returns one server object, and both transports use it. The SDK reads
each connection or request and answers in the revision that the client speaks. No
groundkit handler knows which era it is answering, so the four tools, their schemas and
their error codes are the same for every client.

The floor is 2.3 because this change was written and tested against that release. The
cap stays at the next major version for the reason the old cap existed: a major release
can change the API this module uses.

### 2. Keep sessions for the clients that need them

`create_session_manager` stays stateful, with the same 30-minute idle timeout. Only
handshake clients open a session. A 2026-07-28 request over HTTP is one self-contained
POST, and the SDK answers it without creating one.

### 3. The `Host` and `Origin` checks cover the new path too

ADR-0024's allow-list is passed to the session manager as before. The SDK applies it to
2026-07-28 requests before it parses the body, and a test drives that path without
Starlette's middleware in front of it, so the transport's own check has to refuse.

### 4. Keep catching every exception in the tool handler

SDK version 2 still sends an escaping exception's message to a handshake client, as
`ErrorData(code=0, message=str(e))`. It hides the message only on the 2026-07-28 path.
The handler's own `except` clauses are therefore still what enforces ADR-0014
decision 9.

### 5. Turn off the SDK's built-in tracing

SDK version 2 opens a span for every request and puts the tool name that the client sent
into the span name and an attribute. It does this before anything checks the name, so a
caller could write any text into the operator's traces. ADR-0022 decision 3 forbids that
kind of free text on every span, so `build_mcp_server` removes the middleware. groundkit's
own spans don't change.

## Consequences

- Clients that worked before still work. An SDK 1.30 client was run against the new
  server over stdio and HTTP, and it negotiated 2025-11-25 as before.
- The SDK now rejects an HTTP body over 4 MiB and refuses a new session after 10,000 are
  open. groundkit had no limit of its own on either.
- The base install gains `httpx2` and `mcp-types`, and it loses `httpx-sse`,
  `pydantic-settings` and `python-dotenv`.
- Traces have no per-request MCP span. If one is wanted, it belongs in groundkit's own
  `telemetry.py`, where the tool name comes from the registry.

## Alternatives considered

**Stay on version 1 and wait.** Rejected. The 1.x line does not implement 2026-07-28, so
every client that drops the handshake would lose groundkit.

**Write the 2026-07-28 protocol by hand on top of version 1.** Rejected. It is a new
request format with its own headers, errors and discovery call, and the SDK already
implements it next to the older revisions.

**Use the SDK's high-level `MCPServer`.** Rejected. It builds input schemas from function
signatures and formats its own error messages. ADR-0014 decision 5 needs the schemas to
come from the request models and the errors from `service/errors.py`.

**Serve only 2026-07-28.** Rejected. Claude Desktop, Claude Code and other clients may
still open with the handshake, and serving both costs no extra code here.
