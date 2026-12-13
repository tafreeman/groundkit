# Service

The service is groundkit's read-only surface, and it consists of a FastAPI application,
an MCP server over stdio and streamable HTTP, and the operation registry that both of
them dispatch through (ADR-0014).

Both transports render the same registered operations from `TOOLS`, and parity tests
catch a new operation that bypasses the registry. The two operational REST probes below
are the explicit exception. That is how "the service is read-only" is *enforced* rather than
asserted: `ToolSpec.side_effect` is a closed `Literal` with one member, and widening it
is a change `mypy --strict` blocks until someone makes it visibly.

Neither transport has any authentication. Two controls stand in its place, and they
stop different kinds of caller. The bind address decides who can reach the port, while
`Host` validation (ADR-0024) decides which arriving requests are answered. This control exists because DNS
rebinding can direct a browser onto a loopback socket without its owner routing to it.
Neither is authentication, and a deliberately published bind (`--allow-remote-access`)
turns the second off by design. See [Security](../security.md) and
[Known limitations](../limitations.md) for what that leaves open,
[the deployment guide](../guides/deployment.md) for choosing a bind, and
[the MCP client guide](../guides/mcp-clients.md) for connecting a client.

## Operational probes (unreleased)

- `GET /healthz` checks that the HTTP process responds. It does not read the index.
- `GET /readyz` returns 200 when the configured index path is a directory and 503
  otherwise. It does not check for data or verify retrieval health.

These routes are REST-only and intentionally absent from the OpenAPI schema and the MCP
tool list. See [deployment](../guides/deployment.md) for probe setup.

## Operations

::: groundkit.service.tools

## Request and response models

::: groundkit.service.schemas

## Error mapping

::: groundkit.service.errors

## REST surface

::: groundkit.service.api

## MCP server

::: groundkit.service.mcp_server

## Host binding

::: groundkit.service.binding
