# MCP clients

This page connects groundkit to an AI assistant, Claude Desktop or Claude Code, so the
assistant can search your documents and cite where an answer came from. MCP (Model
Context Protocol) is the open standard that lets an assistant call an external tool in
this way, and the configuration below is all you need.

`grk serve-mcp` uses the **stdio** transport, which exchanges messages over the
process's standard input and output and is how most desktop AI clients expect a local
tool to communicate. `grk serve` exposes the same four operations over **streamable
HTTP** and also mirrors them as a **REST** API for callers that do not want to use
MCP. The target is that `grk ingest ./docs && grk serve-mcp` connects from Claude
Desktop or Claude Code with configuration someone else could follow, and this page is
that configuration.

Both transports serve the current MCP revision, 2026-07-28, and the four older ones that
open with an `initialize` handshake, back to 2024-11-05. You don't choose one, because
the server answers in the revision that your client speaks
([ADR-0029](../adr/ADR-0029-mcp-sdk-v2-serves-both-protocol-eras.md)).

## Prerequisites

```bash
pip install groundkit
```

(See [Installation](../getting-started/installation.md) to install from a clone.)

The server needs no extra. FastAPI, its ASGI server and the MCP SDK are base
dependencies, because
[ADR-0015](../adr/ADR-0015-service-dependencies-are-base-not-an-extra.md) holds that
"an extra may gate an option on a command, never the command itself."

A collection, which is a named, self-contained index, must exist before you point a
client at it, because the server never creates one:

```bash
grk ingest ./docs --index-dir "$PWD/.groundkit"
```

The client configuration below needs the same absolute `--index-dir`. This command
writes a collection named `default` under `.groundkit/`, and every request below uses
that name when it does not specify one.

By default the server answers BM25 searches only, and it refuses a request for another
mode or for reranking. For dense or hybrid search, do both of these steps:

1. Ingest with `--dense` from the first ingest, as the
   [Quickstart](../getting-started/quickstart.md) shows.
2. Add `--dense` to the `serve-mcp` or `serve` arguments, with the same `--embed-*`
   flags you used for the ingest.

For reranking, install the `rerank` extra and add `--rerank` to the same arguments.

## Claude Desktop

Claude Desktop reads server definitions from `claude_desktop_config.json`:

=== "macOS"

    ```
    ~/Library/Application Support/Claude/claude_desktop_config.json
    ```

=== "Windows"

    ```
    %APPDATA%\Claude\claude_desktop_config.json
    ```

Add a `groundkit` entry to `mcpServers`:

```json
{
  "mcpServers": {
    "groundkit": {
      "command": "/absolute/path/to/groundkit/.venv/bin/grk",
      "args": [
        "serve-mcp",
        "--index-dir", "/absolute/path/to/.groundkit",
        "--base-dir", "/absolute/path/to/docs"
      ]
    }
  }
}
```

!!! warning "`command` must be a path the client can actually execute"

    A bare `"command": "grk"` only works if `grk` is on the **PATH that the client
    process inherits**, which is not your shell's PATH. If groundkit lives in a
    virtual environment, as it does after `uv sync` from a checkout, `grk` is on no
    PATH and the client fails at launch. The error looks like the server
    disappearing or "failed to start", which reads like a groundkit bug and is not.

    Use the absolute path to the entry point:

    - **venv (Linux/macOS):** `<repo>/.venv/bin/grk`
    - **venv (Windows):** `<repo>\.venv\Scripts\grk.exe`
    - **`uv tool install groundkit` or a system-wide `pip install`:** bare `grk` is
      fine, since those put it on a PATH the client inherits.

    Check with `which grk` or `Get-Command grk`, and if that prints nothing, you need
    the absolute path.

**Use absolute paths for the arguments too.** Claude Desktop launches the server with
a working directory of its own choosing, so a relative `--index-dir .groundkit`
resolves against that directory rather than your project. The `--base-dir` argument is
required on both `serve` and `serve-mcp`, because it is the containment root that every
citation must resolve inside when `fetch_chunk` re-reads a source to verify a chunk.
Since `search` does not re-read sources for each result, `fetch_chunk` is where this
verification runs.

Restart Claude Desktop after editing the file.

## Claude Code

You can register the same server with Claude Code from the command line:

```bash
claude mcp add groundkit --scope project -- \
  /absolute/path/to/groundkit/.venv/bin/grk serve-mcp \
  --index-dir /absolute/path/to/.groundkit \
  --base-dir /absolute/path/to/docs
```

The same `command` rule applies here, so the executable after `--` must be a path that
the client can run. The `--scope project` option writes the entry to a `.mcp.json` file
at the project root instead of your personal configuration, which lets a team commit it
alongside the corpus it points at. The file has the same structure as the Claude Desktop
block above:

```json
{
  "mcpServers": {
    "groundkit": {
      "command": "/absolute/path/to/groundkit/.venv/bin/grk",
      "args": [
        "serve-mcp",
        "--index-dir", "/absolute/path/to/.groundkit",
        "--base-dir", "/absolute/path/to/docs"
      ]
    }
  }
}
```

The paths inside this file must be absolute on whichever machine runs it. Although
`.mcp.json` is checked out wherever a teammate clones the repository, the server still
starts in an unpredictable working directory.

## The four tools

SPEC.md §1.2 names four operations, and the server exposes exactly those four as tools:

| Tool | What it does | Returns |
|---|---|---|
| `search` | Runs a query against one collection (BM25, dense or hybrid), optionally reranked. | A `SearchResponse`, the same shape `grk search --json` prints, with citation-bearing results. |
| `fetch_chunk` | Fetches one chunk by id and re-verifies its citation by re-reading the source file, not the indexed copy. | A chunk, its citation and a verdict (`verified`, `drifted` or `unresolvable`). Content is included only when verified. |
| `list_collections` | Lists the collections in the server's index directory. | A list of collection names. |
| `index_status` | Reports one collection's document and chunk counts, embedding identity and retriever rebuild counts. | Counts, the embedding manifest when the collection is dense, whether dense search is available on this server, the collection's schema version (below the current one means it must be re-ingested to accept writes) and the rebuild counters (ADR-0026). No document content, no source paths. |

**Ingest is deliberately not among them.** Every operation is read-only, because adding
a write operation would require an authentication mechanism that the service does not
have (see Security posture below). `grk ingest` therefore remains a local command that
an operator types, and nothing reachable over a transport can build or modify a
collection.

## Streamable HTTP

`grk serve` runs the FastAPI application and mounts the MCP streamable-HTTP transport at
`/mcp`, alongside the same four operations as REST routes under `/v1/`. Point a
streamable-HTTP client at `http://<host>:<port>/mcp`, using the `--host` and `--port`
you passed to `grk serve` (loopback by default).

If you reach the service through `127.0.0.1`, `localhost` or `[::1]`, no further
configuration is required. If you point a *custom* hostname at the service, the request
is refused with 400 (REST) or 421 (`/mcp`) unless that name resolves to loopback. A
custom hostname can come from a `hosts` entry, a local DNS alias or a tunnel that
rewrites `Host`. The service validates the `Host` header on both transports
([ADR-0024](../adr/ADR-0024-host-header-validation-on-both-transports.md)). A
deliberately published bind (`--allow-remote-access`) accepts any `Host`. The matcher
is case-sensitive and does not strip a trailing root dot, so `LOCALHOST` and
`localhost.` are refused where `localhost` is accepted.

Both transports dispatch through the same operation registry
([ADR-0014](../adr/ADR-0014-read-only-service-surface-and-outbound-endpoint-safety.md)
decision 5), so a client on either transport exercises the same four operations against
the same collections. The only differences are the message framing, the way errors are
rendered and, for HTTP, the bound network socket.

## Security posture

!!! danger "The service has no authentication of any kind"

    Every operation is read-only, which is why the shared-secret header SPEC.md §7 asks
    for was skipped rather than built: there is nothing mutating to guard. **Two
    controls stand in place of a credential, and neither is one.** The bind decides who
    can open a connection: by default `127.0.0.1`, and anything else is refused unless
    you pass `--allow-remote-access`, which publishes your document content and absolute
    filesystem paths to anyone who can reach the port. `Host` validation decides which
    requests are answered once a connection exists, which stops a web page using your own
    browser to read a loopback port it could never route to
    ([ADR-0024](../adr/ADR-0024-host-header-validation-on-both-transports.md)). A
    published bind switches it off deliberately, since it protects nobody who could
    already connect directly. `search` responses carry source text; `index_status` and
    `list_collections` carry collection topology. None of it is behind a credential.

    There is no ingest and no delete over either transport.

Read [ADR-0014](../adr/ADR-0014-read-only-service-surface-and-outbound-endpoint-safety.md)
for the reasoning, and [Security](../security.md) and
[Known limitations](../limitations.md) for the rest. If you need remote access, put a
reverse proxy that enforces authentication in front of the loopback bind, rather than
exposing the service directly to the internet with `--allow-remote-access`.

## Troubleshooting

**`--base-dir` is required, and the server will not start without it, on both `serve`
and `serve-mcp`.** It is the containment root that `fetch_chunk`'s verification checks
every resolved path against. A service that could not verify a citation would ship the
opposite of groundkit's product claim, so there is no default.

**`--index-dir` must already exist; the server never creates it.** Point it at a
directory where you have already run `grk ingest`. If the client reports that the server
exited immediately, check that the directory exists and that its path is spelled the same
way as when you ingested it. A nonexistent directory is refused at startup rather than
created.

**Asking for a collection that does not exist returns not-found, not a new empty
collection.** Use `list_collections` to see what is there before calling `search`,
`fetch_chunk` or `index_status` on a name you are unsure of.

**If the client cannot launch `grk` at all,** the client process has a different `PATH`
from your shell, as described in the `command` warning above. This is the most common
setup failure, and in most clients it looks like a server crash.

**Test the command line before involving a client.** You can reproduce every launch
failure above from a terminal, where the error message is readable. Run the exact
`command` and `args` from your configuration and send one protocol frame:

```bash
echo '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"probe","version":"0"}}}' \
  | /absolute/path/to/.venv/bin/grk serve-mcp --index-dir /abs/.groundkit --base-dir /abs/docs
```

If the server writes a JSON object naming `groundkit` to stdout, it is working and the
problem is in the client configuration. A traceback, a "not found" message or silence
is the real error that the client was hiding. **Stdout carries JSON-RPC frames and
nothing else.** All logging goes to stderr, so any non-JSON line on stdout is a bug
worth reporting.

## Next

[Deployment](deployment.md) covers running `grk serve` as a long-lived,
network-reachable service. Read its no-authentication warning first.
[Retrieval modes](retrieval-modes.md) explains which retrieval mode suits the content
your assistant will search.
