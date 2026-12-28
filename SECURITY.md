# Security

This page explains how to report a vulnerability and then states what groundkit
does and does not guard against. Every claim is either enforced by a test or marked
as not yet closed. Read it before you deploy groundkit anywhere but your own laptop,
or before you expose its network surface beyond `127.0.0.1`. For plain-language
definitions of *MCP*, *citation* and *local-first*, see
[Concepts](https://tafreeman.github.io/groundkit/concepts/).

## Reporting

Report suspected vulnerabilities through GitHub private vulnerability reporting
on this repository, and do not open a public issue for a security report.

## Version scope

This page describes the `main` branch, not necessarily what `pip install
groundkit` installs. The published PyPI release is v0.2.2 (2026-12-26). Inbound
DNS-rebinding protection (`Host` validation, ADR-0024) shipped in v0.2.0; the
v0.1.0 wheel does not have it. See the `[0.2.2]`, `[0.2.1]` and `[0.2.0]` sections of
[CHANGELOG.md](https://github.com/tafreeman/groundkit/blob/main/CHANGELOG.md)
for what each release contains.

## What the service exposes

BM25 and hybrid retrieval over a persisted SQLite (plus optional LanceDB) index,
with
[citation-bearing search](https://tafreeman.github.io/groundkit/concepts/#grounding-and-why-verified-beats-asserted),
work locally against file and directory input. File loads are contained to an
allowed base directory (`ensure_within_base`). `grk serve` runs a FastAPI REST
surface and the
[MCP](https://tafreeman.github.io/groundkit/concepts/#mcp-how-an-assistant-like-claude-searches-your-documents)
streamable-HTTP transport in one process; `grk serve-mcp` runs the stdio
transport. Both expose the same four tools and nothing else (ADR-0014):
`search`, `fetch_chunk`, `list_collections` and `index_status`.

**Every operation is read-only on both transports.** The shared-secret header
SPEC.md §7 requires for mutating routes is not built, because the set of
mutating operations is empty. Any later change that adds one must build the
header, the constant-time compare and the unset-secret disable in the same
change, and must supersede ADR-0014 rather than amend it.

**There is no authentication.** The service discloses document content and
absolute filesystem paths to anyone who can reach the port. The `127.0.0.1`
default bind decides who can reach it (ADR-0014 decision 7), and that default is
load-bearing. A non-loopback `--host` is refused unless `--allow-remote-access`
is also passed, and passing that flag prints a warning that names what is exposed.
An operator who passes it has published their corpus.

## Inbound DNS rebinding (closed since v0.2.0, ADR-0024)

A bind to loopback is not a security boundary against a browser, because a page on
any site the victim visits can re-point its own hostname at `127.0.0.1` with a
short-TTL DNS answer. The browser then treats the service as same-origin, with no
CORS preflight and a fully readable response, while the connection genuinely arrives
from loopback, and only the `Host` header still names the attacker.

Both surfaces now check it against **one** allow-list derived at serve time from
the bind address:

- Starlette's `TrustedHostMiddleware` on the REST app, which also covers the
  mounted `/mcp` path.
- The MCP SDK's `TransportSecuritySettings` on the streamable-HTTP transport.
  The SDK defaults it off, and the lower-level API groundkit uses does not
  enable it.

The list holds `127.0.0.1`, `localhost` and `[::1]` (with or without a port),
plus the address actually bound when it is not one of those. A fixed list would
refuse every client of `grk serve --host 127.0.0.2`, which is a legal loopback
bind. The MCP transport also refuses any `Origin` outside the same set; an absent
`Origin`, which is what a non-browser client sends, is allowed. A forged `Host` is
refused on REST and on `/mcp`, shown to fail against unfixed source in both
directions (`tests/test_service_host_validation.py`).

**Whether the check is on depends on resolving the bind host, not on how it was
typed.** `--host localhost --allow-remote-access` binds a socket nothing
off-box can route to, which is exactly where rebinding applies. The derivation
resolves a name and keeps the check on when every answer is loopback, and keeps
it on when the name does not resolve, because turning it off needs positive
evidence that the socket is routable. An address literal is never resolved. The
bind guard itself still refuses to resolve: a wrong answer there would publish a
corpus, while a wrong answer in the allow-list costs at most a refused client
(ADR-0024 decision 3).

**Residuals, named rather than implied:**

- **Starlette admits any `[::…]`-shaped `Host` on the REST surface.** It strips
  the port by splitting on the first colon, so `[::1]:8765` reduces to `"["`,
  which the allow-list must contain for any IPv6 loopback client to work. That
  also matches other `Host` values beginning `[:`; `[2001:db8::1]` reduces to
  `"[2001"` and is refused. Rebinding cannot reach it, because a bracketed
  address literal is never a DNS answer.
- **The MCP matcher's port wildcard admits a non-numeric port on SDK 2.3.** With
  `localhost:*` on the list it tests `host.startswith("localhost:")`, so
  `Host: localhost:evil.com` and `Origin: http://localhost:evil` pass. A browser
  will not put a non-numeric port in a URL, and a non-browser client already on
  loopback needs no such trick. SDK 2.4 and later accept only digits there.
- **The two matchers treat letter case differently, and neither strips a trailing
  root dot.** Starlette compares with `==`, so REST refuses `LOCALHOST`,
  `LocalHost:8765` and `localhost.` with 400. The MCP SDK ignores case from 2.4
  on, so MCP accepts the first two and refuses `localhost.` with 421, while SDK
  2.3 refuses all three. Accepting another spelling of a listed name widens
  nothing, and each refusal fails closed, so this is a compatibility gap. It is
  left open on purpose: a normalising matcher was weighed and rejected in
  ADR-0024, and a test pins the current behaviour.
- **A hostname bind is resolved twice**, once for the allow-list and once by the
  ASGI server to bind. Only one direction matters: a name answering routable to
  the derivation and loopback to the bind leaves an unrestricted list on a
  loopback socket. That needs control of DNS for the operator's own bind name
  plus `--allow-remote-access`, which is deeper access than the attack this
  closes. Address literals, including the default bind, are not affected.
- **A genuinely routable bind turns the `Host` check off**, together with the
  widening `--allow-remote-access` authorises, and logs a warning (ADR-0024
  decision 3). Once the port is routable the check stops nobody who could not
  already connect, and a restrictive list would break every reverse-proxy and
  overlay deployment, which is the one way to put authentication in front of a
  service that ships none. `--allow-remote-access` alone does not disable the
  check: a bind that stays on loopback, including a hostname that resolves
  there, keeps it enforced and logs that.

**The library seam defaults closed.** `create_app` and `create_session_manager`
default `host_allow_list` to `LOOPBACK_HOST_ALLOW_LIST` (ADR-0025, amending
ADR-0024), so an embedding application that passes nothing gets the same
fail-closed posture as `grk serve`. A caller behind a reverse proxy under a name
this process cannot predict opts in with `UNRESTRICTED_HOST_ALLOW_LIST`. `grk
serve` always passes the derived list.

**No network-facing caller can set `base_url`, `index_dir`, `base_dir` or any
`embed_*` field.** Every request model is `frozen=True, extra="forbid"`, and a
test walks the generated OpenAPI schemas and every registered MCP tool's input
schema to confirm none accepts them (ADR-0014 decision 6). The embedder,
reranker, index directory and containment root come from serve-time resolution.

## Outbound requests

`utils/url_safety.py` validates every cloud-provider embedding endpoint in two
parts (ADR-0014 decision 10):

- **Shape**, checked once at embedder construction: a scheme allow-list, a
  non-empty host, and no userinfo, query string or fragment.
- **Address**, resolved immediately before every request. Every address the
  resolver returns is classified with `ipaddress` (never a regex), after
  unmapping IPv4-mapped IPv6 literals so they cannot slip past a `.is_loopback`
  check. Loopback, private, link-local, multicast, reserved and unspecified
  addresses are rejected. The one named exception is local Ollama traffic,
  scoped as a `ClassVar` on `OllamaEmbedder` rather than a constructor
  parameter, so requesting it for another provider is not writable.

The polarity differs from the inbound bind on purpose, so never unify them: the
same classification *requires* loopback for the inbound bind and *rejects* it
for outbound provider endpoints.

**URL ingestion shares the address check, not the shape check.** `grk ingest
<url>` (`UrlLoader`, ADR-0016) calls `ensure_safe_endpoint(...,
allow_private_endpoint=False)` immediately before every request, with no
private-endpoint exception. Its own shape check rejects userinfo and any query
parameter with a credential-shaped name (`token`, `key`, `secret`, `password` and
the rest of `CREDENTIAL_QUERY_PARAMS`), because a document URL legitimately
needs a query string for identity. That list is a denylist: `code` and `state`
are excluded as ambiguous, so a credential under an unlisted name still reaches
the fetch. Redirects are refused, not followed (`follow_redirects=False` per
request, and a 3xx raises). The body is capped in bytes and refused, never
truncated, past the cap. `timeout_seconds` bounds the whole exchange
(connect, status, headers and every body read) with `asyncio.timeout`, because
httpx's own timeout is per operation. DNS resolution before the fetch and the
snapshot write after it are outside that bound.

`sanitize_url` redacts userinfo and every query value from URLs that reach logs
and error messages. `follow_redirects=False` is also pinned on the embedding
client. That closes no present hole (an unfollowed 3xx already raises); it
guards against a future httpx default change and an injected client that sets it
`True` (ADR-0014 decision 11).

**Two things this does not close, for either outbound caller:**

- **Outbound DNS rebinding.** The answer can change between `url_safety`'s
  resolution and httpx's own connect-time resolution. The window is two
  resolutions in one process: small, not zero. Closing it needs connections
  pinned to the validated address with the original host kept in `Host` and SNI,
  which is not built.
- **The proxy bypass.** `trust_env=False` was rejected because it also disables
  `SSL_CERT_FILE` and `.netrc`, which operators need, to close a bypass in the
  same trust domain as `base_url` itself. The threat model is operator
  misconfiguration, not a hostile operator.

## Resource limits

- **A concurrency bound exists; rate limiting does not.** `search` and
  `index_status`, the two O(corpus) operations, acquire a semaphore admitting
  `service.tools.MAX_CONCURRENT_CORPUS_SCANS` at a time, shared across both
  transports. Peak memory tracks that bound rather than arrival rate. Waiters
  queue. `search` holds the bound across retriever acquisition as well, since a
  cache-miss rebuild is itself the O(corpus) step.
- It counts concurrent operations, not requests per caller per interval, so a
  client that waits for each response is unbounded and nothing attributes load to
  a caller. Neither control is a substitute for not exposing this surface to
  untrusted callers.
- **`cli.SERVE_MAX_CONNECTIONS` is a separate, generous backstop** against
  connection exhaustion only, passed to uvicorn as `limit_concurrency`. uvicorn
  counts connections server-wide, idle keep-alive included, and a trip answers
  503 on every route before routing, Kubernetes probes included. It is not a
  bound on in-flight requests.

## LLM boundary

Redaction at the LLM boundary (structural patterns by default, names only through
configured patterns) runs on every **chat** call that leaves the machine:
`build_chat` wraps cloud providers, and an Ollama server that is not on loopback
(ADR-0028), in `RedactingChat`, with no operator opt-out. Local mode sends
nothing anywhere. Redaction deliberately does not run on the cloud **embedding**
boundary (ADR-0017 decision 5). Redaction is pattern-based, covers one boundary,
and does not guarantee removal of all sensitive content even there. The full
inventory is in
[the LLM boundary doc](https://tafreeman.github.io/groundkit/architecture/llm-boundary/).
