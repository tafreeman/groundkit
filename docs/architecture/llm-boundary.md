# The LLM boundary

This page answers one question: **when does anything you have indexed, or anything you
type into a query, leave this machine, and what gets stripped out first?** Read it
before you index sensitive material or turn on a cloud embedding or chat provider.
[Concepts](../concepts.md) explains the terms (*embedding*, *reranker*, "the LLM
boundary"). One term is defined here: **redaction** is a pattern-based pass
that replaces values such as email addresses and phone numbers with placeholder tokens
before the text reaches a cloud provider. It does not promise to catch everything
sensitive, as the sections below explain.

SPEC.md §2 promises "Deterministic core, LLM at the boundary" and "Anonymization at the
LLM boundary", and requires this boundary to be documented: **where text can leave the
process, what is redacted, and what is not.** This page describes the current behaviour
of the code, and it says so wherever that behaviour differs from the design intent.

!!! note "The redaction pass runs on exactly one boundary"

    `groundkit.providers.redaction` is wired into **chat prompts that leave the
    machine**: `build_chat` wraps every `openai_compatible` chat provider, and every
    Ollama chat provider that is not on loopback, in `RedactingChat`, with no operator
    opt-out (ADR-0017, ADR-0028). The **embedding** boundary is deliberately *not*
    redacted, a recorded SPEC §2 deviation (ADR-0017 decision 5; reasons in section 2
    below).

## The short version

With the default configuration, groundkit makes no network calls except to a loopback
Ollama endpoint, so nothing leaves the machine.

- Set `EmbeddingConfig.provider` to `openai_compatible` and **your full document text and
  every query go to that endpoint verbatim, unredacted**.
- Set `ChatConfig.provider` to `openai_compatible`, or point the Ollama chat provider at
  another machine, and the prompt text `grk answer` sends goes through the pattern-based
  redaction pass first. That is a narrower promise than it sounds; its limits are below.

## Egress inventory

Every point where bytes derived from your content can leave the process, plus the one
path where the process reaches out to an address you gave it (URL ingestion, row 6).

| # | Path | What leaves | Default | Redacted? |
|---|------|-------------|---------|-----------|
| 1 | `OllamaEmbedder` | Chunk text at ingest; query text at search | **On**, loopback only | No. At the default loopback `base_url` it does not leave the machine |
| 2 | `OpenAICompatibleEmbedder` | Chunk text at ingest; query text at search | Off (opt-in) | **No. Deliberate deviation, ADR-0017 decision 5** |
| 3 | `CrossEncoderReranker` model load | Model *name* only, to a model host | Off (`rerank` extra) | N/A, no content in the request |
| 4 | `OllamaChat` (`grk answer`, `grk eval --synthesis`) | Query, retrieved chunk text, candidate answers: whatever the rewrite/synthesis/judge prompt carries | Off (opt-in commands), loopback only | On loopback, no: the text does not leave the machine. At any other `base_url`, the same pattern pass as row 5 (ADR-0028) |
| 5 | `OpenAICompatChat`, always inside `RedactingChat` | The same prompt text, after the pattern pass | Off (opt-in) | **Pattern-based**: structural values by default, person names only via configured patterns |
| 6 | `UrlLoader` (`grk ingest <url>`, ADR-0016 Wave 4) | The URL itself (host, path, query string) to whatever endpoint it resolves to. Inbound fetch, not content egress: nothing from your existing corpus is sent | On whenever a URL is ingested (opt-in per invocation) | N/A, no content to redact; guarded by the SSRF checks in section 6 |

### 1. Ollama embeddings: the default

`OllamaEmbedder` POSTs to `{base_url}/api/embed` with the raw text of every chunk at
ingest and the raw query at search. `base_url` defaults to `http://127.0.0.1:11434`
(`config.DEFAULT_OLLAMA_BASE_URL`). The text is sent, but to loopback,
so it never reaches a network interface. That default is the whole local-first guarantee.
SPEC.md §7 records this endpoint as the one named exception to the SSRF guard.

!!! note "`base_url` is operator-controlled and not validated as loopback"

    Nothing in `EmbeddingConfig` constrains `base_url` to a local address. Point the
    *Ollama* provider at a remote host and you get the egress described in row 2 (full
    document text over the network) while your config still reads `provider = "ollama"`.
    The provider name is not the boundary; the URL is.

### 2. OpenAI-compatible embeddings: the real boundary crossing

`OpenAICompatibleEmbedder` POSTs to `{base_url}/v1/embeddings`. This is the path SPEC.md
§2's anonymization requirement was written for, and it is where the requirement is
**deliberately not met** (ADR-0017 decision 5). Three reasons:

- Redaction tokens are allocated in encounter order, so the same value redacts to
  different tokens in the ingest process and the search process. That splits the semantic
  space.
- A vector computed over redacted text stops describing the chunk the store holds.
- `CollectionManifest` records nothing about redaction, so a collection mixing redacted
  and unredacted vectors would pass ADR-0004's identity check, the silent-corruption
  class that check exists to catch.

Reopening this needs value-derived stable tokens *and* a redaction marker in the manifest,
together.

**Sent:** the full text of every chunk of every document you ingest, and every query,
batched (`EmbeddingConfig.batch_size`, default 32) and otherwise unmodified.
**Redacted:** nothing, on purpose.
**Protected:** credentials, not content. The API key is read from
`os.environ[config.api_key_env]` at call time and is never stored in the config object,
logged or written to an index. Credential scrubbing covers exception messages and their
`__cause__`/`__context__` chains (ADR-0001 hazard 6). `base_url` is scrubbed from error
messages too, because it can carry a credential in its userinfo component.

In short: **groundkit protects your key from the logs; it does not protect your documents
from the provider.**

### 3. Cross-encoder rerank: model download, not content upload

`CrossEncoderReranker` is a *local* model (see
[Concepts](../concepts.md#reranking-a-slower-more-careful-second-pass)) that scores
query/passage pairs in-process, so no chunk text is transmitted to rerank it. The
only network event happens on the first load, when `sentence_transformers.CrossEncoder`
resolves the model name against a model host and downloads the weights to a local cache.
Only the model name is sent over the network, and only once. If your machine is
air-gapped, populate that cache in advance.

### 4-5. The chat boundary: rewrite, synthesis and the judge share one seam

`grk answer` (and `grk eval --synthesis`) route every LLM feature through a single
`ChatProtocol` provider. The optional query rewrite sends the query, synthesis sends the
query together with the sanitized text of every retrieved chunk, and the advisory judge
sends the query, the candidate answer and the source texts. Because the provider is the
egress point, the inventory above lists providers rather than features.

**Local (`OllamaChat`, the default):** the prompt is sent to loopback verbatim, as in
row 1. It does not leave the machine, so a redaction pass would add cost for no benefit
(ADR-0017).

!!! note "Off loopback, Ollama is redacted"

    `build_chat` returns a bare `OllamaChat` only when `base_url` is `localhost` or a
    loopback IP literal. Any other host, including a private address or a host name that
    resolves to loopback, gets `RedactingChat` with the default patterns (ADR-0028). A
    caller that passes a `redaction` config gets the wrapper with that config on either
    address.

**Cloud (`OpenAICompatChat`):** `build_chat` always wraps it in `RedactingChat`. There is
no bare-cloud-chat path and no opt-out flag, and a cloud chat config with an explicitly
empty pattern set is refused at construction. Each call builds a fresh `Redactor`, redacts
the prompt and system text, and restores the tokens in the completion. Each call needs
its own redactor, because a long-lived one would let `restore()` expand a token created
in one request into a value captured in another. That would be a cross-request disclosure
caused by the mitigation itself, and a regression test covers it.

**What the pattern pass covers:** the default floor is structural: emails, E.164/US phone
shapes, IPv4 addresses and long secret-shaped tokens. **Person names are redacted only via
operator-configured patterns.** No default name regex ships, because detecting names with
a regex is unreliable enough that shipping one as "redacts names" would be a false
promise. You configure patterns in Python, by passing a `RedactionConfig` to
`build_chat`. The `grk` commands have no flag for it, so with them, assume names cross
the wire.

### 6. URL ingestion: an inbound fetch, guarded like the outbound ones

`UrlLoader` (`grk ingest <url>`, ADR-0016 Wave 4) fetches a *new* document in and stores a
local snapshot of what it read. It is listed here because "the process opens a socket to an
address derived from user input" is the shape SPEC.md §7's SSRF guard
exists for. This loader shares that guard (`utils/url_safety.py`) with the cloud
embedding path in row 2.

- Every fetch is checked immediately before the request, not once at construction (DNS can
  change in between), via `ensure_safe_endpoint(..., allow_private_endpoint=False)`.
  Unlike `OllamaEmbedder`, `UrlLoader` has no private-endpoint exception.
- Redirects are refused rather than followed, and a URL with userinfo
  (`user:pass@host`) is refused before the fetch.
- A URL whose query string has a credential-shaped parameter name (`token`, `key`,
  `secret`, `password` and the rest of `url_safety.CREDENTIAL_QUERY_PARAMS`) is refused,
  not redacted: `documents.source` is `TEXT UNIQUE NOT NULL`, and redacting the query
  would collapse two distinct URLs onto one stored identity. The denylist is
  non-exhaustive on purpose (`code` and `state` are excluded as ambiguous), so a credential
  under an unlisted parameter name still gets through.
- The response body is bounded by a byte cap and refused, never truncated, past it.

**Not closed:** DNS rebinding between `url_safety`'s resolution and the connection `httpx`
makes, and the general proxy-bypass risk `trust_env` carries. Both are shared with the
embedding-egress path and stated in [Security](../security.md).

## What is not on the list

- **File ingestion never fetches.** `FileLoader.load` reads from disk inside an
  `allowed_base_dir` containment check and opens no socket.
- **The index is local files.** SQLite metadata and the LanceDB table are written to
  `index_dir`, and the persistence layer opens no socket.
- **The retrieval path is pure.** BM25 scoring, RRF fusion and citation resolution are
  deterministic in-process code with no I/O beyond the store.
- **Logging never carries content.** SPEC.md §3: document content and queries are never
  logged at info level.

The REST and MCP surfaces are read-only with no mutating operation on either transport
(ADR-0014), so SPEC.md §7's shared-secret obligation is dormant until one exists.

## Practical guidance

- **Indexing anything sensitive?** Stay on the default. Local Ollama plus a file-based
  index means no text leaves the machine, and you do not have to maintain that: it is what
  happens if you change nothing.
- **Using a cloud embedding provider?** Assume the provider sees everything you index and
  search for, and check `base_url` as carefully as you check `provider`, because the URL
  decides where the text goes.
- **Air-gapped?** Everything works except the first cross-encoder model load, so pre-seed
  the model cache and the `rerank` extra runs offline too.
- **Using a cloud chat provider with `grk answer`?** The pattern pass covers structural
  identifiers, not meaning, so the provider still sees the substance of retrieved content,
  your questions and every person name in them. Redaction narrows what crosses the
  boundary; it does not make cloud synthesis private.
- **Ingesting a URL?** The fetch is guarded (SSRF checks, refused redirects, refused
  userinfo and credential-shaped query parameters, a byte cap), but the credential check
  is a denylist, and DNS rebinding between the safety check and the connection is not
  closed. Do not rely on it for a URL whose operator you do not trust.
