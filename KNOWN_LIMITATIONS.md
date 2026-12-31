# Known limitations

What groundkit does not do, does only partly, or does with a known defect. This
file describes the `main` branch. The latest PyPI release is 0.2.2
(2026-12-26). An entry says so when it applies to one release only, and says
"by design" when the limit is a decision rather than a bug.

## Read this first

- **Local `.pdf` and `.html`/`.htm` ingest requires the optional `pdf` and `html`
  extras**, and scanned image-only PDFs (OCR) are not supported. Base installs
  read `.md`, `.markdown`, `.txt` files and `http(s)` URLs.
- **`search` does not re-check its results against their sources.**
  `fetch_chunk` and `verify_citation` are the steps that check.
- **Hybrid search cannot return "nothing found",** and dense search does not as
  configured. BM25 can.
- **`--dense` does not backfill an existing collection, and a chunker change
  does not re-chunk one.** Delete the collection and re-ingest.
- **The service has no authentication and no write operations.** The
  `127.0.0.1` bind is its only access control.
- **Redaction covers chat prompts only.** A cloud embedding provider sees your
  document and query text in the clear.
- **The faithfulness judge is advisory and uncalibrated.**

## Ingest and indexing

- **Local PDF and HTML ingest requires the optional `pdf` and `html` extras, and
  scanned image-only PDFs are not OCR'd.** `grk ingest` dispatches local `.pdf`
  files through `PdfLoader` (`PdfExtractor`, `pypdf`) and `.html`/`.htm` files
  through `HtmlLoader` (`HtmlExtractor`, `beautifulsoup4`) via `CompositeLoader`,
  storing them as `extracted`-class documents with their runtime extractor
  identity so `resolve_citation` can re-extract and verify citations. Scanned
  image-only PDFs without embedded text yield empty text and are skipped with a
  warning (OCR is out of scope). URL ingest stores a `snapshot`-class document
  and does not record an extractor identity.
- **Turning on `--dense` does not backfill an existing collection.** The
  incremental skip check runs before chunking and embedding, and its key
  (ADR-0009) deliberately leaves out the embedding identity. A collection first
  ingested BM25-only therefore keeps every unchanged document without vectors,
  and only documents whose content later changes gain them.
  - `dense` and `hybrid` search against a collection with no embedding manifest
    raise `ConfigurationError` (ADR-0008), so the half-dense case is loud.
  - Nothing detects a manifest-bound collection that is only partly embedded, or
    a later loss of some vectors (for example rows deleted from the `.lance`
    store): re-ingest skips unchanged documents, dense search returns the
    surviving subset as a success, and `index_status` still reports full counts
    (`BACKLOG.md` GK-034). groundkit does detect total loss.
  - Fix: delete `<collection>.sqlite3` and `<collection>.lance`, then re-ingest
    with `--dense`.
- **A change to chunker behaviour does not re-chunk an existing collection.**
  The skip key covers document content, the chunker's class name, the chunking
  configuration and any extractor identity (ADR-0009), not a chunker revision. After a fix inside
  `RecursiveChunker` with the same class and config, unchanged documents are
  skipped and keep their old chunk boundaries (and old vectors on a dense
  collection). Stored chunks stay valid, offset-verified substrings. Upgrades
  that change chunk boundaries say so in `CHANGELOG.md`. Fix: delete and
  re-ingest.
- **Stores created before schema version 3 refuse writes.** `upsert_document`,
  `replace_document` and `get_document_records` raise `StorageError` naming
  delete-and-re-ingest. Reads still work. There is no migration before 1.0
  (ADR-0004 decision 5). `index_status.schema_version` reports the collection's
  stamp (0 if it predates the stamp) and does not repair it.
- **Cross-store writes are not atomic.** SQLite and the vector store share no
  transaction. The write order is chunk, embed, write the manifest (once), add
  the new vectors, delete the previous document's vectors, commit SQLite last, so
  SQLite is never ahead of the vector store, and a document never has zero
  vectors mid-write.
  - A vector store *behind* SQLite is silent: the indexer skips the document as
    unchanged, and it never appears in dense results.
  - A crash can leave vectors under a document ID SQLite never recorded. These
    orphans are loud: `Retriever.search` raises `RetrievalError` for any query
    that ranks one, not only queries about that document. Prune sweeps iterate
    SQLite, so they cannot reach the orphans, and recovery is deleting and
    rebuilding the collection. Closing the gap needs a two-phase commit that
    `MetadataStoreProtocol` does not expose.
  - The indexer logs a mismatch between vectors deleted and chunks deleted as a
    warning rather than raising it, because a BM25-to-dense upgrade legitimately
    deletes chunks and zero vectors. `IndexReport` carries only the run's
    `vectors_deleted` total, so the warning is the only record of a mismatch.
  - The indexer refuses a BM25-only ingest into a manifest-bound collection
    with `ConfigurationError` (ADR-0011). The check cannot see a collection that holds
    vectors but never had a manifest written; the CLI cannot reach that state.
- **Total ingest size is unbounded.** Single files cap at 10 MiB
  (`DEFAULT_MAX_BYTES`); nothing caps file count or total bytes for a directory
  run.
- **groundkit does not strip a UTF-8 BOM.** The first chunk, and citations resolved from
  it, contain U+FEFF. This is cosmetic, because offsets stay correct.
- **The chunker silently overwrites a `source` key in `Document.metadata`.**
  It writes `document.source` over it, by design, so a read-back-and-
  re-ingest round trip does not error. A caller who stores their own `source`
  key loses it with no warning. Chunk metadata also keeps an ingest-time copy of
  `source`. Retrieval ignores it (ADR-0006), so it cannot produce a wrong
  citation, but it can be stale after a re-ingest and still appears in
  `RetrievalResult.metadata`.
- **A writer that loses a SQLite lock race waits, then fails.**
  `SQLiteMetadataStore` waits `BUSY_TIMEOUT_MS` (5 seconds), then raises
  `StorageError: database is locked`. Nothing above it retries, so running
  `grk ingest` against a collection the service is writing to can surface as a
  5xx that would succeed on a second try. Retry it.
- **Two first-time opens of case-only-different collection names can both pass
  the case-alias guard.** If two opens create `Alpha` and `alpha` at the
  same instant, both scan an empty directory and both proceed. The guard refuses
  the sequential case. On a case-sensitive filesystem you end up with both files,
  which collide when someone later opens the directory on a case-insensitive one. On a
  case-insensitive filesystem the second open is expected to land on the first
  store, which is the cross-collection leak the guard prevents. It matters only
  if several processes ingest into one index directory at once. Closing it needs
  an atomic name reservation, which is its own design decision.
  **Partly validated:** on Linux, a strict `xfail` test
  (`test_concurrent_first_opens_of_case_only_names_admit_only_one`) reproduces
  the race and fails the suite once it is fixed. The case-insensitive outcome comes
  from reading the code, not from a run; CI runs `ubuntu-latest` only. Run any
  fix on macOS or Windows before closing this entry.

### URL ingestion

- **The URL loader refuses an empty response rather than treating it as a
  deletion.** An emptied
  local file loads as `[]` and the indexer prunes its stored document. A fetched
  page that decodes or extracts to no text is an `IngestionError`, and the
  index keeps any stored copy. To remove a retired or broken URL document
  explicitly, run `grk delete <url> --collection <name>` (or call
  `Indexer.delete_source` / `Indexer.delete_document` from Python).
- **The URL loader refuses a credential in a URL by parameter name, and the name
  list is not exhaustive.** It always refuses userinfo (`user:pass@host`).
  `Document.source` holds the URL verbatim, so a credential under a name not in
  `url_safety.CREDENTIAL_QUERY_PARAMS` lands in SQLite, every result and
  citation, and the ingest log. `code` and `state` are deliberately absent
  because they are ordinary values in many URLs. The check covers the query
  (split on `&` and `;`), the fragment and `;` path parameters; in the last two
  only a `name=value` pair counts. Redacting instead is not possible without
  collapsing `?id=42` and `?id=43` onto one identity. Supply credentials out of
  band.
- **The fetch timeout bounds the network exchange, not everything `load()`
  does.** DNS resolution before the fetch and the snapshot write after it sit
  outside `timeout_seconds`. HTML extraction also runs after the fetch, in a
  thread that nothing can cancel. On CPython 3.11.9 and 3.12.7, a 25 KB body of
  repeated `<a ` took about 12 seconds to parse, and larger bodies take minutes;
  3.13.13 parsed the same body in 0.01 s. Run URL ingest on a current
  interpreter patch release. Bounding extraction properly needs a killable
  worker process, which does not exist yet.
- **The fetched body is held whole in memory.** The size cap, not streaming,
  bounds it, because the loader refuses a body past `DEFAULT_MAX_BYTES` rather
  than truncating it, and a truncated read would give offsets into a partial document.
  The snapshot and scratch writes run off the event loop.
- **Per-document snapshot cleanup is best-effort and there is no `grk gc`.** The
  indexer cleans up snapshots one document at a time. On an unchanged skip it removes the
  new fetch's duplicate and keeps the stored copy, and on a replace, delete or prune it
  removes the old document's copy (ADR-0023). To delete an entire collection and all of
  its on-disk artifacts (`<collection>.sqlite3` plus WAL/SHM sidecars,
  `<collection>.lance`, and `<collection>.snapshots/`), run
  `grk delete --collection <name> --drop-collection --yes` (or call
  `groundkit.indexer.delete_collection`). Per-document snapshot cleanup remains
  best-effort: a snapshot the indexer cannot unlink (permissions, a Windows share
  violation) is a logged warning, the next ingest of that source retries it, and there is
  no `grk gc`. A backup must cover all three artifacts; a restore from the `.sqlite3`
  alone cannot verify a `snapshot` citation.
- **On Windows the snapshot symlink guard is a no-op.** `O_NOFOLLOW` does not
  exist there, so `utils/path_safety.py` uses `0` and nothing follows or refuses
  a symlinked snapshot path. Both regression tests skip on win32, and CI runs Linux.
- **An `extracted` citation resolves only if its recorded extractor is installed.**
  A build with neither the `pdf` nor the `html` extra refuses every `extracted`
  citation, failing closed (ADR-0016 decision 2). `snapshot` citations resolve
  from the local snapshot.

## Search and retrieval

- **Hybrid search cannot abstain; dense search does not as configured.** BM25
  returns nothing when no chunk shares a term with the query. Dense returns its
  `top_k` nearest neighbours however far away they are. Dense does honour
  `score_threshold`, but the default is `None` and no defensible value has been
  measured. Hybrid cannot: fused scores are rank-derived, so
  `RetrievalConfig.score_threshold` applies to `bm25` and `dense` results only
  (ADR-0005 decision 6). No configuration makes a hybrid query abstain.
  `no_answer_abstained_count` is 0 for the dense and fusion stages as run
  while BM25 abstains on every no-answer query, so read abstention per stage,
  never as a delta. This is why the default stays BM25 (ADR-0007).
- **A dense or hybrid result list can be shorter than `top_k` while a retriever
  is open across an ingest.** A retriever is an `open()`-time snapshot. Dense
  search widens its fetch (up to `_MAX_SNAPSHOT_FETCH_ATTEMPTS`) to backfill hits
  from documents ingested after `open()`. If enough new content still outranks
  the eligible chunks, the retriever returns the list short and logs a warning.
  Reopening clears it. The retriever treats a collection that gains its embedding
  manifest after `open()` as unbound and refuses `dense` and `hybrid` until
  reopen. BM25 has no such gap: the stale index has no representation of new
  content at all. The service reopens automatically when it sees a newer ingest
  (ADR-0013).
- **A document record is read once per search.** A document deleted between two
  hits on it inside one `search` call still resolves from the earlier read.
  Fail-closed behaviour across searches is unaffected.
- **Metadata filtering supports bounded Chroma-compatible operators, with no
  substring, prefix, or regex matching.** `metadata_filter` accepts flat
  AND-joined equality pairs (`{"key": value}`), field operators (`$eq`, `$ne`,
  `$gt`, `$gte`, `$lt`, `$lte`, `$in`, `$nin`), and nested logical combinators
  (`$and`, `$or`) uniformly across `bm25`, `dense`, and `hybrid` modes via
  `Retriever.search`, REST `/v1/search`, MCP `search`, `grk search
  --filter`/`--filter-json`, and `grk answer --filter`/`--filter-json`.
  Validation at the API and CLI boundaries enforces strict key charsets and
  bounded limits (at most 16 keys per object, 64-character keys, 256-character
  string values, nesting depth 4, 32 total operator/expression nodes, and 32
  elements per `$in`/`$nin` list). Substring, prefix, regex, and full-text
  metadata operators are intentionally unsupported.
- **A filtered dense search costs O(corpus).** Metadata is one JSON blob, not
  columns, and the store keeps caller-controlled values out of LanceDB
  `WHERE` predicates (ADR-0004 decision 6). Every metadata filter — flat
  equality or nested operator expression — therefore over-fetches the whole
  table and evaluates in Python via `matches_filter`.
- **An unfiltered dense search also scores every vector.** groundkit builds no
  approximate nearest-neighbour index, so LanceDB scans the whole table for each
  dense or hybrid query. From a clone, `scripts/check_dense_index.py` reports this
  for a collection.
- **BM25 rebuilds in memory when a retriever opens**, an O(corpus) startup
  cost accepted under ADR-0002's revisit trigger.
- **An unselective BM25 query still scores most of the corpus.** `BM25Index.search`
  scores the union of the query terms' postings, so a selective query is cheap.
  A stopword present in every chunk puts every chunk in the candidate set. There
  is no stopword list and no early exit, since either changes results or needs a
  score bound. Scoring runs through `asyncio.to_thread`, but it is pure Python
  and holds the GIL, so the loop keeps turning while concurrent callers still
  contend.
- **Index rebuild cost in the service grows with the corpus.** Each ingest
  commit bumps a persisted generation (ADR-0013), and the next request after a
  bump rebuilds the BM25 index. Measured under a real `grk ingest` (ADR-0027),
  the rebuild count stays low and does not rise with the number of changed
  documents, but each rebuild's cost grows with the corpus. At the larger corpus
  measured, the ingest window's rebuilds cost more wall time than the ingest, and
  request throughput fell because the service never serves a waiter stale results. The reading is
  one machine and two corpus sizes. ADR-0027 withdrew the incremental
  remedy. Persisted postings is what the reading indicates, but it reverses
  ADR-0002's choice that SQLite is the sole durable truth and needs its own
  decision (`BACKLOG.md` GK-033).
- **The rebuild counters are process-local.** `index_status` reports
  `retriever_acquires`, `retriever_rebuilds`, `rebuild_seconds_total` and
  `last_rebuild_seconds` (ADR-0026). Nothing persists them, so a restart or an
  LRU eviction of the collection runtime resets them to zero, which means "no
  data", not "no rebuilds". Nothing aggregates them across processes.
- **The cross-encoder reranker is not part of `Retriever.search` or `SearchMode`.**
  It is reachable from the CLI through `grk search --rerank`, `grk answer --rerank`,
  and `grk eval --rerank`, and through the service (`grk serve --rerank`, then
  `rerank: true` per request); `Retriever.search` itself never calls it
  (ADR-0012 decision 2), and `SearchMode` stays `bm25 | dense | hybrid`. The rerank
  path over-fetches candidates to `MAX_TOP_K` and truncates to `top_k` after
  reranking, so a reranker cannot recover a document the upstream stage never
  retrieved.
- **A reranked hybrid search returns a ranking `--mode hybrid` never produces.**
  RRF is not depth-invariant: it sums `1/(rrf_k + rank)` over the rankings a
  chunk appears in at the fetched depth, so fusing at the wider rerank depth is a
  different ranking function, not a deeper slice. A chunk absent from the
  depth-10 fused list can rank first at depth 50. The response metadata records
  the input depth.
- **The two vector stores diverge on zero-magnitude vectors.** LanceDB cosine
  search omits them, while `InMemoryVectorStore` returns them at score 0.0. Real
  embedding models do not emit them.
- **Two byte-identical chunks tie in insertion order.** BM25 breaks ties by
  `content_hash`, which identical chunks share, and no content-derived key can
  separate them.

## Citations and verification

- **`search` does not verify its results against their sources; `fetch_chunk`
  is the step that verifies.** `search` returns the indexed text, because verifying
  every hit would cost one file read per result per query. `fetch_chunk` and
  `verify_citation` re-read the cited span and byte-compare it to the indexed
  chunk, which catches a same-length in-place edit, and report `verified`,
  `drifted` or `unresolvable`. A caller who quotes a `search` hit directly quotes
  unverified text. `resolve_citation` on its own is a resolver, not the verifier:
  it detects drift only by length.
- **Verification is a point-in-time check.** It describes the file as of the
  read; nothing stops an edit a moment later. A stored checksum would not change
  that, and groundkit deliberately does not add one, because the expected text is always
  available to compare byte for byte.
- **A verified citation checks the passage against its source.** It does not
  check that the passage supports an AI's answer, and the advisory judge (see
  "LLM features") is the only check on that.

## Service and network exposure

- **No authentication; the `127.0.0.1` bind is load-bearing.** Every response is
  unauthenticated by design (ADR-0014 decision 1). The bind decides who can reach
  the port and `Host` validation (ADR-0024) decides which arriving requests are
  answered; neither is authentication. `--allow-remote-access` publishes
  document text and absolute source paths (via `search`), and collection
  topology (via `index_status` and `list_collections`), to anyone who can reach
  the port. If you need remote access, put an authenticating reverse proxy in
  front of the loopback bind.
- **No mutating operation over either transport, by design.** There is no
  ingest or delete on REST or MCP (ADR-0014 decision 1). `search`, `fetch_chunk`,
  `list_collections` and `index_status` are the whole surface. Ingest is a local
  operator's CLI command.
- **`Host` validation has known gaps** (details in `SECURITY.md`). The first two
  admit more than intended, but neither is reachable by DNS rebinding; the rest
  are availability gaps.
  - The REST surface admits any `[::…]`-shaped `Host`, because Starlette strips
    the port at the first colon. An address literal is never a DNS answer.
  - The MCP matcher's port wildcard admits a non-numeric port, such as
    `localhost:evil.com`. A browser cannot be made to send one.
  - Matching is case-sensitive and does not strip a trailing root dot, so the
    service refuses `LOCALHOST` and `localhost.` (400 REST, 421 MCP). The trigger to
    fix it is a real client that cannot be configured around it.
  - `grk serve` resolves a hostname `--host` twice (once to derive the allow-list, once to
    bind), and the answers can differ. The dangerous direction needs control of DNS for
    the operator's own bind name plus `--allow-remote-access`. `grk serve` never resolves
    address literals, including the default bind.
  - `grk serve` classifies `--host ''` by resolving the empty string, which
    differs by platform. On Windows the allow-list is correctly unrestricted; on glibc the
    fail-closed branch makes it loopback-only on an all-interfaces bind, refusing
    legitimate clients. It needs `--allow-remote-access` either way.
- **`grk serve` bounds concurrent corpus-scale work; it does not rate-limit.**
  `search` and `index_status` share a semaphore of
  `service.tools.MAX_CONCURRENT_CORPUS_SCANS`. It counts concurrent operations,
  not requests per caller per interval, so a client that waits for each response
  is unbounded and nothing attributes load to a caller. The semaphore queues waiters
  rather than shedding them, so overload shows as latency and a slow corpus looks like a busy
  server. `cli.SERVE_MAX_CONNECTIONS` (uvicorn's `limit_concurrency`) is a
  separate, generous bound on connections only. uvicorn counts connections
  server-wide, idle keep-alive included, and a trip answers 503 on every route
  including the Kubernetes probes.
- **Read-only does not mean the process writes no bytes.** Opening a WAL database
  updates its `-shm` and `-wal` sidecars, and `SQLiteMetadataStore.open` runs
  `CREATE TABLE IF NOT EXISTS` and a best-effort chmod on every open (ADR-0014
  decision 4). The read-only claim covers durable document, chunk and manifest
  state, enforced in Python; the process holds a read-write file handle. In every
  deployment surface `/data/corpus` is a read-only mount (ADR-0021 decision 2);
  `/data/index` stays read-write. A read-only open path in `index/metadata.py`
  would close the rest and is its own `src/` change.
- **`index_status.dense_search_available` is configuration plus manifest, not a
  probe.** It is true when the collection is manifest-bound and the service was
  started with a dense path. It does not open the vector store, so a bound
  collection whose `.lance` directory someone deleted still reports `true`; only a
  `search` attempt reveals it (and fails closed).
- **A missing `chunk_id` returns 400, not 404.** `handle_fetch_chunk` raises
  `ConfigurationError`; telling it apart from an invalid collection name needs a
  new exception type (ADR-0014 decision 9) or message matching, and the code
  uses neither. A non-existent collection does return not-found.
- **Outbound DNS rebinding is not closed.** The answer can change between
  `url_safety`'s resolution and httpx's own connect-time resolution. Closing it
  needs connections pinned to the validated address with the original host kept
  in `Host` and SNI, which does not exist (ADR-0014 Consequences). It applies to
  cloud embedding endpoints and to URL ingestion.
- **The proxy bypass is not closed.** The project rejected `trust_env=False` because
  it also disables `SSL_CERT_FILE` and `.netrc`, which operators need. The threat
  model is operator misconfiguration, not a hostile operator.

## LLM features (`grk answer`, rewrite, judge)

- **Redaction runs only on chat prompts that leave the machine.** `build_chat`
  wraps every `openai_compatible` chat provider, and every Ollama one that is not
  on loopback (ADR-0028), in `RedactingChat`, with no operator opt-out and a
  fresh `Redactor` per call (a long-lived one could expand a token from one
  request into a value from another). The default patterns match structural
  values only: emails, E.164/US phone shapes, IPv4 addresses, long secret-shaped
  tokens. **No person-name pattern ships**, because name detection by regex is
  unreliable; only configured patterns redact names. You can configure patterns
  only from Python (`build_chat(..., redaction=...)`), because `grk` has no flag
  for it.
  - The **embedding** boundary is not redacted, by design (ADR-0017 decision 5):
    redaction tokens depend on encounter order, a vector over redacted text stops
    describing the stored chunk, and `CollectionManifest` records nothing about
    redaction. A cloud embedding provider sees all chunk and query text.
  - Text that already contains a token-shaped substring such as `[EMAIL_1]` is
    indistinguishable from a real token, so `restore()` corrupts it. Tested,
    unfixed.
- **groundkit detects truncated model output only in part** (ADR-0017
  decision 1).
  Truncated JSON fails to parse, and an answer cut before its last `[n]` marker
  fails the uncited-answer rule, but nothing detects a cut that removes only a
  trailing sentence from an otherwise well-formed cited answer.
- **There is no spend cap or token accounting** for chat providers.
- **`grk answer` is CLI-only; synthesis is off the service surface (ADR-0019).**
  Synthesis adds cost and egress amplification that a loopback bind does not
  bound. agentic-evalkit can grade groundkit's retrieval through the HTTP/MCP
  `ExecutionTarget` boundary, but not its generative half.
- **Prompt-injection defence is structural only.** Retrieved content passes
  through `sanitize_content` (`providers/context_assembly.py`): it neutralises
  delimiter-tag forgery, strips control characters and quote-prefixes each
  line. Instruction-like phrasing survives verbatim inside the quoting,
  so this raises the bar against naive smuggling and is not a guarantee a model
  treats the content as inert. The ported `TokenBudgetAssembler` and
  `frame_content` are available but unwired.
- **Citation-marker parsing is naive.** Every `[n]` in a completion counts as a
  marker, including bracketed numbers inside echoed source text; text alone cannot
  reliably tell the two apart. Redaction tokens cannot collide with
  markers (the marker regex is digits-only).
- **Query rewrite is reachable only through `grk answer --rewrite`, and no eval
  number measures it.** Its effect on retrieval quality is unquantified. A
  rewrite failure is a typed error, never a silent fallback to the original
  query.
- **The faithfulness judge is advisory and uncalibrated.** Verdicts gate nothing
  and never affect the exit code. The judge raises `JudgeError` on malformed or
  incoherent model output and never coerces it. No human-labelled verdict set exists, the
  calibration procedure needed before it could gate is in the `providers/judge.py`
  module docstring, and `ci.yml` never runs the judge.

## Evals and measurement

- **Quality deltas are point estimates from a small corpus.** The golden corpus
  is a handful of documents, so a result may not survive corpus growth. A local
  gated run (`EVAL_GATED=1`, `nomic-embed-text` through Ollama) found dense and
  fusion improving on BM25 with no metric regressing, and a BM25-input rerank
  stage improving on the baseline. The fusion-input rerank delta supports no
  conclusion: it is confounded (below) and sits within a small number of query
  flips. Values live in generated artifacts, and the docs never restate them.
  `eval-gated.yml` (Mondays 06:00 UTC) and `rerank-gated.yml` (Mondays 06:30 UTC)
  re-measure weekly, plus on a PR label or manual run; `ci.yml` never runs them.
  The offline BM25 baseline has a per-PR floor (`evals/bm25-floor.json`, checked
  by `bm25-floor.yml` and `release-gates.yml`).
- **Offline test doubles produce noise.** `InMemoryEmbedder` makes hash-derived
  vectors with no semantic signal and, on the golden corpus, reports both dense
  stages as regressions. The CLI stamps a warning on such a report, and
  `RunConfig.embedding` records the provider so an artifact labels itself. The
  default `pytest` suite exercises the `rerank` stage through a stub reranker
  for the same reason (the `rerank` extra pulls torch and is not in the dev
  group), so a rerank delta that means anything needs `RERANK_GATED=1` and
  `uv sync --extra rerank`.
- **A fusion-input rerank delta is not the reranker's own contribution.** Against
  `stages[0]` it sums fusion's gain over BM25 with rerank's gain over fusion.
  `derive_rerank_attribution` (`evals/delta.py`) diffs against the input stage
  and the CLI prints both, but that is a clean isolation of the cross-encoder only
  when the input is `bm25`. RRF is not depth-invariant (see above), so a
  fusion-input diff compares the rerank pipeline at the wider depth against fusion
  as reported.
- **Latency percentiles come from a small sample.** There is one measurement per
  judgment, so p95 and p99 are order-of-magnitude indicators. With rerank, p99 is
  the sample maximum, and the one-time cross-encoder model load dominates it,
  not steady-state inference. On the gated run `recall@10` also reached its
  ceiling on the rerank stage, so on this corpus it cannot discriminate a better
  reranker.
- **Stage latency leaves out query embedding.** `run_eval` embeds every judgment
  query once, before the first stage, and the dense, fusion and rerank stages reuse
  those vectors. Their `latency_ms` covers retrieval and reranking only, so it is not
  comparable with reports from 0.2.2 or earlier, which included one embedding call per
  query. Scoring is serial by default, and raising `scoring_max_concurrent` adds time
  spent waiting on other judgments to each figure.
- **`run_eval` requires a disposable vector store.** It must be empty
  (`ConfigurationError` otherwise) and `run_eval` deletes every vector the run
  writes on exit, including on failure, because stranded vectors make a live collection's
  dense searches fail closed. The gap: `Indexer` commits SQLite last, so a crash
  part-way through ingest can leave the in-flight document's vectors in a store
  SQLite never recorded, and the purge, which enumerates documents through
  SQLite, cannot see them. The emptiness guard bounds this to a store the caller
  already declared disposable.
- **Synthesis quality is unmeasured by the default `pytest` suite.**
  `grk eval --synthesis` runs the planted-marker citation-echo check against a
  real chat provider and writes `evals/results/echo-latest.json`. There is no
  offline double, because an echo number from a scripted chat would be noise.
  `--judge` requires `--synthesis`, folds the judge tallies into the main report,
  and gates nothing. `eval-gated.yml` runs `grk eval --dense --synthesis --judge`
  weekly, so a falling faithfulness tally fails no build.
- **The adversarial category is not a prompt-injection resistance test.** It
  asserts fixture correctness: the documents genuinely contain injection-styled
  text and retrieval returns it verbatim like any other content. A passing
  adversarial test is not a claim that groundkit resists prompt injection.
- **Boundary-straddling gold quotes inflate nDCG's ideal ranking.** A gold
  quote that spans a chunk boundary resolves to two relevant chunks, so a
  retriever that finds the answer through either half cannot reach 1.0. SPEC.md
  §6 specifies `min(|gold|, 10)` with no span/chunk distinction. recall@k is a
  hit rate and is unaffected.
- **No-answer queries are keyword phrases, not questions.** The tokenizer is a
  bare `\w+` split with no stopword removal, so a sentence-shaped query shares
  words with any English prose, scores above zero and returns hits, and
  abstention would be unobservable. The asymmetry is deliberate.
- **Baseline deltas are intra-run only.** `evals/results/` is gitignored, so no
  historical artifact exists to diff across runs.
- **Cutoffs are fixed at 1, 5 and 10.** `run_eval` refuses a `top_k` below
  `MIN_EVAL_TOP_K` (10) rather than publish an `@10` field computed from a
  shorter list. Evaluating a top-3 system is not expressible without
  configurable cutoffs in the schema.
- **The BEIR adapter handles binary relevance only.**
  `groundkit.evals.beir.adapt_beir_dataset` raises `EvalError` on any qrels
  score outside `{0, 1}` (TREC-COVID and FiQA grade 0-2), because a `GoldSpan`
  has no field for a grade and flattening would report binary nDCG that reads as
  comparable to a published graded number. SciFact and NFCorpus's binary splits
  adapt cleanly.
- **The BEIR adapter refuses Windows-reserved names and case-colliding ids on
  every platform**, not only where the collision is real, so a corpus adapts
  identically on any machine. The adapter can reject a legitimate id on a platform
  where it would have worked.

## Deployment (container, Kubernetes, Terraform)

`infra/README.md` is the status board for what has run, with dated rows. Every
path has run at least once, but the scopes below are narrower than a green
row suggests.

- **A container cannot enforce the loopback bind.** Inside a container a process
  bound to `127.0.0.1` is reachable from nothing, so the image binds `0.0.0.0`
  with `--allow-remote-access` and the guarantee moves to the publish boundary:
  host-loopback publish in compose, a ClusterIP Service in Kubernetes, no ingress
  rules in Terraform (ADR-0021 decision 1, ADR-0020 decision 2). `docker run -p
  8765:8765` and `--network host` publish an unauthenticated, content-bearing
  surface on every host interface, and the image cannot tell them from the safe
  case. `Host` validation is off in a container for the same reason.
- **No registry hosts a groundkit image.** The image reference in
  `deployment.yaml` is a placeholder that will not pull, and the Terraform
  module's `container_image` has no default.
- **The compose loopback check ran from the host only.** A control container
  published on `0.0.0.0` answered on the host's LAN address, while the same
  address refused connections to the service published on `127.0.0.1`.
  The check ADR-0021 decision 1 names, a connection attempt from a different
  host, could not complete on the network available. "The bind is correct"
  and "no external host was ever refused" are different claims; only the first is
  demonstrated.
- **The Kubernetes run was single-node.** The documented sequence ran end to end
  on one node (Docker Desktop, kind mode), which cannot produce a
  `ReadWriteOnce` multi-attach failure. Multi-node behaviour is unproven.
- **The Kubernetes boundary rests on a NetworkPolicy, which can be silently
  inert.** A ClusterIP closes the cluster's edge only; every pod can still dial
  it. `infra/k8s/networkpolicy.yaml` (default-deny ingress) closes in-cluster
  reachability, but on a cluster whose CNI does not enforce NetworkPolicy the API
  server accepts the object, reports no status and emits no warning. Confirm
  enforcement against the cluster; no manifest can assert it. The same policy may
  break `kubectl port-forward` on a CNI that blocks node-to-pod traffic. compose
  and Terraform rest on a kernel-level socket bind instead.
- **The Kubernetes probes prove little.** `/healthz` proves only that the process
  answers HTTP; `/readyz` proves the index directory exists (one `stat`).
  Neither proves any collection is usable. The Dockerfile `HEALTHCHECK` targets
  `GET /v1/collections`.
- **Three Kubernetes sequencing rules are not enforceable by a manifest** (all in
  `infra/README.md`, none checked by anything):
  - Scale the Deployment to zero before either one-shot runs. One
    `ReadWriteOnce` claim admits one pod, so on a multi-node cluster the one-shot
    sits Pending on a multi-attach error. The wrong order passes on a laptop
    cluster and stalls in production.
  - Set the image in both `k8s/kustomization.yaml` and
    `k8s/ingest/kustomization.yaml`. An `images:` transformer reaches only its own
    kustomization's resources, so setting one leaves the other on the
    unpublished placeholder.
  - Delete the ingest Job before re-applying it. A Job's pod template is
    immutable, so `apply` over a completed Job creates no pod, and a following
    `wait --for=condition=complete` returns immediately against the previous
    run. Re-ingesting then reports success having done nothing.
- **The base kustomization pins `sortOptions: order: fifo`, and that is
  load-bearing.** The default sort places `NetworkPolicy` after the Deployment,
  so a first `apply -k` could create a reachable pod before the deny policy.
  CI renders the manifests but does not assert the order; check with
  `kubectl kustomize infra/k8s`.
- **The Kubernetes manifests do not solve getting documents onto the volume.**
  `pod-corpus-loader.yaml` is a `kubectl cp` target and a recipe; a real
  deployment substitutes whatever it already uses.
- **The Terraform module is single-instance, x86_64, and has no backups.**
  `prevent_destroy` on the data volume means the index survives instance
  replacement and nothing more: no snapshot schedule, no DLM policy (SPEC.md §7
  makes backup scope and retention product decisions owed before any deployment
  beyond one user's machine). Every AMI or instance-type change is downtime.
  A validation rule limits `instance_type` to x86_64, so `plan` refuses a Graviton
  type; arm64 needs a multi-architecture image build.
- **The Terraform module needs outbound HTTPS at boot, so a private subnet needs
  NAT.** Bootstrap installs docker from Amazon Linux's CDN and pulls the image.
  `create_ssm_vpc_endpoints` carries only the Session Manager control channel, so
  on an egress-free subnet you get an instance you can open a session to and no
  service running. It creates `ssm` and `ssmmessages` only; `ec2messages` is the
  legacy channel and not offered in every region (add it through
  `ssm_vpc_endpoint_services` for an older agent). A genuinely egress-free
  deployment needs a prebaked AMI, or `ecr.api`/`ecr.dkr` interface endpoints plus
  the `s3` gateway endpoint and a VPC-reachable package mirror, none of which this
  module builds (ADR-0020 decision 3). A default VPC that is all-public with no
  NAT does not satisfy the requirement: `associate_public_ip_address` is pinned
  `false`, so the apply succeeds and bootstrap then fails at `dnf install`.
- **The Terraform module derives the embedding egress rule, and `plan` refuses two
  endpoint forms.** The standing egress rule is TCP 443, and `embedding_base_url` adds
  a rule for its own port when that is not 443 (Ollama listens on 11434). A DNS name
  cannot become a CIDR at plan time and needs `embedding_egress_cidr`. An IPv6
  endpoint is unsupported at any port, because the module writes `cidr_ipv4` rules
  only.
- **The module limits some Terraform inputs to character classes** because
  bootstrap writes them into files on the instance. `container_image`, `embedding_base_url` and
  `collection` exclude the single quote, `$`, backticks, backslashes and
  whitespace. `plan` rejects a legitimate value outside those classes.
  `data_volume_type` accepts only `gp3` and `gp2`: `io1`/`io2` need an `iops`
  argument the module does not set, and `st1`/`sc1` have a 125 GiB minimum the
  default size violates.
- **CI does not check the Terraform resource `precondition` refusals.** They
  passed under `terraform test` with a mocked provider on 2026-08-16
  (`infra/README.md`), but no workflow re-runs that suite. CI checks the state
  they reject, not the rejection. The `instance_type` refusal is a variable
  `validation`, which `terraform console` can check directly.
- **The Terraform apply has run once, with a narrow scope:** one real AWS
  account and region, BM25-only, without SSM VPC endpoints. It needed a NAT
  gateway and route table created outside the module.

## Observability

- **A span records only if an SDK tracer provider is installed.** With only
  `opentelemetry-api` (a base dependency) spans are non-recording. Installing the
  `otel` extra and setting `OTEL_*` is not enough on its own: the CLI calls
  `telemetry.configure_tracing()`, and a library embedder must call it too.
- **Spans have been checked against a live Jaeger in one session only**, for
  ingest, retrieve and synthesize, with the attribute allowlist holding (no
  query text, source path or content). The synthesize check used the host's
  Ollama, because the compose stack's own `ollama` volume holds only the
  embedding model.
- **There is no per-file child span.** Per-file latency under `index_directory`'s
  concurrent fan-out needs its own decision about span semantics.

## Notes for maintainers

These do not change what a user sees; they are traps for whoever edits the code.

- `index/dense.py` is in the coverage `core_subset` and is a mixed file: about
  two-thirds shared helpers plus `InMemoryVectorStore`, one-third
  `LanceDBVectorStore`. Well-covered LanceDB rows can mask a thin in-memory path
  or the reverse. It stays safe only while `lancedb` is pinned in the dev group,
  which is a convention, not an invariant. `index/metadata.py` is outside the
  subset by per-file reasoning recorded in `pyproject.toml`.
- `uv run mypy` can disagree with itself depending on whether the `rerank` extra
  is installed, because the `type: ignore` comments guarding the optional import
  in `retrieval/rerank.py` become unused when it resolves (both codes carry
  `unused-ignore` as a mitigation). No CI job runs mypy with the extra installed,
  so this class of failure surfaces only locally.
- `Chunk.content_hash` recomputes on every access, deliberately. Caching it
  with `functools.cached_property` would unfreeze the model, because pydantic's
  `__setattr__` special-cases `cached_property` before it consults `frozen`.
  `TestChunk::test_content_hash_cannot_be_decoupled_from_content_by_assignment`
  pins the refusal.
- `Retriever` reads provenance through `DocumentRecordStoreProtocol`
  (`get_document_record`, `get_document_records`, `count_documents`,
  `count_chunks`), and its `isinstance` check is all-or-nothing. A store
  implementing only part would silently take the slow whole-table fallback, and
  a store with no implementation degrades to `("text", None)`. No second real
  store exists today. `SQLiteMetadataStore` implements all four and a
  conformance test pins it.

## Out of scope for v1 (will not be built)

- Multi-tenant auth. This is a single-operator service with no authentication
  and no mutating routes.
- Distributed indexing. It is one node and a file-based index.
- Fine-tuning of embedding or rerank models.
- Agent loops. This is a retrieval service, not an agent runtime.
- A UI beyond the docs site.
- GraphRAG.
- Broad vector-DB support. LanceDB (dense) and SQLite (metadata) sit behind
  interfaces; pgvector is a designed-for extension point, not a v1 feature.
- A semantic key-value memory store. ADR-0001 dropped ARP's `memory.py`:
  its in-process key map is non-durable even over a persistent store.
- LLM-based reranking. Rerank is a local, non-LLM cross-encoder only.
