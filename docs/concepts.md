# Concepts

The other pages assume you know what a *chunk* is, what *BM25* means, why an *ADR*
gets written, and what makes a citation *verified* rather than merely *asserted*.
This page explains each once, in plain language. No background in search or
machine learning is needed. If you know the territory, skim it for what is
specific to this project: the grounding mechanism, the eval harness's baseline
discipline and exactly where the LLM boundary sits.

## Grounding, and why "verified" beats "asserted"

This is the idea groundkit is built around. Ask a language model a factual
question and it answers fluently whether or not it knows. That is
**hallucination**: nothing forces the words it generates to correspond to
anything real. The failure that matters is "wrong with no way to tell", because a
hallucinated answer and a correct one read identically until someone checks.

A system that answers *from your documents* can fail the same way. It can invent
a fact, or it can **cite a source that does not say what was claimed.** A citation
nobody checks is decoration.

groundkit ties every passage it returns to an exact **character range in a
specific source file**: not "somewhere in `policy.md`", but "`policy.md`, exactly
these characters." It can re-open the source, re-read that range and confirm the
text is still there. If the document changed since it was indexed, the check
reports the citation as **drifted**. If the source cannot be checked at all, it
reports `unresolvable` rather than guessing.

- **Asserted** means "trust the index": a passage is returned because it was
  retrieved.
- **Verified** means "we just checked": the passage was re-read from its source
  and still matches.

!!! example "What this looks like in practice"
    Ask "how long do we keep deployment logs?" and a grounded answer does not just
    say "30 days". It names which file said so and where, in a form that can be
    re-checked. `fetch_chunk`, one of groundkit's four read-only tools, re-reads
    the cited span and reports `verified`, `drifted` or `unresolvable`, never a
    silent pass.

See [The LLM boundary](architecture/llm-boundary.md) for what groundkit checks and
what it does not, and the [data model reference](reference/contracts.md) for the
exact fields.

## Chunks and character offsets

A search index cannot hand back a 40-page document as "the answer". The useful unit
is a paragraph or two. So before anything is indexed, groundkit splits each
document into **chunks**: overlapping windows of a few hundred to a couple of
thousand characters, cut on natural boundaries (paragraphs, headings) where it
can. The overlap matters. Without it, an answer that straddles a cut gets sliced
in half, with neither half enough to answer the question.

A chunk carries **exactly where it came from**: a `start_offset` and `end_offset`,
character positions in the original document, such that the chunk's text is
always the literal substring of its parent between them. The data model enforces
that arithmetic, so a buggy chunker cannot construct an invalid chunk. A chunk
with no reliable offset is just a quote; a chunk with one is a **citation**.

## Two ways to find the right text

groundkit can search a collection two ways, and they fail differently, which is
why it has both.

### BM25: matching words

**BM25** is **lexical retrieval**. It matches the words in your query, weighting a
word more when it is rare across the corpus (an unusual product code counts for a
lot, "the" for almost nothing) and slightly less when the chunk is long. It is
decades-old technology, and groundkit's implementation is pure Python with no
external service.

BM25 is excellent at names, product codes, error messages and exact phrases. It is
also **blind to synonyms**: search "car" and a chunk that only says "automobile"
scores zero.

### Embeddings: matching meaning

An **embedding** model reads a chunk and produces a vector, a list of numbers
marking where the text sits in a "meaning space". Two chunks about the same thing,
worded differently, land near each other. **Dense retrieval** searches by finding
the vectors nearest to your query's vector.

That is what lets "car" match "automobile". The trade runs the other way from
BM25: dense retrieval handles paraphrase, and can miss an exact product code or an
unusual acronym.

|  | BM25 (lexical) | Embeddings (dense) |
|---|---|---|
| Matches on | shared words | shared meaning |
| Strong at | names, codes, exact phrases | paraphrase, synonyms |
| Blind spot | synonyms it never saw | exact identifiers it wasn't trained to weight |
| Needs to run | nothing extra | an embedding model (Ollama, locally, by default) |

## Combining them: hybrid retrieval and RRF

BM25 and embeddings fail in largely non-overlapping ways, so running both and
combining the results beats either alone. This is **hybrid retrieval**.

```
query
  ├─ BM25 (lexical)     ─┐
  └─ embeddings (dense)  ─┼─► RRF fusion ─► optional rerank ─► citation-bearing results
                         ─┘
```

The hard part is combining the two lists honestly. A BM25 score and an embedding
similarity are different kinds of number on incomparable scales. **Reciprocal Rank
Fusion (RRF)** sidesteps this by discarding the scores and using only *rank*:
every result earns `1 / (k + its rank)` points from each list it appears in, for
a small constant `k`, and the points are added up. A chunk that ranks well in both
lists comes out on top, and one that ranks well in only one still earns credit.
RRF cares about position, never about how confident either retriever was.

Hybrid measures better than BM25 alone on this project's own quality metrics, yet
`grk search` still defaults to plain BM25. Hybrid needs a running embedding model,
and the default has to work on a machine with zero setup. See
[Retrieval modes](guides/retrieval-modes.md) and
[ADR-0007](adr/ADR-0007-default-retrieval-mode.md), which is a good first example
of what an ADR looks like.

## Reranking: a slower, more careful second pass

BM25 and dense retrieval score each chunk against the query independently, which
is what makes them fast enough to run over a whole collection. A **cross-encoder**
reranker reads the query *and* one candidate chunk together and produces one
relevance score for that pair. That catches signals independent scoring misses,
but it is far too slow to run over a collection. So groundkit retrieves a wider
set of candidates cheaply (BM25, dense or hybrid), then lets the cross-encoder
re-score and reorder just that shortlist.

**A cross-encoder is not a language model.** It is a small local scoring model: it
reads a (query, passage) pair, outputs a number and never generates text. It runs
offline once its weights are cached, and it belongs to the deterministic side of
this project. The reranker is wired into the eval harness (`grk eval --rerank`)
and, optionally, into the service (`grk serve --rerank`), but not into `grk
search`. See [Retrieval modes](guides/retrieval-modes.md) and
[ADR-0012](adr/ADR-0012-rerank-eval-stage-reorders-upstream-stage.md).

## Measuring quality: the eval harness

### Why measure before you build

It is tempting to add a feature that sounds like it should help, such as dense
retrieval, fusion or reranking, and assume it does. groundkit built the tool that
measures whether a retrieval change helps, over a fixed set of known-answer
questions, before those features existed. Every retrieval feature since reports a
result against the same reference point in the same generated report, including
when the feature did not clearly beat what came before. The point is not that every
feature has to win. It is that the project cannot fool itself about which ones did.

### The golden corpus

The **golden corpus** is a small, hand-curated set of documents plus a list of
questions someone has already answered by hand: for each, which document and which
exact quote answers it. Because it is fixed and versioned, the same questions run
against the same documents after every change, so scores compare run to run. It
deliberately includes ambiguous questions and questions the corpus *cannot*
answer, to measure whether a mode comes back empty rather than returning nonsense.

### recall@k and nDCG: what "good" means

**recall@k** asks one yes/no question per query: did a relevant chunk show up
*anywhere* in the top `k` results? groundkit reports it at several `k`; `k = 1` is
strict and a larger `k` is more forgiving. It is a hit rate, not "what fraction of
everything relevant did we find", so a correct answer that straddles a chunk
boundary does not make the score depend on chunk size.

**nDCG@10** (normalized discounted cumulative gain) *does* care about position. A
ranking that puts the right answer first scores higher than one that buries it near
the bottom of the top 10, though recall@10 calls both a hit. recall@k tells you
whether the retriever found the answer; nDCG tells you whether it put it near the
top.

### The baseline, and what "delta" means

groundkit measures every mode against one reference: plain BM25 with nothing else
enabled. Each report line for a later stage (dense, hybrid, reranked) includes its
**delta**: that stage's score minus the BM25 score on the same questions in the
same report. "Beat the baseline" and "did not beat the baseline" are both
acceptable things for a report to say. A feature that shipped unmeasured is not.

A delta is not automatically a result. The golden corpus holds a few dozen
questions, and over a set that small a modest difference can reflect which
questions happen to be in it. groundkit ships a separate tool that re-runs the
comparison over thousands of resampled question sets and reports the range the
difference falls in, so "this helped" can be told from "this set of questions
liked it". The harness also scores a corpus other than the one shipped with it,
including a public retrieval benchmark converted into its format, which checks the
search implementation against an external reference.

See [Eval harness](guides/evals.md) to run all of it yourself.

## MCP: how an assistant like Claude searches your documents

**MCP (Model Context Protocol)** is an open standard that lets an AI assistant call
external tools mid-conversation instead of only generating text from what it
already knows. Both sides just need to speak MCP.

groundkit runs an MCP server with four read-only tools:

| Tool | What it does |
|---|---|
| `search` | Search a collection and return citation-bearing results |
| `fetch_chunk` | Fetch one chunk and re-verify its citation against its source, right now |
| `list_collections` | List the collections this server can search |
| `index_status` | Report a collection's document/chunk counts, embedding identity, and retriever rebuild counters |

Point an MCP-capable assistant such as Claude Desktop or Claude Code at a running
server and it can search your indexed documents mid-conversation and get back
grounded, citation-bearing passages, instead of you pasting text into the chat. See
[MCP clients](guides/mcp-clients.md) to connect one.

## Local-first: no cloud credentials required

groundkit's default retrieval path, plain BM25, makes no network calls. When you opt
into dense or hybrid retrieval, the only call it makes is to a local Ollama process
on `127.0.0.1`, which never reaches a network interface. Every cloud provider, for
embeddings or for the optional chat features, is opt-in configuration.

That means **privacy** (nothing you index or search for is sent anywhere unless you
point groundkit at a cloud provider), **no per-token cost** for indexing or
searching your own documents, and **no lock-in**, since the retrieval path never
requires a provider.

This is a default, not an unconditional guarantee.
[The LLM boundary](architecture/llm-boundary.md) inventories every path text can
leave the process, what changes when you configure a cloud provider, and what is
not closed even then. Read it before pointing anything at a cloud endpoint.

## Deterministic core, LLM at the boundary

This is the organizing principle behind most other decisions.

Most of what groundkit does (reading files, chunking, scoring BM25, computing
embedding distances, fusing rankings, re-verifying a citation) is **deterministic**
code: the same input produces the same output every time. That includes the
cross-encoder reranker, which is a model in the machine-learning sense but scores
deterministically and never generates text.

A language model is different in kind. It is useful for open-ended language tasks
and unsuited to a step that must be *right* every time: it can phrase the same
request two ways on two calls. So groundkit draws a hard line: **no model runs
anywhere in the retrieval or citation path.** A language model appears only at the
*boundary*: optionally rewriting a query before it is searched, optionally writing
a synthesized answer from chunks retrieval already found and verified, or
optionally acting as an advisory judge of whether that answer stayed faithful to its
citations. Every one of those is skippable. Turn them off and nothing about search,
ranking or citation changes.

Deterministic code can be tested exhaustively, so a green suite means what it says.
An LLM call cannot be pinned down that way. Confining the LLM to a narrow, optional
boundary is what lets the rest of the system make the "verified, not asserted"
claim.

## ADRs: recording a decision so it stays one

An **ADR (Architecture Decision Record)** is a short document recording one
decision: what was decided, which alternatives were considered and rejected, and
why. It is not a feature spec. It is a permanent note on *why the code looks the way
it does*, for whoever reads it next.

Example: hybrid retrieval measures better than BM25, so why does `grk search` default
to BM25? [ADR-0007](adr/ADR-0007-default-retrieval-mode.md) answers it: hybrid needs
a running embedding model and BM25 needs nothing. Without the ADR, a reader sees a
default that ignores the project's own measurements and cannot tell "considered and
rejected" from "nobody got around to it". Every irreversible decision gets one; the
full list is the [ADR index](adr/index.md).

## Where to go next

- [Architecture](architecture/index.md): how these pieces fit together in the
  codebase.
- [The LLM boundary](architecture/llm-boundary.md): where text can leave the
  process.
- [Retrieval modes](guides/retrieval-modes.md), [Eval harness](guides/evals.md) and
  [MCP clients](guides/mcp-clients.md): using each of the above.
- [ADR index](adr/index.md): every recorded decision.
- [Security](security.md) and [Known limitations](limitations.md): what is guarded
  and what is not.
- [SPEC.md](https://github.com/tafreeman/groundkit/blob/main/SPEC.md): the formal
  spec this project holds itself to, for the primary source.
