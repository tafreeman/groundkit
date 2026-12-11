# Concepts

The other pages assume you know what a *chunk* is, what *BM25* means, why an *ADR*
gets written, and what makes a citation *verified* rather than merely *asserted*.
This page explains each of those terms once, so you do not need a background in
information retrieval or machine learning to follow the rest of the documentation.
If you already know the territory, skim it for what is specific to this project:
the grounding mechanism, the evaluation harness's baseline discipline and exactly
where the LLM boundary sits.

## Grounding, and why "verified" beats "asserted"

Grounding is the idea groundkit is built around. If you ask a language model a
factual question, it answers fluently whether or not it actually knows the answer.
That behavior is called **hallucination**. Nothing forces the words it
generates to correspond to anything real. The failure that matters is "wrong with
no way to tell", since a hallucinated answer and a correct one read identically
until someone checks.

A system that answers *from your documents* can fail the same way, either by
inventing a fact or by **citing a source that does not say what was claimed.** A
citation that nobody checks is only decoration.

groundkit ties every passage it returns to an exact **character range in a
specific source file**: not "somewhere in `policy.md`", but "`policy.md`, exactly
these characters." That means it can re-open the source, re-read the range and
confirm that the text is still there. If the document changed after it was indexed,
the verification reports the citation as **drifted**, and if the source cannot be
checked at all, it reports `unresolvable` rather than guessing.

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

A search index cannot hand back a 40-page document as "the answer", because the
useful unit is usually a paragraph or two. Before anything is indexed, groundkit
therefore splits each document into **chunks**. These are overlapping windows of a
few hundred to a couple of thousand characters, cut on natural boundaries such as
paragraphs and headings where possible. The overlap matters because without it, an
answer that straddles a cut gets sliced into two halves, and neither half is enough
to answer the question.

Every chunk records **exactly where it came from** in a `start_offset` and an
`end_offset`, which are character positions in the original document. The chunk's
text is always the literal substring of its parent between them. The data model
enforces that arithmetic. As a result, a buggy chunker cannot construct an invalid
chunk. A chunk without a reliable offset is only a quotation, while a chunk with one
is a **citation**.

## Two ways to find the right text

groundkit can search a collection in two different ways, and it includes both
because each one fails in situations where the other succeeds.

### BM25: matching words

**BM25** is a form of **lexical retrieval**, which means it matches the words in
your query. It gives a word more weight when that word is rare across the corpus,
so an unusual product code counts for a lot and "the" counts for almost nothing.
It also gives a match slightly less weight when the chunk is long. The technique is
decades old, and groundkit's implementation is pure Python with no external
service.

BM25 is excellent at names, product codes, error messages and exact phrases, but it
is also **blind to synonyms**. If you search for "car", a chunk that only says
"automobile" receives a score of zero.

### Embeddings: matching meaning

An **embedding** model reads a chunk and produces a vector, which is a list of
numbers marking where the text sits in a "meaning space". Two chunks about the same
subject land near each other even when they are worded differently, and **dense
retrieval** searches by finding the vectors nearest to your query's vector.

That proximity is what lets a query for "car" match a passage about an
"automobile". The tradeoff runs in the opposite direction from BM25, because dense
retrieval handles paraphrased wording well but can miss an exact product code or an
unusual acronym.

|  | BM25 (lexical) | Embeddings (dense) |
|---|---|---|
| Matches on | shared words | shared meaning |
| Strong at | names, codes, exact phrases | paraphrase, synonyms |
| Blind spot | synonyms it never saw | exact identifiers it wasn't trained to weight |
| Needs to run | nothing extra | an embedding model (Ollama, locally, by default) |

## Combining them: hybrid retrieval and RRF

BM25 and embeddings fail in largely non-overlapping ways, so running both retrievers
and combining their results beats either one alone. This combination is called
**hybrid retrieval**.

```
query
  ├─ BM25 (lexical)     ─┐
  └─ embeddings (dense)  ─┼─► RRF fusion ─► optional rerank ─► citation-bearing results
                         ─┘
```

The difficult part is combining the two ranked lists honestly, because a BM25 score
and an embedding similarity are different kinds of number on incomparable scales.
**Reciprocal Rank Fusion (RRF)** avoids the problem by discarding the scores and
using only *rank*. Every result earns `1 / (k + its rank)` points from each list it
appears in, where `k` is a small constant, and those points are added together. A
chunk that ranks well in both lists therefore comes out on top, while one that ranks
well in only one list still earns credit. RRF considers only position, never how
confident either retriever was.

Hybrid retrieval measures better than BM25 alone on this project's own quality
metrics, yet `grk search` still defaults to plain BM25. The reason is that hybrid
retrieval needs a running embedding model, and the default has to work on a machine
with zero setup. See
[Retrieval modes](guides/retrieval-modes.md) and
[ADR-0007](adr/ADR-0007-default-retrieval-mode.md), which is a good first example
of what an ADR looks like.

## Reranking: a slower, more careful second pass

BM25 and dense retrieval score each chunk against the query independently, which is
what makes them fast enough to run over a whole collection. A **cross-encoder**
reranker instead reads the query *and* one candidate chunk together and produces a
single relevance score for that pair. This catches signals that independent scoring
misses, but it is far too slow to run over an entire collection. groundkit therefore
retrieves a wider set of candidates cheaply, using BM25, dense or hybrid retrieval,
and then lets the cross-encoder re-score and reorder only that shortlist.

**A cross-encoder is not a language model.** It is a small local scoring model that
reads a (query, passage) pair and outputs a number, without ever generating text. It
runs offline once its weights are cached, so it belongs to the deterministic side of
this project. The reranker is wired into the evaluation harness (`grk eval --rerank`)
and, optionally, into the service (`grk serve --rerank`), but not into `grk
search`. See [Retrieval modes](guides/retrieval-modes.md) and
[ADR-0012](adr/ADR-0012-rerank-eval-stage-reorders-upstream-stage.md).

## Measuring quality: the eval harness

### Why measure before you build

It is tempting to add a feature that sounds like it should help, such as dense
retrieval, fusion or reranking, and then assume that it does. groundkit built its
measurement tool before those features existed, so there was already a way to test
whether a retrieval change helps over a fixed set of known-answer questions. Every
retrieval feature added since then reports a result against the same reference point
in the same generated report, including when it did not clearly beat what came
before. The point is not that every feature has to win, but that the project cannot
fool itself about which ones did.

### The golden corpus

The **golden corpus** is a small, hand-curated set of documents together with a list
of questions that someone has already answered by hand, recording which document and
which exact quotation answers each one. Because the corpus is fixed and versioned,
the same questions run against the same documents after every change, so scores are
comparable from one run to the next. It also deliberately includes ambiguous
questions and questions the corpus *cannot* answer, which measures whether a
retrieval mode comes back empty rather than returning irrelevant passages.

### recall@k and nDCG: what "good" means

**recall@k** asks one yes/no question for each query: did a relevant chunk appear
*anywhere* in the top `k` results? groundkit reports it at several values of `k`,
where `k = 1` is strict and a larger `k` is more forgiving. It is a hit rate rather
than "what fraction of everything relevant did we find", so a correct answer that
straddles a chunk boundary does not make the score depend on chunk size.

**nDCG@10** (normalized discounted cumulative gain) *does* take position into
account, so a ranking that puts the right answer first scores higher than one that
buries it near the bottom of the top 10. Yet recall@10 counts both as a hit.
In other words, recall@k tells you whether the retriever found the answer, and nDCG
tells you whether it placed that answer near the top.

### The baseline, and what "delta" means

groundkit measures every retrieval mode against one reference configuration, which
is plain BM25 with nothing else enabled. Each report line for a later stage (dense,
hybrid or reranked) includes its **delta**, meaning that stage's score minus the BM25
score on the same questions in the same report. Both "beat the baseline" and "did not
beat the baseline" are acceptable things for a report to say, but shipping a feature
without measuring it is not acceptable.

A delta is not automatically a meaningful result, because the golden corpus holds
only a few dozen questions, and over a set that small a modest difference can reflect
which questions happen to be included. groundkit ships a separate tool that re-runs
the comparison over thousands of resampled question sets and reports the range the
difference falls in. That range lets you tell "this change helped" apart from "this
particular set of questions favored it". The harness can also score a corpus other
than the one shipped with it, including a public retrieval benchmark converted into
its format, which checks the search implementation against an external reference.

See [Eval harness](guides/evals.md) to run all of it yourself.

## MCP: how an assistant like Claude searches your documents

**MCP (Model Context Protocol)** is an open standard that lets an AI assistant call
external tools in the middle of a conversation, instead of only generating text from
what it already knows. The only requirement is that both the assistant and the tool
implement the protocol.

groundkit runs an MCP server that exposes four read-only tools:

| Tool | What it does |
|---|---|
| `search` | Search a collection and return citation-bearing results |
| `fetch_chunk` | Fetch one chunk and re-verify its citation against its source, right now |
| `list_collections` | List the collections this server can search |
| `index_status` | Report a collection's document/chunk counts, embedding identity, and retriever rebuild counters |

Once you point an MCP-capable assistant such as Claude Desktop or Claude Code at a
running server, it can search your indexed documents during a conversation and
receive grounded, citation-bearing passages. You then no longer need to paste text
into the chat. See [MCP clients](guides/mcp-clients.md) to connect one.

## Local-first: no cloud credentials required

groundkit's default retrieval path, plain BM25, makes no network calls. If you opt
into dense or hybrid retrieval, the only call it makes is to a local Ollama process
on `127.0.0.1`, which never reaches a network interface. Every cloud provider,
whether for embeddings or for the optional chat features, is opt-in configuration.

The practical benefit is **privacy**, since nothing you index or search for is sent
anywhere unless you point groundkit at a cloud provider. There is also **no
per-token cost** for indexing or searching your own documents, and **no lock-in**,
because the retrieval path never requires a provider.

Treat this as a default rather than an unconditional guarantee.
[The LLM boundary](architecture/llm-boundary.md) inventories every path by which
text can leave the process, what changes when you configure a cloud provider, and
what is not closed even then. Read it before you point anything at a cloud endpoint.

## Deterministic core, LLM at the boundary

This separation is the organizing principle behind most of the other design
decisions.

Most of what groundkit does, including reading files, chunking, scoring BM25,
computing embedding distances, fusing rankings and re-verifying a citation, is
**deterministic** code, which means the same input produces the same output every
time. That includes the cross-encoder reranker, which is a model in the
machine-learning sense but scores deterministically and never generates text.

A language model is different in kind, because it can phrase the same request two
ways on two separate calls. That makes it useful for open-ended language tasks and
unsuited to any step that must be *right* every time. groundkit therefore draws a
hard line: **no model runs anywhere in the retrieval or citation path.** A language
model appears only at the *boundary*, where it has three optional uses. It can
rewrite a query before it is searched, write a synthesized answer from chunks that
retrieval has already found and verified. It can also act as an advisory judge of whether that
answer stayed faithful to its citations. Every one of those uses is skippable, and turning
them off changes nothing about search, ranking or citation.

Deterministic code can be tested exhaustively, so a passing test suite means what it
says, whereas an LLM call cannot be verified that way. Confining the language model
to a narrow, optional boundary is what lets the rest of the system make the
"verified, not asserted" claim.

## ADRs: recording a decision so it stays one

An **ADR (Architecture Decision Record)** is a short document recording one
decision, including what was decided, which alternatives were considered and
rejected, and why. It is not a feature specification but a permanent explanation of
*why the code looks the way it does*, written for whoever reads it next.

For example, hybrid retrieval measures better than BM25, so why does `grk search`
default to BM25? [ADR-0007](adr/ADR-0007-default-retrieval-mode.md) answers that
hybrid retrieval needs a running embedding model while BM25 needs nothing. Without
the ADR, a reader sees a default that ignores the project's own measurements and
cannot distinguish "considered and rejected" from "nobody got around to it". Every
irreversible decision gets one, and the full list is the [ADR index](adr/index.md).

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
