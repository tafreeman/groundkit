"""Command-line entry point (``grk``).

Phase 1 shipped ``ingest`` and ``search`` end-to-end against the persisted
local index with zero cloud credentials. Phase 2 adds ``eval``, running the
BM25-baseline retrieval harness (``groundkit.evals.runner``) against a
golden corpus and judgment set. Phase 3 Wave C wires the dense write and
read paths into both commands: ``grk ingest --dense`` embeds and writes
vectors alongside the existing SQLite write, and ``grk search --mode
{bm25,dense,hybrid}`` can read them back. Both are opt-in and default off.
``search --mode`` in particular defaults to, and stays, ``"bm25"``. Wave E
measured the delta Q1 was waiting on and hybrid won it on every quality
metric — and ADR-0007 still keeps BM25 as the default, because hybrid cannot
abstain (ADR-0005 decision 6 keeps ``score_threshold`` away from fused
scores, so no configuration lets it return nothing for an unanswerable
question) and because a hybrid default would require an embedding provider
the default install does not ship, against SPEC.md §10. Hybrid is documented
as *recommended where a provider is configured*, which is a tradeoff a caller
opts into rather than one they inherit.

Phase 5 adds ``answer`` — retrieval composed with the optional LLM boundary
(ADR-0019): optional query rewrite, cited synthesis whose citations can only
be the retrieved results' own (ADR-0018), and the advisory faithfulness
judge. It is a new verb rather than a ``search`` flag because a rewrite makes
"the query" two strings and ``SearchResponse`` has one field for it; it is
CLI-only because ADR-0019 keeps synthesis off the service surface (cost and
egress amplification are not bounded by a loopback bind). ``grk eval
--synthesis`` runs the planted-marker citation-echo check (SPEC.md §2)
against a real chat provider, writing its own artifact — there is
deliberately no offline double for it, because an echo number from one would
be noise presented as a measurement. ``grk eval --judge`` (requires
``--synthesis``) is a separate pass over the same chat provider: it
synthesizes an answer for every golden-corpus query against this run's best
available retrieval stage and runs the advisory faithfulness judge over each
one, folding the outcome counts into the main report's ``synthesis`` field
(``groundkit.evals.synthesis_eval``, ADR-0018 decision 6) rather than into
the echo check's own artifact — the two share a chat provider but measure
different things and were structure without a producer until this landed.

Phase 4 adds ``serve`` and ``serve-mcp``, the read-only service surface: one
FastAPI app carrying both the REST routes and the mounted MCP streamable-HTTP
transport, and the MCP stdio transport respectively (ADR-0014 decision 5).
Both build one :class:`~groundkit.service.tools.ServiceContext` over one
:class:`~groundkit.runtime.CollectionRegistry` at serve time, so the index
directory, the containment root, the reranker and every provider setting are
resolved from the operator's own arguments and are unreachable from a request
(ADR-0014 decision 6). ``grk serve`` binds loopback unless the operator
acknowledges the exposure, which — with no authentication anywhere in Phase 4
— is the service's only access control (ADR-0014 decision 7,
:mod:`groundkit.service.binding`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from groundkit import __version__, snapshots
from groundkit._cli_common import (
    build_reranker_from_args,
    dense_store_path,
    embed_flags_supplied,
    resolve_embedding_args,
    validate_rerank_args,
)
from groundkit.answer import AnswerPipeline, AnswerReport
from groundkit.config import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_CHAT_TIMEOUT_SECONDS,
    ChatConfig,
    ChunkingConfig,
    RetrievalConfig,
    resolve_chat_config,
    resolve_chunking_config,
)
from groundkit.contracts import Citation
from groundkit.errors import ConfigurationError, EvalError, GroundkitError, RetrievalError
from groundkit.evals.delta import StageDelta, derive_rerank_attribution, derive_stage_deltas
from groundkit.evals.echo import (
    DEFAULT_ECHO_REPORT_PATH,
    EchoReport,
    run_echo_check,
    write_echo_report,
)
from groundkit.evals.golden import default_corpus_dir, default_judgments
from groundkit.evals.runner import MIN_EVAL_TOP_K, run_eval, write_report
from groundkit.evals.schema import EvalReport, SynthesisReport
from groundkit.extraction import html_extractor, pdf_extractor
from groundkit.index.dense import InMemoryVectorStore, LanceDBVectorStore
from groundkit.index.metadata import (
    SQLiteMetadataStore,
    collection_store_exists,
    list_collections,
)
from groundkit.indexer import (
    CollectionDeleteReport,
    DeleteReport,
    Indexer,
    IndexReport,
    delete_collection,
)
from groundkit.ingestion.chunking import AutoChunker, MarkdownChunker, RecursiveChunker
from groundkit.ingestion.loaders import (
    HTML_EXTENSIONS,
    PDF_EXTENSIONS,
    CompositeLoader,
    default_local_loader,
)
from groundkit.ingestion.pipeline import discover_files
from groundkit.ingestion.url_loader import UrlLoader
from groundkit.providers.embeddings import INMEMORY_PROVIDER, build_embedder
from groundkit.providers.judge import FaithfulnessJudge
from groundkit.providers.llm import build_chat
from groundkit.providers.query_rewrite import QueryRewriter
from groundkit.providers.synthesis import Synthesizer

# Importing this module never imports torch: `retrieval/rerank.py` defers the
# optional dependency to `_import_cross_encoder`, which nothing reaches until a
# reranker actually loads a model. `grk --help` on a base install therefore
# costs nothing, and `--rerank` fails at first use with the typed error that
# names the install command.
from groundkit.retrieval.rerank import DEFAULT_RERANK_MODEL
from groundkit.retrieval.search import MAX_TOP_K
from groundkit.runtime import CollectionRuntime

# Importing this module never imports FastAPI, uvicorn or the MCP SDK either.
# `binding.py` is stdlib + `errors.py` only, and `service/tools.py` reaches no
# further than pydantic and `contracts.py`; the web framework, the ASGI server
# and the SDK are imported inside `_serve_http`/`_build_mcp_mount`/`_cmd_serve_mcp`
# instead. They are base dependencies (ADR-0015), so the deferral is about
# startup cost — `grk search` must not pay to import a server it never runs —
# and never about availability.
from groundkit.serve import SERVE_MAX_CONNECTIONS as SERVE_MAX_CONNECTIONS
from groundkit.serve import _build_service_context, _serve_http
from groundkit.service.binding import (
    DEFAULT_SERVE_HOST,
    DEFAULT_SERVE_PORT,
    ensure_bindable_host,
)
from groundkit.service.schemas import MetadataFilterValue, validate_metadata_filter
from groundkit.telemetry import configure_logging, configure_tracing

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from typing import Any

    from groundkit.answer import SearchCallable
    from groundkit.contracts import CollectionManifest, SearchResponse
    from groundkit.index.protocols import VectorStoreProtocol
    from groundkit.ingestion.protocols import ChunkerProtocol
    from groundkit.providers.protocols import ChatProtocol, EmbeddingProtocol
    from groundkit.retrieval.protocols import RerankerProtocol
    from groundkit.retrieval.search import SearchMode


#: Characters of chunk content shown per result in text output.
_SNIPPET_CHARS: int = 160

logger = logging.getLogger(__name__)


#: ``--chat-*`` flags shared by ``answer`` and ``eval --synthesis``, and the
#: ``argparse.Namespace`` attribute each maps to.
_CHAT_FLAG_ATTRS: tuple[str, ...] = (
    "chat_provider",
    "chat_model",
    "chat_base_url",
    "chat_api_key_env",
    "chat_timeout_seconds",
)


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch. Returns a process exit code.

    ``configure_logging()`` runs first, before argument parsing touches
    anything: it is what makes ``GROUNDKIT_LOG_FORMAT=json`` mean anything
    anywhere else in the process, including inside argument parsing errors
    argparse itself might print. It is idempotent, so nothing here is
    order-sensitive with respect to other callers of ``main`` within the same
    process (e.g. a test harness invoking it repeatedly).

    ``configure_tracing()`` follows it, and is equally load-bearing: it is
    the call that installs an SDK tracer provider, and without it every span
    in this package is non-recording no matter how the ``OTEL_*``
    environment is set (see :func:`~groundkit.telemetry.configure_tracing`).
    It runs before dispatch so the spans opened inside a command are
    recorded, and it no-ops unless the environment actually asks for export —
    a plain ``grk search`` makes no network call because of it.
    """
    configure_logging()
    configure_tracing()
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        result: int = asyncio.run(args.func(args))
    except GroundkitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return result


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grk",
        description="groundkit: grounded, citation-verifiable hybrid retrieval.",
    )
    parser.add_argument("--version", action="version", version=f"grk {__version__}")
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser(
        "ingest", help="Ingest a file, a directory, or an http(s) URL into the local index."
    )
    ingest.add_argument(
        "path",
        help=(
            "File or directory to ingest, or an http(s) URL to fetch and store a local "
            "snapshot of (ADR-0016 decision 4). Classified by shape (scheme) before any "
            "path handling runs, so a URL is never treated as a filesystem path."
        ),
    )
    ingest.add_argument("--index-dir", default=".groundkit", help="Index directory.")
    ingest.add_argument("--collection", default="default", help="Collection name.")
    ingest.add_argument(
        "--base-dir",
        default=None,
        help=(
            "Containment root for loads (default: the ingested directory, or the file's "
            "parent). Not meaningful for a URL source: a fetched document has no local "
            "file for this to bound, and its snapshot is contained under --index-dir "
            "instead."
        ),
    )
    ingest.add_argument(
        "--meta",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Attach custom metadata KEY=VALUE to every ingested chunk. Repeatable; "
            "duplicate keys, invalid keys, and the reserved 'source' key are rejected."
        ),
    )
    ingest.add_argument(
        "--frontmatter",
        action="store_true",
        help=(
            "Extract flat scalar YAML frontmatter fields from leading '---' blocks "
            "in Markdown (.md, .markdown) files into chunk metadata without stripping "
            "file bytes."
        ),
    )
    ingest.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Target chunk size in characters (default: 512).",
    )
    ingest.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help="Overlap between consecutive chunks in characters (default: 64).",
    )
    ingest.add_argument(
        "--chunk-strategy",
        choices=["recursive", "markdown", "auto"],
        default="recursive",
        help=(
            "Chunking strategy: 'recursive' (default, character separator cascade), "
            "'markdown' (ATX heading and fenced code block splitting), or 'auto' "
            "(Markdown splitting for .md/.markdown files, recursive for all others)."
        ),
    )
    ingest.add_argument(
        "--dense",
        action="store_true",
        help="Also embed and write vectors to the collection's LanceDB store (opt-in).",
    )
    _add_embedding_args(ingest)
    ingest.set_defaults(func=_cmd_ingest)

    search = sub.add_parser("search", help="Search the local index.")
    search.add_argument("query", help="Query text.")
    search.add_argument("--index-dir", default=".groundkit", help="Index directory.")
    search.add_argument("--collection", default="default", help="Collection name.")
    search.add_argument(
        "--top-k", type=int, default=None, help=f"Results to return (1-{MAX_TOP_K})."
    )
    search.add_argument("--json", action="store_true", help="Emit the full response as JSON.")
    search.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid"],
        default="bm25",
        help=(
            "Retrieval mode. Defaults to 'bm25'. On the golden corpus, 'hybrid' measured "
            "better than the BM25 baseline on every retrieval-quality metric -- but it "
            "cannot abstain: unlike bm25, it returns its top-k for a question the corpus "
            "cannot answer, and no score threshold applies to fused scores. It also needs "
            "a running embedding provider. Recommended where you have one and can accept "
            "that tradeoff; see ADR-0007."
        ),
    )
    search.add_argument(
        "--filter",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Require chunk metadata KEY to equal VALUE. Repeatable for AND "
            "filtering; duplicate keys or malformed entries are rejected. "
            "Cannot be combined with --filter-json."
        ),
    )
    search.add_argument(
        "--filter-json",
        default=None,
        metavar="JSON",
        help=(
            "JSON object specifying a Chroma-compatible metadata filter "
            "($eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $and, $or). "
            "Cannot be combined with --filter."
        ),
    )
    search.add_argument(
        "--rerank",
        action="store_true",
        help=(
            "Rerank retrieved candidates with a local cross-encoder (over-fetching "
            f"{MAX_TOP_K} candidates and truncating to --top-k). Requires the optional "
            "'rerank' extra: pip install groundkit[rerank]."
        ),
    )
    search.add_argument(
        "--rerank-model",
        default=None,
        help=f"Cross-encoder for --rerank (default: {DEFAULT_RERANK_MODEL}).",
    )
    _add_embedding_args(search)
    search.set_defaults(func=_cmd_search)

    answer = sub.add_parser(
        "answer",
        help=(
            "Retrieve, then synthesize a cited answer with a chat model (ADR-0019). "
            "The model may cite only retrieved spans; an out-of-set citation is an "
            "error, never repaired (ADR-0018)."
        ),
    )
    answer.add_argument("query", help="The question to answer.")
    answer.add_argument("--index-dir", default=".groundkit", help="Index directory.")
    answer.add_argument("--collection", default="default", help="Collection name.")
    answer.add_argument(
        "--top-k", type=int, default=None, help=f"Results to retrieve (1-{MAX_TOP_K})."
    )
    answer.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid"],
        default="bm25",
        help="Retrieval mode feeding synthesis. Same semantics and tradeoffs as grk search.",
    )
    answer.add_argument(
        "--rewrite",
        action="store_true",
        help=(
            "Rewrite the query with the chat model before retrieval. Retrieval runs on "
            "the rewritten query; synthesis and the judge still answer the original. A "
            "rewrite failure is an error, never a silent fallback to the original query."
        ),
    )
    answer.add_argument(
        "--judge",
        action="store_true",
        help=(
            "Run the advisory faithfulness judge over the answer. Advisory only: the "
            "verdict is reported and gates nothing — the exit code does not depend on "
            "it (SPEC.md §6; uncalibrated against human labels)."
        ),
    )
    answer.add_argument(
        "--filter",
        action="append",
        default=None,
        metavar="KEY=VALUE",
        help=(
            "Require chunk metadata KEY to equal VALUE. Repeatable for AND "
            "filtering; duplicate keys or malformed entries are rejected. "
            "Cannot be combined with --filter-json."
        ),
    )
    answer.add_argument(
        "--filter-json",
        default=None,
        metavar="JSON",
        help=(
            "JSON object specifying a Chroma-compatible metadata filter "
            "($eq, $ne, $gt, $gte, $lt, $lte, $in, $nin, $and, $or). "
            "Cannot be combined with --filter."
        ),
    )
    answer.add_argument(
        "--rerank",
        action="store_true",
        help=(
            "Rerank retrieved candidates with a local cross-encoder before synthesis "
            f"(over-fetching {MAX_TOP_K} candidates and truncating to --top-k). Requires "
            "the optional 'rerank' extra: pip install groundkit[rerank]."
        ),
    )
    answer.add_argument(
        "--rerank-model",
        default=None,
        help=f"Cross-encoder for --rerank (default: {DEFAULT_RERANK_MODEL}).",
    )
    answer.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    _add_embedding_args(answer)
    _add_chat_args(answer)
    answer.set_defaults(func=_cmd_answer)

    eval_parser = sub.add_parser(
        "eval", help="Run the BM25-baseline retrieval eval against a golden corpus."
    )
    eval_parser.add_argument(
        "--corpus-dir",
        default=None,
        help=(
            "Golden corpus directory. Defaults to evals/corpus in the current "
            "directory, else the copy shipped with the package."
        ),
    )
    eval_parser.add_argument(
        "--judgments",
        default=None,
        help=(
            "Judgments JSONL file. Defaults to evals/judgments.jsonl in the current "
            "directory, else the copy shipped with the package."
        ),
    )
    eval_parser.add_argument(
        "--output",
        default="evals/results/latest.json",
        help="Path to write the JSON eval report.",
    )
    eval_parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help=f"Results retrieved per query ({MIN_EVAL_TOP_K}-{MAX_TOP_K}).",
    )
    eval_parser.add_argument("--json", action="store_true", help="Emit the full report as JSON.")
    eval_parser.add_argument(
        "--dense",
        action="store_true",
        help=(
            "Also evaluate the dense and fusion stages, reporting each one's delta "
            "against the BM25 baseline. Requires a working embedding provider; with "
            "--embed-provider inmemory the stages run but their quality numbers are "
            "hash-derived noise, not a measurement (SPEC.md §2)."
        ),
    )
    eval_parser.add_argument(
        "--rerank",
        action="store_true",
        help=(
            "Also evaluate a cross-encoder rerank stage over the best upstream stage "
            "the run produced (fusion with --dense, otherwise the BM25 baseline), "
            "reporting its delta against the baseline AND against that input stage. "
            "Requires the optional 'rerank' extra: pip install groundkit[rerank]."
        ),
    )
    eval_parser.add_argument(
        "--rerank-model",
        default=None,
        help=f"Cross-encoder for --rerank (default: {DEFAULT_RERANK_MODEL}).",
    )
    eval_parser.add_argument(
        "--synthesis",
        action="store_true",
        help=(
            "Also run the planted-marker citation-echo check (SPEC.md §2) through the "
            "configured chat provider, writing its own artifact "
            f"({DEFAULT_ECHO_REPORT_PATH}) alongside the main report. Requires a "
            "running chat provider: there is deliberately no offline double for this "
            "check, because an echo number from one would be noise presented as a "
            "measurement (SPEC.md §2)."
        ),
    )
    eval_parser.add_argument(
        "--judge",
        action="store_true",
        help=(
            "Also synthesize an answer for every golden-corpus query, over this run's "
            "best available retrieval stage, and run the advisory faithfulness judge "
            "over each one — folding the result into the main report's 'synthesis' "
            "field. Requires --synthesis. Advisory only: the verdict tallies are "
            "reported and gate nothing — the exit code does not depend on them "
            "(SPEC.md §6; uncalibrated against human labels)."
        ),
    )
    _add_embedding_args(eval_parser)
    _add_chat_args(eval_parser)
    eval_parser.set_defaults(func=_cmd_eval)

    serve = sub.add_parser(
        "serve",
        help="Serve the read-only REST + MCP streamable-HTTP surface over one runtime.",
    )
    _add_serve_args(serve)
    serve.add_argument(
        "--host",
        default=DEFAULT_SERVE_HOST,
        help=(
            f"Address to bind (default: {DEFAULT_SERVE_HOST}). A non-loopback address is "
            "refused unless --allow-remote-access is also passed; a hostname such as "
            "'localhost' is refused without it too, because only an address literal can "
            "be classified without a resolver whose answer can change. With the flag, "
            "either kind is accepted and they are not equivalent: a routable address "
            "publishes the corpus and turns Host validation off, while a hostname is "
            "resolved at serve time and keeps it enforced if every answer is loopback."
        ),
    )
    serve.add_argument(
        "--port",
        type=int,
        default=DEFAULT_SERVE_PORT,
        help=f"Port (default: {DEFAULT_SERVE_PORT}).",
    )
    serve.add_argument(
        "--allow-remote-access",
        action="store_true",
        help=(
            "Acknowledge binding a non-loopback address. This server has NO "
            "authentication of any kind, so anyone who can reach the port can read "
            "indexed document content and the absolute filesystem paths it was ingested "
            "from. Passing this publishes the corpus."
        ),
    )
    serve.set_defaults(func=_cmd_serve)

    serve_mcp = sub.add_parser(
        "serve-mcp",
        help="Serve the MCP stdio transport (for Claude Desktop / Claude Code).",
    )
    _add_serve_args(serve_mcp)
    serve_mcp.set_defaults(func=_cmd_serve_mcp)

    delete = sub.add_parser(
        "delete",
        help=(
            "Delete one indexed document (by file path, URL, or --document-id) "
            "or drop an entire collection."
        ),
    )
    delete.add_argument(
        "source",
        nargs="?",
        default=None,
        help="Indexed file path or http(s) URL to delete.",
    )
    delete.add_argument(
        "--document-id",
        default=None,
        help="Delete the indexed document with this document ID.",
    )
    delete.add_argument("--index-dir", default=".groundkit", help="Index directory.")
    delete.add_argument("--collection", default="default", help="Collection name.")
    delete.add_argument(
        "--drop-collection",
        action="store_true",
        help=(
            "Remove the entire collection and all on-disk artifacts "
            "(.sqlite3, WAL/SHM sidecars, .lance, and .snapshots/). Requires --yes."
        ),
    )
    delete.add_argument(
        "--yes",
        action="store_true",
        help="Confirm destructive --drop-collection teardown.",
    )
    delete.add_argument("--json", action="store_true", help="Emit the delete report as JSON.")
    delete.set_defaults(func=_cmd_delete)

    collections = sub.add_parser(
        "collections",
        help="List collections in the local index directory.",
    )
    collections.add_argument("--index-dir", default=".groundkit", help="Index directory.")
    collections.add_argument(
        "--json", action="store_true", help="Emit the collection list as JSON."
    )
    collections.set_defaults(func=_cmd_collections)

    status = sub.add_parser(
        "status",
        help="Inspect counts, embedding manifest, and optional document list for a collection.",
    )
    status.add_argument("--index-dir", default=".groundkit", help="Index directory.")
    status.add_argument("--collection", default="default", help="Collection name.")
    status.add_argument(
        "--documents",
        action="store_true",
        help="List indexed document IDs and their sources.",
    )
    status.add_argument("--json", action="store_true", help="Emit the status report as JSON.")
    status.set_defaults(func=_cmd_status)

    return parser


def _add_serve_args(parser: argparse.ArgumentParser) -> None:
    """Add the flags ``serve`` and ``serve-mcp`` share.

    ``--host``, ``--port`` and ``--allow-remote-access`` are deliberately
    *not* here: only the HTTP transport binds a socket, so ADR-0014 decision
    7 applies to ``grk serve`` alone, and offering the flags on ``grk
    serve-mcp`` would advertise a guard with nothing to guard.

    Everything here is resolved once, at serve time, and reaches the handlers
    only through :class:`~groundkit.service.tools.ServiceContext` — ADR-0014
    decision 6, which is why no request model carries an index directory, a
    containment root or a provider setting.
    """
    parser.add_argument(
        "--index-dir",
        default=".groundkit",
        help=(
            "Index directory. Must already exist: the service never creates an index "
            "directory or a collection (ADR-0014 decision 3)."
        ),
    )
    parser.add_argument(
        "--base-dir",
        required=True,
        help=(
            "Containment root every citation must resolve within. Required, not "
            "defaulted: it is what resolve_citation checks against, and a service that "
            "cannot verify any citation must not start, because verifiable citations are "
            "the product claim (SPEC.md section 2, ADR-0014 decision 6)."
        ),
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help=(
            f"Results returned for a request that omits top_k (1-{MAX_TOP_K}). Defaults "
            "to ServiceContext's own default rather than a second copy of it."
        ),
    )
    parser.add_argument(
        "--dense",
        action="store_true",
        help=(
            "Serve dense and hybrid retrieval modes as well as bm25, reading each "
            "collection's LanceDB store at <index-dir>/<collection>.lance. Opt-in "
            "because it requires the optional 'dense' extra, which a default install "
            "does not carry: pip install groundkit[dense]."
        ),
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help=(
            "Load a cross-encoder so requests may ask for rerank=true. Without it, such "
            "a request is refused rather than served unreranked. Requires the optional "
            "'rerank' extra: pip install groundkit[rerank]."
        ),
    )
    parser.add_argument(
        "--rerank-model",
        default=None,
        help=f"Cross-encoder for --rerank (default: {DEFAULT_RERANK_MODEL}).",
    )
    _add_embedding_args(parser)


def _add_embedding_args(parser: argparse.ArgumentParser) -> None:
    """Add the ``--embed-*`` flags shared by ``ingest --dense`` and ``search --mode``.

    All four default to ``None`` and are only resolved into an
    :class:`~groundkit.config.EmbeddingConfig` (falling back to its own
    defaults — ``ollama`` / ``nomic-embed-text`` / 768 dimensions /
    :data:`~groundkit.config.DEFAULT_OLLAMA_BASE_URL`) once the dense path
    is actually active. Supplying any of them while the dense path is
    inactive is a :class:`~groundkit.errors.ConfigurationError` (see
    :func:`_embed_flags_supplied`) rather than a silently ignored flag.
    """
    parser.add_argument(
        "--embed-provider",
        choices=["ollama", "openai_compatible", "inmemory"],
        default=None,
        help=(
            "Embedding provider for the dense path (default: ollama). 'inmemory' is an "
            "offline test double with no semantic signal — never use it to measure "
            "retrieval quality."
        ),
    )
    parser.add_argument(
        "--embed-model", default=None, help="Embedding model name (default: nomic-embed-text)."
    )
    parser.add_argument(
        "--embed-dimensions",
        type=int,
        default=None,
        help="Expected embedding vector width (default: 768).",
    )
    parser.add_argument(
        "--embed-base-url",
        default=None,
        help="Embedding provider endpoint (default: the local Ollama endpoint).",
    )


def _add_chat_args(parser: argparse.ArgumentParser) -> None:
    """Add the ``--chat-*`` flags shared by ``answer`` and ``eval --synthesis``.

    All five default to ``None`` and are resolved into a
    :class:`~groundkit.config.ChatConfig` (falling back to its own defaults)
    by :func:`_resolve_chat_config`, the same shape the ``--embed-*`` flags
    follow. The cloud path's egress is always redaction-wrapped by
    :func:`~groundkit.providers.llm.build_chat` — there is no flag to turn
    that off, by design (ADR-0017).
    """
    parser.add_argument(
        "--chat-provider",
        choices=["ollama", "openai_compatible"],
        default=None,
        help=(
            "Chat provider for the synthesis boundary (default: ollama, local). "
            "'openai_compatible' egress is always redaction-wrapped; there is no "
            "opt-out (ADR-0017)."
        ),
    )
    parser.add_argument(
        "--chat-model", default=None, help=f"Chat model name (default: {DEFAULT_CHAT_MODEL})."
    )
    parser.add_argument(
        "--chat-base-url",
        default=None,
        help="Chat provider endpoint (default: the local Ollama endpoint).",
    )
    parser.add_argument(
        "--chat-api-key-env",
        default=None,
        help=(
            "NAME of the environment variable holding the API key for "
            "openai_compatible (default: GROUNDKIT_OPENAI_API_KEY). The value is read "
            "at call time, never stored or logged (SPEC.md §7)."
        ),
    )
    parser.add_argument(
        "--chat-timeout-seconds",
        type=float,
        default=None,
        help=(
            f"Per-request timeout for the chat provider in seconds "
            f"(default: {DEFAULT_CHAT_TIMEOUT_SECONDS}). Raise this for a slow or "
            "CPU-only inference backend — a completion that legitimately takes longer "
            "than the default should widen this flag, not the retrieval-quality gate."
        ),
    )


def _chat_flags_supplied(args: argparse.Namespace) -> bool:
    """True if any ``--chat-*`` flag was explicitly supplied."""
    return any(getattr(args, attr) is not None for attr in _CHAT_FLAG_ATTRS)


def _resolve_chat_config(args: argparse.Namespace) -> ChatConfig:
    """Unpack ``--chat-*`` flags and delegate to the promoted resolver.

    The exact peer of :func:`_resolve_embedding_config`; see
    :func:`groundkit.config.resolve_chat_config` for the defaulting rule and
    the ``ValidationError`` -> ``ConfigurationError`` translation.
    """
    return resolve_chat_config(
        provider=args.chat_provider,
        model_name=args.chat_model,
        base_url=args.chat_base_url,
        api_key_env=args.chat_api_key_env,
        timeout_seconds=args.chat_timeout_seconds,
    )


async def _open_dense_deps(
    args: argparse.Namespace,
) -> tuple[EmbeddingProtocol, VectorStoreProtocol]:
    """Build the embedder + LanceDB store pair ``ingest --dense`` needs eagerly.

    The read commands do not use this: they need the vector store built
    *lazily*, inside the runtime's rebuild — see :func:`_open_read_runtime`.
    """
    embedder = build_embedder(resolve_embedding_args(args))
    vector_store = await LanceDBVectorStore.open(
        dense_store_path(Path(args.index_dir), args.collection)
    )
    return embedder, vector_store


async def _open_read_runtime(
    args: argparse.Namespace,
) -> tuple[CollectionRuntime, EmbeddingProtocol | None]:
    """Open the one read lifecycle ``grk search`` and ``grk answer`` share (ADR-0013 decision 7).

    ADR-0013 decided that the CLI's read lifecycle *is* the runtime's, and
    said why: the cache never hits in a one-shot process — one ``acquire``,
    one rebuild, identical behaviour — so what is bought is not speed but
    that the CLI and the service surface open, stamp and close a collection
    through the same code, and the default suite therefore exercises the
    path a long-lived server runs on. The decision was recorded and not
    implemented; ``_cmd_answer`` then added a fourth ``Retriever.open``
    lifecycle the ADR never counted (GK-026). Both now route here.

    Ordering is load-bearing and is preserved by the factory being lazy.
    ``SQLiteMetadataStore.open`` — which :meth:`CollectionRuntime.open` calls
    first — is what validates the collection name, and the LanceDB path is
    built by interpolating that same name. The direct predecessor of this
    function opened the store first for exactly that reason. Here the
    factory is not *called* until :meth:`CollectionRuntime.acquire` runs a
    rebuild, which is strictly after the store opened, so the name is
    validated before any path is derived from it whatever the caller does.

    Returns:
        ``(runtime, embedder)``. The embedder comes back rather than staying
        reachable only through the runtime because **nothing else will close
        it**: :meth:`CollectionRuntime.aclose` deliberately does not close an
        embedder it was merely handed. ``None`` in ``--mode bm25``, where no
        embedder is built at all. Closing the runtime is likewise the
        caller's job — it owns the store handle.

    Raises:
        ConfigurationError: An invalid collection name, a collection that
            does not exist in the index directory, or an unusable embedding
            configuration.
        StorageError: The collection's store could not be opened.
    """
    # Reading must never create a collection: SQLiteMetadataStore.open would
    # make the directory and an empty store, so a typo'd --collection would
    # exit 0 with "no results" and leave debris. Checked before the embedder
    # is built so a missing collection needs no provider. This also validates
    # the name and refuses a case-only alias, as open() does.
    if not collection_store_exists(Path(args.index_dir), args.collection):
        raise ConfigurationError(
            f"collection {args.collection!r} does not exist in {args.index_dir}. "
            "Collections are created by `grk ingest`, never by reading one."
        )
    embedder: EmbeddingProtocol | None = None
    vector_store_factory: Callable[[], Awaitable[VectorStoreProtocol]] | None = None
    if args.mode != "bm25":
        embedder = build_embedder(resolve_embedding_args(args))

        async def _open_dense_store() -> VectorStoreProtocol:
            return await LanceDBVectorStore.open(
                dense_store_path(Path(args.index_dir), args.collection)
            )

        vector_store_factory = _open_dense_store

    try:
        runtime = await CollectionRuntime.open(
            Path(args.index_dir),
            args.collection,
            RetrievalConfig(),
            embedder=embedder,
            vector_store_factory=vector_store_factory,
        )
    except BaseException:
        # The embedder is built before the store is opened, so a rejected
        # collection name or an unopenable store would otherwise leak the
        # provider's HTTP client — there is no caller yet to close it.
        await _maybe_aclose(embedder)
        raise
    return runtime, embedder


async def _maybe_aclose(provider: object | None) -> None:
    """Close ``provider``'s underlying resources if it exposes ``aclose``.

    ``aclose`` is part of neither :class:`EmbeddingProtocol` nor
    ``ChatProtocol`` — the in-memory/scripted doubles have nothing to release
    and do not define it, while the HTTP-backed providers do (and
    ``RedactingChat`` delegates it to whatever it wraps). Duck-typed rather
    than an isinstance check against a concrete class, so a future provider
    with its own ``aclose`` is closed too without this function needing to
    know about it.
    """
    if provider is None:
        return
    aclose = getattr(provider, "aclose", None)
    if callable(aclose):
        await aclose()


#: Schemes that route ``grk ingest``'s ``path`` argument to
#: :class:`~groundkit.ingestion.url_loader.UrlLoader` instead of
#: :class:`~groundkit.ingestion.loaders.FileLoader`. Matches the schemes
#: ADR-0016 decision 4 scopes URL ingestion to (SPEC.md §7's SSRF guard is
#: HTTP-only); anything else — including a bare relative path, an absolute
#: Windows path, or a Windows drive letter (``urlsplit`` would otherwise
#: parse ``C:\...``'s leading ``C`` as a one-letter "scheme", which is why
#: this is an explicit membership check against exactly these two, never a
#: "has any scheme at all" test) — is a filesystem path.
_URL_SCHEMES: frozenset[str] = frozenset({"http", "https"})


def _is_url_source(source: str) -> bool:
    """True when ``source`` is shaped like an http(s) URL, not a filesystem path.

    Classification by shape (scheme) only — no DNS, no filesystem access —
    so it is safe to call before anything else touches ``source``. That
    ordering is ADR-0016 decision 4's third constraint applied at the CLI
    layer: a URL must be classified as such before any path-shaped operation
    (``Path()``, ``.is_dir()``, ``ensure_within_base``) is asked to make
    sense of it, even though none of those would raise on one — the whole
    point of classifying first is that no path-shaped operation is ever
    handed a URL in the first place.
    """
    return urlsplit(source).scheme in _URL_SCHEMES


def _format_ingest_report(report: IndexReport, *, dense: bool) -> str:
    """Render one ``grk ingest`` report line, shared by the file/directory and URL paths."""
    line = (
        f"ingested: {report.files_seen} files seen, "
        f"{report.documents_indexed} indexed, "
        f"{report.documents_skipped} unchanged, "
        f"{report.chunks_written} chunks written"
    )
    # Only when nonzero, so the common line is unchanged. A prune deletes
    # indexed content, and it used to happen without a word (GK-3 F-GK3-6).
    if report.documents_pruned:
        line += f", {report.documents_pruned} removed (source now empty or gone)"
    if dense:
        line += (
            f", {report.vectors_written} vectors written, {report.vectors_deleted} vectors deleted"
        )
    return line


def _resolve_chunking(args: argparse.Namespace) -> tuple[ChunkerProtocol, ChunkingConfig]:
    """Resolve ``--chunk-strategy``, ``--chunk-size``, and ``--chunk-overlap``."""
    chunking_config = resolve_chunking_config(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    strategy = args.chunk_strategy
    chunker: ChunkerProtocol
    if strategy == "recursive":
        chunker = RecursiveChunker()
    elif strategy == "markdown":
        chunker = MarkdownChunker()
    elif strategy == "auto":
        chunker = AutoChunker()
    else:
        raise ConfigurationError(
            f"unsupported --chunk-strategy {strategy!r}; "
            "expected 'recursive', 'markdown', or 'auto'"
        )
    return chunker, chunking_config


async def _cmd_ingest(args: argparse.Namespace) -> int:
    if not args.dense and embed_flags_supplied(args):
        raise ConfigurationError(
            "--embed-provider/--embed-model/--embed-dimensions/--embed-base-url require "
            "--dense; without --dense there is no dense path for them to configure"
        )

    chunker, chunking_config = _resolve_chunking(args)
    extra_metadata = _parse_ingest_metadata(args.meta)

    source = args.path
    # Classified before `source` is ever wrapped in a Path() or asked
    # .is_dir() — see _is_url_source's docstring for why the ordering
    # itself, not just the branch, is the point (ADR-0016 decision 4).
    if _is_url_source(source):
        if args.base_dir is not None:
            raise ConfigurationError(
                "--base-dir has no meaning for a URL source: there is no local file "
                "for it to bound, and the fetched snapshot is contained under "
                "--index-dir instead (ADR-0016 decision 4)"
            )
        if args.frontmatter:
            raise ConfigurationError(
                "--frontmatter is only supported for local Markdown files, not URL sources"
            )
        return await _cmd_ingest_url(
            args,
            source,
            chunker=chunker,
            chunking_config=chunking_config,
            extra_metadata=extra_metadata,
        )

    path = Path(source)
    if args.base_dir is not None:
        base_dir = Path(args.base_dir)
    elif path.is_dir():
        base_dir = path
    else:
        base_dir = path.parent

    loader = default_local_loader(
        allowed_base_dir=base_dir,
        extract_frontmatter=args.frontmatter,
        extra_metadata=extra_metadata,
    )
    if not path.is_dir():
        _raise_if_missing_optional_extra(path, loader)

    # SQLiteMetadataStore.open validates the collection name before any
    # path (including the LanceDB directory below) is built from it.
    store = await SQLiteMetadataStore.open(Path(args.index_dir), args.collection)
    embedder: EmbeddingProtocol | None = None
    try:
        vector_store: VectorStoreProtocol | None = None
        if args.dense:
            embedder, vector_store = await _open_dense_deps(args)
        indexer = Indexer(
            store,
            loader,
            chunker=chunker,
            chunking_config=chunking_config,
            embedder=embedder,
            vector_store=vector_store,
            collection=args.collection,
        )
        if path.is_dir():
            report = await indexer.index_directory(str(path))
            await _warn_skipped_optional_files(path, loader)
        else:
            report = await indexer.index_source(str(path))
    finally:
        await store.close()
        await _maybe_aclose(embedder)

    print(_format_ingest_report(report, dense=args.dense))
    return 0


def _raise_if_missing_optional_extra(path: Path, loader: CompositeLoader) -> None:
    """Raise :class:`ConfigurationError` with install hint for a single PDF/HTML file
    whose optional extra is not installed."""
    suffix = path.suffix.lower()
    if suffix in loader.supported_extensions:
        return
    if suffix in PDF_EXTENSIONS:
        pdf_extractor()
    elif suffix in HTML_EXTENSIONS:
        html_extractor()


async def _warn_skipped_optional_files(root: Path, loader: CompositeLoader) -> None:
    """Log a warning when a directory contains PDF/HTML files skipped due to missing extras."""
    supported = set(loader.supported_extensions)
    optional_checks: tuple[tuple[tuple[str, ...], str, str], ...] = (
        (PDF_EXTENSIONS, "pdf", "pip install groundkit[pdf]"),
        (HTML_EXTENSIONS, "html", "pip install groundkit[html]"),
    )
    for extensions, extra, install_cmd in optional_checks:
        if any(ext in supported for ext in extensions):
            continue
        skipped = await asyncio.to_thread(discover_files, root, extensions)
        if skipped:
            ext_list = "/".join(extensions)
            logger.warning(
                "Skipped %d %s file(s) in %s because the optional %r extra is not installed: "
                "install with `%s` to ingest them.",
                len(skipped),
                ext_list,
                root,
                extra,
                install_cmd,
            )


async def _cmd_ingest_url(
    args: argparse.Namespace,
    source: str,
    *,
    chunker: ChunkerProtocol | None = None,
    chunking_config: ChunkingConfig | None = None,
    extra_metadata: Mapping[str, MetadataFilterValue] | None = None,
) -> int:
    """Ingest one URL as a ``source_class="snapshot"`` document (ADR-0016 decision 4).

    Always a single-source ingest via :meth:`~groundkit.indexer.Indexer.index_source`
    — there is no directory-walk equivalent for a URL — so this shares only
    the dense-path setup with :func:`_cmd_ingest`'s file/directory branch,
    not the ``path.is_dir()`` dispatch above it.

    The snapshot containment root is computed once, here, from the same
    ``(index_dir, collection)`` pair the service surface later derives it
    from (:func:`groundkit.service.tools.handle_fetch_chunk`) — both call
    :func:`groundkit.snapshots.snapshot_dir_for`, so the write side (this
    function's :class:`~groundkit.ingestion.url_loader.UrlLoader`) and every
    read side agree on the directory without either recomputing the other's
    convention.
    """
    store = await SQLiteMetadataStore.open(Path(args.index_dir), args.collection)
    embedder: EmbeddingProtocol | None = None
    try:
        vector_store: VectorStoreProtocol | None = None
        if args.dense:
            embedder, vector_store = await _open_dense_deps(args)
        snapshot_dir = snapshots.snapshot_dir_for(Path(args.index_dir), args.collection)
        indexer = Indexer(
            store,
            UrlLoader(snapshot_dir, extra_metadata=extra_metadata),
            chunker=chunker,
            chunking_config=chunking_config,
            embedder=embedder,
            vector_store=vector_store,
            collection=args.collection,
            # The same directory the loader writes into, so the write side
            # and the cleanup side cannot disagree about where snapshots
            # live (ADR-0023 decision 2).
            snapshot_dir=snapshot_dir,
        )
        report = await indexer.index_source(source)
    finally:
        await store.close()
        await _maybe_aclose(embedder)

    print(_format_ingest_report(report, dense=args.dense))
    return 0


def _format_delete_report(report: DeleteReport, *, dense: bool) -> str:
    """Render one ``grk delete`` document deletion report line."""
    parts = [
        f"{report.documents_deleted} document",
        f"{report.chunks_deleted} chunks",
    ]
    if dense or report.vectors_deleted:
        parts.append(f"{report.vectors_deleted} vectors")
    if report.snapshots_deleted:
        parts.append(f"{report.snapshots_deleted} snapshot")
    return "deleted: " + ", ".join(parts)


def _format_collection_delete_report(report: CollectionDeleteReport) -> str:
    """Render one ``grk delete --drop-collection`` summary line."""
    artifacts = ", ".join(report.removed_artifacts)
    return f"deleted collection {report.collection!r}: removed {artifacts}"


async def _cmd_delete(args: argparse.Namespace) -> int:
    index_dir = Path(args.index_dir)

    if args.drop_collection:
        if args.source is not None or args.document_id is not None:
            raise ConfigurationError(
                "--drop-collection cannot be combined with a source path/URL or --document-id"
            )
        if not args.yes:
            raise ConfigurationError(
                "--drop-collection permanently removes the collection and all its on-disk "
                "artifacts; re-run with --yes to confirm"
            )
        collection_report = await asyncio.to_thread(delete_collection, index_dir, args.collection)
        if args.json:
            print(collection_report.model_dump_json())
        else:
            print(_format_collection_delete_report(collection_report))
        return 0

    if args.yes:
        raise ConfigurationError("--yes is only valid with --drop-collection")
    if args.source is not None and args.document_id is not None:
        raise ConfigurationError("specify either a source path/URL or --document-id, not both")
    if args.source is None and args.document_id is None:
        raise ConfigurationError(
            "specify a source path/URL, --document-id, or --drop-collection --yes"
        )

    if not collection_store_exists(index_dir, args.collection):
        raise ConfigurationError(
            f"collection {args.collection!r} does not exist in {args.index_dir}."
        )

    store = await SQLiteMetadataStore.open(index_dir, args.collection)
    try:
        lance_path = dense_store_path(index_dir, args.collection)
        vector_store: VectorStoreProtocol | None = None
        if await store.get_manifest() is not None or lance_path.exists():
            vector_store = await LanceDBVectorStore.open(lance_path)
        snapshot_dir = snapshots.snapshot_dir_for(index_dir, args.collection)
        indexer = Indexer.for_deletion(
            store,
            vector_store=vector_store,
            collection=args.collection,
            snapshot_dir=snapshot_dir,
        )
        if args.document_id is not None:
            report = await indexer.delete_document(args.document_id)
        else:
            report = await indexer.delete_source(args.source)
    finally:
        await store.close()

    if args.json:
        print(report.model_dump_json())
    else:
        print(_format_delete_report(report, dense=vector_store is not None))
    return 0


def _parse_ingest_metadata(
    raw_meta: list[str] | None,
) -> dict[str, MetadataFilterValue] | None:
    """Parse repeatable ``--meta KEY=VALUE`` CLI flags into a metadata dict.

    Fails closed with :class:`~groundkit.errors.ConfigurationError` on missing
    ``=``, empty keys, duplicate keys, the reserved ``source`` key, or any
    key/value bound violation shared with
    :func:`~groundkit.service.schemas.validate_metadata_filter`.
    """
    if not raw_meta:
        return None
    parsed: dict[str, MetadataFilterValue] = {}
    for entry in raw_meta:
        if "=" not in entry:
            raise ConfigurationError(f"Invalid --meta {entry!r}: expected KEY=VALUE")
        key, value = entry.split("=", 1)
        if not key:
            raise ConfigurationError(f"Invalid --meta {entry!r}: key must not be empty")
        if key == "source":
            raise ConfigurationError(
                "Invalid --meta 'source=...': 'source' is reserved and cannot be overwritten"
            )
        if key in parsed:
            raise ConfigurationError(f"Duplicate --meta key {key!r}")
        parsed[key] = value
    try:
        validate_metadata_filter(parsed)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    return parsed


async def _cmd_collections(args: argparse.Namespace) -> int:
    names = await asyncio.to_thread(list_collections, Path(args.index_dir))
    if args.json:
        print(json.dumps({"collections": names}, indent=2))
        return 0
    if not names:
        print("no collections")
        return 0
    for name in names:
        print(name)
    return 0


def _print_status(
    *,
    collection: str,
    document_count: int,
    chunk_count: int,
    manifest: CollectionManifest | None,
    generation: int | None,
    schema_version: int,
    documents: list[tuple[str, str]] | None,
) -> None:
    """Render one ``grk status`` human-readable report."""
    print(f"collection: {collection}")
    print(f"documents: {document_count}")
    print(f"chunks: {chunk_count}")
    if manifest is None:
        print("embedding: none (bm25 only)")
    else:
        print(
            f"embedding: provider={manifest.provider} model={manifest.model_name} "
            f"dimensions={manifest.dimensions} created_at={manifest.created_at}"
        )
    print(f"generation: {'none' if generation is None else generation}")
    print(f"schema_version: {schema_version}")
    if documents is not None:
        if not documents:
            print("indexed documents: none")
        else:
            print("indexed documents:")
            for document_id, source in documents:
                print(f"  {document_id}  {source}")


async def _cmd_status(args: argparse.Namespace) -> int:
    index_dir = Path(args.index_dir)
    if not collection_store_exists(index_dir, args.collection):
        raise ConfigurationError(
            f"collection {args.collection!r} does not exist in {args.index_dir}. "
            "Collections are created by `grk ingest`, never by reading one."
        )

    store = await SQLiteMetadataStore.open(index_dir, args.collection)
    try:
        document_count = await store.count_documents()
        chunk_count = await store.count_chunks()
        manifest = await store.get_manifest()
        generation = await store.get_generation()
        schema_version = store.stored_schema_version
        documents: list[tuple[str, str]] | None = None
        if args.documents:
            sources = await store.get_document_sources()
            documents = sorted(sources.items(), key=lambda item: (item[1], item[0]))
    finally:
        await store.close()

    if args.json:
        payload: dict[str, Any] = {
            "collection": args.collection,
            "document_count": document_count,
            "chunk_count": chunk_count,
            "embedding": manifest.model_dump() if manifest is not None else None,
            "generation": generation,
            "schema_version": schema_version,
        }
        if documents is not None:
            payload["documents"] = [
                {"document_id": document_id, "source": source} for document_id, source in documents
            ]
        print(json.dumps(payload, indent=2))
        return 0

    _print_status(
        collection=args.collection,
        document_count=document_count,
        chunk_count=chunk_count,
        manifest=manifest,
        generation=generation,
        schema_version=schema_version,
        documents=documents,
    )
    return 0


def _parse_metadata_filters(raw_filters: list[str] | None) -> dict[str, MetadataFilterValue] | None:
    """Parse repeatable ``--filter KEY=VALUE`` CLI flags into an equality filter dict.

    Fails closed with :class:`~groundkit.errors.ConfigurationError` on missing
    ``=``, empty keys, duplicate keys, or any key/value bound violation shared
    with :class:`~groundkit.service.schemas.SearchRequest`.
    """
    if not raw_filters:
        return None
    parsed: dict[str, MetadataFilterValue] = {}
    for entry in raw_filters:
        if "=" not in entry:
            raise ConfigurationError(f"Invalid --filter {entry!r}: expected KEY=VALUE")
        key, value = entry.split("=", 1)
        if not key:
            raise ConfigurationError(f"Invalid --filter {entry!r}: key must not be empty")
        if key in parsed:
            raise ConfigurationError(f"Duplicate --filter key {key!r}")
        parsed[key] = value
    try:
        validate_metadata_filter(parsed)
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc
    return parsed


def _resolve_metadata_filter(
    raw_filters: list[str] | None,
    raw_filter_json: str | None,
) -> dict[str, Any] | None:
    """Resolve ``--filter`` or ``--filter-json`` into a validated metadata filter.

    Rejects combining both flags in one command, invalid JSON, non-object JSON,
    or any validation failure with :class:`~groundkit.errors.ConfigurationError`.
    """
    if raw_filters and raw_filter_json is not None:
        raise ConfigurationError("Cannot combine --filter and --filter-json; use one or the other")
    if raw_filter_json is not None:
        try:
            parsed_json = json.loads(raw_filter_json)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ConfigurationError(f"Invalid --filter-json: {exc}") from exc
        if not isinstance(parsed_json, dict):
            raise ConfigurationError("Invalid --filter-json: expected a JSON object")
        try:
            validate_metadata_filter(parsed_json)
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        return parsed_json
    return _parse_metadata_filters(raw_filters)


def _wrap_search_with_reranker(
    search: SearchCallable,
    reranker: RerankerProtocol,
) -> SearchCallable:
    """Wrap a search callable to over-fetch ``MAX_TOP_K`` candidates and rerank.

    Satisfies :class:`~groundkit.answer.SearchCallable` so both ``grk search``
    and ``grk answer`` share one over-fetch + rerank + metadata-stamping path
    without modifying :meth:`Retriever.search` (ADR-0012 decision 2).
    """

    async def _reranking_search(
        query: str,
        top_k: int | None = None,
        *,
        mode: SearchMode = "bm25",
        metadata_filter: dict[str, Any] | None = None,
    ) -> SearchResponse:
        effective_top_k = top_k if top_k is not None else RetrievalConfig().top_k
        if not 1 <= effective_top_k <= MAX_TOP_K:
            raise RetrievalError(f"top_k must be between 1 and {MAX_TOP_K}, got {effective_top_k}")
        response = await search(
            query,
            top_k=MAX_TOP_K,
            mode=mode,
            metadata_filter=metadata_filter,
        )
        reranked = await reranker.rerank(query, list(response.results), top_k=effective_top_k)
        metadata = {
            **response.metadata,
            "reranked": True,
            "rerank_model": getattr(reranker, "model_name", type(reranker).__name__),
            "rerank_input_depth": MAX_TOP_K,
        }
        return response.model_copy(
            update={
                "results": reranked,
                "total_results": len(reranked),
                "metadata": metadata,
            }
        )

    return _reranking_search


async def _cmd_search(args: argparse.Namespace) -> int:
    if args.mode == "bm25" and embed_flags_supplied(args):
        raise ConfigurationError(
            "--embed-provider/--embed-model/--embed-dimensions/--embed-base-url require "
            "--mode dense or --mode hybrid; bm25 mode never touches the dense path"
        )
    reranker = build_reranker_from_args(args)
    if reranker is not None and args.top_k is not None and not 1 <= args.top_k <= MAX_TOP_K:
        raise ConfigurationError(f"--top-k must be between 1 and {MAX_TOP_K}, got {args.top_k}")
    metadata_filter = _resolve_metadata_filter(args.filter, args.filter_json)

    runtime, embedder = await _open_read_runtime(args)
    try:
        acquired = await runtime.acquire()
        if reranker is not None:
            search_fn = _wrap_search_with_reranker(acquired.retriever.search, reranker)
            response = await search_fn(
                args.query,
                top_k=args.top_k,
                mode=args.mode,
                metadata_filter=metadata_filter,
            )
        else:
            response = await acquired.retriever.search(
                args.query,
                top_k=args.top_k,
                mode=args.mode,
                metadata_filter=metadata_filter,
            )
    finally:
        # aclose() closes the store the runtime owns; the embedder it was
        # handed is ours to close, and it never is.
        await runtime.aclose()
        await _maybe_aclose(embedder)

    if args.json:
        print(json.dumps(response.model_dump(), indent=2))
        return 0

    if not response.results:
        print("no results")
        return 0

    for rank, result in enumerate(response.results, start=1):
        snippet = " ".join(result.content.split())[:_SNIPPET_CHARS]
        print(
            f"{rank}. [{result.score:.3f}] {result.source}"
            f"#{result.start_offset}-{result.end_offset}\n   {snippet}"
        )
    return 0


async def _cmd_answer(args: argparse.Namespace) -> int:
    if args.mode == "bm25" and embed_flags_supplied(args):
        raise ConfigurationError(
            "--embed-provider/--embed-model/--embed-dimensions/--embed-base-url require "
            "--mode dense or --mode hybrid; bm25 mode never touches the dense path"
        )
    reranker = build_reranker_from_args(args)
    if reranker is not None and args.top_k is not None and not 1 <= args.top_k <= MAX_TOP_K:
        raise ConfigurationError(f"--top-k must be between 1 and {MAX_TOP_K}, got {args.top_k}")
    metadata_filter = _resolve_metadata_filter(args.filter, args.filter_json)

    runtime, embedder = await _open_read_runtime(args)
    chat: ChatProtocol | None = None
    try:
        # Before build_chat, deliberately: a collection this process cannot
        # read is a failure worth reaching before any provider is built, let
        # alone called.
        acquired = await runtime.acquire()
        chat = build_chat(_resolve_chat_config(args))
        search_fn: SearchCallable = (
            _wrap_search_with_reranker(acquired.retriever.search, reranker)
            if reranker is not None
            else acquired.retriever.search
        )
        pipeline = AnswerPipeline(
            search_fn,
            Synthesizer(chat),
            rewriter=QueryRewriter(chat) if args.rewrite else None,
            judge=FaithfulnessJudge(chat) if args.judge else None,
        )
        report = await pipeline.answer(
            args.query,
            top_k=args.top_k,
            mode=args.mode,
            metadata_filter=metadata_filter,
        )
    finally:
        await runtime.aclose()
        await _maybe_aclose(embedder)
        await _maybe_aclose(chat)

    if args.json:
        print(json.dumps(report.model_dump(), indent=2))
        return 0

    _print_answer_report(report)
    return 0


def _print_answer_report(report: AnswerReport) -> None:
    """Print the answer, its citations, and any advisory verdict.

    An abstention (empty ``citations``) is stated in words rather than left
    as an answer with nothing under it — the empty tuple IS the abstention
    signal (ADR-0018), and the console should say so instead of relying on a
    reader noticing an absence.

    The verdict, when present, is labeled advisory in the output itself: it
    gates nothing and the exit code never depends on it (SPEC.md §6).
    """
    if report.rewritten_query is not None:
        print(f"rewritten query: {report.rewritten_query}")
    print(report.answer)
    if not report.citations:
        print("(abstained: the answer cites no retrieved span)")
    else:
        # Labels reuse the answer's own [n] source numbers — each citation's
        # 1-based position in report.results — never a fresh 1..k renumbering
        # of the deduplicated list: an answer citing only source 3 must print
        # a "[3]" entry, or the marker in the answer text resolves to nothing
        # while "[1]" names a result the model never cited.
        source_numbers: dict[Citation, int] = {}
        for index, result in enumerate(report.results, start=1):
            source_numbers.setdefault(result.citation, index)
        print()
        for citation in report.citations:
            number = source_numbers[citation]
            print(f"[{number}] {citation.source}#{citation.start_offset}-{citation.end_offset}")
    if report.verdict is not None:
        verdict = "faithful" if report.verdict.faithful else "NOT faithful"
        print(f"judge (advisory, uncalibrated): {verdict}")
        for claim in report.verdict.unsupported_claims:
            print(f"  unsupported: {claim}")
        if report.verdict.reasoning:
            print(f"  reasoning: {report.verdict.reasoning}")


def _validate_eval_flags(args: argparse.Namespace) -> None:
    """Fail closed on `grk eval` flag combinations, before anything is constructed."""
    # Both bounds are checked before anything is constructed or ingested. The
    # upper one matters most on the dense path: without it, an out-of-range
    # --top-k embeds the whole corpus and only then gets rejected inside the
    # stage loop, spending real provider work — billable, against a hosted
    # endpoint — on an invocation that could never have produced a report.
    # run_eval enforces both bounds itself; these restate them in --top-k's
    # own vocabulary, and share run_eval's constants so the two cannot drift.
    if args.top_k < MIN_EVAL_TOP_K:
        raise EvalError(
            f"--top-k must be at least {MIN_EVAL_TOP_K} (recall@10 cannot be computed "
            f"from fewer than {MIN_EVAL_TOP_K} retrieved results), got {args.top_k}"
        )
    if args.top_k > MAX_TOP_K:
        raise EvalError(
            f"--top-k must be at most {MAX_TOP_K} (the retrieval cap enforced by "
            f"Retriever.search), got {args.top_k}"
        )
    if not args.dense and embed_flags_supplied(args):
        raise ConfigurationError(
            "--embed-provider/--embed-model/--embed-dimensions/--embed-base-url require "
            "--dense; without --dense the eval runs the BM25 baseline stage only"
        )
    # Same fail-closed rule the --embed-* flags follow: a flag that
    # configures a path the run will not take is a mistake to name, not
    # one to ignore. Silently accepting it lets someone believe they
    # measured a model the run never loaded.
    validate_rerank_args(
        args,
        reason="without --rerank there is no rerank stage for it to configure",
    )
    if not args.synthesis and _chat_flags_supplied(args):
        # The same fail-closed rule the --embed-* flags follow.
        raise ConfigurationError(
            "--chat-provider/--chat-model/--chat-base-url/--chat-api-key-env require "
            "--synthesis; without --synthesis the eval never touches a chat provider"
        )
    if args.judge and not args.synthesis:
        # SynthesisReport's docstring (evals/schema.py) states this exact
        # requirement: a report with half a judge record would describe a
        # run that could not have happened, so --judge cannot run without
        # --synthesis also being enabled.
        raise ConfigurationError(
            "--judge requires --synthesis; without --synthesis there is no "
            "synthesized answer for the judge to evaluate"
        )


async def _cmd_eval(args: argparse.Namespace) -> int:
    _validate_eval_flags(args)

    judgments_path = Path(args.judgments) if args.judgments else default_judgments()
    corpus_dir = Path(args.corpus_dir) if args.corpus_dir else default_corpus_dir()
    if not judgments_path.is_file():
        # groundkit.evals.corpus.load_judgments reads this path unguarded, so a
        # missing file must be caught here to fail closed with an EvalError
        # rather than an unhandled FileNotFoundError escaping main().
        raise EvalError(f"judgments file not found: {judgments_path}")

    embedder: EmbeddingProtocol | None = None
    chat: ChatProtocol | None = None
    try:
        vector_store: VectorStoreProtocol | None = None
        if args.dense:
            # A throwaway in-memory store, not the LanceDB path ingest and
            # search use: run_eval builds its whole index in an OS temp
            # directory per run, so there is no collection for dense vectors
            # to persist into and nothing that would outlive the run.
            embedder = build_embedder(resolve_embedding_args(args))
            vector_store = InMemoryVectorStore()
        reranker = build_reranker_from_args(
            args,
            reason="without --rerank there is no rerank stage for it to configure",
        )
        if args.synthesis:
            # Built once, here, and reused below for the echo check too:
            # both need the same configured chat provider, and constructing
            # it is cheap (no network call happens at construction time).
            chat = build_chat(_resolve_chat_config(args))
        # `chat is not None` is always true here when args.judge is set — the
        # "--judge requires --synthesis" check above already rejected the
        # only case where it would not be — but it is spelled out so mypy
        # can narrow `chat` from `ChatProtocol | None` without an assert.
        judge = FaithfulnessJudge(chat) if args.judge and chat is not None else None
        report = await run_eval(
            corpus_dir,
            judgments_path,
            top_k=args.top_k,
            embedder=embedder,
            vector_store=vector_store,
            reranker=reranker,
            # Pinned to the retriever's own ceiling rather than exposed as a
            # flag (ADR-0012 decision 1a). The depth is what decides whether
            # the stage's @10 metrics are free to move at all, so a knob here
            # would let two CLI runs be silently incomparable in the one
            # dimension a reader is least likely to check. run_eval keeps the
            # parameter for library callers, and RunConfig records whatever
            # was used either way.
            rerank_candidates=MAX_TOP_K,
            # Only passed through when --judge is set: --synthesis alone
            # still means exactly what it always has — the echo check below
            # — and does not by itself fold anything into report.synthesis.
            chat=chat if args.judge else None,
            judge=judge,
        )

        output_path = Path(args.output)
        write_report(report, output_path)

        echo_report: EchoReport | None = None
        if chat is not None:
            # chat is non-None exactly when args.synthesis was set (built
            # above). The echo check builds its own synthetic marker corpus
            # per run in an OS temp directory (its markers are generated
            # fresh, so nesting the result inside the golden-corpus report
            # would claim a provenance the two runs do not share —
            # ADR-0018). It writes its own artifact, and reuses this same
            # `chat` the judge pass above did rather than constructing a
            # second provider.
            with tempfile.TemporaryDirectory() as tmp_dir:
                echo_report = await run_echo_check(chat, corpus_dir=Path(tmp_dir))
            write_echo_report(echo_report, DEFAULT_ECHO_REPORT_PATH)
    finally:
        await _maybe_aclose(embedder)
        await _maybe_aclose(chat)

    if args.json:
        print(json.dumps(report.model_dump(), indent=2))
        return 0

    _print_eval_summary(report, output_path)
    if report.synthesis is not None:
        _print_synthesis_summary(report.synthesis)
    if echo_report is not None:
        _print_echo_summary(echo_report)
    return 0


def _print_echo_summary(report: EchoReport) -> None:
    """Print the planted-marker echo check's aggregate counts and artifact path.

    Every count is printed, including the failure-side ones — the same
    no-filtering rule :func:`_print_eval_summary` follows: a check that
    exists to catch citation echo failing must never render only its
    successes.
    """
    print(
        f"echo: cases={report.case_count} correct={report.correct_count} "
        f"wrong_source={report.wrong_source_count} abstained={report.abstained_count} "
        f"rejected={report.rejected_count} leaked={report.leaked_count}"
    )
    print(f"  chat: provider={report.chat_provider} model={report.chat_model}")
    print(f"  echo report written to {DEFAULT_ECHO_REPORT_PATH}")


def _print_synthesis_summary(report: SynthesisReport) -> None:
    """Print the golden-corpus synthesis pass's outcome counts and, if run, the judge's.

    Every count is printed unconditionally, matching :func:`_print_echo_summary`
    and :func:`_print_eval_summary`'s shared no-filtering rule. The judge
    line is labeled "advisory" in the output itself and only appears when
    ``report.judged_count`` is set — SynthesisReport's judge fields are
    all-or-nothing, so checking one stands in for all seven.
    """
    print(
        f"synthesis ({report.input_stage}): answered={report.answered_count} "
        f"abstained={report.abstained_count} rejected={report.rejected_count}"
    )
    print(f"  chat: provider={report.synthesis_provider} model={report.synthesis_model}")
    if report.judged_count is not None:
        print(
            f"judge (advisory, uncalibrated): judged={report.judged_count} "
            f"faithful={report.faithful_count} unfaithful={report.unfaithful_count} "
            f"errors={report.judge_error_count}"
        )
        print(f"  chat: provider={report.judge_provider} model={report.judge_model}")


def _print_eval_summary(report: EvalReport, output_path: Path) -> None:
    """Print every stage and, for non-baseline stages, its delta vs baseline.

    Prints stages unconditionally and in report order, including stages that
    lost to the baseline: SPEC.md §6 requires a feature that does not beat
    baseline to be *reported as such*, so there is deliberately no filtering,
    sorting-by-winner, or "only show improvements" mode here.
    """
    for stage in report.stages:
        metrics = stage.aggregate
        marker = " (baseline)" if stage.is_baseline else ""
        print(
            f"eval: stage={stage.stage}{marker} queries={metrics.query_count} "
            f"recall@1={metrics.recall_at_1:.3f} recall@5={metrics.recall_at_5:.3f} "
            f"recall@10={metrics.recall_at_10:.3f} mrr={metrics.mrr:.3f} "
            f"ndcg@10={metrics.ndcg_at_10:.3f}"
        )
        print(
            f"  no_answer: {stage.no_answer_abstained_count}/{stage.no_answer_query_count} "
            f"abstained | latency: p50={stage.latency_p50_ms:.1f}ms "
            f"p95={stage.latency_p95_ms:.1f}ms p99={stage.latency_p99_ms:.1f}ms"
        )

    for delta in derive_stage_deltas(report):
        _print_delta(delta)

    # Printed after the baseline deltas, never instead of them. On a dense
    # run the rerank row's baseline delta sums fusion's gain with the
    # reranker's; this is the reranker's own contribution, against the stage
    # it actually reordered (ADR-0012). Both are true, and only both together
    # answer "did the cross-encoder help".
    #
    # Skipped when the input stage IS the baseline — on a BM25-only run the
    # attribution is byte-identical to the delta just printed above, so this
    # suppresses a duplicate line, never a fact. `derive_rerank_attribution`
    # deliberately still returns it, so a library caller never has to
    # reimplement this check to know whether an attribution exists.
    attribution = derive_rerank_attribution(report)
    if attribution is not None and attribution.baseline_stage != report.stages[0].stage:
        _print_delta(attribution)

    _print_rerank_provenance(report)

    embedding = report.run.config.embedding
    if embedding is not None:
        print(
            f"embedding: provider={embedding.provider} model={embedding.model_name} "
            f"dimensions={embedding.dimensions}"
        )
        if embedding.provider == INMEMORY_PROVIDER:
            # ASCII only — see the matching note in evals/runner.py: a
            # section sign printed to a cp1252 console becomes a
            # replacement character, in the middle of the one line that
            # most needs to be read literally.
            print(
                "  WARNING: this provider produces hash-derived vectors with no semantic "
                "signal. The dense and fusion numbers above exercise the code paths and "
                "are NOT a retrieval-quality measurement (SPEC.md section 2)."
            )
    print(f"corpus: {report.run.document_count} documents, {report.run.chunk_count} chunks")
    print(f"report written to {output_path}")


def _print_delta(delta: StageDelta) -> None:
    """Print one derived delta, its latency change, and its verdict.

    Shared by the baseline deltas and the rerank attribution so the two
    render identically — they are the same type describing the same kind of
    comparison, and formatting them differently would suggest one is more
    authoritative than the other.

    Args:
        delta: The delta to render.
    """
    # Signs are always explicit: a bare "0.040" leaves the reader to
    # infer direction, which is exactly what baseline discipline is
    # meant to remove.
    quality = " ".join(f"{name}={value:+.3f}" for name, value in delta.quality.items())
    print(f"delta[{delta.stage} vs {delta.baseline_stage}]: {quality}")
    print(
        f"  latency: p50={delta.latency_p50_delta_ms:+.1f}ms "
        f"p95={delta.latency_p95_delta_ms:+.1f}ms "
        f"p99={delta.latency_p99_delta_ms:+.1f}ms"
    )
    print(f"  {_delta_verdict(delta)}")


def _print_rerank_provenance(report: EvalReport) -> None:
    """Print what the rerank stage reordered, with how much, if one ran.

    The rerank row is the only stage in the report whose meaning depends on
    how the run was configured (ADR-0012 decision 1), so the console states
    it rather than leaving a reader to open the JSON. The candidate depth is
    printed alongside because it is what decides whether the ``@10`` metrics
    were free to move: reranking truncates after reordering, so a depth equal
    to ``top_k`` can only permute a fixed set.

    Args:
        report: The completed report.
    """
    config = report.run.config
    if config.rerank_input is None:
        return
    print(
        f"rerank: input={config.rerank_input} model={config.rerank_model} "
        f"candidates={config.rerank_candidates} truncated_to={config.top_k}"
    )
    if config.rerank_candidates == config.top_k:
        # ASCII only, for the reason the embedding warning in
        # `_print_eval_summary` gives.
        print(
            "  WARNING: candidate depth equals top_k, so the reranker could only "
            "permute a fixed set. The @10 metrics above are pinned to the input "
            "stage's by construction, not measured."
        )


def _delta_verdict(delta: StageDelta) -> str:
    """One line naming the direction of a stage's delta, never hiding a loss.

    Reports "mixed" when a stage both gained and lost metrics rather than
    collapsing it to a single winner, and applies no noise threshold — see
    :mod:`groundkit.evals.delta` for why a tolerance band would be an
    invented number on a corpus this size.
    """
    if delta.is_regression and delta.is_improvement:
        return "MIXED vs baseline: some metrics improved, some regressed."
    if delta.is_regression:
        return "REGRESSION vs baseline: this stage does not beat BM25."
    if delta.is_improvement:
        return "improvement vs baseline."
    return "no change vs baseline on any metric."


async def _cmd_serve(args: argparse.Namespace) -> int:
    """Serve REST and MCP streamable-HTTP from one app.

    The bind guard runs *first* — before the index directory is opened, before
    a registry exists, before a reranker is constructed. A refused host must
    cost nothing and touch nothing, and ordering it first is also what lets
    its test assert the refusal without a valid index on disk.
    """
    ensure_bindable_host(args.host, allow_remote_access=args.allow_remote_access)
    ctx, embedder = _build_service_context(args)
    try:
        await _serve_http(ctx, host=args.host, port=args.port)
    finally:
        # Registry first, embedder second, matching every other embedder-owning
        # command here: the runtimes are what might still be mid-embed, and
        # closing the client out from under one would surface as a transport
        # error on the way down rather than a clean shutdown.
        await ctx.registry.aclose()
        await _maybe_aclose(embedder)
    return 0


async def _cmd_serve_mcp(args: argparse.Namespace) -> int:
    """Serve the MCP stdio transport.

    No socket is bound, so ADR-0014 decision 7's host guard has nothing to
    apply to and the flags driving it are absent by design. The stdio-specific
    rule that *is* load-bearing — stdout carries JSON-RPC frames and nothing
    else — is why this command prints nothing at all: diagnostics go through
    :mod:`logging`, which writes to stderr.
    """
    from groundkit.service.mcp_server import run_stdio

    ctx, embedder = _build_service_context(args)
    try:
        await run_stdio(ctx)
    finally:
        await ctx.registry.aclose()
        await _maybe_aclose(embedder)
    return 0
