"""Composition root for ``grk serve`` and ``grk serve-mcp`` (ADR-0014, ADR-0015).

Moved out of :mod:`groundkit.cli` so the argparse wiring and the service wiring
are separate modules. This is deliberately **not** under ``groundkit.service``:
ADR-0014 decision 6 puts every serve-time resolution (index directory,
containment root, reranker, provider settings) outside the package a request
handler can reach, and the AST guard in ``tests/test_service_*`` forbids
``service/`` from importing the write path or providers.

Importing this module never imports FastAPI, uvicorn or the MCP SDK. They are
base dependencies (ADR-0015); ``_serve_http`` and ``_build_mcp_mount`` import
them at call time so ``grk search`` does not pay for a server it never runs.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from groundkit._cli_common import dense_store_path, embed_flags_supplied, resolve_embedding_args
from groundkit.config import RetrievalConfig
from groundkit.errors import ConfigurationError
from groundkit.index.dense import LanceDBVectorStore
from groundkit.providers.embeddings import build_embedder
from groundkit.retrieval.rerank import DEFAULT_RERANK_MODEL, CrossEncoderReranker
from groundkit.retrieval.search import MAX_TOP_K
from groundkit.runtime import CollectionRegistry
from groundkit.service.binding import (
    LOOPBACK_HOST_ALLOW_LIST,
    HostAllowList,
    derive_host_allow_list,
)
from groundkit.service.tools import ServiceContext

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from starlette.types import Receive, Scope, Send

    from groundkit.index.protocols import VectorStoreProtocol
    from groundkit.providers.protocols import EmbeddingProtocol
    from groundkit.service.api import McpMount

#: Open connections ``grk serve`` tolerates before uvicorn answers 503
#: (``uvicorn.Config(limit_concurrency=...)``). A backstop against connection
#: exhaustion — **not** the bound on work, which is
#: :data:`~groundkit.service.tools.MAX_CONCURRENT_CORPUS_SCANS`.
#:
#: Named for connections because that is what the setting counts. uvicorn trips
#: on ``len(connections) >= limit or len(tasks) >= limit``, where ``connections``
#: is server-wide and includes idle keep-alive, and it substitutes a 503 app
#: *before* routing — so every route answers 503, the Kubernetes probes in
#: ``infra/k8s/deployment.yaml`` included. The first version of this control set
#: it to a small number and described it as bounding in-flight requests, which
#: it does not: `grk serve` mounts a stateful MCP transport whose clients hold
#: an SSE stream open for up to half an hour, so idle sessions alone could have
#: 503-ed a server doing no work and restart-looped the pod through its liveness
#: probe.
#:
#: The value is therefore deliberately generous. It exists to stop a socket
#: flood from exhausting file descriptors, and nothing else; memory is bounded
#: at the operation instead, where the expensive work actually is.
SERVE_MAX_CONNECTIONS: int = 512


def _build_service_context(
    args: argparse.Namespace,
) -> tuple[ServiceContext, EmbeddingProtocol | None]:
    """Assemble the serve-time context both transports share.

    Every setting a handler can reach is resolved *here*, once, from the
    operator's own arguments. That is what makes ADR-0014 decision 6 hold by
    construction rather than by review: there is no resolution path inside
    ``service/`` for a request to reach, so no request model needs — or is
    allowed — an ``index_dir``, a ``base_dir`` or an ``embed_*`` field.

    ``default_top_k`` is applied with :func:`dataclasses.replace` only when
    ``--top-k`` was supplied, so the unflagged default stays
    :class:`~groundkit.service.tools.ServiceContext`'s own rather than a second
    copy of it living here — the same single-source-of-truth rule
    :func:`groundkit.config.resolve_embedding_config` follows for
    ``EmbeddingConfig``.

    Returns:
        ``(context, embedder)``. The embedder is handed back rather than left
        reachable only through the registry because **nothing else will close
        it**: :meth:`CollectionRuntime.aclose` documents that it deliberately
        does not close an embedder it was merely handed, and the registry
        follows suit. An ``OllamaEmbedder`` owns an ``httpx.AsyncClient`` and a
        connection pool, so with ``--dense`` the serve commands were leaving a
        live client open at shutdown. Returning it makes the CLI the owner in
        the same explicit way ``_open_dense_deps`` already does for
        ``ingest``/``search`` — every one of which pairs its embedder with a
        ``_maybe_aclose`` in a ``finally``. ``None`` without ``--dense``, where
        no embedder is built at all.

    Raises:
        ConfigurationError: ``--rerank-model`` without ``--rerank``; any
            ``--embed-*`` flag (see below); an out-of-range ``--top-k``; a
            missing ``--index-dir``; or a missing ``--base-dir``.
    """
    if not args.rerank and args.rerank_model is not None:
        # The same fail-closed rule `grk eval` applies: a flag configuring a
        # path this process will not take is a mistake to name, not one to
        # ignore. Silently accepting it lets an operator believe requests are
        # being reranked by a model this server never loaded.
        raise ConfigurationError(
            "--rerank-model requires --rerank; without --rerank this server holds no "
            "reranker for it to configure"
        )

    if not args.dense and embed_flags_supplied(args):
        # The same fail-closed rule `grk ingest` and `grk search` apply: a flag
        # configuring a path this process will not take is a mistake to name,
        # not one to ignore.
        raise ConfigurationError(
            "--embed-provider/--embed-model/--embed-dimensions/--embed-base-url require "
            "--dense; without --dense this server serves bm25 only and has no dense path "
            "for them to configure"
        )

    if args.top_k is not None and not 1 <= args.top_k <= MAX_TOP_K:
        # Checked at startup because this value is the default applied to
        # every request that omits top_k: out of range, it would fail those
        # requests one at a time, from a fault the operator committed once.
        raise ConfigurationError(f"--top-k must be between 1 and {MAX_TOP_K}, got {args.top_k}")

    index_dir = Path(args.index_dir)
    if not index_dir.is_dir():
        raise ConfigurationError(
            f"--index-dir {index_dir} does not exist. The service never creates an index "
            "directory or a collection (ADR-0014 decision 3): reading one into existence "
            "would make an unauthenticated surface a disk-fill primitive. Run "
            "`grk ingest` first."
        )

    base_dir = Path(args.base_dir)
    if not base_dir.is_dir():
        raise ConfigurationError(
            f"--base-dir {base_dir} does not exist. It is the containment root every "
            "citation must resolve within, so a root that is not there can verify "
            "nothing, and a service that cannot verify any citation must not start "
            "(ADR-0014 decision 6)."
        )

    # Constructed, never loaded: CrossEncoderReranker.__init__ touches no
    # model, no filesystem and no optional extra, so a server started with
    # --rerank on an install without the extra starts, and the first request
    # asking for rerank=true fails with RerankerNotConfiguredError instead of
    # being served an unreranked list that would look identical to a reranked
    # one.
    reranker = (
        CrossEncoderReranker(args.rerank_model or DEFAULT_RERANK_MODEL) if args.rerank else None
    )

    # The registry's factory takes the COLLECTION NAME, unlike a single
    # runtime's, which takes nothing. That is what makes serving more than one
    # dense collection correct: the LanceDB store is laid out per collection,
    # so a collection-agnostic factory would search one collection's vectors
    # and join the resulting chunk ids against another's SQLite — no error, just
    # a silently thin result on a healthy collection.
    async def _open_collection_store(collection: str) -> VectorStoreProtocol:
        return await LanceDBVectorStore.open(dense_store_path(index_dir, collection))

    embedder: EmbeddingProtocol | None = None
    vector_store_factory: Callable[[str], Awaitable[VectorStoreProtocol]] | None = None
    if args.dense:
        embedder = build_embedder(resolve_embedding_args(args))
        vector_store_factory = _open_collection_store

    ctx = ServiceContext(
        registry=CollectionRegistry(
            index_dir,
            RetrievalConfig(),
            embedder=embedder,
            vector_store_factory=vector_store_factory,
        ),
        index_dir=index_dir,
        base_dir=base_dir,
        reranker=reranker,
    )
    if args.top_k is None:
        return ctx, embedder
    return replace(ctx, default_top_k=args.top_k), embedder


def _build_mcp_mount(
    ctx: ServiceContext, *, host_allow_list: HostAllowList = LOOPBACK_HOST_ALLOW_LIST
) -> McpMount:
    """Adapt the MCP session manager into the mount :func:`create_app` accepts.

    ``StreamableHTTPSessionManager`` exposes two halves that ASGI keeps apart:
    ``run()`` is an async context manager owning the transport's lifecycle,
    and ``handle_request(scope, receive, send)`` is the per-connection entry
    point. :class:`~groundkit.service.api.McpMount` carries them separately
    for exactly that reason — the app's lifespan drives the first, the router
    the second — so the method is wrapped in an ASGI callable here rather than
    the manager being handed over as though it were an app.

    Defaults to :data:`~groundkit.service.binding.LOOPBACK_HOST_ALLOW_LIST`,
    matching the two service constructors' own default since ADR-0025: never
    publishing a corpus because an argument was omitted, here or in a caller
    embedding either of them directly.

    Args:
        ctx: Serve-time context every handler is invoked with.
        host_allow_list: The ``Host`` decision the transport enforces, derived
            from the bind address by
            :func:`~groundkit.service.binding.derive_host_allow_list`.
    """
    from groundkit.service.api import McpMount
    from groundkit.service.mcp_server import MCP_HTTP_PATH, create_session_manager

    manager = create_session_manager(ctx, host_allow_list=host_allow_list)

    async def mcp_app(scope: Scope, receive: Receive, send: Send) -> None:
        await manager.handle_request(scope, receive, send)

    return McpMount(path=MCP_HTTP_PATH, app=mcp_app, lifespan=manager.run)


async def _serve_http(ctx: ServiceContext, *, host: str, port: int) -> None:
    """Run uvicorn over the FastAPI app with the MCP transport mounted on it.

    One runtime, two transports, one registry (ADR-0014 decision 5): the REST
    routes and the MCP streamable-HTTP endpoint are the same operations over
    the same ``ctx``, so two processes would mean two caches over one index
    and two snapshots that drift.

    A named module-level coroutine rather than an inline block, so the CLI's
    own tests can substitute it and exercise every startup guard without
    binding a socket.

    The ``Host`` allow-list is derived **here**, from the same ``host`` that is
    about to be bound, and handed to both transports as one object (ADR-0024).
    Deriving it from the bind rather than plumbing ``--allow-remote-access``
    through is what makes the two impossible to contradict: ``ensure_bindable_host``
    has already refused every non-loopback address the operator did not
    acknowledge, so by the time this runs the address itself carries the flag's
    answer.
    """
    import uvicorn

    from groundkit.service.api import create_app

    host_allow_list = derive_host_allow_list(host)
    app = create_app(
        ctx,
        mcp_mount=_build_mcp_mount(ctx, host_allow_list=host_allow_list),
        host_allow_list=host_allow_list,
    )
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level="info",
            limit_concurrency=SERVE_MAX_CONNECTIONS,
        )
    )
    await server.serve()
