"""Both MCP protocol eras, over both real transports (ADR-0029).

These drive the shipped entry points end to end: ``grk serve-mcp`` as a child
process, and the ``grk serve`` app on a real loopback socket. ``legacy`` is a
client that opens with the ``initialize`` handshake; the revision string is a
client that speaks the handshake-free 2026-07-28 protocol.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import textwrap
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Final

import pytest
import uvicorn
from fastapi.testclient import TestClient
from mcp import Client, StdioServerParameters
from mcp.types.version import HANDSHAKE_PROTOCOL_VERSIONS, LATEST_MODERN_VERSION

from groundkit.runtime import CollectionRegistry
from groundkit.serve import _build_mcp_mount
from groundkit.service.api import create_app
from groundkit.service.mcp_server import LIST_COLLECTIONS_RESULT_KEY, MCP_HTTP_PATH
from groundkit.service.tools import TOOL_NAMES, ServiceContext

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

_ERAS: Final[tuple[str, ...]] = ("legacy", LATEST_MODERN_VERSION)

#: What a 2026-07-28 client sends on every request in place of a handshake.
_MODERN_META: Final[dict[str, Any]] = {
    "io.modelcontextprotocol/protocolVersion": LATEST_MODERN_VERSION,
    "io.modelcontextprotocol/clientCapabilities": {},
}
_HTTP_HEADERS: Final[dict[str, str]] = {
    "content-type": "application/json",
    "accept": "application/json, text/event-stream",
}
_MODERN_HEADERS: Final[dict[str, str]] = {
    **_HTTP_HEADERS,
    "mcp-protocol-version": LATEST_MODERN_VERSION,
    "mcp-method": "tools/list",
}
_LIST_TOOLS: Final[dict[str, Any]] = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/list",
    "params": {"_meta": _MODERN_META},
}
_RUN_CLI: Final[str] = "import sys; from groundkit.cli import main; sys.exit(main())"
_ENDPOINT: Final[str] = f"{MCP_HTTP_PATH}/"


@pytest.fixture
def ctx(tmp_path: Path) -> ServiceContext:
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    return ServiceContext(
        registry=CollectionRegistry(index_dir), index_dir=index_dir, base_dir=index_dir
    )


@asynccontextmanager
async def _http_url(ctx: ServiceContext) -> AsyncIterator[str]:
    """Serve the assembled app on a free loopback port and yield its MCP URL."""
    app = create_app(ctx, mcp_mount=_build_mcp_mount(ctx))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    try:
        while not server.started:
            assert not task.done(), "the server stopped before it accepted a connection"
            await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}{MCP_HTTP_PATH}"
    finally:
        server.should_exit = True
        await task


async def _exercise(client: Client) -> None:
    """The contract every era and transport must give a client."""
    async with client:
        listed = (await client.list_tools()).tools
        assert {tool.name for tool in listed} == set(TOOL_NAMES)
        assert all(tool.annotations and tool.annotations.read_only_hint for tool in listed)

        collections = await client.call_tool("list_collections", {})
        assert collections.structured_content == {LIST_COLLECTIONS_RESULT_KEY: []}

        refused = await client.call_tool("search", {})
        assert refused.is_error
        assert refused.structured_content is not None
        assert refused.structured_content["kind"] == "invalid_request"


@pytest.mark.parametrize("era", _ERAS)
def test_streamable_http_serves_both_eras(ctx: ServiceContext, era: str) -> None:
    async def run() -> None:
        async with _http_url(ctx) as url:
            await _exercise(Client(url, mode=era))

    asyncio.run(run())


@pytest.mark.parametrize("era", _ERAS)
def test_stdio_serves_both_eras(ctx: ServiceContext, era: str) -> None:
    args = ["--index-dir", str(ctx.index_dir), "--base-dir", str(ctx.base_dir)]
    command = StdioServerParameters(
        command=sys.executable, args=["-c", _RUN_CLI, "serve-mcp", *args]
    )
    asyncio.run(_exercise(Client(command, mode=era)))


@pytest.mark.parametrize("revision", HANDSHAKE_PROTOCOL_VERSIONS)
def test_each_handshake_revision_is_accepted_as_proposed(
    ctx: ServiceContext, revision: str
) -> None:
    """An older client keeps the revision it asked for rather than being moved off it."""
    initialize = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": revision,
            "capabilities": {},
            "clientInfo": {"name": "groundkit-tests", "version": "0"},
        },
    }
    app = create_app(ctx, mcp_mount=_build_mcp_mount(ctx))
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        response = client.post(_ENDPOINT, json=initialize, headers=_HTTP_HEADERS)
    assert response.status_code == 200
    data = next(line for line in response.text.splitlines() if line.startswith("data: {"))
    assert json.loads(data.removeprefix("data: "))["result"]["protocolVersion"] == revision


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({"host": "127.0.0.1:8765"}, 200),
        ({"host": "rebind.example:8765"}, 421),
        ({"host": "127.0.0.1:8765", "origin": "http://rebind.example"}, 403),
    ],
)
def test_a_handshake_free_request_gets_the_same_host_and_origin_check(
    ctx: ServiceContext, headers: dict[str, str], status: int
) -> None:
    """ADR-0024 on the 2026-07-28 path, which never opens a session.

    The mount is driven directly, without ``TrustedHostMiddleware`` in front of
    it, so only the transport's own check can produce these refusals.
    """
    mount = _build_mcp_mount(ctx)

    async def app(scope: Any, receive: Any, send: Any) -> None:
        async with mount.lifespan():
            await mount.app(scope, receive, send)

    # Not entered as a context manager: this bare ASGI app takes no lifespan
    # events and opens the transport for the one request instead.
    response = TestClient(app).post(
        _ENDPOINT, json=_LIST_TOOLS, headers={**_MODERN_HEADERS, **headers}
    )
    assert response.status_code == status


def test_a_caller_supplied_tool_name_reaches_no_server_span(ctx: ServiceContext) -> None:
    """ADR-0022 decision 3: free text from a caller is never exported.

    Runs in a child process because a tracer provider is process-global. The
    in-process client opens spans of its own, so only server spans are read.
    Delete ``server.middleware.clear()`` and the name appears.
    """
    script = textwrap.dedent(
        """
        import asyncio, sys
        from pathlib import Path

        from mcp import Client
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

        from groundkit.runtime import CollectionRegistry
        from groundkit.service.mcp_server import build_mcp_server
        from groundkit.service.tools import ServiceContext

        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        index = Path(sys.argv[1])
        ctx = ServiceContext(registry=CollectionRegistry(index), index_dir=index, base_dir=index)

        async def main():
            async with Client(build_mcp_server(ctx), mode="legacy") as client:
                await client.call_tool("caller-secret-7f3a", {})

        asyncio.run(main())
        spans = [s for s in exporter.get_finished_spans() if s.kind is trace.SpanKind.SERVER]
        print("".join(s.to_json() for s in spans))
        """
    )
    completed = subprocess.run(  # noqa: S603 - fixed argv, interpreter is sys.executable
        [sys.executable, "-c", script, str(ctx.index_dir)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "OTEL_SDK_DISABLED": "false"},
    )
    assert "caller-secret-7f3a" not in completed.stdout
