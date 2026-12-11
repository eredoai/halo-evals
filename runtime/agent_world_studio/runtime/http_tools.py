"""Expose one trusted Studio session to the local Prime harness."""

import asyncio
import socket
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from uuid import uuid4

import uvicorn
from mcp.server.streamable_http_manager import (
    StreamableHTTPASGIApp,
    StreamableHTTPSessionManager,
)
from mcp.server.transport_security import TransportSecuritySettings
from starlette.routing import Route, Router

from .server import create_server
from .session import WorldSession


class _EpisodeServer(uvicorn.Server):
    def capture_signals(self) -> nullcontext[None]:
        # The evaluation process owns signal handling across concurrent episodes.
        return nullcontext()


@asynccontextmanager
async def serve_tools(session: WorldSession, instruction: str) -> AsyncIterator[str]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        host, port = listener.getsockname()
        authority = f"{host}:{port}"
        manager = StreamableHTTPSessionManager(
            create_server(session, instruction=instruction),
            json_response=True,
            stateless=True,
            security_settings=TransportSecuritySettings(allowed_hosts=[authority]),
        )
        path = f"/{uuid4().hex}/mcp"
        route = Route(
            path, StreamableHTTPASGIApp(manager), methods=["GET", "POST", "DELETE"]
        )
        server = _EpisodeServer(
            uvicorn.Config(
                Router([route]),
                lifespan="off",
                ws="none",
                log_config=None,
                access_log=False,
                timeout_graceful_shutdown=2,
            )
        )
        async with manager.run(), asyncio.TaskGroup() as group:
            serving = group.create_task(server.serve(sockets=[listener]))
            try:
                yield f"http://{authority}{path}"
            finally:
                server.should_exit = True
                await serving
