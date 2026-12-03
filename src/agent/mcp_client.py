from __future__ import annotations

import logging
import sys
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

logger = logging.getLogger(__name__)

_client: MultiServerMCPClient | None = None
_stack: AsyncExitStack | None = None
_persistent_tools: list[Any] | None = None
_stateless_tools: list[Any] | None = None


def _server_config() -> dict[str, dict[str, Any]]:
    return {
        "documents": {
            "command": sys.executable,
            "args": ["-m", "src.mcp_servers.document_server"],
            "transport": "stdio",
        },
        "web_search": {
            "command": sys.executable,
            "args": ["-m", "src.mcp_servers.web_search_server"],
            "transport": "stdio",
        },
    }


def get_client() -> MultiServerMCPClient:
    global _client
    if _client is None:
        _client = MultiServerMCPClient(_server_config())
    return _client


async def start() -> list[Any]:
    """Open one persistent session per MCP server and load their tools.

    Must be closed with `stop()` from the same task that called `start()`
    (the FastAPI lifespan does this).
    """
    global _stack, _persistent_tools
    if _persistent_tools is not None:
        return _persistent_tools

    stack = AsyncExitStack()
    try:
        client = get_client()
        tools: list[Any] = []
        for server_name in _server_config():
            session = await stack.enter_async_context(client.session(server_name))
            tools.extend(await load_mcp_tools(session, server_name=server_name))
    except BaseException:
        await stack.aclose()
        raise
    _stack, _persistent_tools = stack, tools
    logger.info("MCP sessions started: %s", sorted(t.name for t in tools))
    return tools


async def stop() -> None:
    global _stack, _persistent_tools
    if _stack is not None:
        try:
            await _stack.aclose()
        finally:
            _stack, _persistent_tools = None, None
            logger.info("MCP sessions closed")


@asynccontextmanager
async def mcp_session() -> AsyncIterator[list[Any]]:
    """`async with mcp_session():` for scripts and evals that run the graph directly."""
    owns_sessions = _persistent_tools is None  # don't close sessions the API owns
    tools = await start()
    try:
        yield tools
    finally:
        if owns_sessions:
            await stop()


async def get_tools(refresh: bool = False) -> list[Any]:
    """All MCP tools as LangChain tools (persistent if `start()` was called)."""
    global _stateless_tools
    if _persistent_tools is not None:
        return _persistent_tools
    if _stateless_tools is None or refresh:
        _stateless_tools = await get_client().get_tools()
    return _stateless_tools


async def get_tools_by_name() -> dict[str, Any]:
    return {t.name: t for t in await get_tools()}


async def call_tool(name: str, **kwargs: Any) -> Any:
    """Call a single MCP tool by name."""
    tools = await get_tools_by_name()
    if name not in tools:
        raise KeyError(f"MCP tool '{name}' not found. Available: {sorted(tools)}")
    return await tools[name].ainvoke(kwargs)