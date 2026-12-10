"""Category/access-scoped MCP resolution, multi-transport client, and dynamic tool discovery."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from orchestrator.schemas import McpServerConfig, McpServersConfig, load_mcp_servers_config
from orchestrator.telemetry import TelemetryManager


def resolve_role_mcp_servers(
    config: McpServersConfig,
    *,
    categories: list[str],
    max_access: str = "read_only",
    explicit_servers: list[str] | None = None,
) -> dict[str, McpServerConfig]:
    """Resolve independent MCP servers permitted for a role by category and access level."""
    resolved: dict[str, McpServerConfig] = {}
    cat_set = set(categories)
    explicit_set = set(explicit_servers or [])

    for name, raw_srv in config.mcpServers.items():
        if not raw_srv.enabled:
            continue
        if raw_srv.category not in cat_set and name not in explicit_set:
            continue

        srv = raw_srv.model_copy(deep=True)
        if max_access == "read_only" and srv.access == "read_write":
            if srv.read_only_args:
                for arg in srv.read_only_args:
                    if arg not in srv.args:
                        srv.args.append(arg)
                srv.access = "read_only"
            elif srv.read_only_tools:
                srv.allowed_tools = list(srv.read_only_tools)
                srv.access = "read_only"
            else:
                # Fail-safe: never expose an unconstrained read_write server to a read-only role
                continue

        resolved[name] = srv

    return resolved


def write_scoped_mcp_json(servers: dict[str, McpServerConfig], dest: Path) -> Path:
    """Serialize role-scoped MCP servers in standard `mcpServers` JSON format."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mcpServers": {k: v.to_harness_dict() for k, v in servers.items()}}
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return dest


class McpToolClient:
    """Synchronous wrapper around stdio/HTTP/SSE MCP client sessions with OTel instrumentation."""

    def __init__(
        self,
        mcp_config_path: Path | None = None,
        servers: dict[str, McpServerConfig] | None = None,
        telemetry: TelemetryManager | None = None,
        cwd: Path | None = None,
    ) -> None:
        if servers is not None:
            self.servers = servers
        elif mcp_config_path is not None:
            self.servers = load_mcp_servers_config(mcp_config_path).mcpServers
        else:
            self.servers = {}
        self.telemetry = telemetry
        self.cwd = cwd

    @asynccontextmanager
    async def _open_session(self, srv: McpServerConfig) -> AsyncIterator[ClientSession]:
        if srv.transport == "stdio":
            if not srv.command:
                raise ValueError("Stdio MCP server requires 'command'")
            effective_cwd = self.cwd
            if srv.cwd:
                p = Path(srv.cwd)
                effective_cwd = p if p.is_absolute() or self.cwd is None else (self.cwd / p)
            params = StdioServerParameters(
                command=srv.command,
                args=srv.args,
                env=srv.env or None,
                cwd=str(effective_cwd) if effective_cwd else None,
            )
            async with stdio_client(params) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    yield session
            return

        if srv.transport == "sse":
            if not srv.url:
                raise ValueError("SSE MCP server requires 'url'")
            async with sse_client(srv.url, headers=srv.headers or None) as (
                read_stream,
                write_stream,
            ):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    yield session
            return

        if srv.transport == "streamable_http":
            if not srv.url:
                raise ValueError("Streamable HTTP MCP server requires 'url'")
            if srv.headers:
                async with create_mcp_http_client(headers=srv.headers) as http_client:
                    async with streamable_http_client(srv.url, http_client=http_client) as streams:
                        async with ClientSession(streams[0], streams[1]) as session:
                            await session.initialize()
                            yield session
            else:
                async with streamable_http_client(srv.url) as streams:
                    async with ClientSession(streams[0], streams[1]) as session:
                        await session.initialize()
                        yield session
            return

        raise ValueError(f"Unsupported MCP transport: {srv.transport}")

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        node_id: str = "planning",
    ) -> Any:
        """Invoke a permitted MCP tool and return parsed text/JSON payload."""
        if server_name not in self.servers:
            raise KeyError(f"MCP server '{server_name}' is not configured or not permitted")

        srv = self.servers[server_name]
        if srv.allowed_tools and tool_name not in srv.allowed_tools:
            raise PermissionError(
                f"Tool '{tool_name}' is not in allowed_tools for '{server_name}' "
                f"({srv.allowed_tools})"
            )
        args = arguments or {}

        async def _invoke() -> Any:
            async with self._open_session(srv) as session:
                result = await session.call_tool(tool_name, args)
                if getattr(result, "isError", False):
                    text = _extract_text(result)
                    raise RuntimeError(f"MCP tool {server_name}.{tool_name} failed: {text}")
                structured = getattr(result, "structuredContent", None)
                if structured is not None:
                    return structured
                text = _extract_text(result)
                try:
                    return json.loads(text)
                except (TypeError, json.JSONDecodeError):
                    return text

        if self.telemetry is not None:
            with self.telemetry.span_execute_tool(
                server_name=server_name,
                tool_name=tool_name,
                node_id=node_id,
            ):
                return asyncio.run(_invoke())
        return asyncio.run(_invoke())

    def list_tools(self, server_name: str) -> list[str]:
        """List permitted tool names exposed by a configured MCP server."""
        discovered = self.discover_tools([server_name])
        return [t["name"] for t in discovered[server_name]]

    def discover_tools(
        self, server_names: list[str] | None = None
    ) -> dict[str, list[dict[str, str]]]:
        """Dynamically discover permitted tools (name + description) across MCP servers."""
        targets = server_names if server_names is not None else sorted(self.servers.keys())
        for name in targets:
            if name not in self.servers:
                raise KeyError(f"MCP server '{name}' is not configured or not permitted")

        async def _discover_one(name: str) -> list[dict[str, str]]:
            srv = self.servers[name]
            allowed = set(srv.allowed_tools)
            async with self._open_session(srv) as session:
                res = await session.list_tools()
                items: list[dict[str, str]] = []
                for t in res.tools:
                    if allowed and t.name not in allowed:
                        continue
                    items.append({"name": t.name, "description": (t.description or "").strip()})
                return items

        async def _discover_all() -> dict[str, list[dict[str, str]]]:
            out: dict[str, list[dict[str, str]]] = {}
            for name in targets:
                out[name] = await _discover_one(name)
            return out

        return asyncio.run(_discover_all())


def _extract_text(result: Any) -> str:
    parts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
    return "\n".join(parts)
