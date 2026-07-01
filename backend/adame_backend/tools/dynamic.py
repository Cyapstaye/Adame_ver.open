from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from .filesystem import require_string
from .registry import ToolContext, ToolRegistry


def register_dynamic_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="mcp_tool",
        description="Invoke a configured MCP server tool by server and tool name.",
        parameters={
            "type": "object",
            "properties": {
                "server": {"type": "string"},
                "tool": {"type": "string"},
                "arguments": {"type": "object"},
            },
            "required": ["server", "tool"],
        },
        handler=mcp_tool,
        mutating=True,
        category="dynamic",
    )
    registry.register(
        name="mcp_list_tools",
        description="List the tools exposed by a configured MCP server.",
        parameters={
            "type": "object",
            "properties": {"server": {"type": "string"}},
            "required": ["server"],
        },
        handler=mcp_list_tools,
        category="dynamic",
    )
    registry.register(
        name="plugins_list",
        description="List Adame plugin manifests discovered in app data.",
        parameters={"type": "object", "properties": {}},
        handler=plugins_list,
        category="dynamic",
    )
    registry.register(
        name="plugin_tool",
        description="Invoke an Adame plugin command declared by a local plugin manifest.",
        parameters={
            "type": "object",
            "properties": {
                "plugin": {"type": "string"},
                "command": {"type": "string"},
                "arguments": {"type": "object"},
            },
            "required": ["plugin", "command"],
        },
        handler=plugin_tool,
        mutating=True,
        category="dynamic",
    )


def _resolve_server(context: ToolContext, server_name: str) -> dict[str, Any]:
    store = require_store(context)
    servers = store.get_setting("mcp.servers", {})
    if not isinstance(servers, dict) or server_name not in servers:
        configured = sorted(servers.keys()) if isinstance(servers, dict) else []
        raise ValueError(f"MCP server is not configured: {server_name}. Configured: {configured}")
    server = servers[server_name]
    if not isinstance(server, dict) or not isinstance(server.get("command"), list):
        raise ValueError(f"MCP server config is invalid (needs a command argv list): {server_name}")
    return server


def mcp_tool(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    from ..mcp_client import MCPError, flatten_content, manager

    server_name = require_string(args, "server")
    tool_name = require_string(args, "tool")
    arguments = args.get("arguments") if isinstance(args.get("arguments"), dict) else {}
    try:
        server = _resolve_server(context, server_name)
        result = manager.call_tool(server_name, server, tool_name, arguments)
    except (ValueError, MCPError) as error:
        return {"error": str(error), "server": server_name, "tool": tool_name}
    return {
        "server": server_name,
        "tool": tool_name,
        "isError": bool(result.get("isError")),
        "content": flatten_content(result),
        "structuredContent": result.get("structuredContent"),
    }


def mcp_list_tools(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    from ..mcp_client import MCPError, manager

    server_name = require_string(args, "server")
    try:
        server = _resolve_server(context, server_name)
        tools = manager.list_tools(server_name, server)
    except (ValueError, MCPError) as error:
        return {"error": str(error), "server": server_name}
    return {
        "server": server_name,
        "tools": [{"name": tool.get("name"), "description": tool.get("description")} for tool in tools],
    }


def plugins_list(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    root = Path(context.data_dir or ".").resolve() / "plugins"
    plugins: list[dict[str, Any]] = []
    if root.is_dir():
        for manifest in root.rglob("plugin.json"):
            try:
                payload = json.loads(manifest.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            plugins.append({"path": str(manifest), "manifest": payload})
    return {"plugins": plugins}


def plugin_tool(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    plugin = require_string(args, "plugin")
    command = require_string(args, "command")
    root = Path(context.data_dir or ".").resolve() / "plugins" / plugin
    manifest = root / "plugin.json"
    if not manifest.is_file():
        return {"error": f"Plugin not found: {plugin}"}
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    commands = payload.get("commands")
    if not isinstance(commands, dict) or command not in commands:
        return {"error": f"Plugin command not found: {plugin}.{command}"}
    command_spec = commands[command]
    if not isinstance(command_spec, list):
        return {"error": f"Plugin command must be an argv list: {plugin}.{command}"}
    started = time.time()
    completed = subprocess.run(
        [str(part) for part in command_spec],
        cwd=str(root),
        text=True,
        input=json.dumps(args.get("arguments") if isinstance(args.get("arguments"), dict) else {}),
        capture_output=True,
        timeout=30,
    )
    return {
        "plugin": plugin,
        "command": command,
        "exitCode": completed.returncode,
        "stdout": completed.stdout[-40_000:],
        "stderr": completed.stderr[-10_000:],
        "durationMs": int((time.time() - started) * 1000),
    }


def require_store(context: ToolContext):
    if context.store is None:
        raise RuntimeError("Store is unavailable in tool context")
    return context.store
