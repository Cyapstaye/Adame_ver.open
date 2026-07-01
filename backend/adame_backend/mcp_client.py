"""Minimal but real MCP (Model Context Protocol) stdio client.

Replaces Adame's stub. Each server runs as a subprocess speaking newline-delimited
JSON-RPC. One client per server, RPCs serialized per server (a lock), with the
standard initialize -> notifications/initialized -> tools/list / tools/call flow.

This is the local-stdio transport (the common case); HTTP/SSE transports and OAuth
can layer on later behind the same MCPManager interface.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from typing import Any

PROTOCOL_VERSION = "2024-11-05"
DEFAULT_TIMEOUT = 30.0


class MCPError(RuntimeError):
    pass


class MCPClient:
    def __init__(
        self,
        command: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        if not command or not isinstance(command, list):
            raise MCPError("MCP server command must be a non-empty argv list")
        self.timeout = timeout
        self._id = 0
        self._lock = threading.Lock()
        child_env = dict(os.environ)
        if env:
            child_env.update({str(k): str(v) for k, v in env.items()})
        try:
            self._proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=child_env,
                cwd=cwd,
                bufsize=1,
            )
        except (OSError, ValueError) as error:
            raise MCPError(f"Failed to start MCP server: {error}") from error
        self._initialize()

    def alive(self) -> bool:
        return self._proc.poll() is None

    def _write(self, message: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(message) + "\n")
        self._proc.stdin.flush()

    def _read_response(self, request_id: int) -> Any:
        assert self._proc.stdout is not None
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            line = self._proc.stdout.readline()
            if not line:
                raise MCPError("MCP server closed the connection")
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if message.get("id") != request_id:
                continue  # skip notifications / unrelated ids
            if message.get("error"):
                raise MCPError(str(message["error"].get("message") or "MCP error"))
            return message.get("result")
        raise MCPError("Timed out waiting for MCP server response")

    def _request(self, method: str, params: dict[str, Any] | None = None) -> Any:
        with self._lock:
            self._id += 1
            request_id = self._id
            self._write({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params or {}})
            return self._read_response(request_id)

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        with self._lock:
            self._write({"jsonrpc": "2.0", "method": method, "params": params or {}})

    def _initialize(self) -> None:
        self._request(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "adame", "version": "0.1"},
            },
        )
        self._notify("notifications/initialized")

    def list_tools(self) -> list[dict[str, Any]]:
        result = self._request("tools/list", {})
        tools = result.get("tools") if isinstance(result, dict) else None
        return tools if isinstance(tools, list) else []

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self._request("tools/call", {"name": name, "arguments": arguments or {}})
        return result if isinstance(result, dict) else {"content": [], "raw": result}

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                self._proc.kill()
        for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except Exception:  # noqa: BLE001
                pass


def flatten_content(result: dict[str, Any]) -> str:
    """Collapse an MCP tools/call result's content blocks into text."""
    parts: list[str] = []
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
        elif isinstance(block, dict):
            parts.append(json.dumps(block, ensure_ascii=False))
    return "\n".join(parts)


class MCPManager:
    """Lazily starts and reuses one client per configured server."""

    def __init__(self) -> None:
        self._clients: dict[str, MCPClient] = {}
        self._lock = threading.Lock()

    def _client(self, name: str, config: dict[str, Any]) -> MCPClient:
        with self._lock:
            existing = self._clients.get(name)
            if existing is not None and existing.alive():
                return existing
            command = config.get("command")
            client = MCPClient(
                command if isinstance(command, list) else [],
                env=config.get("env") if isinstance(config.get("env"), dict) else None,
                cwd=config.get("cwd") if isinstance(config.get("cwd"), str) else None,
            )
            self._clients[name] = client
            return client

    def list_tools(self, name: str, config: dict[str, Any]) -> list[dict[str, Any]]:
        return self._client(name, config).list_tools()

    def call_tool(self, name: str, config: dict[str, Any], tool: str, arguments: dict[str, Any] | None) -> dict[str, Any]:
        return self._client(name, config).call_tool(tool, arguments)

    def shutdown(self) -> None:
        with self._lock:
            for client in self._clients.values():
                client.close()
            self._clients.clear()


# Process-wide manager reused across tool calls.
manager = MCPManager()
