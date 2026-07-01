from __future__ import annotations

import os
import re
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .filesystem import (
    MAX_SHELL_TIMEOUT_SECONDS,
    blocked_command_reason,
    clamp_int,
    display_path,
    optional_string,
    require_permission,
    require_string,
    resolve_workspace_path,
)
from .registry import ToolContext, ToolRegistry


DEFAULT_TERMINAL_TIMEOUT_SECONDS = 30
MAX_OUTPUT_CHARS = 80_000
MAX_STDERR_CHARS = 20_000
MAX_PROCESS_TAIL_CHARS = 80_000

ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
BASE_ENV_KEYS = {
    "CARGO_HOME",
    "GIT_CONFIG_GLOBAL",
    "GIT_SSH_COMMAND",
    "GOFLAGS",
    "GOPATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "NODE_PATH",
    "NPM_CONFIG_PREFIX",
    "PATH",
    "PIP_INDEX_URL",
    "PIP_TRUSTED_HOST",
    "PYTHONPATH",
    "SHELL",
    "TERM",
    "TMP",
    "TMPDIR",
    "UV_CACHE_DIR",
    "VIRTUAL_ENV",
}
ENV_PREFIX_ALLOWLIST = (
    "ADAME_",
    "CARGO_",
    "GIT_",
    "GO",
    "LC_",
    "NODE_",
    "NPM_",
    "PIP_",
    "PYTHON",
    "RUST",
    "TMP",
    "UV_",
)

LONG_LIVED_FOREGROUND_PATTERNS = (
    re.compile(r"\b(?:npm|pnpm|yarn|bun)\s+(?:run\s+)?(?:dev|start|serve|watch)\b", re.I),
    re.compile(r"\b(?:vite|webpack-dev-server|next\s+dev|astro\s+dev|nuxt\s+dev)\b", re.I),
    re.compile(r"\b(?:python3?|uvicorn|gunicorn|flask|django-admin)\b[^\n]*(?:http\.server|runserver|--reload)", re.I),
)
SHELL_LEVEL_BACKGROUND_RE = re.compile(r"\b(?:nohup|disown|setsid)\b", re.I)


@dataclass
class ManagedProcess:
    id: str
    session_id: str
    command: str
    workdir: Path
    process: subprocess.Popen[bytes]
    started_at: float
    stdout: list[str] = field(default_factory=list)
    stderr: list[str] = field(default_factory=list)
    completed_at: float | None = None
    timed_out: bool = False
    stopped: bool = False


PROCESS_REGISTRY: dict[str, ManagedProcess] = {}


def register_terminal_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="terminal",
        description=(
            "Run a shell command in the selected workspace. Foreground commands that exceed timeout "
            "remain alive and return a processId; use process to inspect or terminate them. "
            "Use background=true when the command is expected to keep running."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
                "workdir": {"type": "string", "description": "Workspace-relative working directory.", "default": "."},
                "timeout": {"type": "integer", "description": "Foreground timeout in seconds.", "default": DEFAULT_TERMINAL_TIMEOUT_SECONDS},
                "background": {"type": "boolean", "description": "Start command and return immediately.", "default": False},
                "env": {
                    "type": "object",
                    "description": "Optional environment overrides. Only allowlisted variable names are accepted.",
                    "additionalProperties": {"type": "string"},
                },
            },
            "required": ["command"],
        },
        handler=terminal,
        mutating=True,
        category="terminal",
        approval="ask",
        timeout_seconds=MAX_SHELL_TIMEOUT_SECONDS,
    )
    registry.register(
        name="process",
        description="Inspect, wait for, or terminate an Adame-owned terminal process from this session.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "status", "output", "wait", "stop", "terminate", "poll", "log", "kill", "write", "submit", "close"],
                },
                "processId": {"type": "string", "description": "Process id returned by terminal."},
                "session_id": {"type": "string", "description": "Compatibility alias for processId."},
                "data": {"type": "string", "description": "Text to send for write/submit actions."},
                "timeout": {"type": "integer", "description": "Wait timeout in seconds.", "default": 5},
                "tail": {"type": "integer", "description": "Maximum output characters to return.", "default": MAX_PROCESS_TAIL_CHARS},
                "offset": {"type": "integer", "description": "Line offset for log action.", "default": 0},
                "limit": {"type": "integer", "description": "Maximum lines for log action.", "default": 200},
            },
            "required": ["action"],
        },
        handler=process_tool,
        mutating=True,
        category="terminal",
        approval="ask",
    )


def terminal(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    command = require_string(args, "command")
    workdir_arg = optional_string(args.get("workdir")) or "."
    timeout = clamp_int(args.get("timeout", DEFAULT_TERMINAL_TIMEOUT_SECONDS), 1, MAX_SHELL_TIMEOUT_SECONDS)
    background = bool(args.get("background", False))
    workdir = resolve_workspace_path(workdir_arg, context)
    if not workdir.is_dir():
        return {"error": f"Terminal workdir is not a directory: {workdir_arg}", "path": str(workdir)}

    blocked_reason = blocked_command_reason(command)
    if blocked_reason:
        return {"blocked": True, "error": f"Command blocked: {blocked_reason}", "command": command}

    child_env, env_error = child_environment(args.get("env"))
    if env_error:
        return {"error": env_error, "command": command}

    if not background:
        guidance = foreground_background_guidance(command)
        if guidance:
            return {"error": guidance, "status": "error", "exitCode": -1, "command": command}

    approval = require_permission(
        context,
        tool_name="terminal",
        summary=f"Run terminal command in {display_path(workdir, context)}",
        detail=command,
        arguments={"command": command, "workdir": display_path(workdir, context), "timeout": timeout, "background": background},
    )
    if approval is not None:
        return approval

    if background:
        return start_background_process(command, workdir, child_env, context)
    return run_foreground(command, workdir, child_env, timeout, context)


def run_foreground(command: str, workdir: Path, env: dict[str, str], timeout: int, context: ToolContext) -> dict[str, Any]:
    managed = spawn_managed_process(command, workdir, env, context, stdin_pipe=False)
    deadline = time.monotonic() + timeout
    try:
        while True:
            drain_output(managed)
            if managed.process.poll() is not None:
                managed.completed_at = managed.completed_at or time.time()
                drain_output(managed)
                stdout, stderr = process_output(managed)
                close_process_streams(managed)
                return {
                    "command": command,
                    "workdir": display_path(workdir, context),
                    "exitCode": managed.process.returncode,
                    "stdout": stdout[-MAX_OUTPUT_CHARS:],
                    "stderr": stderr[-MAX_STDERR_CHARS:],
                    "truncated": len(stdout) > MAX_OUTPUT_CHARS or len(stderr) > MAX_STDERR_CHARS,
                }
            if context.interrupt_check is not None and context.interrupt_check():
                stop_process(managed)
                drain_output(managed)
                managed.completed_at = managed.completed_at or time.time()
                stdout, stderr = process_output(managed)
                close_process_streams(managed)
                return {
                    "command": command,
                    "workdir": display_path(workdir, context),
                    "status": "interrupted",
                    "interrupted": True,
                    "stdout": stdout[-MAX_OUTPUT_CHARS:],
                    "stderr": stderr[-MAX_STDERR_CHARS:],
                    "message": "Command interrupted by user.",
                }
            if time.monotonic() >= deadline:
                managed.timed_out = True
                PROCESS_REGISTRY[managed.id] = managed
                drain_output(managed)
                stdout, stderr = process_output(managed)
                return {
                    **process_summary(managed, context),
                    "processId": managed.id,
                    "pid": managed.process.pid,
                    "timedOut": True,
                    "stdout": stdout[-MAX_OUTPUT_CHARS:],
                    "stderr": stderr[-MAX_STDERR_CHARS:],
                    "truncated": len(stdout) > MAX_OUTPUT_CHARS or len(stderr) > MAX_STDERR_CHARS,
                    "message": f"Command exceeded {timeout}s and is still running. Use process with this processId to inspect or terminate it.",
                }
            time.sleep(0.03)
    except Exception:
        stop_process(managed)
        raise


def start_background_process(command: str, workdir: Path, env: dict[str, str], context: ToolContext) -> dict[str, Any]:
    managed = spawn_managed_process(command, workdir, env, context, stdin_pipe=True)
    PROCESS_REGISTRY[managed.id] = managed
    return {
        "processId": managed.id,
        "session_id": managed.id,
        "command": command,
        "workdir": display_path(workdir, context),
        "status": "running",
        "pid": managed.process.pid,
    }


def spawn_managed_process(command: str, workdir: Path, env: dict[str, str], context: ToolContext, *, stdin_pipe: bool) -> ManagedProcess:
    process_id = uuid.uuid4().hex
    process = subprocess.Popen(
        command,
        shell=True,
        cwd=str(workdir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.PIPE if stdin_pipe else subprocess.DEVNULL,
        env=env,
        executable=os.environ.get("SHELL") or "/bin/zsh",
        start_new_session=True,
    )
    managed = ManagedProcess(
        id=process_id,
        session_id=context.session_id,
        command=command,
        workdir=workdir,
        process=process,
        started_at=time.time(),
    )
    set_nonblocking(process.stdout)
    set_nonblocking(process.stderr)
    return managed


def process_tool(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    action = process_action_alias(require_string(args, "action"))
    if action == "list":
        return {"processes": [process_summary(item, context) for item in PROCESS_REGISTRY.values() if item.session_id == context.session_id]}

    process_id = optional_string(args.get("processId")) or optional_string(args.get("session_id")) or ""
    if not process_id:
        return {"error": f"processId is required for {action}"}
    managed = PROCESS_REGISTRY.get(process_id)
    if managed is None or managed.session_id != context.session_id:
        return {"error": f"Unknown processId: {process_id}"}

    drain_output(managed)
    tail = clamp_int(args.get("tail", MAX_PROCESS_TAIL_CHARS), 1, MAX_PROCESS_TAIL_CHARS)
    if action == "status":
        return process_summary(managed, context)
    if action == "output":
        stdout, stderr = process_output(managed)
        return {**process_summary(managed, context), "stdout": stdout[-tail:], "stderr": stderr[-tail:], "output": (stdout + stderr)[-tail:]}
    if action == "log":
        stdout, stderr = process_output(managed)
        output = stdout + stderr
        lines = output.splitlines()
        limit = clamp_int(args.get("limit", 200), 1, 2_000)
        offset = clamp_int(args.get("offset", max(0, len(lines) - limit)), 0, max(0, len(lines)))
        selected = lines[offset : offset + limit]
        return {
            **process_summary(managed, context),
            "offset": offset,
            "limit": limit,
            "linesTotal": len(lines),
            "output": "\n".join(selected),
        }
    if action == "wait":
        timeout = clamp_int(args.get("timeout", 5), 0, MAX_SHELL_TIMEOUT_SECONDS)
        deadline = time.monotonic() + timeout
        while managed.process.poll() is None and time.monotonic() < deadline:
            if context.interrupt_check is not None and context.interrupt_check():
                break
            drain_output(managed)
            time.sleep(0.03)
        drain_output(managed)
        stdout, stderr = process_output(managed)
        if managed.process.poll() is None:
            return {**process_summary(managed, context), "timedOut": True, "stdout": stdout[-tail:], "stderr": stderr[-tail:], "output": (stdout + stderr)[-tail:]}
        managed.completed_at = managed.completed_at or time.time()
        close_process_streams(managed)
        return {**process_summary(managed, context), "stdout": stdout[-tail:], "stderr": stderr[-tail:], "output": (stdout + stderr)[-tail:]}
    if action in {"write", "submit", "close"}:
        detail = "Close process stdin" if action == "close" else str(args.get("data", ""))
        approval = require_permission(
            context,
            tool_name="process",
            summary=f"Send stdin to process {process_id}" if action != "close" else f"Close stdin for process {process_id}",
            detail=detail,
            arguments={"processId": process_id, "action": action},
        )
        if approval is not None:
            return approval
        if action == "close":
            error = close_process_stdin(managed)
            if error:
                return {**process_summary(managed, context), "error": error}
            return {**process_summary(managed, context), "closed": True}
        data = str(args.get("data", ""))
        if action == "submit":
            data += "\n"
        error = write_process_stdin(managed, data)
        if error:
            return {**process_summary(managed, context), "error": error}
        return {**process_summary(managed, context), "bytesWritten": len(data.encode("utf-8"))}
    if action in {"stop", "terminate"}:
        approval = require_permission(
            context,
            tool_name="process",
            summary=f"Terminate process {process_id}",
            detail=managed.command,
            arguments={"processId": process_id, "command": managed.command},
        )
        if approval is not None:
            return approval
        stop_process(managed)
        drain_output(managed)
        managed.completed_at = managed.completed_at or time.time()
        stdout, stderr = process_output(managed)
        close_process_streams(managed)
        return {**process_summary(managed, context), "stopped": managed.stopped, "stdout": stdout[-tail:], "stderr": stderr[-tail:], "output": (stdout + stderr)[-tail:]}
    return {"error": f"Unsupported process action: {action}"}


def process_action_alias(action: str) -> str:
    if action == "poll":
        return "output"
    if action == "kill":
        return "terminate"
    return action


def process_summary(managed: ManagedProcess, context: ToolContext) -> dict[str, Any]:
    return_code = managed.process.poll()
    if return_code is not None:
        managed.completed_at = managed.completed_at or time.time()
    return {
        "processId": managed.id,
        "session_id": managed.id,
        "pid": managed.process.pid,
        "command": managed.command,
        "workdir": display_path(managed.workdir, context),
        "status": "running" if return_code is None else ("stopped" if managed.stopped else "completed"),
        "exitCode": return_code,
        "timedOut": managed.timed_out,
        "stopped": managed.stopped,
        "startedAt": managed.started_at,
        "completedAt": managed.completed_at,
    }


def drain_output(managed: ManagedProcess) -> None:
    drain_stream(managed.process.stdout, managed.stdout)
    drain_stream(managed.process.stderr, managed.stderr)


def drain_stream(stream: Any, target: list[str]) -> None:
    if stream is None:
        return
    while True:
        try:
            chunk = os.read(stream.fileno(), 8192)
        except BlockingIOError:
            return
        except (OSError, ValueError):
            return
        if not chunk:
            return
        target.append(chunk.decode("utf-8", errors="replace"))
        compact_chunks(target)


def compact_chunks(chunks: list[str]) -> None:
    if sum(len(part) for part in chunks) > MAX_PROCESS_TAIL_CHARS * 2:
        chunks[:] = ["".join(chunks)[-MAX_PROCESS_TAIL_CHARS:]]


def process_output(managed: ManagedProcess) -> tuple[str, str]:
    return "".join(managed.stdout), "".join(managed.stderr)


def set_nonblocking(stream: Any) -> None:
    if stream is None:
        return
    try:
        os.set_blocking(stream.fileno(), False)
    except OSError:
        return


def close_process_streams(managed: ManagedProcess) -> None:
    for stream in (managed.process.stdout, managed.process.stderr, managed.process.stdin):
        if stream is None or stream.closed:
            continue
        try:
            stream.close()
        except OSError:
            pass


def write_process_stdin(managed: ManagedProcess, data: str) -> str | None:
    if managed.process.poll() is not None:
        return "Process is no longer running"
    if managed.process.stdin is None or managed.process.stdin.closed:
        return "Process stdin is closed or unavailable"
    try:
        managed.process.stdin.write(data.encode("utf-8"))
        managed.process.stdin.flush()
    except (BrokenPipeError, OSError, ValueError) as error:
        return f"Failed to write process stdin: {error}"
    return None


def close_process_stdin(managed: ManagedProcess) -> str | None:
    if managed.process.stdin is None or managed.process.stdin.closed:
        return "Process stdin is already closed or unavailable"
    try:
        managed.process.stdin.close()
    except OSError as error:
        return f"Failed to close process stdin: {error}"
    return None


def stop_process(managed: ManagedProcess) -> None:
    if managed.process.poll() is not None:
        return
    try:
        os.killpg(managed.process.pid, signal.SIGTERM)
    except ProcessLookupError:
        managed.stopped = True
        return
    except OSError:
        managed.process.terminate()
    try:
        managed.process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(managed.process.pid, signal.SIGKILL)
        except OSError:
            managed.process.kill()
    managed.stopped = True


def child_environment(raw_env: Any) -> tuple[dict[str, str], str | None]:
    env: dict[str, str] = {}
    for name in BASE_ENV_KEYS:
        if name in os.environ:
            env[name] = os.environ[name]
    for name, value in os.environ.items():
        if name.startswith("LC_"):
            env.setdefault(name, value)
    env.setdefault("PATH", "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin")

    if raw_env is None:
        return env, None
    if not isinstance(raw_env, dict):
        return env, "env must be an object with string values"
    for name, value in raw_env.items():
        if not isinstance(name, str) or not ENV_NAME_RE.match(name):
            return env, f"env contains an invalid variable name: {name!r}"
        if not is_allowed_env_name(name):
            return env, f"env variable is not allowlisted: {name}"
        if not isinstance(value, str):
            return env, f"env variable {name} must be a string"
        env[name] = value
    return env, None


def is_allowed_env_name(name: str) -> bool:
    if name in BASE_ENV_KEYS:
        return True
    return any(name.startswith(prefix) for prefix in ENV_PREFIX_ALLOWLIST)


def foreground_background_guidance(command: str) -> str | None:
    if looks_like_help_or_version_command(command):
        return None
    unquoted = strip_quoted_content(command)
    if SHELL_LEVEL_BACKGROUND_RE.search(unquoted):
        return (
            "Foreground command uses shell-level background wrappers (nohup/disown/setsid). "
            "Use terminal(background=true) so Adame can track the process, then run readiness checks separately."
        )
    if has_shell_background_amp(unquoted):
        return (
            "Foreground command uses '&' backgrounding. Use terminal(background=true) for long-lived processes, "
            "then run health checks and tests in follow-up terminal calls."
        )
    for pattern in LONG_LIVED_FOREGROUND_PATTERNS:
        if pattern.search(unquoted):
            return (
                "This foreground command appears to start a long-lived server/watch process. "
                "Run it with background=true, verify readiness, then execute tests in a separate command."
            )
    return None


def looks_like_help_or_version_command(command: str) -> bool:
    normalized = " ".join(command.lower().split())
    return (
        " --help" in normalized
        or normalized.endswith(" -h")
        or " --version" in normalized
        or normalized.endswith(" -v")
    )


def strip_quoted_content(command: str) -> str:
    out: list[str] = []
    quote: str | None = None
    escape = False
    for char in command:
        if escape:
            escape = False
            out.append(" " if quote else char)
            continue
        if char == "\\":
            escape = True
            out.append(" " if quote else char)
            continue
        if quote:
            if char == quote:
                quote = None
            out.append(" ")
            continue
        if char in {"'", '"'}:
            quote = char
            out.append(" ")
            continue
        out.append(char)
    return "".join(out)


def has_shell_background_amp(command: str) -> bool:
    for index, char in enumerate(command):
        if char != "&":
            continue
        previous_char = command[index - 1] if index > 0 else ""
        next_char = command[index + 1] if index + 1 < len(command) else ""
        if previous_char in {"&", ">"} or next_char == "&":
            continue
        return True
    return False
