from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Any, Iterable, NamedTuple

from . import file_state
from .registry import ToolContext, ToolRegistry


TEXT_READ_MAX_CHARS = 100_000
READ_STREAM_THRESHOLD_BYTES = 10 * 1024 * 1024
DEFAULT_READ_LIMIT = 500
MAX_READ_LIMIT = 2_000
DEFAULT_LIST_LIMIT = 200
MAX_LIST_LIMIT = 500
DEFAULT_SEARCH_LIMIT = 50
MAX_SEARCH_LIMIT = 500
DEFAULT_SHELL_TIMEOUT_SECONDS = 30
MAX_SHELL_TIMEOUT_SECONDS = 120

SENSITIVE_WRITE_PREFIXES = (
    "/etc",
    "/private/etc",
    "/System",
    "/bin",
    "/sbin",
    "/usr/bin",
    "/usr/sbin",
    "/private/var/db",
    "/private/var/root",
)

BLOCKED_COMMAND_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\brm\s+(-[^\s]*\s+)*(/|/\*|~|\$HOME)(\s|$)", re.I), "recursive deletion of root or home"),
    (re.compile(r"\brm\b(?=[^\n]*(?:-[^\s]*r|--recursive))(?=[^\n]*(?:-[^\s]*f|--force))[^\n]*(?:^|\s)(\.|\*|\./\*)(?:\s|$|[;&|])", re.I), "recursive deletion of the current workspace"),
    (re.compile(r"\bfind\s+(/|~|\$HOME|\.)\b[^\n]*\s-delete\b", re.I), "bulk find-delete command"),
    (re.compile(r"\bmkfs(\.[a-z0-9]+)?\b", re.I), "filesystem formatting"),
    (re.compile(r"\bdd\b[^\n]*\bof=/dev/(sd|nvme|hd|mmcblk|vd|xvd)", re.I), "raw block device overwrite"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", re.I), "fork bomb"),
    (re.compile(r"\b(shutdown|reboot|halt|poweroff)\b", re.I), "system shutdown"),
    (re.compile(r"\bsudo\b", re.I), "sudo command"),
    (re.compile(r"\b(chmod|chown)\s+-R\b[^\n]*(/|~|\$HOME)(\s|$)", re.I), "recursive permission/owner change on system or home path"),
    (re.compile(r">\s*(/etc/|/private/etc/|/var/|/private/var/)", re.I), "write to system path"),
)

BINARY_EXTENSIONS = {
    ".7z",
    ".a",
    ".app",
    ".bin",
    ".bmp",
    ".class",
    ".dmg",
    ".doc",
    ".docx",
    ".exe",
    ".gif",
    ".gz",
    ".ico",
    ".jar",
    ".jpeg",
    ".jpg",
    ".mov",
    ".mp3",
    ".mp4",
    ".o",
    ".pdf",
    ".png",
    ".pyc",
    ".so",
    ".tar",
    ".tiff",
    ".webp",
    ".zip",
}


def create_workspace_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(
        name="read_file",
        description=(
            "Read a UTF-8 text file with line numbers and pagination. "
            "Use this before answering questions about workspace files or uploaded attachments."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative path or authorized absolute path."},
                "offset": {"type": "integer", "description": "1-indexed starting line.", "default": 1, "minimum": 1},
                "limit": {"type": "integer", "description": "Maximum lines to return.", "default": DEFAULT_READ_LIMIT, "maximum": MAX_READ_LIMIT},
            },
            "required": ["path"],
        },
        handler=read_file,
        category="file",
    )
    registry.register(
        name="list_files",
        description="List files and directories directly under a workspace or uploaded-attachment directory.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory to list. Defaults to workspace root.", "default": "."},
                "limit": {"type": "integer", "description": "Maximum entries to return.", "default": DEFAULT_LIST_LIMIT, "maximum": MAX_LIST_LIMIT},
            },
        },
        handler=list_files,
        category="file",
    )
    registry.register(
        name="search_files",
        description="Regex-search text files in the authorized workspace or uploaded attachments.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression to search for."},
                "path": {"type": "string", "description": "Directory or file to search. Defaults to workspace root.", "default": "."},
                "file_glob": {"type": "string", "description": "Optional filename glob, such as *.py."},
                "limit": {"type": "integer", "description": "Maximum matches to return.", "default": DEFAULT_SEARCH_LIMIT, "maximum": MAX_SEARCH_LIMIT},
                "offset": {"type": "integer", "description": "Number of matches to skip.", "default": 0, "minimum": 0},
            },
            "required": ["pattern"],
        },
        handler=search_files,
        category="file",
    )
    registry.register(
        name="write_file",
        description="Write UTF-8 text to a workspace file, replacing the whole file. Creates parent directories.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative path to write."},
                "content": {"type": "string", "description": "Complete file contents."},
            },
            "required": ["path", "content"],
        },
        handler=write_file,
        mutating=True,
        category="file",
        approval="ask",
    )
    registry.register(
        name="run_shell",
        description="Compatibility alias for terminal foreground command execution in the selected workspace.",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
                "workdir": {"type": "string", "description": "Workspace-relative working directory.", "default": "."},
                "timeout": {"type": "integer", "description": "Timeout in seconds.", "default": DEFAULT_SHELL_TIMEOUT_SECONDS, "maximum": MAX_SHELL_TIMEOUT_SECONDS},
            },
            "required": ["command"],
        },
        handler=run_shell,
        mutating=True,
        category="terminal",
        approval="ask",
    )
    from .browser import register_browser_tools
    from .dynamic import register_dynamic_tools
    from .integrations import register_integration_tools
    from .media import register_media_tools
    from .patching import register_patch_tool
    from .productivity import register_productivity_tools
    from .terminal import register_terminal_tools
    from .web import register_web_tools

    register_patch_tool(registry)
    register_terminal_tools(registry)
    register_web_tools(registry)
    register_browser_tools(registry)
    register_media_tools(registry)
    register_productivity_tools(registry)
    register_integration_tools(registry)
    register_dynamic_tools(registry)
    return registry


def read_file(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    raw_path = require_string(args, "path")
    offset = clamp_int(args.get("offset", 1), 1, 1_000_000)
    limit = clamp_int(args.get("limit", DEFAULT_READ_LIMIT), 1, MAX_READ_LIMIT)
    path = resolve_read_path(raw_path, context)

    if path.suffix.lower() in BINARY_EXTENSIONS:
        return {"error": f"Cannot read binary file: {raw_path}", "path": str(path)}
    if not path.is_file():
        return {"error": f"Not a file: {raw_path}", "path": str(path)}

    window = read_text_window(path, offset=offset, limit=limit)
    numbered, returned_lines, truncated_by_char_cap = number_lines_with_char_cap(
        window.lines,
        start_line=window.start_line,
        max_chars=TEXT_READ_MAX_CHARS,
    )
    end = window.start_line + returned_lines - 1
    partial = offset > 1 or end < window.total_lines or truncated_by_char_cap
    record_file_read(path, context, partial=partial)
    return {
        "path": display_path(path, context),
        "absolutePath": str(path),
        "offset": offset,
        "limit": limit,
        "totalLines": window.total_lines,
        "truncated": partial,
        "truncatedByCharCap": truncated_by_char_cap,
        "content": numbered,
    }


class TextWindow(NamedTuple):
    lines: list[str]
    start_line: int
    total_lines: int


def read_text_window(path: Path, *, offset: int, limit: int) -> TextWindow:
    """Read a requested 1-indexed line window without forcing large files into memory.

    Small files stay on the simple in-memory path. Large files are streamed so
    offset/limit affects what we retain, instead of reading the whole file before
    slicing it. The stream still walks to EOF to report an exact totalLines value.
    """
    size = path.stat().st_size
    if size <= READ_STREAM_THRESHOLD_BYTES:
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start = min(max(offset - 1, 0), len(lines))
        end = min(start + limit, len(lines))
        return TextWindow(lines=lines[start:end], start_line=start + 1, total_lines=len(lines))

    start_index = max(offset - 1, 0)
    end_index = start_index + limit
    selected: list[str] = []
    total = 0
    with path.open("r", encoding="utf-8", errors="replace", newline=None) as handle:
        for raw_line in handle:
            if start_index <= total < end_index:
                selected.append(raw_line.rstrip("\n"))
            total += 1
    return TextWindow(lines=selected, start_line=min(offset, total + 1), total_lines=total)


def number_lines_with_char_cap(lines: list[str], *, start_line: int, max_chars: int) -> tuple[str, int, bool]:
    """Format line-numbered content while keeping the tool result bounded."""
    parts: list[str] = []
    used = 0
    truncated = False
    for index, line in enumerate(lines):
        entry = f"{start_line + index}|{line}"
        separator = 1 if parts else 0
        projected = used + separator + len(entry)
        if projected > max_chars:
            truncated = True
            remaining = max_chars - used - separator
            if remaining > 1:
                parts.append(entry[: remaining - 1] + "…")
            elif not parts and max_chars > 1:
                parts.append(entry[: max_chars - 1] + "…")
            break
        parts.append(entry)
        used = projected
    return "\n".join(parts), len(parts), truncated


def list_files(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    raw_path = optional_string(args.get("path")) or "."
    limit = clamp_int(args.get("limit", DEFAULT_LIST_LIMIT), 1, MAX_LIST_LIMIT)
    path = resolve_read_path(raw_path, context)
    if not path.is_dir():
        return {"error": f"Not a directory: {raw_path}", "path": str(path)}

    entries: list[dict[str, Any]] = []
    for child in sorted(path.iterdir(), key=lambda item: (not item.is_dir(), item.name.lower())):
        if len(entries) >= limit:
            break
        try:
            stat = child.stat()
        except OSError:
            continue
        entries.append(
            {
                "name": child.name,
                "path": display_path(child, context),
                "type": "directory" if child.is_dir() else "file",
                "size": stat.st_size,
                "modifiedAt": stat.st_mtime,
            }
        )
    return {
        "path": display_path(path, context),
        "absolutePath": str(path),
        "entries": entries,
        "truncated": len(entries) >= limit,
    }


def search_files(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    pattern = require_string(args, "pattern")
    raw_path = optional_string(args.get("path")) or "."
    file_glob = optional_string(args.get("file_glob"))
    limit = clamp_int(args.get("limit", DEFAULT_SEARCH_LIMIT), 1, MAX_SEARCH_LIMIT)
    offset = clamp_int(args.get("offset", 0), 0, 1_000_000)

    try:
        compiled = re.compile(pattern)
    except re.error as error:
        return {"error": f"Invalid regex pattern: {error}"}

    root = resolve_read_path(raw_path, context)
    paths = [root] if root.is_file() else iter_search_paths(root, file_glob)
    matches: list[dict[str, Any]] = []
    skipped = 0
    total = 0
    for file_path in paths:
        if file_path.suffix.lower() in BINARY_EXTENSIONS or not file_path.is_file():
            continue
        try:
            lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        for line_number, line in enumerate(lines, start=1):
            if not compiled.search(line):
                continue
            total += 1
            if skipped < offset:
                skipped += 1
                continue
            if len(matches) >= limit:
                return {"matches": matches, "totalCount": total, "truncated": True}
            matches.append(
                {
                    "path": display_path(file_path, context),
                    "line": line_number,
                    "content": line,
                }
            )
            record_file_search_match(file_path, context)
    return {"matches": matches, "totalCount": total, "truncated": False}


def write_file(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    raw_path = require_string(args, "path")
    content = require_string(args, "content")
    path = resolve_workspace_path(raw_path, context)
    blocked_reason = blocked_sensitive_write_reason(path)
    if blocked_reason:
        return {"error": blocked_reason, "path": str(path)}
    stale_warning = stale_write_warning(path, context)
    if stale_warning:
        return {"error": stale_warning, "path": str(path), "hint": "Call read_file on the target path, then retry the write with current contents."}
    approval = require_permission(
        context,
        tool_name="write_file",
        summary=f"Write {display_path(path, context)}",
        detail=f"Replace file contents with {len(content)} characters.",
        arguments={"path": display_path(path, context), "bytes": len(content.encode("utf-8"))},
    )
    if approval is not None:
        return approval

    with file_state.registry.lock_path(str(path)):
        path.parent.mkdir(parents=True, exist_ok=True)
        capture_edit_baseline(path, context)
        path.write_text(content, encoding="utf-8")
        record_file_write(path, context, "write_file")
    return {
        "path": display_path(path, context),
        "absolutePath": str(path),
        "bytesWritten": len(content.encode("utf-8")),
    }


def run_shell(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    from .terminal import terminal

    forwarded = dict(args)
    forwarded.setdefault("background", False)
    return terminal(forwarded, context)


BASELINE_MAX_BYTES = 1_000_000


def capture_edit_baseline(path: Path, context: ToolContext) -> None:
    """Record a file's pre-edit text once per (session, turn, path) for the right-bar
    diff view. Best-effort: skips when there's no store/turn, or the file is binary
    or too large to diff."""
    store = getattr(context, "store", None)
    if store is None or not context.session_id or not context.turn_id:
        return
    existed = path.is_file()
    content = ""
    if existed:
        try:
            if path.stat().st_size > BASELINE_MAX_BYTES:
                return
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return  # binary / unreadable -> no diff for this file
    try:
        store.capture_file_baseline(
            session_id=context.session_id,
            turn_id=context.turn_id,
            path=str(path.resolve()),
            content=content,
            existed=existed,
        )
    except Exception:  # noqa: BLE001 - diff capture must never break a write
        return


def _safe_session_segment(session_id: str) -> str:
    """A filesystem-safe folder segment derived from a session id."""
    cleaned = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (session_id or "")).strip("_")
    return cleaned or "session"


def session_output_path(data_dir: "str | Path", session_id: str) -> Path:
    """``<data_dir>/<sessionID>_output`` — the managed per-session root.

    For sessions with no user-chosen workspace this is the session's home: curated
    output files live directly here, while each agent turn works inside a
    ``sandbox/sandbox_<n>`` subfolder (see :func:`turn_sandbox_path`).
    """
    return Path(data_dir).resolve() / f"{_safe_session_segment(session_id)}_output"


def session_sandbox_root(data_dir: "str | Path", session_id: str) -> Path:
    """``<managed root>/sandbox`` — container for the per-turn scratch folders."""
    return session_output_path(data_dir, session_id) / "sandbox"


def turn_sandbox_path(data_dir: "str | Path", session_id: str, turn_ordinal: int) -> Path:
    """``<managed root>/sandbox/sandbox_<n>`` — one agent turn's working directory.

    Isolating each turn's files makes the auxiliary curator's review target
    unambiguous: everything new in this folder was produced by this turn.
    """
    ordinal = turn_ordinal if isinstance(turn_ordinal, int) and turn_ordinal > 0 else 1
    return session_sandbox_root(data_dir, session_id) / f"sandbox_{ordinal}"


def is_managed_workspace(workspace_path: "str | None", data_dir: "str | Path") -> bool:
    """True when the workspace is one Adame manages (no user-chosen folder).

    Managed sessions live under the data dir (``<id>_output``); a user who picked
    a real project folder gets in-place edits instead of the sandbox/promote flow.
    """
    if not workspace_path:
        return True
    try:
        return is_under(Path(workspace_path).resolve(), Path(data_dir).resolve())
    except (OSError, ValueError):
        return False


def session_output_dir(context: ToolContext, *, create: bool = False) -> Path | None:
    """The per-session fallback workspace under the local data dir.

    Used when no workspace is selected: tools operate inside
    ``<data_dir>/<sessionID>_output`` instead of refusing. Returns None when we
    have no data dir / session id to anchor it.
    """
    if not context.data_dir or not context.session_id:
        return None
    out = session_output_path(context.data_dir, context.session_id)
    if create:
        try:
            out.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
    return out


def effective_workspace(context: ToolContext, *, create: bool = False) -> Path | None:
    """The directory tools may read/write within.

    Prefers an explicitly selected workspace; otherwise falls back to the
    per-session output folder so a chat with no workspace can still produce files.
    """
    if context.workspace_path:
        return Path(context.workspace_path).resolve()
    return session_output_dir(context, create=create)


def resolve_read_path(raw_path: str, context: ToolContext) -> Path:
    path = expand_path(raw_path, context)
    if is_under(path, Path(context.uploads_root).resolve()):
        return path
    if context.data_dir:
        data_root = Path(context.data_dir).resolve()
        if is_under(path, data_root / "results") or is_under(path, data_root / "skills"):
            return path
    try:
        from ..skills import bundled_root

        if is_under(path, bundled_root()):
            return path
    except Exception:
        pass
    workspace = effective_workspace(context)
    if workspace is not None and is_under(path, workspace):
        return path
    if context.workspace_path:
        raise ValueError(f"Path is outside the selected workspace: {raw_path}")
    if workspace is not None:
        raise ValueError(f"Path is outside the session output folder: {raw_path}")
    raise ValueError("No workspace is selected. Only uploaded attachment paths can be read.")


def resolve_workspace_path(raw_path: str, context: ToolContext) -> Path:
    workspace = effective_workspace(context, create=True)
    if workspace is None:
        raise ValueError("A selected workspace is required for this tool.")
    path = expand_path(raw_path, context)
    if not is_under(path, workspace):
        if context.workspace_path:
            raise ValueError(f"Path is outside the selected workspace: {raw_path}")
        raise ValueError(f"Path is outside the session output folder: {raw_path}")
    return path


def expand_path(raw_path: str, context: ToolContext) -> Path:
    if "\0" in raw_path:
        raise ValueError("Path contains a null byte")
    candidate = Path(raw_path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    root = effective_workspace(context)
    if root is not None:
        return (root / candidate).resolve()
    return candidate.resolve()


def is_under(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def iter_search_paths(root: Path, file_glob: str | None) -> Iterable[Path]:
    if not root.is_dir():
        return []
    pattern = file_glob or "*"
    return (path for path in root.rglob(pattern) if path.is_file() and ".git" not in path.parts)


def display_path(path: Path, context: ToolContext) -> str:
    uploads_root = Path(context.uploads_root).resolve()
    if is_under(path, uploads_root):
        return str(path)
    workspace = effective_workspace(context)
    if workspace is not None and is_under(path, workspace):
        rel = path.relative_to(workspace)
        return "." if not str(rel) else str(rel)
    return str(path)


def blocked_sensitive_write_reason(path: Path) -> str | None:
    resolved = str(path.resolve())
    for prefix in SENSITIVE_WRITE_PREFIXES:
        if resolved == prefix or resolved.startswith(prefix + "/"):
            return f"Refusing to write to sensitive system path: {resolved}"
    return None


def blocked_command_reason(command: str) -> str | None:
    for pattern, reason in BLOCKED_COMMAND_PATTERNS:
        if pattern.search(command):
            return reason
    return None


def record_file_read(path: Path, context: ToolContext, *, partial: bool = False) -> None:
    task_id = context.turn_id or context.session_id
    resolved = str(path.resolve())
    file_state.registry.record_read(task_id, resolved, partial=partial)
    if context.store is not None:
        context.store.record_file_access(
            session_id=context.session_id,
            turn_id=context.turn_id,
            tool_name="read_file",
            action="read",
            path=path,
        )


def record_file_search_match(path: Path, context: ToolContext) -> None:
    task_id = context.turn_id or context.session_id
    resolved = str(path.resolve())
    file_state.registry.record_read(task_id, resolved, partial=True)
    if context.store is not None:
        context.store.record_file_access(
            session_id=context.session_id,
            turn_id=context.turn_id,
            tool_name="search_files",
            action="search_match",
            path=path,
        )


def record_file_write(path: Path, context: ToolContext, tool_name: str) -> None:
    task_id = context.turn_id or context.session_id
    resolved = str(path.resolve())
    file_state.registry.note_write(task_id, resolved)
    if context.store is not None:
        context.store.record_file_access(
            session_id=context.session_id,
            turn_id=context.turn_id,
            tool_name=tool_name,
            action="write",
            path=path,
        )


def stale_write_warning(path: Path, context: ToolContext) -> str | None:
    task_id = context.turn_id or context.session_id
    warning = file_state.registry.check_stale(task_id, str(path.resolve()))
    if warning:
        return warning
    if context.store is None or not path.exists():
        return None
    latest = context.store.latest_file_read(context.session_id, path)
    if not latest or latest.get("action") == "write":
        return None
    try:
        current_mtime_ns = path.stat().st_mtime_ns
    except OSError:
        return None
    if latest.get("mtimeNs") is not None and latest["mtimeNs"] != current_mtime_ns:
        return f"{path.resolve()} changed on disk since the last recorded read in this session. Re-read before writing."
    return None


def require_permission(
    context: ToolContext,
    *,
    tool_name: str,
    summary: str,
    detail: str,
    arguments: dict[str, Any],
) -> dict[str, Any] | None:
    if context.execution_auth_mode == "autonomous":
        return None
    policy = context.permission_policy
    if policy is not None:
        decision = policy.decide(context.session_id, tool_name)
        if decision == "allow":
            return None
        if decision == "deny":
            return {"error": f"Permission denied for {tool_name} by saved policy"}
    if context.permission_requester is None:
        return {"error": f"Permission denied: no approval handler is available for {tool_name}"}
    response = context.permission_requester(
        {
            "sessionId": context.session_id,
            "toolName": tool_name,
            "summary": summary,
            "detail": detail,
            "arguments": arguments,
        }
    )
    approved = response.get("approved") is True
    scope = response.get("scope")
    if policy is not None:
        if approved and scope in {"session", "always"}:
            policy.remember(context.session_id, tool_name, scope)
        elif not approved and scope == "always":
            policy.remember(context.session_id, tool_name, "always_deny")
    if approved:
        return None
    return {"error": f"Permission denied for {tool_name}"}


def require_string(args: dict[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} is required")
    return value


def optional_string(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = minimum
    return min(max(number, minimum), maximum)
