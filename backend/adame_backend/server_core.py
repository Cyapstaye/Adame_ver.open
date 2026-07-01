from __future__ import annotations

import base64
import binascii
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from . import __version__
from .agent_runner import AgentRunner, CallBudget
from .auxiliary import AuxiliaryClient
from .checkpoints import CheckpointManager
from .cron import cron_due
from .interrupts import InterruptRegistry
from .jsonrpc import RpcError
from .kanban_dispatch import KanbanDispatcher
from .permissions import PermissionPolicy
from .pre_execution import load_config as load_pre_exec_config, run_with_orchestration
from .pre_execution.evaluate import EVAL_SYSTEM, build_eval_prompt, parse_verdict
from .persistence import Store, make_session_title
from .providers import (
    DEFAULT_OPENAI_MODEL,
    OpenAIProvider,
    ProviderConfigurationError,
    create_provider,
    infer_provider_for_model,
    low_effort_for_model,
)
from .providers.openai import set_ambient_oauth
from .providers.openai_compat import normalize_openai_compatible_api_root
from .skills import (
    create_skill_config,
    delete_skill_config,
    discover_enabled_skills,
    discover_skills_for_config,
    find_skill,
    import_skill_config,
    restore_default_skill,
    update_skill_config,
)
from .tools import ToolContext, create_workspace_registry
from . import output_curation
from .tools.filesystem import (
    is_managed_workspace,
    is_under,
    session_output_path,
    turn_sandbox_path,
)

# The orchestration canvas tracks only the LLM-call branching tree and the
# produced document; orchestrator/context/tool/system/compaction nodes are dropped.
ALLOWED_RUNGRAPH_KINDS = {"llm", "subagent", "chapter", "orchestrated", "linear", "plan"}


class _NullGraph:
    """Run-graph sink that drops everything. Used to run the chapter-eval agent turn
    without flooding the canvas with the evaluator's own model/tool nodes — the eval is
    surfaced as a single ``Chapter eval`` node by the caller instead."""

    def make_run_node(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"id": "null", "status": "running"}

    def emit_run_event(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def complete_run_node(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def fail_run_node(self, *_args: Any, **_kwargs: Any) -> None:
        pass

    def emit_reasoning(self, *_args: Any, **_kwargs: Any) -> None:
        pass

EXECUTION_AUTH_SETTING_KEY = "execution.auth_mode"
DEFAULT_EXECUTION_AUTH_MODE = "autonomous"
EXECUTION_AUTH_MODES = {"passive", "autonomous"}
LOCAL_BASE_URL_SETTING_KEY = "local.base_url"
LOCAL_MODEL_SETTING_KEY = "local.model"
# Reasoning effort sent when MAX mode is on ("extra high"). Omitted when off.
MAX_REASONING_EFFORT = "xhigh"


def resolve_skill_slash_command(message: str, data_dir: Path) -> tuple[str, str | None]:
    """Expand `/skill <name> [request]` into a turn-local loaded skill instruction."""
    match = re.match(r"^/skill\s+(.+)$", message.strip(), re.IGNORECASE | re.DOTALL)
    if not match:
        return message, None
    body = match.group(1).strip()
    if not body:
        return message, None
    lower_body = body.lower()
    candidates = sorted(discover_enabled_skills(data_dir), key=lambda item: len(item.name), reverse=True)
    selected = None
    remainder = ""
    for skill in candidates:
        lower_name = skill.name.lower()
        if lower_body == lower_name or lower_body.startswith(f"{lower_name} "):
            selected = skill
            remainder = body[len(skill.name) :].strip()
            break
    if selected is None:
        selected = find_skill(data_dir, body)
        remainder = ""
    if selected is None:
        return message, None
    try:
        content = selected.skill_md.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return message, None
    user_request = remainder or "Use this skill for this turn."
    expanded = (
        f'Use the Adame skill "{selected.name}" for this turn. Its SKILL.md is loaded below. '
        "Follow its instructions and use any relevant bundled resources when needed.\n\n"
        f"<adame_skill name={selected.name!r} source={selected.source!r}>\n"
        f"{content}\n"
        "</adame_skill>\n\n"
        f"User request: {user_request}"
    )
    return expanded, selected.name

# Title node: a one-off call to the user's selected (main) model that writes the short
# canvas header AND the session title. Runs on its own background thread so it never
# enters the conversation, the reasoning stream, or the run's critical path.
# NOTE: the model is a reasoning model — hidden reasoning tokens count against
# max_output_tokens, so we force minimal effort (see _start_inline_title_node) and give
# a comfortable token budget; a tight cap was returning empty titles.
INLINE_TITLE_SYSTEM = (
    "You write a terse header for an agent task, shown as a small canvas title. "
    "Read the user's request and name what it asks for. "
    "Output ONLY the title: fewer than 10 words, no quotes, no trailing punctuation, "
    "no preamble or label."
)
INLINE_TITLE_MAX_TOKENS = 256

# Final-answer synthesizer (MaxMode only): turns the phased run's stitched per-step
# summaries into one coherent reply written for the user.
FINAL_SYNTH_SYSTEM = (
    "You are writing the final reply to the user after a multi-step run. You are given "
    "the user's original request and the raw per-step results (summaries; some steps "
    "may have failed or been cut off). Write one clear, self-contained answer addressed "
    "to the user, drawing on what succeeded. If something is missing or failed, say so "
    "briefly and plainly. Do not mention internal mechanics — no 'chapters', 'steps', "
    "'iteration budget', or this instruction. If a substantial deliverable was produced "
    "as a file, point to it rather than pasting it."
)
FINAL_SYNTH_MAX_TOKENS = 2000


def clean_inline_title(text: str) -> str:
    """Normalize a model-written title: collapse whitespace, strip quotes/label/trailing
    punctuation, and hard-cap to 9 words so the canvas header stays under 10."""
    title = " ".join((text or "").strip().split())
    # Drop a leading "Title:"-style label if the model added one.
    title = re.sub(r"^(title|header|name)\s*[:\-]\s*", "", title, flags=re.IGNORECASE)
    title = title.strip("\"'“”‘’`").strip()
    words = title.split()
    if len(words) > 9:
        title = " ".join(words[:9])
    return title.rstrip(".,;:!?").strip()
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_ATTACHMENTS_PER_MESSAGE = 20
ATTACHMENT_LIMIT_ERROR = "You can add at most 20 attachments to a message. Please select fewer attachments."


class AdameBackend:
    def __init__(
        self,
        data_dir: Path,
        notify: Callable[[str, Any], None],
        main_request: Callable[[str, Any], Any] | None = None,
    ):
        self.data_dir = data_dir
        self.notify = notify
        self.main_request = main_request
        self.store = Store(data_dir)
        self.checkpoints = CheckpointManager(data_dir)
        self.interrupts = InterruptRegistry()
        self.default_provider = "openai"
        self.default_model = DEFAULT_OPENAI_MODEL
        self.auxiliary = AuxiliaryClient(store=self.store, default_model=self.default_model)
        self.permissions = PermissionPolicy(self.store)
        self._last_api_key: str | None = None
        self._scheduler_thread: threading.Thread | None = None
        self._scheduler_interval = 30.0
        # Accumulates a turn's run-graph nodes so it can be persisted on completion.
        self._run_node_buffers: dict[str, dict[str, dict[str, Any]]] = {}
        # Accumulates a turn's streamed reasoning ({ turnId: { nodeId: text } }) so it
        # can be flushed to the DB once, at turn end (otherwise it's live-only memory).
        self._reasoning_buffers: dict[str, dict[str, str]] = {}

    def initialize(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "protocolVersion": "adame-jsonrpc-0.1",
            "serverInfo": {
                "name": "adame-backend",
                "version": __version__,
            },
            "capabilities": {
                "sessions": True,
                "sessionBranching": True,
                "settings": True,
                "chat": True,
                "streaming": True,
                "attachments": True,
                "tools": True,
                "permissions": True,
                "executionAuth": True,
                "artifacts": True,
            },
            "defaults": {
                "provider": self.default_provider,
                "model": self.default_model,
            },
            "dataDir": str(self.data_dir),
        }

    def ping(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "ok": True,
            "version": __version__,
            "provider": self.default_provider,
            "defaultModel": self.default_model,
            "dataDir": str(self.data_dir),
        }

    def _create_provider(
        self,
        *,
        provider_name: str,
        model: str,
        api_key: str | None,
        base_url: str | None = None,
        max_mode: bool = False,
        effort: str | None = None,
    ) -> Any:
        if provider_name == "openai":
            reasoning_effort = effort if effort is not None else (MAX_REASONING_EFFORT if max_mode else None)
            if reasoning_effort is None:
                return OpenAIProvider(api_key=api_key)
            return OpenAIProvider(api_key=api_key, reasoning_effort=reasoning_effort)
        if provider_name == "local":
            base_url = self._resolve_local_base_url({}) if base_url is None else base_url
        return create_provider(
            provider=provider_name,
            model=model,
            api_key=api_key,
            base_url=base_url,
            max_mode=max_mode,
            effort=effort,
        )

    def _resolve_local_base_url(self, params: dict[str, Any] | None = None) -> str:
        params = params or {}
        base_url = (
            normalize_optional_string(params.get("localBaseUrl"))
            or normalize_optional_string(params.get("baseUrl"))
            or normalize_optional_string(params.get("base_url"))
            or normalize_optional_string(self.store.get_setting(LOCAL_BASE_URL_SETTING_KEY, None))
            or normalize_optional_string(os.environ.get("LOCAL_BASE_URL"))
        )
        if not base_url:
            raise ProviderConfigurationError("Local provider base URL is required")
        # Validate the URL shape here, inside the callers' handled error paths.
        # Deferring to LocalProvider.__init__ would let a malformed saved value
        # (e.g. "localhost:11434") escape after run_started and strand the run.
        normalize_openai_compatible_api_root(base_url)
        return base_url

    def _resolve_local_model(self, params: dict[str, Any], loaded_session: dict[str, Any]) -> str:
        requested_model = normalize_optional_string(params.get("model"))
        loaded_provider = normalize_optional_string(loaded_session.get("provider"))
        loaded_model = normalize_optional_string(loaded_session.get("model")) if loaded_provider == "local" else None
        configured_model = normalize_optional_string(self.store.get_setting(LOCAL_MODEL_SETTING_KEY, None))
        model = requested_model or loaded_model or configured_model
        if not model:
            raise ProviderConfigurationError("Local provider model is required")
        return model

    def _resolve_chat_model_provider(
        self,
        params: dict[str, Any],
        loaded_session: dict[str, Any],
    ) -> tuple[str, str]:
        requested_model = normalize_optional_string(params.get("model"))
        loaded_model = normalize_optional_string(loaded_session.get("model"))
        requested_provider = (
            normalize_optional_string(params.get("provider"))
            or normalize_optional_string(loaded_session.get("provider"))
            or self.default_provider
        )
        provider_name = infer_provider_for_model(requested_model or loaded_model or self.default_model, requested_provider)
        if provider_name == "local":
            return self._resolve_local_model(params, loaded_session), provider_name
        return requested_model or loaded_model or self.default_model, provider_name

    def _resolve_provider_api_keys(
        self,
        params: dict[str, Any],
        provider_name: str,
    ) -> tuple[str | None, str | None, str | None, str | None, str | None]:
        openai_api_key = (
            normalize_optional_string(params.get("openAiApiKey"))
            or (normalize_optional_string(params.get("apiKey")) if provider_name == "openai" else None)
            or os.environ.get("OPENAI_API_KEY")
        )
        anthropic_api_key = (
            normalize_optional_string(params.get("anthropicApiKey"))
            or (normalize_optional_string(params.get("apiKey")) if provider_name == "anthropic" else None)
            or os.environ.get("ANTHROPIC_API_KEY")
        )
        local_api_key = (
            normalize_optional_string(params.get("localApiKey"))
            or (normalize_optional_string(params.get("apiKey")) if provider_name == "local" else None)
            or os.environ.get("LOCAL_API_KEY")
        )
        deepseek_api_key = (
            normalize_optional_string(params.get("deepSeekApiKey"))
            or (normalize_optional_string(params.get("apiKey")) if provider_name == "deepseek" else None)
            or os.environ.get("DEEPSEEK_API_KEY")
        )
        if provider_name == "anthropic":
            main_api_key = anthropic_api_key
        elif provider_name == "local":
            main_api_key = local_api_key
        elif provider_name == "deepseek":
            main_api_key = deepseek_api_key
        else:
            main_api_key = openai_api_key
        return main_api_key, openai_api_key, anthropic_api_key, local_api_key, deepseek_api_key

    def _resolve_openai_oauth(self, params: dict[str, Any]) -> tuple[str | None, str | None]:
        """Subscription ("Sign in with ChatGPT") credentials for the OpenAI provider.

        The Electron main process refreshes the access token and passes it per-turn.
        Returns (access_token, account_id); both None when the user is on an API key."""
        if normalize_optional_string(params.get("openAiAuthMode")) != "oauth":
            return None, None
        access_token = normalize_optional_string(params.get("openAiAccessToken"))
        account_id = normalize_optional_string(params.get("openAiAccountId"))
        return (access_token, account_id) if access_token else (None, None)

    def list_sessions(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        include_archived = bool((params or {}).get("includeArchived", False))
        return {"sessions": self.store.list_sessions(include_archived=include_archived)}

    def create_session(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        session = self.store.create_session(
            title=params.get("title"),
            model=params.get("model") or self.default_model,
            provider=params.get("provider") or self.default_provider,
            workspace_path=normalize_optional_string(params.get("workspacePath")),
            parent_session_id=normalize_optional_string(params.get("parentSessionId")),
        )
        return {"session": session}

    def branch_session(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        session_id = params.get("sessionId")
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        from_message_id = params.get("fromMessageId")
        try:
            parsed_from_message_id = int(from_message_id) if from_message_id is not None else None
        except (TypeError, ValueError) as error:
            raise RpcError(-32602, "fromMessageId must be a number") from error
        try:
            return self.store.branch_session(
                str(session_id),
                title=normalize_optional_string(params.get("title")),
                from_message_id=parsed_from_message_id,
            )
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error
        except ValueError as error:
            raise RpcError(-32602, str(error)) from error

    def load_session(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        session_id = (params or {}).get("sessionId")
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        try:
            loaded = self.store.get_session(session_id)
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error
        # Light graphs only: heavy per-node detail is lazy-loaded via run_graph/detail.
        loaded["runGraphs"] = self.store.get_run_graphs(session_id, light=True)
        loaded["outputFiles"] = self.store.list_session_artifacts(session_id)
        loaded["reasoningByTurn"] = self.store.get_turn_reasoning(session_id)
        return loaded

    def run_graph_detail(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        session_id = (params or {}).get("sessionId")
        turn_id = (params or {}).get("turnId")
        if not session_id or not turn_id:
            raise RpcError(-32602, "sessionId and turnId are required")
        return {"turnId": turn_id, "nodes": self.store.get_run_graph_nodes(session_id, turn_id)}

    def archive_session(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        session_id = (params or {}).get("sessionId")
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        try:
            return {"session": self.store.archive_session(session_id)}
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error

    def rename_session(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        session_id = params.get("sessionId")
        title = str(params.get("title") or "").strip()
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        if not title:
            raise RpcError(-32602, "title is required")
        try:
            return {"session": self.store.rename_session(session_id, title[:120])}
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error

    def pin_session(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        session_id = params.get("sessionId")
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        try:
            return {"session": self.store.set_session_pinned(session_id, bool(params.get("pinned")))}
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error

    def delete_session(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        session_id = (params or {}).get("sessionId")
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        try:
            return {"session": self.store.delete_session(session_id)}
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error

    def get_setting(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        key = params.get("key")
        if not key:
            raise RpcError(-32602, "key is required")
        return {"key": key, "value": self.store.get_setting(key, params.get("default"))}

    def set_setting(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        key = params.get("key")
        if not key:
            raise RpcError(-32602, "key is required")
        return self.store.set_setting(key, params.get("value"))

    def get_execution_auth_mode(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        mode = self.store.get_setting(EXECUTION_AUTH_SETTING_KEY, DEFAULT_EXECUTION_AUTH_MODE)
        if mode == "ask":
            mode = "passive"
            self.store.set_setting(EXECUTION_AUTH_SETTING_KEY, mode)
        elif mode not in EXECUTION_AUTH_MODES:
            mode = DEFAULT_EXECUTION_AUTH_MODE
        return {"mode": mode}

    def set_execution_auth_mode(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        mode = (params or {}).get("mode")
        if mode not in EXECUTION_AUTH_MODES:
            raise RpcError(-32602, "mode must be one of: passive, autonomous")
        self.store.set_setting(EXECUTION_AUTH_SETTING_KEY, mode)
        return {"mode": mode}

    def context_status(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        session_id = (params or {}).get("sessionId")
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        from .compaction import context_status as compute_context_status

        try:
            return compute_context_status(self.store, str(session_id))
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error

    def list_memory(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        query = normalize_optional_string(params.get("query")) or ""
        limit = clamp_int(params.get("limit", 100), 1, 500)
        return {"memories": self.store.search_memory(query, limit)}

    def delete_memory(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        memory_id = normalize_optional_string(params.get("id"))
        if not memory_id:
            raise RpcError(-32602, "id is required")
        return {"deleted": self.store.delete_memory(memory_id), "id": memory_id}

    def list_tools(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        registry = create_workspace_registry()
        return {"tools": registry.definitions()}

    def tool_status(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        registry = create_workspace_registry()
        return {"tools": registry.statuses(self.make_tool_context(params.get("sessionId"), params.get("apiKey")))}

    def configure_tool(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        key = str(params.get("key") or "").strip()
        if not key:
            raise RpcError(-32602, "key is required")
        if not key.startswith(("tools.", "mcp.", "homeassistant.", "integrations.", "auxiliary.")):
            raise RpcError(-32602, "tool configuration keys must start with tools., mcp., homeassistant., integrations., or auxiliary.")
        return self.store.set_setting(key, params.get("value"))

    def list_processes(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        registry = create_workspace_registry()
        return {
            "result": json_loads_tool_result(
                registry.dispatch("process", '{"action":"list"}', self.make_tool_context((params or {}).get("sessionId")))
            )
        }

    def stop_process(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        process_id = str(params.get("processId") or "").strip()
        if not process_id:
            raise RpcError(-32602, "processId is required")
        registry = create_workspace_registry()
        payload = {"action": "stop", "processId": process_id}
        return {"result": json_loads_tool_result(registry.dispatch("process", json.dumps(payload), self.make_tool_context(params.get("sessionId"))))}

    def _artifact_path_allowed(self, target: "Path") -> bool:
        """A path is openable/readable if it lives in artifact storage, in the
        uploads area (user attachments), or is a registered curated output file."""
        artifact_root = (self.data_dir / "artifacts").resolve()
        uploads_root = (self.data_dir / "uploads").resolve()
        return (
            is_under(target, artifact_root)
            or is_under(target, uploads_root)
            or self.store.is_registered_artifact(str(target))
        )

    def open_artifact(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        path = str(params.get("path") or "").strip()
        if not path:
            raise RpcError(-32602, "path is required")
        target = Path(path).resolve()
        if not self._artifact_path_allowed(target):
            raise RpcError(-32602, "artifact path is outside artifact storage")
        if not target.exists():
            raise RpcError(-32602, "artifact path does not exist")
        response = self.request_main("artifacts/open", {"path": str(target)})
        return {"opened": bool(response.get("opened")), "path": str(target)}

    def read_artifact(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return an artifact file as a base64 data URL so the renderer can show it
        inline (it cannot read local disk directly). Scoped to artifact storage."""
        import base64
        import mimetypes

        params = params or {}
        path = str(params.get("path") or "").strip()
        if not path:
            raise RpcError(-32602, "path is required")
        target = Path(path).resolve()
        if not self._artifact_path_allowed(target):
            raise RpcError(-32602, "artifact path is outside artifact storage")
        if not target.is_file():
            raise RpcError(-32602, "artifact path does not exist")
        max_bytes = 25 * 1024 * 1024
        size = target.stat().st_size
        if size > max_bytes:
            raise RpcError(-32602, f"artifact is too large to inline ({size} bytes)")
        mime_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        encoded = base64.b64encode(target.read_bytes()).decode("ascii")
        return {"path": str(target), "mimeType": mime_type, "dataUrl": f"data:{mime_type};base64,{encoded}"}

    def file_diff(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """A unified diff of what a turn changed in a file (pre-edit baseline vs the
        file's current content). hasDiff is False for new files or unedited paths."""
        import difflib

        params = params or {}
        session_id = params.get("sessionId")
        turn_id = params.get("turnId")
        path = str(params.get("path") or "").strip()
        if not session_id or not turn_id or not path:
            raise RpcError(-32602, "sessionId, turnId and path are required")
        target = Path(path).resolve()
        if not self._artifact_path_allowed(target):
            raise RpcError(-32602, "artifact path is outside artifact storage")
        baseline = self.store.get_file_baseline(session_id, turn_id, str(target))
        # No baseline (path wasn't edited via the file tools this turn) or a brand-new
        # file → nothing to diff against.
        if baseline is None or not baseline.get("existed"):
            return {"hasDiff": False, "diff": ""}
        try:
            current = target.read_text(encoding="utf-8") if target.is_file() else ""
        except (OSError, UnicodeDecodeError):
            return {"hasDiff": False, "diff": ""}
        before = baseline.get("content") or ""
        if before == current:
            return {"hasDiff": False, "diff": ""}
        diff = "".join(
            difflib.unified_diff(
                before.splitlines(keepends=True),
                current.splitlines(keepends=True),
                fromfile=f"a/{target.name}",
                tofile=f"b/{target.name}",
            )
        )
        return {"hasDiff": bool(diff), "diff": diff}

    def list_kanban(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        return {
            "tasks": self.store.list_kanban_tasks(
                board_id=normalize_optional_string(params.get("boardId")) or "default",
                status=normalize_optional_string(params.get("status")),
                assignee=normalize_optional_string(params.get("assignee")),
                limit=clamp_int(params.get("limit", 100), 1, 200),
            )
        }

    def show_kanban(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        task_id = normalize_optional_string((params or {}).get("id"))
        if not task_id:
            raise RpcError(-32602, "id is required")
        try:
            return {"task": self.store.get_kanban_task(task_id)}
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error

    def dispatch_kanban(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        return {
            "claimed": self.store.claim_kanban_tasks(
                board_id=normalize_optional_string(params.get("boardId")) or "default",
                worker_id=normalize_optional_string(params.get("workerId")) or f"adame-backend-{os.getpid()}",
                limit=clamp_int(params.get("limit", 1), 1, 10),
                lease_seconds=clamp_int(params.get("leaseSeconds", 900), 60, 86_400),
            )
        }

    def decompose_kanban(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        goal = normalize_optional_string(params.get("goal"))
        if not goal:
            raise RpcError(-32602, "goal is required")
        api_key = params.get("apiKey") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RpcError(-32602, "An OpenAI API key is required to decompose a goal; kanban decomposition is OpenAI-only.")
        from .kanban_decompose import plan_decomposition

        assignees = params.get("assignees") if isinstance(params.get("assignees"), list) else None
        default_assignee = normalize_optional_string(params.get("defaultAssignee")) or "worker"
        try:
            plan = plan_decomposition(
                self.auxiliary,
                goal=goal,
                body=str(params.get("body") or ""),
                assignees=[str(a) for a in assignees] if assignees else [default_assignee],
                default_assignee=default_assignee,
                api_key=api_key,
            )
        except ValueError as error:
            raise RpcError(-32603, str(error)) from error
        return {"plan": plan}

    def create_kanban_plan(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        plan = params.get("plan")
        if not isinstance(plan, dict) or not isinstance(plan.get("tasks"), list):
            raise RpcError(-32602, "plan with a tasks array is required")
        from .kanban_decompose import commit_plan

        created = commit_plan(
            self.store,
            plan,
            board_id=normalize_optional_string(params.get("boardId")) or "default",
            workspace_path=normalize_optional_string(params.get("workspacePath")),
        )
        return {"created": created}

    def run_kanban(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        board_id = normalize_optional_string(params.get("boardId")) or "default"
        api_key = params.get("apiKey") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RpcError(-32602, "An OpenAI API key is required to run kanban workers; kanban workers are OpenAI-only.")
        drain = bool(params.get("drain", False))
        max_concurrent = clamp_int(self.store.get_setting("kanban.max_concurrent", 2), 1, 8)
        failure_limit = clamp_int(self.store.get_setting("kanban.failure_limit", 2), 1, 10)
        execution_auth_mode = self.get_execution_auth_mode()["mode"]
        provider = OpenAIProvider(api_key=api_key)

        def run_worker(task: dict[str, Any], worker_context: str) -> dict[str, Any]:
            workspace_path = task.get("workspacePath") or normalize_optional_string(params.get("workspacePath"))
            worker_session = self.store.create_session(
                title=f"Kanban: {task['title'][:48]}",
                workspace_path=workspace_path,
                source="kanban",
            )
            turn_id = uuid.uuid4().hex
            run_title = f"kanban: {task['title'][:60]}"
            self.emit_run_event("run_started", worker_session["id"], turn_id, run_title, "running")
            runner = AgentRunner(
                store=self.store,
                provider=provider,
                graph=self,
                permission_requester=self.request_permission,
                main_requester=self.request_main,
                auxiliary=self.auxiliary,
                permission_policy=self.permissions,
            )
            message = (
                f"{worker_context}\n\n"
                "Work this kanban task to completion using the tools available. "
                "When finished, end with a concise handoff summary of what you did and produced."
            )
            try:
                run = runner.run(
                    session_id=worker_session["id"],
                    turn_id=turn_id,
                    run_title=run_title,
                    message=message,
                    persisted_user_content=f"Kanban task: {task['title']}",
                    model=self.default_model,
                    workspace_path=workspace_path,
                    attachments=[],
                    execution_auth_mode=execution_auth_mode,
                    api_key=api_key,
                    emit_delta=lambda _delta: None,
                    interrupt_check=self.interrupts.checker(worker_session["id"]),
                )
                self.emit_run_event("run_completed", worker_session["id"], turn_id, run_title, "completed")
                return {"ok": not run.interrupted, "summary": run.final_text, "sessionId": worker_session["id"]}
            except Exception as error:  # noqa: BLE001
                self.emit_run_event("run_failed", worker_session["id"], turn_id, run_title, "failed")
                return {"ok": False, "error": str(error), "sessionId": worker_session["id"]}

        dispatcher = KanbanDispatcher(
            self.store, run_worker, max_concurrent=max_concurrent, failure_limit=failure_limit
        )
        return dispatcher.drain(board_id) if drain else dispatcher.tick(board_id)

    def upload_attachment(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        name = str(params.get("name") or "").strip()
        encoded = params.get("base64")
        local_path = str(params.get("path") or "").strip()
        mime_type = str(params.get("mimeType") or "application/octet-stream")
        declared_size = params.get("size")

        if not name:
            raise RpcError(-32602, "attachment name is required")
        if local_path:
            source_path = Path(local_path).expanduser().resolve()
            if not source_path.is_file():
                raise RpcError(-32602, "attachment path does not exist")
            size = source_path.stat().st_size
            if size > MAX_UPLOAD_BYTES:
                raise RpcError(-32602, f"attachment exceeds {MAX_UPLOAD_BYTES} byte limit")
            try:
                expected_size = int(declared_size) if declared_size is not None else None
            except (TypeError, ValueError) as error:
                raise RpcError(-32602, "attachment size must be a number") from error
            if expected_size is not None and expected_size != size:
                raise RpcError(-32602, "attachment size does not match file")

            upload_id = uuid.uuid4().hex
            upload_dir = self.data_dir / "uploads" / upload_id
            upload_dir.mkdir(parents=True, exist_ok=False)
            path = upload_dir / safe_filename(name)
            shutil.copyfile(source_path, path)

            return {
                "attachment": {
                    "id": upload_id,
                    "name": name,
                    "mimeType": mime_type,
                    "size": size,
                    "path": str(path),
                    "createdAt": time.time(),
                }
            }

        if not isinstance(encoded, str) or not encoded:
            raise RpcError(-32602, "attachment base64 payload is required")

        try:
            contents = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as error:
            raise RpcError(-32602, "attachment base64 payload is invalid") from error

        size = len(contents)
        if size > MAX_UPLOAD_BYTES:
            raise RpcError(-32602, f"attachment exceeds {MAX_UPLOAD_BYTES} byte limit")
        try:
            expected_size = int(declared_size) if declared_size is not None else None
        except (TypeError, ValueError) as error:
            raise RpcError(-32602, "attachment size must be a number") from error
        if expected_size is not None and expected_size != size:
            raise RpcError(-32602, "attachment size does not match payload")

        upload_id = uuid.uuid4().hex
        upload_dir = self.data_dir / "uploads" / upload_id
        upload_dir.mkdir(parents=True, exist_ok=False)
        path = upload_dir / safe_filename(name)
        path.write_bytes(contents)

        return {
            "attachment": {
                "id": upload_id,
                "name": name,
                "mimeType": mime_type,
                "size": size,
                "path": str(path),
                "createdAt": time.time(),
            }
        }

    def chat_prompt(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        session_id = params.get("sessionId")
        message = (params.get("message") or "").strip()
        attachments = self.normalize_attachment_refs(params.get("attachments") or [])
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        if not message and not attachments:
            raise RpcError(-32602, "message or attachment is required")
        try:
            loaded_session = self.store.get_session(session_id)["session"]
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error
        session_workspace = normalize_optional_string(params.get("workspacePath")) or loaded_session.get("workspacePath")

        user_visible_message = message
        message, _loaded_skill_name = resolve_skill_slash_command(message, self.data_dir)

        turn_id = uuid.uuid4().hex
        # Managed (no user-chosen workspace) sessions run each turn inside an isolated
        # sandbox folder; a post-turn curator then promotes genuine deliverables up to
        # the session root. Chosen workspaces edit their files in place.
        managed_session = is_managed_workspace(session_workspace, self.data_dir)
        session_root: Path | None = None
        sandbox_seed: dict[str, int] = {}
        if managed_session:
            session_root = Path(session_workspace) if session_workspace else session_output_path(self.data_dir, session_id)
            sandbox_dir = turn_sandbox_path(self.data_dir, session_id, self._turn_ordinal(session_id))
            try:
                sandbox_dir.mkdir(parents=True, exist_ok=True)
                sandbox_seed = output_curation.seed_sandbox(session_root, sandbox_dir)
                workspace_path = str(sandbox_dir)
            except OSError:
                workspace_path = session_workspace
                managed_session = False
        else:
            workspace_path = session_workspace
        # Snapshot the persistent workspace BEFORE the agent can mutate it, so a later
        # "revert turn" can restore exactly this pre-turn state (including arbitrary
        # run_shell side effects). For managed sessions that's the session root the
        # curator promotes into; for chosen workspaces it's the folder edited in place.
        # Best-effort: a failed snapshot just leaves this turn non-revertable.
        checkpoint_root = str(session_root) if (managed_session and session_root) else workspace_path
        if checkpoint_root:
            pre_sha = self.checkpoints.snapshot(session_id, checkpoint_root, turn_id)
            try:
                self.store.record_turn_checkpoint(
                    session_id=session_id, turn_id=turn_id, pre_sha=pre_sha, root_path=checkpoint_root
                )
            except Exception:  # persistence of the checkpoint must not break the turn
                pass
        run_title = run_title_from_prompt(user_visible_message, attachments)
        # The inline-title node refines this provisional header; both the live canvas
        # (via the node's output) and persistence (run_completed below) read the holder.
        # "status" tracks the run lifecycle for the title worker, which races the turn:
        # its terminal node event must carry the run's CURRENT status, not "running".
        title_holder = {"title": run_title, "status": "running"}
        # Reset the legacy session flag (for background callers), then register THIS
        # turn so its interrupt is scoped to the turn — a later turn's start can't
        # clear it and revive this (possibly still-running) one.
        self.interrupts.clear(session_id)
        self.interrupts.register_turn(session_id, turn_id)
        self.emit_run_event("run_started", session_id, turn_id, run_title, "running")
        try:
            model, provider_name = self._resolve_chat_model_provider(params, loaded_session)
            # Queued image edits go straight to the OpenAI image API and never
            # touch the local provider, so they don't need local readiness.
            needs_local_config = provider_name == "local" and not bool(params.get("imageEdit"))
            local_base_url = self._resolve_local_base_url(params) if needs_local_config else None
        except ProviderConfigurationError as error:
            self.emit_run_event("run_failed", session_id, turn_id, run_title, "failed")
            self.notify(
                "session/update",
                {
                    "sessionId": session_id,
                    "update": {"type": "error", "message": str(error)},
                },
            )
            self.interrupts.unregister_turn(session_id, turn_id)
            self.interrupts.clear(session_id)
            raise RpcError(-32602, str(error)) from error
        main_api_key, openai_api_key, anthropic_api_key, _local_api_key, _deepseek_api_key = self._resolve_provider_api_keys(
            params,
            provider_name,
        )
        openai_access_token, openai_account_id = self._resolve_openai_oauth(params)
        # Single-user desktop app: park the subscription token process-wide so every
        # OpenAIProvider built during this turn (agent, sub-agents, title, tools) routes
        # through it. Cleared to None on API-key turns so a stale token can't leak across.
        set_ambient_oauth(openai_access_token, openai_account_id)
        # Direct-API media tools (image generation/edit, audio) hit api.openai.com, which
        # the "Sign in with ChatGPT" subscription token can NOT reach — so they always need
        # a real OpenAI key. Capture it before the next block nulls the routing keys: on an
        # OAuth login every LLM call routes through the ambient token (api_key None →
        # ambient), while images/audio keep using the real key.
        image_api_key = openai_api_key
        if openai_access_token is not None and provider_name == "openai":
            main_api_key = None
            openai_api_key = None
        try:
            self.store.set_session_model_provider(session_id, model=model, provider=provider_name)
        except KeyError as error:
            raise RpcError(-32004, str(error)) from error
        if openai_api_key:
            self._last_api_key = openai_api_key  # reused by the background cron scheduler (OpenAI-only today)
        if main_api_key or openai_access_token or provider_name == "local":
            # Kick off the title node in parallel with the turn so it never delays
            # reasoning (its own model call + thread, separate from the agent). It sets
            # both the canvas header and the session title. Local endpoints may not
            # require an API key, so Base URL/model readiness is enough for this path.
            self._start_inline_title_node(
                session_id,
                turn_id,
                provider_name,
                model,
                main_api_key,
                user_visible_message,
                attachments,
                title_holder,
                base_url=local_base_url,
            )
        # Queue follow-ups (image + optional mask + prompt) are forced straight to the
        # OpenAI image-edit API — no agent loop, no deliberation — per product decision.
        if params.get("imageEdit"):
            try:
                return self._run_queue_image_edit(
                    session_id=session_id,
                    turn_id=turn_id,
                    message=user_visible_message,
                    attachments=attachments,
                    workspace_path=workspace_path,
                    api_key=openai_api_key,
                    title_holder=title_holder,
                )
            finally:
                self.interrupts.unregister_turn(session_id, turn_id)
                self.interrupts.clear(session_id)
        provider = self._create_provider(
            provider_name=provider_name,
            model=model,
            api_key=main_api_key,
            base_url=local_base_url,
            max_mode=bool(params.get("maxMode")),
        )

        def emit_delta(delta: str) -> None:
            self.notify(
                "session/update",
                {
                    "sessionId": session_id,
                    "update": {
                        "type": "agent_message_chunk",
                        "delta": delta,
                    },
                },
            )

        auth_mode = self.get_execution_auth_mode()["mode"]
        persisted_user = message_with_attachment_refs(user_visible_message, attachments)
        chapter_cap = load_pre_exec_config(self.store).chapter_max_iterations
        try:
            budget_limit = int(self.store.get_setting("agent.request_call_budget", 1200))
        except (TypeError, ValueError):
            budget_limit = 1200
        request_budget = CallBudget(budget_limit)
        try:
            runner = AgentRunner(
                store=self.store,
                provider=provider,
                graph=self,
                permission_requester=self.request_permission,
                main_requester=self.request_main,
                auxiliary=self.auxiliary,
                permission_policy=self.permissions,
            )

            def run_leaf(leaf_message: str, depth: int, _phased: bool) -> dict[str, Any]:
                if depth == 0:
                    run = runner.run(
                        session_id=session_id,
                        turn_id=turn_id,
                        run_title=run_title,
                        message=leaf_message,
                        persisted_user_content=persisted_user,
                        model=model,
                        workspace_path=workspace_path,
                        attachments=attachments,
                        execution_auth_mode=auth_mode,
                        api_key=openai_api_key,
                        emit_delta=emit_delta,
                        interrupt_check=self.interrupts.checker(turn_id),
                        call_budget=request_budget,
                        provider_name=provider_name,
                        main_api_key=main_api_key,
                        openai_api_key=openai_api_key,
                        anthropic_api_key=anthropic_api_key,
                        image_api_key=image_api_key,
                        max_mode=bool(params.get("maxMode")),
                    )
                    return {"final_text": run.final_text, "interrupted": run.interrupted}
                return self._run_chapter(
                    leaf_message,
                    parent_session_id=session_id,
                    parent_turn_id=turn_id,
                    parent_run_title=run_title,
                    provider=provider,
                    model=model,
                    workspace_path=workspace_path,
                    api_key=openai_api_key,
                    auth_mode=auth_mode,
                    chapter_cap=chapter_cap,
                    call_budget=request_budget,
                    provider_name=provider_name,
                    main_api_key=main_api_key,
                    openai_api_key=openai_api_key,
                    anthropic_api_key=anthropic_api_key,
                    image_api_key=image_api_key,
                    max_mode=bool(params.get("maxMode")),
                    # Nest the executing leaf's nodes under its chapter node so its
                    # reasoning + tool work render inside the chapter in the canvas.
                    chapter_node=chapter_stack[-1] if chapter_stack else None,
                    node_sequence_allocator=_chapter_seq,
                )

            # Pre-exec chapter tree for the run canvas. Orchestrator events become a
            # nested "Orchestrated → Chapter" node tree: chapters are pre-created as
            # pending (rendered "Awaiting Prerequisites"), flip to running when they
            # start, and complete/fail at the end. chapter_stack tracks the active
            # chapter so recursion + leaf execution nest correctly.
            chapter_stack: list[dict[str, Any]] = []
            chapters_by_depth: dict[int, list[dict[str, Any]]] = {}
            node_prefix: dict[str, str] = {}
            chapter_seq = {"n": 0}
            active_plan_node: dict[str, Any] | None = None

            def _chapter_seq() -> int:
                chapter_seq["n"] += 1
                return chapter_seq["n"]

            def emit_plan_event(event: dict[str, Any]) -> None:
                nonlocal active_plan_node
                kind = event.get("type")
                if kind == "plan_started":
                    depth = int(event.get("depth", 0))
                    parent = chapter_stack[-1] if chapter_stack else None
                    parent_id = parent["id"] if parent else None
                    base_prefix = node_prefix.get(parent["id"]) if parent else None
                    container = self.make_run_node(
                        f"orch-{uuid.uuid4().hex[:6]}", parent_id, _chapter_seq(), "Orchestrated", None, "orchestrated"
                    )
                    self.emit_run_event("node_started", session_id, turn_id, run_title, "running", container)
                    self.complete_run_node(container)
                    self.emit_run_event("node_completed", session_id, turn_id, run_title, "running", container)
                    nodes: list[dict[str, Any]] = []
                    for index, title in enumerate(event.get("chapters") or []):
                        # Top-level chapters are 1, 2, 3 (no ".0"); children extend the
                        # parent's number — 1 → 1.1, 1.2; 1.1 → 1.1.1. (Using the full
                        # label as the prefix is what produced the bogus "1.0.1".)
                        number = f"{index + 1}" if base_prefix is None else f"{base_prefix}.{index + 1}"
                        node = self.make_run_node(
                            f"chapter-{uuid.uuid4().hex[:6]}", container["id"], _chapter_seq(), f"Chapter {number}", str(title), "chapter"
                        )
                        node["status"] = "pending"  # renders "Awaiting Prerequisites" until it starts
                        node_prefix[node["id"]] = number
                        self.emit_run_event("node_started", session_id, turn_id, run_title, "running", node)
                        nodes.append(node)
                    chapters_by_depth[depth] = nodes
                elif kind == "chapter_plan_started":
                    parent = chapter_stack[-1] if chapter_stack else None
                    active_plan_node = self.make_run_node(
                        f"chapter-plan-{uuid.uuid4().hex[:6]}",
                        parent["id"] if parent else None,
                        _chapter_seq(),
                        "Plan current chapter",
                        str(event.get("reason") or ""),
                        "plan",
                    )
                    active_plan_node["status"] = "running"
                    self.emit_run_event("node_started", session_id, turn_id, run_title, "running", active_plan_node)
                elif kind == "chapter_plan_completed" and active_plan_node:
                    plan_text = str(event.get("plan") or "")
                    active_plan_node["subtitle"] = plan_text[:240]
                    if plan_text:
                        active_plan_node["output"] = plan_text[:500]
                    self.complete_run_node(active_plan_node)
                    self.emit_run_event("node_completed", session_id, turn_id, run_title, "running", active_plan_node)
                    active_plan_node = None
                elif kind == "chapter_started":
                    depth = int(event.get("depth", 0))
                    index = int(event.get("index", 0))
                    nodes = chapters_by_depth.get(depth) or []
                    if 0 <= index < len(nodes):
                        node = nodes[index]
                        node["status"] = "running"
                        self.emit_run_event("node_started", session_id, turn_id, run_title, "running", node)
                        chapter_stack.append(node)
                elif kind in ("chapter_completed", "chapter_failed") and chapter_stack:
                    node = chapter_stack.pop()
                    if kind == "chapter_failed":
                        self.fail_run_node(node, str(event.get("reason") or "failed"))
                        self.emit_run_event("node_failed", session_id, turn_id, run_title, "running", node)
                    else:
                        self.complete_run_node(node)
                        self.emit_run_event("node_completed", session_id, turn_id, run_title, "running", node)

            def run_eval(instruction: str, criteria: list[str], output: str, _depth: int) -> dict[str, Any]:
                # Independent eval turn, nested under the active chapter node in the canvas.
                return self._run_eval_turn(
                    instruction,
                    criteria,
                    output,
                    parent_session_id=session_id,
                    parent_turn_id=turn_id,
                    parent_run_title=run_title,
                    provider=provider,
                    model=model,
                    workspace_path=workspace_path,
                    api_key=openai_api_key,
                    auth_mode=auth_mode,
                    chapter_cap=chapter_cap,
                    call_budget=request_budget,
                    provider_name=provider_name,
                    main_api_key=main_api_key,
                    openai_api_key=openai_api_key,
                    anthropic_api_key=anthropic_api_key,
                    image_api_key=image_api_key,
                    max_mode=bool(params.get("maxMode")),
                    parent_node=chapter_stack[-1] if chapter_stack else None,
                    node_sequence_allocator=_chapter_seq,
                )

            orchestration = run_with_orchestration(
                message=message,
                store=self.store,
                auxiliary=self.auxiliary,
                api_key=openai_api_key,
                run_leaf=run_leaf,
                emit_event=emit_plan_event,
                workspace_path=workspace_path,
                source_attachments=attachments,
                force_enabled=bool(params.get("maxMode")),
                run_eval=run_eval,
            )
            final_text = orchestration["final_text"]
            interrupted = bool(orchestration.get("interrupted"))
            # MaxMode only: the phased path otherwise returns mechanically stitched step
            # summaries. Rewrite them into one coherent answer with the selected model,
            # streamed to the chat. Best-effort — falls back to the stitched text.
            if (
                params.get("maxMode")
                and orchestration.get("phased")
                and not interrupted
                and final_text.strip()
            ):
                synthesized = self._synthesize_final_answer(
                    message=message,
                    raw_results=final_text,
                    provider_name=provider_name,
                    model=model,
                    api_key=main_api_key,
                    base_url=local_base_url,
                    emit_delta=emit_delta,
                    session_id=session_id,
                    turn_id=turn_id,
                    run_title=title_holder["title"],
                )
                if synthesized:
                    final_text = synthesized
            if orchestration.get("phased"):
                # Chapters ran in isolated child sessions; record the turn on the main session.
                self.store.append_message(session_id, role="user", content=persisted_user, turn_id=turn_id)
                self.store.append_message(session_id, role="assistant", content=final_text, finish_reason="stop", turn_id=turn_id)
            # The background title worker sets a main-model session title when one can
            # run. Local can run without a key; only fall back here for key-gated
            # providers where the title worker was skipped.
            if not main_api_key and not openai_access_token and provider_name != "local":
                self.store.set_session_title_if_empty(session_id, make_session_title(session_title_source(message, attachments, final_text)))
        except Exception as error:
            title_holder["status"] = "failed"
            self.emit_run_event("run_failed", session_id, turn_id, title_holder["title"], "failed")
            self.notify(
                "session/update",
                {
                    "sessionId": session_id,
                    "update": {
                        "type": "error",
                        "message": str(error),
                    },
                },
            )
            raise
        finally:
            # Drop this turn's interrupt scope (and the legacy session flag).
            self.interrupts.unregister_turn(session_id, turn_id)
            self.interrupts.clear(session_id)
            # Persist the turn's reasoning (one write) so it survives a restart.
            reasoning_text = self._reasoning_buffers.pop(turn_id, None)
            if reasoning_text:
                try:
                    self.store.save_turn_reasoning(session_id, turn_id, reasoning_text)
                except Exception:  # noqa: BLE001 - reasoning persistence is best-effort
                    pass

        self.notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {
                    "type": "final",
                    "message": final_text,
                    "interrupted": interrupted,
                },
            },
        )
        title_holder["status"] = "completed"
        self.emit_run_event("run_completed", session_id, turn_id, title_holder["title"], "completed")
        if not interrupted:
            self._maybe_curate_outputs(
                session_id=session_id,
                turn_id=turn_id,
                query=message,
                api_key=openai_api_key,
                managed=managed_session,
                sandbox_path=workspace_path if managed_session else None,
                session_root=session_root,
                seed_mtimes=sandbox_seed,
            )
        return {
            "stopReason": "interrupted" if interrupted else "end_turn",
            "message": final_text,
        }

    def _turn_ordinal(self, session_id: str) -> int:
        """1-based index of the turn about to run (number of prior user turns + 1)."""
        try:
            messages = self.store.get_session(session_id)["messages"]
        except KeyError:
            return 1
        return sum(1 for message in messages if message.get("role") == "user") + 1

    def _maybe_curate_outputs(
        self,
        *,
        session_id: str,
        turn_id: str,
        query: str,
        api_key: str | None,
        managed: bool,
        sandbox_path: str | None,
        session_root: "Path | None",
        seed_mtimes: dict[str, int],
    ) -> None:
        # Runs off the response path: the final message is already sent, and the
        # output-file cards arrive a moment later via an `output_files` event.
        threading.Thread(
            target=self._run_output_curation,
            kwargs={
                "session_id": session_id,
                "turn_id": turn_id,
                "query": query,
                "api_key": api_key,
                "managed": managed,
                "sandbox_path": sandbox_path,
                "session_root": session_root,
                "seed_mtimes": seed_mtimes,
            },
            daemon=True,
        ).start()

    def _run_output_curation(
        self,
        *,
        session_id: str,
        turn_id: str,
        query: str,
        api_key: str | None,
        managed: bool,
        sandbox_path: str | None,
        session_root: "Path | None",
        seed_mtimes: dict[str, int],
    ) -> None:
        try:
            descriptors: list[dict[str, Any]] = []
            if managed and sandbox_path and session_root is not None:
                sandbox = Path(sandbox_path)
                new_files, modified = output_curation.classify(sandbox, seed_mtimes or {})
                previews = output_curation.build_previews(new_files, sandbox)
                kept_new = output_curation.curate_with_aux(self.auxiliary, query, previews, api_key)
                modified_rels = [str(path.relative_to(sandbox)) for path in modified]
                descriptors = output_curation.promote(list(kept_new) + modified_rels, sandbox, session_root)
                # Files that already existed and were edited this turn are boundary #1.
                modified_abs = {str((session_root / rel).resolve()) for rel in modified_rels}
                for descriptor in descriptors:
                    if descriptor["path"] in modified_abs:
                        descriptor["origin"] = "modified"
            else:
                # Chosen workspace: surface the files the model wrote in place this turn.
                for entry in self.store.turn_written_paths(session_id, turn_id):
                    path = Path(entry["path"])
                    seen_before = self.store.path_seen_before_turn(session_id, str(path.resolve()), turn_id)
                    descriptor = output_curation.describe_in_place(path, "modified" if seen_before else "created")
                    if descriptor:
                        descriptors.append(descriptor)
            if not descriptors:
                return
            recorded: list[dict[str, Any]] = []
            for descriptor in descriptors:
                recorded.append(
                    self.store.record_session_artifact(
                        session_id=session_id,
                        turn_id=turn_id,
                        path=descriptor["path"],
                        name=descriptor["name"],
                        mime_type=descriptor.get("mime"),
                        origin=descriptor.get("origin", "promoted"),
                        size=descriptor.get("size"),
                    )
                )
            self.notify(
                "session/update",
                {
                    "sessionId": session_id,
                    "update": {"type": "output_files", "event": {"turnId": turn_id, "files": recorded}},
                },
            )
        except Exception:  # noqa: BLE001 - curation must never affect the user's turn
            return

    def start_scheduler(self, interval: float = 30.0) -> None:
        if self._scheduler_thread is not None:
            return
        self._scheduler_interval = interval
        self._scheduler_thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._scheduler_thread.start()

    def _scheduler_loop(self) -> None:
        while True:
            try:
                self._run_due_cronjobs(time.time())
            except Exception:  # noqa: BLE001 - the scheduler must never crash the backend
                pass
            time.sleep(self._scheduler_interval)

    def run_due_cronjobs(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._run_due_cronjobs(time.time())

    def _run_due_cronjobs(self, now: float) -> dict[str, Any]:
        fired: list[dict[str, Any]] = []
        for job in self.store.list_cronjobs():
            if job.get("status") != "active":
                continue
            if cron_due(job.get("schedule") or "", now, job.get("lastRunAt")):
                self.store.mark_cronjob_run(job["id"], now)  # mark first, so a slow run can't double-fire
                fired.append({"id": job["id"], "name": job["name"], **self._run_cron_job(job)})
        return {"fired": fired, "count": len(fired)}

    def _run_cron_job(self, job: dict[str, Any]) -> dict[str, Any]:
        api_key = self._last_api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return {"ok": False, "error": "No OpenAI API key available for scheduled execution; cron jobs are OpenAI-only."}
        session = self.store.create_session(title=f"Cron: {job['name'][:48]}", source="cron")
        turn_id = uuid.uuid4().hex
        run_title = f"cron: {job['name']}"
        self.emit_run_event("run_started", session["id"], turn_id, run_title, "running")
        runner = AgentRunner(
            store=self.store,
            provider=OpenAIProvider(api_key=api_key),
            graph=self,
            permission_requester=self.request_permission,
            main_requester=self.request_main,
            auxiliary=self.auxiliary,
            permission_policy=self.permissions,
        )
        try:
            run = runner.run(
                session_id=session["id"],
                turn_id=turn_id,
                run_title=run_title,
                message=job["prompt"],
                persisted_user_content=job["prompt"],
                model=self.default_model,
                workspace_path=None,
                attachments=[],
                execution_auth_mode="autonomous",
                api_key=api_key,
                emit_delta=lambda _delta: None,
                interrupt_check=self.interrupts.checker(session["id"]),
            )
            self.emit_run_event("run_completed", session["id"], turn_id, run_title, "completed")
            self.notify(
                "session/update",
                {
                    "sessionId": session["id"],
                    "update": {"type": "cron_run", "job": job["name"], "message": (run.final_text or "")[:500]},
                },
            )
            return {"ok": True, "sessionId": session["id"]}
        except Exception as error:  # noqa: BLE001
            self.emit_run_event("run_failed", session["id"], turn_id, run_title, "failed")
            return {"ok": False, "error": str(error), "sessionId": session["id"]}

    def _run_chapter(
        self,
        message: str,
        *,
        parent_session_id: str,
        parent_turn_id: str,
        parent_run_title: str,
        provider: Any,
        model: str,
        workspace_path: str | None,
        api_key: str | None,
        auth_mode: str,
        chapter_cap: int,
        call_budget: Any = None,
        provider_name: str = "openai",
        main_api_key: str | None = None,
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
        image_api_key: str | None = None,
        max_mode: bool = False,
        chapter_node: dict[str, Any] | None = None,
        node_sequence_allocator: Any = None,
    ) -> dict[str, Any]:
        """Run one pre-exec chapter as an isolated agent turn (fresh session,
        lower iteration cap, nested in the parent run-graph).

        Transient mid-stream provider drops are retried at the *model-call* level inside
        the agent loop (``allow_partial_stream_retry``), so a single broken node re-runs
        in place instead of discarding the chapter's completed iterations. If the whole
        run still raises, the chapter returns ``failed=True`` and the orchestrator halts.

        When a pre-created chapter_node is supplied, the leaf's nodes nest under it
        and its lifecycle (running/completed/failed) is owned by the orchestrator's
        chapter events; otherwise we create our own subagent node (legacy path)."""
        from .agent_runner import ChildGraphEmitter

        run_id = uuid.uuid4().hex
        child = self.store.create_session(
            title=f"Chapter {message[:40]}", source="chapter", workspace_path=workspace_path, parent_session_id=parent_session_id
        )
        owns_node = chapter_node is None
        if chapter_node is None:
            chapter_node = self.make_run_node(f"chapter-{run_id}", None, 0, "chapter", message[:48], "subagent")
            self.emit_run_event("node_started", parent_session_id, parent_turn_id, parent_run_title, "running", chapter_node)
        linear_node = self.make_run_node(
            f"linear-{run_id}",
            chapter_node["id"],
            node_sequence_allocator() if node_sequence_allocator is not None else 1,
            "Linear 1",
            "direct work",
            "linear",
        )
        self.emit_run_event("node_started", parent_session_id, parent_turn_id, parent_run_title, "running", linear_node)
        child_graph = ChildGraphEmitter(
            self,
            parent_session_id=parent_session_id,
            parent_turn_id=parent_turn_id,
            parent_run_title=parent_run_title,
            subagent_node=chapter_node,
            prefix=f"ch{run_id[:6]}-",
            linear_node=linear_node,
        )
        runner = AgentRunner(
            store=self.store,
            provider=provider,
            graph=child_graph,
            permission_requester=self.request_permission,
            main_requester=self.request_main,
            auxiliary=self.auxiliary,
            permission_policy=self.permissions,
        )
        chapter_message = (
            f"{message}\n\n"
            "Chapter execution limits: each Linear segment may contain at most "
            f"{chapter_cap} direct model calls. If the chapter is not finished after that, "
            "continue automatically in the next Linear segment; do not stop merely because one "
            "Linear segment reached its cap. delegate_task or kanban_* interventions also end "
            "the current Linear segment immediately before direct work continues."
        )
        chapter_iteration_cap = None
        if call_budget is not None:
            try:
                # Let CallBudget produce the graceful budget-exhausted finish on
                # the first iteration after the final allowed model call.
                chapter_iteration_cap = max(1, int(call_budget.remaining) + 1)
            except (AttributeError, TypeError, ValueError):
                chapter_iteration_cap = None
        try:
            run = runner.run(
                session_id=child["id"],
                turn_id=f"chapter-{run_id}",
                run_title="chapter",
                message=chapter_message,
                persisted_user_content=chapter_message,
                model=model,
                workspace_path=workspace_path,
                attachments=[],
                execution_auth_mode=auth_mode,
                api_key=api_key,
                emit_delta=lambda _delta: None,
                interrupt_check=self.interrupts.checker(parent_turn_id),
                max_iterations_override=chapter_iteration_cap,
                call_budget=call_budget,
                linear_segment_llm_limit=chapter_cap,
                provider_name=provider_name,
                main_api_key=main_api_key,
                openai_api_key=openai_api_key,
                anthropic_api_key=anthropic_api_key,
                image_api_key=image_api_key,
                max_mode=max_mode,
                # Chapter output isn't streamed to the UI, so a mid-stream drop can
                # safely retry the same model call instead of failing the chapter.
                allow_partial_stream_retry=True,
            )
            child_graph.complete_active_linear_segment()
            # When we own the node (legacy path) close it here; otherwise the
            # orchestrator's chapter_completed/failed event owns its lifecycle.
            if owns_node:
                self.complete_run_node(chapter_node)
                self.emit_run_event("node_completed", parent_session_id, parent_turn_id, parent_run_title, "running", chapter_node)
            return {"final_text": run.final_text, "interrupted": run.interrupted, "failed": False}
        except Exception as error:  # noqa: BLE001
            child_graph.fail_active_linear_segment(str(error))
            if owns_node:
                self.fail_run_node(chapter_node, str(error))
                self.emit_run_event("node_failed", parent_session_id, parent_turn_id, parent_run_title, "running", chapter_node)
            return {"final_text": f"Chapter failed: {error}", "interrupted": False, "failed": True}

    def _run_eval_turn(
        self,
        instruction: str,
        criteria: list[str],
        output: str,
        *,
        parent_session_id: str,
        parent_turn_id: str,
        parent_run_title: str,
        provider: Any,
        model: str,
        workspace_path: str | None,
        api_key: str | None,
        auth_mode: str,
        chapter_cap: int,
        call_budget: Any,
        provider_name: str,
        main_api_key: str | None,
        openai_api_key: str | None,
        anthropic_api_key: str | None,
        image_api_key: str | None,
        max_mode: bool,
        parent_node: dict[str, Any] | None,
        node_sequence_allocator: Any,
    ) -> dict[str, Any]:
        """Independently evaluate a chapter's output against its success criteria.

        Runs a real tool-using agent turn (so completeness checks can re-inspect the
        source), surfaced as a single ``Chapter eval`` node; the evaluator's own model/
        tool nodes are dropped via _NullGraph. Returns the parsed verdict; any failure to
        run or parse is fail-open (``passed=True``) so a flaky evaluator never wedges a
        chapter."""
        run_id = uuid.uuid4().hex
        child = self.store.create_session(
            title="Chapter eval", source="chapter", workspace_path=workspace_path, parent_session_id=parent_session_id
        )
        eval_node = self.make_run_node(
            f"eval-{run_id}",
            parent_node["id"] if parent_node else None,
            node_sequence_allocator() if node_sequence_allocator is not None else 1,
            "Chapter eval",
            "verifying output against criteria",
            "plan",
        )
        eval_node["status"] = "running"
        self.emit_run_event("node_started", parent_session_id, parent_turn_id, parent_run_title, "running", eval_node)

        eval_iteration_cap = None
        if call_budget is not None:
            try:
                eval_iteration_cap = max(1, int(call_budget.remaining) + 1)
            except (AttributeError, TypeError, ValueError):
                eval_iteration_cap = None
        eval_message = f"{EVAL_SYSTEM}\n\n{build_eval_prompt(instruction, criteria, output)}"
        runner = AgentRunner(
            store=self.store,
            provider=provider,
            graph=_NullGraph(),
            permission_requester=self.request_permission,
            main_requester=self.request_main,
            auxiliary=self.auxiliary,
            permission_policy=self.permissions,
        )
        final_text = ""
        try:
            run = runner.run(
                session_id=child["id"],
                turn_id=f"eval-{run_id}",
                run_title="eval",
                message=eval_message,
                persisted_user_content=eval_message,
                model=model,
                workspace_path=workspace_path,
                attachments=[],
                execution_auth_mode=auth_mode,
                api_key=api_key,
                emit_delta=lambda _delta: None,
                interrupt_check=self.interrupts.checker(parent_turn_id),
                max_iterations_override=eval_iteration_cap,
                call_budget=call_budget,
                linear_segment_llm_limit=chapter_cap,
                provider_name=provider_name,
                main_api_key=main_api_key,
                openai_api_key=openai_api_key,
                anthropic_api_key=anthropic_api_key,
                image_api_key=image_api_key,
                max_mode=max_mode,
                allow_partial_stream_retry=True,
            )
            final_text = run.final_text or ""
        except Exception as error:  # noqa: BLE001 - eval failure must not break the chapter
            eval_node["detail"] = f"eval error: {error}"
        verdict = parse_verdict(final_text)
        verbatim = "passed" if verdict.get("passed") else f"failed: {', '.join(verdict.get('failed_criteria') or []) or 'see evidence'}"
        eval_node["subtitle"] = verbatim[:240]
        eval_node["output"] = (verdict.get("evidence") or final_text or "")[:500]
        self.complete_run_node(eval_node)
        self.emit_run_event("node_completed", parent_session_id, parent_turn_id, parent_run_title, "running", eval_node)
        return verdict

    def get_permissions(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.permissions.snapshot()

    def set_permission(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        params = params or {}
        tool_name = str(params.get("toolName") or "").strip()
        decision = str(params.get("decision") or "").strip()
        if not tool_name:
            raise RpcError(-32602, "toolName is required")
        if decision not in {"allow", "deny", "ask"}:
            raise RpcError(-32602, "decision must be allow, deny, or ask")
        permanent = self.permissions.set_permanent(tool_name, decision)
        return {"toolName": tool_name, "decision": decision, "permanent": permanent}

    def interrupt_chat(self, params: dict[str, Any] | None = None) -> dict[str, Any]:
        session_id = (params or {}).get("sessionId")
        if not session_id:
            raise RpcError(-32602, "sessionId is required")
        requested = self.interrupts.request(str(session_id))
        return {"interrupted": True, "newlyRequested": requested}

    def request_permission(self, payload: dict[str, Any]) -> dict[str, Any]:
        session_id = str(payload.get("sessionId") or "")
        if session_id:
            self.notify(
                "session/update",
                {
                    "sessionId": session_id,
                    "update": {
                        "type": "permission_requested",
                        "event": payload,
                    },
                },
            )
        return self.request_main("permission/request", payload)

    def request_main(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        if method == "clarify/request" and payload.get("sessionId"):
            self.notify(
                "session/update",
                {
                    "sessionId": str(payload["sessionId"]),
                    "update": {
                        "type": "clarification_requested",
                        "event": payload,
                    },
                },
            )
        if self.main_request is None:
            return {"approved": False, "reason": "main process request handler is unavailable"}
        try:
            response = self.main_request(method, payload)
        except Exception as error:
            return {"approved": False, "reason": str(error)}
        if isinstance(response, dict):
            return response
        return {"approved": False, "reason": "invalid main process response"}

    def _notify_session_title(self, session_id: str, session: dict[str, Any] | None) -> None:
        """Push the freshly-set session title to the UI so the sidebar/header swap happens
        as soon as the title worker finishes — not only on the post-turn refresh."""
        title = (session or {}).get("title")
        if not title:
            return
        self.notify(
            "session/update",
            {"sessionId": session_id, "update": {"type": "session_title", "title": title}},
        )

    def _start_inline_title_node(
        self,
        session_id: str,
        turn_id: str,
        provider_name: str,
        model: str,
        api_key: str | None,
        message: str,
        attachments: list[dict[str, Any]],
        title_holder: dict[str, str],
        base_url: str | None = None,
    ) -> None:
        """Spawn a background 'llm' node that asks the user's selected (main) model for a
        short title. It runs on its own provider with a single-message input — never
        touching the agent's conversation, reasoning stream, or the run's critical path —
        and uses the result for BOTH the canvas header (``title_holder``, read live + at
        persistence) and the session title (set once, if still empty).

        reasoning_effort='none' is essential: the main model is a reasoning model, and
        its hidden reasoning tokens are billed against max_output_tokens. Without it the
        whole budget was spent on reasoning and the visible title came back empty. (gpt-5.5
        rejects 'minimal' — supported efforts are none/low/medium/high/xhigh.)
        Best-effort throughout: any failure leaves a heuristic title in place."""

        def worker() -> None:
            node = self.make_run_node("inline-title", None, 0, "title", None, "llm")
            node["input"] = message[:600]
            self.emit_run_event(
                "node_started", session_id, turn_id, title_holder["title"], title_holder.get("status") or "running", node
            )
            try:
                provider = self._create_provider(
                    provider_name=provider_name,
                    model=model,
                    api_key=api_key,
                    base_url=base_url,
                    effort=low_effort_for_model(provider_name),
                )
                response = provider.create_response(
                    input_items=[{"role": "user", "content": message[:4000]}],
                    model=model,
                    tools=None,
                    emit_delta=None,
                    instructions=INLINE_TITLE_SYSTEM,
                    max_output_tokens=INLINE_TITLE_MAX_TOKENS,
                )
                title = clean_inline_title(response.content or "")
                if title:
                    title_holder["title"] = title
                    node["subtitle"] = title
                    node["output"] = title
                # Same main-model title doubles as the session title (first turn only;
                # set_session_title_if_empty is idempotent). Fall back to the heuristic
                # only if the model produced nothing.
                session = self.store.set_session_title_if_empty(
                    session_id,
                    title or make_session_title(session_title_source(message, attachments, "")),
                )
                self._notify_session_title(session_id, session)
                self.complete_run_node(node)
                self._emit_title_node_finished(session_id, turn_id, title_holder, node, failed=False)
            except Exception as error:  # noqa: BLE001 - title is best-effort, never fails the turn
                # Still give the session a (heuristic) title so the sidebar isn't blank.
                try:
                    session = self.store.set_session_title_if_empty(
                        session_id, make_session_title(session_title_source(message, attachments, ""))
                    )
                    self._notify_session_title(session_id, session)
                except Exception:  # noqa: BLE001
                    pass
                self.fail_run_node(node, str(error))
                self._emit_title_node_finished(session_id, turn_id, title_holder, node, failed=True)

        threading.Thread(target=worker, name=f"inline-title-{turn_id[:8]}", daemon=True).start()

    def _emit_title_node_finished(
        self,
        session_id: str,
        turn_id: str,
        title_holder: dict[str, str],
        node: dict[str, Any],
        *,
        failed: bool,
    ) -> None:
        """Finish the inline-title node with the run's CURRENT status. The worker races
        the turn: a hardcoded "running" here used to land after run_completed and drag a
        finished run back to "running" in the UI (stuck Working… + a phantom draft
        bubble). When the run already finished — its graph was persisted without this
        node's terminal state — merge the node into the stored row so a reload shows it
        settled and picks up the refined title."""
        run_status = title_holder.get("status") or "running"
        event_type = "node_failed" if failed else "node_completed"
        self.emit_run_event(event_type, session_id, turn_id, title_holder["title"], run_status, node)
        if run_status not in {"completed", "failed"}:
            return
        # emit_run_event re-seeded a node buffer for this already-persisted turn; drop
        # it so no later persist can shrink the stored graph to this single node.
        self._run_node_buffers.pop(turn_id, None)
        try:
            nodes = [
                item
                for item in self.store.get_run_graph_nodes(session_id, turn_id)
                if item.get("id") != node["id"]
            ]
            nodes.append(node)
            nodes.sort(key=lambda item: (item.get("sequence") or 0))
            self.store.save_run_graph(session_id, turn_id, title_holder["title"], run_status, nodes)
        except Exception:  # noqa: BLE001 - the late re-persist is best-effort
            pass

    def _run_queue_image_edit(
        self,
        *,
        session_id: str,
        turn_id: str,
        message: str,
        attachments: list[dict[str, Any]],
        workspace_path: str | None,
        api_key: str | None,
        title_holder: dict[str, str],
    ) -> dict[str, Any]:
        """A queue follow-up edits the queued image directly via the image API — no agent
        loop. When the user painted a region we send two plain images: the green-marked
        overlay ('masked-overlay.png') and the clean original. The result surfaces live
        through image_edit's artifact event."""
        from .tools.media import image_edit
        from .tools.registry import ToolContext

        persisted_user = message_with_attachment_refs(message, attachments)
        self.store.append_message(session_id, role="user", content=persisted_user, turn_id=turn_id)

        overlay_att = next((item for item in attachments if item.get("name") == "masked-overlay.png"), None)
        images = [item for item in attachments if str(item.get("mimeType") or "").startswith("image/")]
        original = next((item for item in images if item is not overlay_att), None)

        if original is None or not api_key:
            final_text = "No source image was attached." if original is None else "No API key configured."
            self.store.append_message(session_id, role="assistant", content=final_text, finish_reason="stop", turn_id=turn_id)
            self._emit_final_and_complete(session_id, turn_id, title_holder, final_text)
            return {"stopReason": "end_turn", "message": final_text}

        context = ToolContext(
            session_id=session_id,
            workspace_path=workspace_path,
            uploads_root=str((self.data_dir / "uploads").resolve()),
            execution_auth_mode="autonomous",
            turn_id=turn_id,
            data_dir=str(self.data_dir),
            api_key=api_key,
            store=self.store,
            interrupt_check=self.interrupts.checker(turn_id),
            graph=self,
        )
        # CONTEXT ISOLATION (hard requirement): the image API receives ONLY this turn's
        # prompt — never any prior conversation, system prompt, soul.md, or turn history.
        # `message` is exactly the latest user text; nothing else is concatenated in. Do
        # not add conversation context here.
        args: dict[str, Any] = {
            "image": original["path"],
            "prompt": message or "Apply the requested edit.",
            "size": "1024x1024",
        }
        # When painted, also send the green-marked overlay so the model sees where to act.
        if overlay_att:
            args["images"] = [overlay_att["path"]]

        result = image_edit(args, context)
        if result.get("cancelled"):
            final_text = "Image edit was interrupted."
        elif result.get("error"):
            final_text = f"Image edit failed: {result['error']}"
        else:
            final_text = "Done — applied your edit to the marked region." if overlay_att else "Done — applied your edit."
        self.store.append_message(session_id, role="assistant", content=final_text, finish_reason="stop", turn_id=turn_id)
        self._emit_final_and_complete(session_id, turn_id, title_holder, final_text)
        return {"stopReason": "end_turn", "message": final_text}

    def _emit_final_and_complete(self, session_id: str, turn_id: str, title_holder: dict[str, str], final_text: str) -> None:
        self.notify(
            "session/update",
            {"sessionId": session_id, "update": {"type": "final", "message": final_text, "interrupted": False}},
        )
        title_holder["status"] = "completed"
        self.emit_run_event("run_completed", session_id, turn_id, title_holder["title"], "completed")

    def _synthesize_final_answer(
        self,
        *,
        message: str,
        raw_results: str,
        provider_name: str,
        model: str,
        api_key: str | None,
        emit_delta: Callable[[str], None],
        session_id: str,
        turn_id: str,
        run_title: str,
        base_url: str | None = None,
    ) -> str | None:
        """Rewrite the phased run's stitched step summaries into one coherent reply with
        the user's selected model, streaming it to the chat. Emitted as a final 'llm'
        node. Best-effort: returns None on any failure so the caller keeps the stitched
        text."""
        node = self.make_run_node("final-answer", None, 999_999, "write answer", None, "llm")
        self.emit_run_event("node_started", session_id, turn_id, run_title, "running", node)
        try:
            user = (
                f"User's request:\n{message}\n\n"
                f"Raw results from the run (some steps may have failed or been cut off):\n{raw_results}"
            )
            response = self._create_provider(provider_name=provider_name, model=model, api_key=api_key, base_url=base_url).create_response(
                input_items=[{"role": "user", "content": user}],
                model=model,
                tools=None,
                emit_delta=emit_delta,
                instructions=FINAL_SYNTH_SYSTEM,
                max_output_tokens=FINAL_SYNTH_MAX_TOKENS,
            )
            text = (response.content or "").strip()
            node["output"] = text[:500]
            self.complete_run_node(node)
            self.emit_run_event("node_completed", session_id, turn_id, run_title, "running", node)
            return text or None
        except Exception as error:  # noqa: BLE001 - synthesis is best-effort
            self.fail_run_node(node, str(error))
            self.emit_run_event("node_failed", session_id, turn_id, run_title, "running", node)
            return None

    def make_run_node(
        self,
        node_id: str,
        parent_id: str | None,
        sequence: int,
        title: str,
        subtitle: str | None,
        kind: str,
    ) -> dict[str, Any]:
        now = time.time()
        return {
            "id": node_id,
            "parentId": parent_id,
            "sequence": sequence,
            "title": title,
            "subtitle": subtitle,
            "kind": kind,
            "status": "running",
            "startedAt": now,
            "completedAt": None,
            "durationMs": None,
            "detail": None,
        }

    def complete_run_node(self, node: dict[str, Any]) -> None:
        completed_at = time.time()
        node["status"] = "completed"
        node["completedAt"] = completed_at
        started_at = node.get("startedAt")
        if isinstance(started_at, (int, float)):
            node["durationMs"] = int((completed_at - started_at) * 1000)

    def fail_run_node(self, node: dict[str, Any], detail: str) -> None:
        completed_at = time.time()
        node["status"] = "failed"
        node["completedAt"] = completed_at
        node["detail"] = detail
        started_at = node.get("startedAt")
        if isinstance(started_at, (int, float)):
            node["durationMs"] = int((completed_at - started_at) * 1000)

    def emit_run_event(
        self,
        event_type: str,
        session_id: str,
        turn_id: str,
        title: str,
        status: str,
        node: dict[str, Any] | None = None,
    ) -> None:
        # Slim the graph: only LLM-branching + document nodes are tracked. Drop
        # node events of any other kind (orchestrator/context/tools/system/etc.).
        if node is not None and node.get("kind") not in ALLOWED_RUNGRAPH_KINDS:
            return

        # >>> TEMP DIAGNOSTIC (remove after the leaf-timing investigation): record every
        # run-graph event the backend actually emits, with a timestamp, so we can compare
        # "how many leaves the backend sent & when" against what the UI rendered.
        try:
            with open("/tmp/adame_nodes.jsonl", "a", encoding="utf-8") as _fh:
                _fh.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "event": event_type,
                            "turn": turn_id[:8],
                            "node": (node or {}).get("id"),
                            "kind": (node or {}).get("kind"),
                            "node_status": (node or {}).get("status"),
                        }
                    )
                    + "\n"
                )
        except Exception:  # noqa: BLE001 - diagnostic must never break a turn
            pass
        # <<< END TEMP DIAGNOSTIC

        if event_type == "run_started":
            self._run_node_buffers[turn_id] = {}
        if node is not None:
            self._run_node_buffers.setdefault(turn_id, {})[node["id"]] = node

        if event_type in {"run_completed", "run_failed"}:
            self._persist_run_graph(session_id, turn_id, title, status)

        self.notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {
                    "type": "run_graph",
                    "event": {
                        "type": event_type,
                        "sessionId": session_id,
                        "turnId": turn_id,
                        "title": title,
                        "status": status,
                        "node": node,
                        "timestamp": time.time(),
                    },
                },
            },
        )

    def emit_reasoning(self, session_id: str, turn_id: str, node_id: str, delta: str) -> None:
        # Live reasoning-summary stream for an executing ("Working") model node.
        # Tagged with turn + node so the renderer attaches it under the right chapter.
        # Buffered per (turn, node); flushed to the DB once at turn end so it survives
        # a restart while keeping writes to one per turn rather than one per delta.
        buffer = self._reasoning_buffers.setdefault(turn_id, {})
        buffer[node_id] = f"{buffer.get(node_id, '')}{delta}"
        self.notify(
            "session/update",
            {
                "sessionId": session_id,
                "update": {
                    "type": "reasoning_delta",
                    "turnId": turn_id,
                    "nodeId": node_id,
                    "delta": delta,
                },
            },
        )

    def _persist_run_graph(self, session_id: str, turn_id: str, title: str, status: str) -> None:
        nodes_by_id = self._run_node_buffers.pop(turn_id, None)
        if not nodes_by_id:
            return
        nodes = sorted(nodes_by_id.values(), key=lambda item: (item.get("sequence") or 0))
        try:
            self.store.save_run_graph(session_id, turn_id, title, status, nodes)
        except Exception:  # noqa: BLE001 - persistence of the run graph must not break the turn
            pass

    def normalize_attachment_refs(self, attachments: Any) -> list[dict[str, Any]]:
        if not isinstance(attachments, list):
            raise RpcError(-32602, "attachments must be an array")
        if len(attachments) > MAX_ATTACHMENTS_PER_MESSAGE:
            raise RpcError(-32602, ATTACHMENT_LIMIT_ERROR)

        normalized: list[dict[str, Any]] = []
        for attachment in attachments:
            if not isinstance(attachment, dict):
                raise RpcError(-32602, "attachment reference must be an object")
            attachment_id = str(attachment.get("id") or "").strip()
            name = str(attachment.get("name") or "").strip()
            path_value = str(attachment.get("path") or "").strip()
            if not attachment_id or not name or not path_value:
                raise RpcError(-32602, "attachment id, name, and path are required")

            file_path = Path(path_value).resolve()
            if not file_path.is_file():
                raise RpcError(-32602, "attachment file is missing")

            normalized.append(
                {
                    "id": attachment_id,
                    "name": name,
                    "mimeType": str(attachment.get("mimeType") or "application/octet-stream"),
                    "size": int(attachment.get("size") or file_path.stat().st_size),
                    "path": str(file_path),
                }
            )
        return normalized

    def list_skill_config(self, params: dict[str, Any] | None = None) -> dict[str, object]:
        return {"skills": discover_skills_for_config(str(self.data_dir))}

    def create_skill_config_handler(self, params: dict[str, Any] | None = None) -> dict[str, object]:
        params = params or {}
        try:
            return create_skill_config(str(self.data_dir), params.get("name"), params.get("description", ""))
        except ValueError as exc:
            raise RpcError(-32602, str(exc)) from exc
        except KeyError as exc:
            raise RpcError(-32603, str(exc)) from exc

    def import_skill_config_handler(self, params: dict[str, Any] | None = None) -> dict[str, object]:
        params = params or {}
        try:
            return import_skill_config(str(self.data_dir), params.get("path"))
        except ValueError as exc:
            raise RpcError(-32602, str(exc)) from exc
        except KeyError as exc:
            raise RpcError(-32603, str(exc)) from exc

    def update_skill_config_handler(self, params: dict[str, Any] | None = None) -> dict[str, object]:
        params = params or {}
        skill_id = str(params.get("id") or "").strip()
        if not skill_id:
            raise RpcError(-32602, "skill id is required")
        try:
            return update_skill_config(str(self.data_dir), skill_id, params.get("enabled"), params.get("content"))
        except KeyError as exc:
            raise RpcError(-32602, str(exc)) from exc

    def delete_skill_config_handler(self, params: dict[str, Any] | None = None) -> dict[str, object]:
        params = params or {}
        skill_id = str(params.get("id") or "").strip()
        if not skill_id:
            raise RpcError(-32602, "skill id is required")
        try:
            return delete_skill_config(str(self.data_dir), skill_id)
        except ValueError as exc:
            raise RpcError(-32602, str(exc)) from exc
        except KeyError as exc:
            raise RpcError(-32602, str(exc)) from exc

    def restore_default_skill_handler(self, params: dict[str, Any] | None = None) -> dict[str, object]:
        params = params or {}
        skill_id = str(params.get("id") or "").strip()
        if not skill_id:
            raise RpcError(-32602, "skill id is required")
        try:
            return restore_default_skill(str(self.data_dir), skill_id)
        except KeyError as exc:
            raise RpcError(-32602, str(exc)) from exc

    def handle(self, method: str, params: dict[str, Any] | None = None) -> Any:
        handlers: dict[str, Callable[[dict[str, Any] | None], Any]] = {
            "initialize": self.initialize,
            "ping": self.ping,
            "session/list": self.list_sessions,
            "session/new": self.create_session,
            "session/branch": self.branch_session,
            "session/load": self.load_session,
            "session/archive": self.archive_session,
            "session/rename": self.rename_session,
            "session/pin": self.pin_session,
            "session/delete": self.delete_session,
            "settings/get": self.get_setting,
            "settings/set": self.set_setting,
            "execution-auth/get": self.get_execution_auth_mode,
            "execution-auth/set": self.set_execution_auth_mode,
            "tools/list": self.list_tools,
            "tools/status": self.tool_status,
            "tools/configure": self.configure_tool,
            "skills/list-config": self.list_skill_config,
            "skills/create-config": self.create_skill_config_handler,
            "skills/import-config": self.import_skill_config_handler,
            "skills/update-config": self.update_skill_config_handler,
            "skills/delete-config": self.delete_skill_config_handler,
            "skills/restore-default": self.restore_default_skill_handler,
            "process/list": self.list_processes,
            "process/stop": self.stop_process,
            "artifacts/open": self.open_artifact,
            "artifacts/read": self.read_artifact,
            "files/diff": self.file_diff,
            "kanban/list": self.list_kanban,
            "kanban/show": self.show_kanban,
            "kanban/dispatch": self.dispatch_kanban,
            "kanban/run": self.run_kanban,
            "kanban/decompose": self.decompose_kanban,
            "kanban/create-plan": self.create_kanban_plan,
            "attachments/upload": self.upload_attachment,
            "chat/prompt": self.chat_prompt,
            "chat/interrupt": self.interrupt_chat,
            "context/status": self.context_status,
            "run_graph/detail": self.run_graph_detail,
            "memory/list": self.list_memory,
            "memory/delete": self.delete_memory,
            "permissions/get": self.get_permissions,
            "permissions/set": self.set_permission,
            "cron/run-due": self.run_due_cronjobs,
        }
        handler = handlers.get(method)
        if handler is None:
            raise RpcError(-32601, f"Method not found: {method}")
        return handler(params)

    def make_tool_context(self, session_id: Any = None, api_key: Any = None) -> ToolContext:
        workspace_path = None
        normalized_session_id = str(session_id or "tool-status")
        if session_id:
            try:
                loaded = self.store.get_session(str(session_id))["session"]
                workspace_path = loaded.get("workspacePath")
            except KeyError:
                workspace_path = None
        return ToolContext(
            session_id=normalized_session_id,
            workspace_path=workspace_path,
            uploads_root=str((self.data_dir / "uploads").resolve()),
            execution_auth_mode=self.get_execution_auth_mode()["mode"],
            data_dir=str(self.data_dir),
            api_key=normalize_optional_string(api_key) or os.environ.get("OPENAI_API_KEY"),
            permission_requester=self.request_permission,
            main_requester=self.request_main,
            store=self.store,
            permission_policy=self.permissions,
            auxiliary=self.auxiliary,
            provider="openai",
            model=self.default_model,
            main_api_key=normalize_optional_string(api_key) or os.environ.get("OPENAI_API_KEY"),
            openai_api_key=normalize_optional_string(api_key) or os.environ.get("OPENAI_API_KEY"),
            anthropic_api_key=os.environ.get("ANTHROPIC_API_KEY"),
        )


def safe_filename(name: str) -> str:
    cleaned = name.replace("/", "_").replace("\\", "_").replace("\0", "")
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", cleaned).strip(" .")
    return (cleaned or "attachment")[:160]


def normalize_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def clamp_int(value: Any, minimum: int, maximum: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = minimum
    return min(max(number, minimum), maximum)


def json_loads_tool_result(value: str) -> dict[str, Any]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {"success": False, "error": "Tool returned invalid JSON", "raw": value}
    if isinstance(parsed, dict):
        return parsed
    return {"success": False, "error": "Tool returned non-object JSON", "raw": parsed}


def run_title_from_prompt(message: str, attachments: list[dict[str, Any]]) -> str:
    if message:
        compact = re.sub(r"\s+", " ", message).strip()
        return compact[:80]
    if attachments:
        if len(attachments) == 1:
            return f"process {attachments[0]['name']}"
        return f"process {len(attachments)} attachments"
    return "agent turn"


def session_title_source(message: str, attachments: list[dict[str, Any]], final_text: str) -> str:
    if message:
        return message
    if attachments:
        return run_title_from_prompt(message, attachments)
    return final_text


def message_with_attachment_refs(message: str, attachments: list[dict[str, Any]]) -> str:
    if not attachments:
        return message
    lines = [message, "", "Attached files:"] if message else ["Attached files:"]
    lines.extend(f"- {attachment['name']} ({attachment['path']})" for attachment in attachments)
    return "\n".join(lines)


def provider_prompt_with_workspace_and_attachment_refs(
    message: str,
    workspace_path: str | None,
    attachments: list[dict[str, Any]],
) -> str:
    lines = [message] if message else []
    if workspace_path:
        if lines:
            lines.append("")
        lines.extend(
            [
                "Authorized workspace:",
                f"- path: {workspace_path}",
                "Use this as the working directory for workspace-scoped file and shell operations.",
            ]
        )
    if not attachments:
        return "\n".join(lines)
    if lines:
        lines.append("")
    lines.append("Attached files are available on disk. Do not infer their contents without reading them via tools.")
    for attachment in attachments:
        lines.append(
            f"- name: {attachment['name']}; path: {attachment['path']}; mimeType: {attachment['mimeType']}; size: {attachment['size']} bytes"
        )
    return "\n".join(lines)
