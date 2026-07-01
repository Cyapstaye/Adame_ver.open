from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Callable


MAX_TOOL_RESULT_CHARS = 100_000


PermissionRequester = Callable[[dict[str, Any]], dict[str, Any]]
MainRequester = Callable[[str, dict[str, Any]], dict[str, Any]]
ToolHandler = Callable[[dict[str, Any], "ToolContext"], dict[str, Any]]
AvailabilityCheck = Callable[["ToolContext"], tuple[bool, str | None]]


@dataclass(frozen=True)
class ToolContext:
    session_id: str
    workspace_path: str | None
    uploads_root: str
    execution_auth_mode: str
    turn_id: str | None = None
    data_dir: str | None = None
    # Legacy/tool API key: OpenAI-only tools (image generation/editing, TTS,
    # transcription, cheap auxiliary helpers) read this field. Do not put an
    # Anthropic key here, or those tools will send it to OpenAI endpoints.
    api_key: str | None = None
    # OpenAI key for DIRECT-API tools only (image generation/edit, TTS, transcription).
    # These hit api.openai.com, which the "Sign in with ChatGPT" subscription token can
    # NOT reach — so on a dual login (OAuth + key) the LLM routes through OAuth (api_key
    # is None) while this carries the real key so images/audio still work. Never used for
    # provider/LLM routing.
    image_api_key: str | None = None
    permission_requester: PermissionRequester | None = None
    main_requester: MainRequester | None = None
    store: Any = None
    delegation_depth: int = 0
    interrupt_check: Callable[[], bool] | None = None
    graph: Any = None
    run_title: str | None = None
    auxiliary: Any = None
    permission_policy: Any = None
    call_budget: Any = None
    # Main chat provider context, used by delegate_task/subagents so Anthropic
    # conversations stay Anthropic instead of silently falling back to OpenAI.
    provider: str = "openai"
    model: str | None = None
    main_api_key: str | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    max_mode: bool = False


def openai_usable(context: ToolContext) -> bool:
    """True when an OpenAI-backed sub-agent / job can run from this tool context.

    OpenAI work needs EITHER an explicit OpenAI key (``context.api_key``) OR an active
    "Sign in with ChatGPT" subscription — the ambient OAuth token, which OpenAIProvider
    falls back to when built without a key. The legacy ``if not context.api_key`` gates
    only checked for the key and so wrongly blocked delegate_task / kanban / cron on an
    OAuth-only login even though the execution path itself routes fine through OAuth.
    """
    if context.api_key:
        return True
    from ..providers.openai import get_ambient_oauth

    return get_ambient_oauth() is not None


@dataclass(frozen=True)
class ToolEntry:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    mutating: bool = False
    category: str = "general"
    approval: str = "never"
    timeout_seconds: int | None = None
    result_budget: int = MAX_TOOL_RESULT_CHARS
    availability_check: AvailabilityCheck | None = None
    toolset: str = "general"
    # Mutating tools normally run serially, but some (independent network calls
    # that write unique files, e.g. image_generate) are safe to run concurrently.
    parallel_safe: bool = False


class ToolRegistry:
    def __init__(self) -> None:
        self._entries: dict[str, ToolEntry] = {}
        # Bumped on every register so the schema cache auto-invalidates, the way
        self._generation = 0
        self._definitions_cache: dict[tuple[Any, Any, int], list[dict[str, Any]]] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
        mutating: bool = False,
        category: str = "general",
        approval: str | None = None,
        timeout_seconds: int | None = None,
        result_budget: int = MAX_TOOL_RESULT_CHARS,
        availability_check: AvailabilityCheck | None = None,
        toolset: str | None = None,
        parallel_safe: bool = False,
    ) -> None:
        self._entries[name] = ToolEntry(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            mutating=mutating,
            category=category,
            approval=approval or ("ask" if mutating else "never"),
            timeout_seconds=timeout_seconds,
            result_budget=result_budget,
            availability_check=availability_check,
            toolset=toolset or category,
            parallel_safe=parallel_safe,
        )
        self._generation += 1
        self._definitions_cache.clear()

    def has(self, name: str) -> bool:
        return name in self._entries

    def toolsets(self) -> list[str]:
        return sorted({entry.toolset for entry in self._entries.values()})

    def names(self) -> list[str]:
        return sorted(self._entries.keys())

    def subset(self, allowed_names: set[str] | list[str]) -> "ToolRegistry":
        """Return a new registry containing only the named tools that exist here.

        Used to give a child/sub-agent a restricted toolset: the child literally
        never sees disallowed tools in its schema, and dispatch of an omitted tool
        fails as Unknown - enforcement is structural.
        """
        allowed = set(allowed_names)
        child = ToolRegistry()
        for name, entry in self._entries.items():
            if name in allowed:
                child._entries[name] = entry
        child._generation += 1
        return child

    def result_budget(self, name: str) -> int | None:
        entry = self._entries.get(name)
        return entry.result_budget if entry is not None else None

    def is_mutating(self, name: str) -> bool:
        entry = self._entries.get(name)
        return bool(entry.mutating) if entry is not None else True

    def is_parallel_safe(self, name: str) -> bool:
        entry = self._entries.get(name)
        return bool(entry.parallel_safe) if entry is not None else False

    def definitions(
        self,
        enabled_toolsets: list[str] | set[str] | None = None,
        disabled_toolsets: list[str] | set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return Responses-format tool schemas, optionally gated by toolset.

        ``enabled_toolsets=None`` means every toolset is enabled (default). When a
        set is given, only entries whose toolset is in it are returned; entries in
        ``disabled_toolsets`` are always removed. Results are memoized per
        (enabled, disabled, generation) so the agent loop's per-iteration call is
        cheap and auto-invalidates when tools are (de)registered.
        """
        enabled = frozenset(enabled_toolsets) if enabled_toolsets is not None else None
        disabled = frozenset(disabled_toolsets) if disabled_toolsets is not None else None
        cache_key = (enabled, disabled, self._generation)
        cached = self._definitions_cache.get(cache_key)
        if cached is not None:
            return cached

        definitions: list[dict[str, Any]] = []
        for entry in sorted(self._entries.values(), key=lambda item: item.name):
            if enabled is not None and entry.toolset not in enabled:
                continue
            if disabled is not None and entry.toolset in disabled:
                continue
            definitions.append(
                {
                    "type": "function",
                    "name": entry.name,
                    "description": entry.description,
                    "parameters": entry.parameters,
                }
            )
        self._definitions_cache[cache_key] = definitions
        return definitions

    def statuses(self, context: ToolContext | None = None) -> list[dict[str, Any]]:
        statuses: list[dict[str, Any]] = []
        for entry in sorted(self._entries.values(), key=lambda item: item.name):
            available = True
            reason = None
            if context is not None and entry.availability_check is not None:
                try:
                    available, reason = entry.availability_check(context)
                except Exception as error:
                    available = False
                    reason = f"{type(error).__name__}: {error}"
            statuses.append(
                {
                    "name": entry.name,
                    "category": entry.category,
                    "toolset": entry.toolset,
                    "mutating": entry.mutating,
                    "approval": entry.approval,
                    "available": available,
                    "unavailableReason": reason,
                    "timeoutSeconds": entry.timeout_seconds,
                    "resultBudget": entry.result_budget,
                }
            )
        return statuses

    def dispatch(self, name: str, raw_arguments: str, context: ToolContext) -> str:
        entry = self._entries.get(name)
        if entry is None:
            return encode_tool_error(f"Unknown tool: {name}")

        try:
            arguments = json.loads(raw_arguments or "{}")
        except json.JSONDecodeError as error:
            return encode_tool_error(f"Invalid JSON arguments for {name}: {error}")
        if not isinstance(arguments, dict):
            return encode_tool_error(f"Invalid arguments for {name}: expected object")

        started_at = time.monotonic()
        try:
            if entry.availability_check is not None:
                available, reason = entry.availability_check(context)
                if not available:
                    return encode_tool_result(
                        {
                            "success": False,
                            "blocked": True,
                            "error": reason or f"{name} is unavailable",
                            "tool": name,
                        }
                    )
            result = entry.handler(arguments, context)
        except Exception as error:
            result = {"success": False, "error": f"{type(error).__name__}: {error}"}
        duration_ms = int((time.monotonic() - started_at) * 1000)
        result.setdefault("durationMs", duration_ms)
        if "success" not in result:
            result["success"] = "error" not in result
        if result.get("error") and "success" not in result:
            result["success"] = False
        # Non-destructive: return the full encoded result. Oversized outputs are
        # offloaded to disk by the result-storage layer in the agent loop, which
        # has the tool_call id and per-turn context needed to do it well.
        return encode_tool_result(result, budget=None)


def encode_tool_error(message: str, **extra: Any) -> str:
    payload = {"success": False, "error": message}
    payload.update(extra)
    return encode_tool_result(payload)


def encode_tool_result(payload: dict[str, Any], *, budget: int | None = MAX_TOOL_RESULT_CHARS) -> str:
    text = json.dumps(payload, ensure_ascii=False)
    if budget is None or len(text) <= budget:
        return text
    truncated = {
        "success": False,
        "error": "Tool result exceeded size limit and was truncated.",
        "truncated": True,
        "originalChars": len(text),
        "content": text[:budget],
    }
    return json.dumps(truncated, ensure_ascii=False)
