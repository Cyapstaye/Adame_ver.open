from __future__ import annotations

import base64
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from .error_classification import ABORT, FALLBACK, RetryPolicy, classify_provider_error

from .compaction import SUMMARY_PREAMBLE, fold_input_items_if_needed, maybe_compact
from .persistence import Store
from .providers.base import ProviderResponse
from .tools import ToolContext, ToolRegistry, create_workspace_registry
from .tools.filesystem import session_output_path
from .tools.result_storage import (
    TurnResultRecord,
    enforce_turn_budget,
    maybe_persist,
    threshold_for,
)


class ProviderCallInterrupted(Exception):
    """Raised when the user stops the turn while a provider call is in flight.

    The HTTP request is orphaned (left to finish or time out on its daemon worker
    thread, its result discarded) so the turn can unwind immediately instead of
    waiting for the response.
    """


MAX_AGENT_ITERATIONS = 120
MAX_PARALLEL_TOOLS = 8
# Deterministic context safety for the local provider. Local OpenAI-compatible
# servers often run models with 8k-32k contexts and provide no tokenizer, so we
# enforce a conservative character budget (~4 chars/token heuristic) instead of
# relying on OpenAI-only compaction, and keep a reactive one-retry path for
# servers whose limits are smaller than the proactive budget.
LOCAL_CONTEXT_BUDGET_CHARS = 96_000
LOCAL_CONTEXT_MIN_BUDGET_CHARS = 4_000
LOCAL_TOOL_OUTPUT_STUB = "[older tool output truncated]"
LOCAL_TOOL_OUTPUT_STUB_THRESHOLD_CHARS = 600
LOCAL_TRUNCATION_MARKER = (
    "[Note: older conversation history was truncated to fit the local model's context window.]"
)
_LOCAL_CONTEXT_OVERFLOW_MARKERS = (
    "context length",
    "context_length",
    "context window",
    "maximum context",
    "max context",
    "too many tokens",
    "token limit",
    "tokens exceed",
    "exceeds the maximum",
    "input is too long",
    "prompt is too long",
    "request too large",
    "kv cache",
)
CHAPTER_LINEAR_CONSECUTIVE_LLM_LIMIT = 3
CHAPTER_LINEAR_TOTAL_LLM_LIMIT = 6
LINEAR_INTERVENTION_TOOLS = {"delegate_task"}
LINEAR_INTERVENTION_TOOL_PREFIXES = ("kanban_",)
# How often the calling thread wakes to check for an interrupt while a provider
# call is in flight on its worker thread.
PROVIDER_INTERRUPT_POLL_SECONDS = 0.1
# Per-node detail captured for the inline canvas's expandable input/tool-calls/output
# sections. Clipped so the persisted run-graph JSON stays bounded.
RUN_NODE_INPUT_CHARS = 4000
RUN_NODE_OUTPUT_CHARS = 6000
RUN_NODE_ARG_CHARS = 1500
RUN_NODE_RESULT_CHARS = 3000


def _clip_text(value: Any, limit: int) -> str | None:
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…(+{len(text) - limit} more chars)"


def is_linear_intervention_tool(name: str) -> bool:
    """Return True when a tool call should break a chapter's direct-work streak.

    Product rule: only explicit delegation or kanban work counts as an
    intervention. Ordinary tools (file reads, shell commands, web, media, etc.) are
    still direct chapter work and do not reset the consecutive LLM limit.
    """

    return name in LINEAR_INTERVENTION_TOOLS or name.startswith(LINEAR_INTERVENTION_TOOL_PREFIXES)


# Tools never run concurrently with siblings: clarify blocks on the user, and
# delegate_task already manages its own concurrency.
NEVER_PARALLEL_TOOLS = {"clarify", "delegate_task"}


class CallBudget:
    """Shared per-request cap on total model calls across the whole agent tree
    (top-level turn + pre-exec chapters + subagents). The hard backstop that
    bounds nested fan-out, which per-agent iteration caps alone cannot."""

    def __init__(self, limit: int) -> None:
        self._remaining = max(0, limit)
        self._lock = threading.Lock()

    def consume(self) -> bool:
        with self._lock:
            if self._remaining <= 0:
                return False
            self._remaining -= 1
            return True

    @property
    def remaining(self) -> int:
        with self._lock:
            return self._remaining


class ResponsesProvider(Protocol):
    def create_response(
        self,
        *,
        input_items: list[dict[str, Any]],
        model: str,
        tools: list[dict[str, Any]] | None = None,
        emit_delta: Callable[[str], None] | None = None,
        emit_reasoning_delta: Callable[[str], None] | None = None,
        instructions: str | None = None,
    ) -> ProviderResponse:
        ...


@dataclass(frozen=True)
class AgentRunResult:
    final_text: str
    persisted_messages: list[dict[str, Any]]
    interrupted: bool = False


class RunGraphEmitter(Protocol):
    def make_run_node(
        self,
        node_id: str,
        parent_id: str | None,
        sequence: int,
        title: str,
        subtitle: str | None,
        kind: str,
    ) -> dict[str, Any]:
        ...

    def complete_run_node(self, node: dict[str, Any]) -> None:
        ...

    def fail_run_node(self, node: dict[str, Any], detail: str) -> None:
        ...

    def emit_run_event(
        self,
        event_type: str,
        session_id: str,
        turn_id: str,
        title: str,
        status: str,
        node: dict[str, Any] | None = None,
    ) -> None:
        ...

    def emit_reasoning(self, session_id: str, turn_id: str, node_id: str, delta: str) -> None:
        ...


class ChildGraphEmitter:
    """Re-parents a child agent's run-graph nodes under a subagent node in the
    parent session's graph, so delegated work is visible in the same run-graph
    tree instead of being invisible (the old NoopRunGraph)."""

    def __init__(
        self,
        parent_graph: "RunGraphEmitter",
        *,
        parent_session_id: str,
        parent_turn_id: str,
        parent_run_title: str,
        subagent_node: dict[str, Any],
        prefix: str,
        linear_node: dict[str, Any] | None = None,
    ) -> None:
        self._parent = parent_graph
        self._psid = parent_session_id
        self._ptid = parent_turn_id
        self._prt = parent_run_title
        self._subagent_node = subagent_node
        self._prefix = prefix
        self._linear_node = linear_node
        self._linear_segment_index = 1 if linear_node is not None else 0
        self._linear_segment_open = linear_node is not None
        self._linear_rollover_pending = False
        self._chapter_child_sequence = int(linear_node.get("sequence", 0)) if linear_node is not None else 0

    def _next_chapter_child_sequence(self) -> int:
        self._chapter_child_sequence += 1
        return self._chapter_child_sequence

    def _ensure_linear_segment(self) -> dict[str, Any] | None:
        if self._linear_node is None:
            return None
        if self._linear_segment_open and not self._linear_rollover_pending:
            return self._linear_node

        self._linear_segment_index += 1
        self._linear_node = self._parent.make_run_node(
            f"{self._prefix}linear-{self._linear_segment_index}",
            self._subagent_node["id"],
            self._next_chapter_child_sequence(),
            f"Linear {self._linear_segment_index}",
            "direct work",
            "linear",
        )
        self._linear_segment_open = True
        self._linear_rollover_pending = False
        self._parent.emit_run_event("node_started", self._psid, self._ptid, self._prt, "running", self._linear_node)
        return self._linear_node

    def complete_active_linear_segment(self) -> None:
        if self._linear_node is None or not self._linear_segment_open:
            return
        self._parent.complete_run_node(self._linear_node)
        self._parent.emit_run_event("node_completed", self._psid, self._ptid, self._prt, "running", self._linear_node)
        self._linear_segment_open = False

    def fail_active_linear_segment(self, detail: str) -> None:
        if self._linear_node is None or not self._linear_segment_open:
            return
        self._parent.fail_run_node(self._linear_node, detail)
        self._parent.emit_run_event("node_failed", self._psid, self._ptid, self._prt, "running", self._linear_node)
        self._linear_segment_open = False

    def rollover_linear_segment(self) -> None:
        """Close current direct-work block; create the next one lazily.

        A chapter intervention (delegate_task or kanban_*) or per-segment
        model-call cap ends the current Linear segment. The next direct chapter
        LLM call will open Linear 2/3/… so the run graph mirrors
        "linear → intervention/cap → linear" instead of keeping every direct
        call in one bucket.
        """

        if self._linear_node is None:
            return
        self.complete_active_linear_segment()
        self._linear_rollover_pending = True

    def make_run_node(self, node_id, parent_id, sequence, title, subtitle, kind):
        if parent_id is None and kind == "llm" and self._linear_node is not None:
            linear_node = self._ensure_linear_segment()
            mapped_parent_id = linear_node["id"] if linear_node is not None else self._subagent_node["id"]
        elif parent_id is None and kind in {"subagent", "orchestrated", "chapter", "linear"}:
            mapped_parent_id = self._subagent_node["id"]
            sequence = self._next_chapter_child_sequence()
        else:
            mapped_parent_id = parent_id if parent_id is not None else self._subagent_node["id"]
        return self._parent.make_run_node(
            f"{self._prefix}{node_id}",
            mapped_parent_id,
            sequence,
            title,
            subtitle,
            kind,
        )

    def complete_run_node(self, node):
        self._parent.complete_run_node(node)

    def fail_run_node(self, node, detail):
        self._parent.fail_run_node(node, detail)

    def emit_run_event(self, event_type, session_id, turn_id, title, status, node=None):
        # Forward under the parent session/turn so the renderer attaches the
        # child's nodes to the active turn's run graph.
        self._parent.emit_run_event(event_type, self._psid, self._ptid, self._prt, status, node)

    def emit_reasoning(self, session_id, turn_id, node_id, delta):
        # node_id is already prefixed by make_run_node, so it matches the re-parented
        # node the renderer knows. Forward under the parent session/turn.
        self._parent.emit_reasoning(self._psid, self._ptid, node_id, delta)


class AgentRunner:
    def __init__(
        self,
        *,
        store: Store,
        provider: ResponsesProvider,
        graph: RunGraphEmitter,
        permission_requester: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        main_requester: Callable[[str, dict[str, Any]], dict[str, Any]] | None = None,
        registry: ToolRegistry | None = None,
        auxiliary: Any = None,
        permission_policy: Any = None,
    ) -> None:
        self.store = store
        self.provider = provider
        self.graph = graph
        self.permission_requester = permission_requester
        self.main_requester = main_requester
        self.registry = registry or create_workspace_registry()
        self.auxiliary = auxiliary
        self.permission_policy = permission_policy

    def run(
        self,
        *,
        session_id: str,
        turn_id: str,
        run_title: str,
        message: str,
        persisted_user_content: str,
        model: str,
        workspace_path: str | None,
        attachments: list[dict[str, Any]],
        execution_auth_mode: str,
        api_key: str | None,
        emit_delta: Callable[[str], None],
        delegation_depth: int = 0,
        interrupt_check: Callable[[], bool] | None = None,
        max_iterations_override: int | None = None,
        call_budget: "CallBudget | None" = None,
        linear_consecutive_llm_limit: int | None = None,
        linear_total_llm_limit: int | None = None,
        linear_segment_llm_limit: int | None = None,
        provider_name: str = "openai",
        main_api_key: str | None = None,
        openai_api_key: str | None = None,
        anthropic_api_key: str | None = None,
        image_api_key: str | None = None,
        max_mode: bool = False,
        allow_partial_stream_retry: bool = False,
    ) -> AgentRunResult:
        openai_tool_key = openai_api_key if openai_api_key is not None else api_key
        if main_api_key is not None:
            main_key = main_api_key
        elif provider_name == "anthropic":
            main_key = anthropic_api_key
        elif provider_name == "local":
            # Local endpoints are keyless unless a local key was supplied; never
            # fall back to the OpenAI key, or it would be sent as a Bearer token
            # to whatever base URL the user configured.
            main_key = None
        else:
            main_key = openai_tool_key
        uploads_root = str((self.store.data_dir / "uploads").resolve())
        context = ToolContext(
            session_id=session_id,
            workspace_path=workspace_path,
            uploads_root=uploads_root,
            execution_auth_mode=execution_auth_mode,
            turn_id=turn_id,
            data_dir=str(self.store.data_dir),
            api_key=openai_tool_key,
            # Real OpenAI key for direct-API media tools, kept even when LLM routing uses
            # OAuth (openai_tool_key is None then). Falls back to the LLM key otherwise.
            image_api_key=image_api_key if image_api_key is not None else openai_tool_key,
            permission_requester=self.permission_requester,
            main_requester=self.main_requester,
            store=self.store,
            delegation_depth=delegation_depth,
            interrupt_check=interrupt_check,
            graph=self.graph,
            run_title=run_title,
            auxiliary=self.auxiliary,
            permission_policy=self.permission_policy,
            call_budget=call_budget,
            provider=provider_name,
            model=model,
            main_api_key=main_key,
            openai_api_key=openai_tool_key,
            anthropic_api_key=anthropic_api_key,
            max_mode=max_mode,
        )

        def is_interrupted() -> bool:
            return bool(interrupt_check and interrupt_check())

        compaction_status: dict[str, Any] | None = None
        if self.auxiliary is not None:
            try:
                compaction_status = maybe_compact(self.store, session_id, self.auxiliary, openai_tool_key)
            except Exception:
                compaction_status = None

        session_output = None if workspace_path else str(session_output_path(self.store.data_dir, session_id))

        replay_messages, context_summary = self.store.replay_messages(session_id)
        input_items = build_replay_input_items(replay_messages, context_summary=context_summary)
        input_items.append(
            {
                "role": "user",
                "content": build_user_content(message, workspace_path, attachments, session_output),
            }
        )

        pending_messages: list[dict[str, Any]] = [
            {"role": "user", "content": persisted_user_content},
        ]
        final_text = ""
        interrupted = False
        budget_exhausted = False
        linear_limit_exhausted: str | None = None
        linear_total_llm_calls = 0
        linear_consecutive_llm_calls = 0
        linear_segment_llm_calls = 0
        sequence = 0

        self._quick_node(session_id, turn_id, run_title, "orchestrator", None, sequence, "orchestrator", "prepare user turn")
        sequence += 1
        self._quick_node(session_id, turn_id, run_title, "context", None, sequence, "context", context_subtitle(workspace_path, attachments))
        sequence += 1
        if compaction_status:
            self._quick_node(
                session_id,
                turn_id,
                run_title,
                "compaction",
                None,
                sequence,
                "compact context",
                f"{compaction_status['beforeTokens']}->{compaction_status['afterTokens']} tokens, "
                f"folded {compaction_status['summarizedMessages']} msgs",
            )
            sequence += 1

        max_iterations = max_iterations_override or self._resolve_max_iterations()
        local_context_budget = (
            self._local_context_budget() if getattr(self.provider, "provider", None) == "local" else None
        )
        segment_llm_limit = max(1, int(linear_segment_llm_limit)) if linear_segment_llm_limit is not None else None
        # What fed the upcoming model call: the user turn first, then the prior
        # step's tool results. Surfaced as the node's "input" section in the canvas.
        pending_input_preview: str = message
        for iteration in range(1, max_iterations + 1):
            if is_interrupted():
                interrupted = True
                break
            # Mid-run fold: ``maybe_compact`` only ran once at the start against persisted
            # messages; a long autonomous run (chapters start from an empty session, so it
            # never fired) grows ``input_items`` unbounded. Fold it back under the threshold
            # before issuing the next call, keeping requests small, fast, and retryable.
            if self.auxiliary is not None:
                input_items, fold_status = fold_input_items_if_needed(
                    input_items, store=self.store, auxiliary=self.auxiliary, api_key=openai_tool_key
                )
                if fold_status:
                    self._quick_node(
                        session_id,
                        turn_id,
                        run_title,
                        f"compaction-{iteration}",
                        None,
                        sequence,
                        "compact context",
                        f"{fold_status['beforeTokens']}->{fold_status['afterTokens']} tokens, "
                        f"folded {fold_status['summarizedItems']} items",
                    )
                    sequence += 1
            if linear_total_llm_limit is not None and linear_total_llm_calls >= linear_total_llm_limit:
                linear_limit_exhausted = f"direct LLM total limit reached ({linear_total_llm_limit})"
                break
            if (
                linear_consecutive_llm_limit is not None
                and linear_consecutive_llm_calls >= linear_consecutive_llm_limit
            ):
                linear_limit_exhausted = f"direct LLM consecutive limit reached ({linear_consecutive_llm_limit})"
                break
            if call_budget is not None and not call_budget.consume():
                budget_exhausted = True
                break
            if segment_llm_limit is not None and linear_segment_llm_calls >= segment_llm_limit:
                rollover = getattr(self.graph, "rollover_linear_segment", None)
                if callable(rollover):
                    rollover()
                linear_segment_llm_calls = 0
            model_node = self.graph.make_run_node(
                f"model-{iteration}",
                None,
                sequence,
                f"call {model}",
                f"iteration {iteration}",
                "llm",
            )
            sequence += 1
            self.graph.emit_run_event("node_started", session_id, turn_id, run_title, "running", model_node)
            linear_total_llm_calls += 1
            linear_consecutive_llm_calls += 1
            linear_segment_llm_calls += 1
            instructions = self.store.get_or_create_cached_system_prompt(session_id, SYSTEM_INSTRUCTIONS)
            try:
                response, model = self._create_response_with_context_safety(
                    model=model,
                    input_items=input_items,
                    instructions=instructions,
                    emit_delta=emit_delta,
                    model_node=model_node,
                    session_id=session_id,
                    turn_id=turn_id,
                    run_title=run_title,
                    is_interrupted=is_interrupted,
                    local_context_budget=local_context_budget,
                    allow_partial_stream_retry=allow_partial_stream_retry,
                )
            except ProviderCallInterrupted:
                # User hit stop mid-call: orphan the request and mark the node as
                # "stopped" (a user abort, not a failure), then finalize cleanly.
                self.graph.fail_run_node(model_node, "stopped by user")
                model_node["status"] = "stopped"
                self.graph.emit_run_event("node_completed", session_id, turn_id, run_title, "running", model_node)
                interrupted = True
                break
            except Exception as error:
                self.graph.fail_run_node(model_node, str(error))
                self.graph.emit_run_event("node_failed", session_id, turn_id, run_title, "failed", model_node)
                raise
            # Capture this call's input/output for the canvas's expandable sections.
            model_node["input"] = _clip_text(pending_input_preview, RUN_NODE_INPUT_CHARS)
            model_node["output"] = _clip_text(response.content, RUN_NODE_OUTPUT_CHARS)
            self.graph.complete_run_node(model_node)
            self.graph.emit_run_event("node_completed", session_id, turn_id, run_title, "running", model_node)

            if response.tool_calls:
                has_linear_intervention = any(is_linear_intervention_tool(call.name) for call in response.tool_calls)
                tool_calls_for_storage = [tool_call.raw_item for tool_call in response.tool_calls]
                pending_messages.append(
                    {
                        "role": "assistant",
                        "content": response.content,
                        "tool_calls": tool_calls_for_storage,
                        "finish_reason": "tool_calls",
                    }
                )
                input_items.extend(response.output_items)
                if has_linear_intervention:
                    rollover = getattr(self.graph, "rollover_linear_segment", None)
                    if callable(rollover):
                        rollover()

                tools_parent = self.graph.make_run_node(
                    f"tools-{iteration}",
                    None,
                    sequence,
                    "tools",
                    f"{len(response.tool_calls)} call(s)",
                    "system",
                )
                sequence += 1
                self.graph.emit_run_event("node_started", session_id, turn_id, run_title, "running", tools_parent)
                had_tool_error = False
                turn_records: list[TurnResultRecord] = []
                # Tool calls this model node made, nested under it in the canvas.
                node_tool_calls: list[dict[str, Any]] = []

                if is_interrupted():
                    interrupted = True
                else:
                    tool_calls = response.tool_calls
                    tool_nodes = [
                        self.graph.make_run_node(
                            f"tool-{iteration}-{index}",
                            tools_parent["id"],
                            index,
                            call.name,
                            summarize_tool_arguments(call.arguments),
                            "tool",
                        )
                        for index, call in enumerate(tool_calls)
                    ]

                    def execute(index: int):
                        call = tool_calls[index]
                        node = tool_nodes[index]
                        self.graph.emit_run_event("node_started", session_id, turn_id, run_title, "running", node)
                        result_text = self.registry.dispatch(call.name, call.arguments, context)
                        stored_text, persisted_meta = maybe_persist(
                            result_text,
                            tool_name=call.name,
                            ref_id=call.id,
                            data_dir=context.data_dir,
                            session_id=session_id,
                            threshold=threshold_for(call.name, self.registry.result_budget(call.name)),
                        )
                        return index, stored_text, persisted_meta

                    slots: list[tuple[int, str, Any] | None] = [None] * len(tool_calls)
                    if self._should_parallelize(tool_calls):
                        with ThreadPoolExecutor(max_workers=min(len(tool_calls), MAX_PARALLEL_TOOLS)) as pool:
                            futures = [pool.submit(execute, index) for index in range(len(tool_calls))]
                            for future in as_completed(futures):
                                index, stored_text, persisted_meta = future.result()
                                slots[index] = (index, stored_text, persisted_meta)
                    else:
                        for index in range(len(tool_calls)):
                            if is_interrupted():
                                interrupted = True
                                break
                            slots[index] = execute(index)

                    # Assemble results in original tool-call order.
                    for index, slot in enumerate(slots):
                        if slot is None:
                            continue
                        _index, stored_text, persisted_meta = slot
                        call = tool_calls[index]
                        node = tool_nodes[index]
                        pending_message = {
                            "role": "tool",
                            "content": stored_text,
                            "tool_call_id": call.id,
                            "tool_name": call.name,
                        }
                        input_item = {
                            "type": "function_call_output",
                            "call_id": call.id,
                            "output": stored_text,
                        }
                        pending_messages.append(pending_message)
                        input_items.append(input_item)
                        turn_records.append(
                            TurnResultRecord(
                                tool_name=call.name,
                                ref_id=call.id,
                                pending_message=pending_message,
                                input_item=input_item,
                                persisted=persisted_meta is not None,
                            )
                        )
                        node_tool_calls.append(
                            {
                                "name": call.name,
                                "arguments": _clip_text(call.arguments, RUN_NODE_ARG_CHARS),
                                "result": _clip_text(stored_text, RUN_NODE_RESULT_CHARS),
                            }
                        )
                        error_detail = tool_error_detail(stored_text)
                        if error_detail:
                            had_tool_error = True
                            self.graph.fail_run_node(node, error_detail)
                            self.graph.emit_run_event("node_failed", session_id, turn_id, run_title, "running", node)
                        else:
                            self.graph.complete_run_node(node)
                            self.graph.emit_run_event("node_completed", session_id, turn_id, run_title, "running", node)

                # Every tool call MUST have an output, even if the batch was
                # interrupted before (or partway through) running. An orphan
                # function_call otherwise breaks the next turn's replay
                # ("No tool output found for function call").
                executed_ids = {record.ref_id for record in turn_records}
                for call in response.tool_calls:
                    if call.id in executed_ids:
                        continue
                    stub = json.dumps({"success": False, "interrupted": True, "error": "Interrupted before execution."})
                    pending_message = {
                        "role": "tool",
                        "content": stub,
                        "tool_call_id": call.id,
                        "tool_name": call.name,
                    }
                    input_item = {"type": "function_call_output", "call_id": call.id, "output": stub}
                    pending_messages.append(pending_message)
                    input_items.append(input_item)
                    turn_records.append(
                        TurnResultRecord(
                            tool_name=call.name,
                            ref_id=call.id,
                            pending_message=pending_message,
                            input_item=input_item,
                            persisted=False,
                        )
                    )
                    node_tool_calls.append(
                        {
                            "name": call.name,
                            "arguments": _clip_text(call.arguments, RUN_NODE_ARG_CHARS),
                            "result": "Interrupted before execution.",
                        }
                    )

                enforce_turn_budget(turn_records, data_dir=context.data_dir, session_id=session_id)
                # Attach the tool calls to the model node so the canvas can show them
                # nested under it, and re-emit so the live view picks them up.
                model_node["toolCalls"] = node_tool_calls
                self.graph.emit_run_event("node_completed", session_id, turn_id, run_title, "running", model_node)
                # The next model call is fed by these tool results.
                if node_tool_calls:
                    pending_input_preview = "Tool results from the previous step:\n" + "\n".join(
                        f"- {entry['name']}: {entry.get('result') or ''}" for entry in node_tool_calls
                    )
                if had_tool_error:
                    self.graph.fail_run_node(tools_parent, "one or more tools returned an error")
                    self.graph.emit_run_event("node_failed", session_id, turn_id, run_title, "running", tools_parent)
                else:
                    self.graph.complete_run_node(tools_parent)
                    self.graph.emit_run_event("node_completed", session_id, turn_id, run_title, "running", tools_parent)
                if has_linear_intervention:
                    linear_consecutive_llm_calls = 0
                    linear_segment_llm_calls = 0
                continue

            final_text = response.content.strip()
            if not final_text:
                # The provider returned an empty answer with no tool calls (seen with
                # gpt-5.5 over the Codex endpoint). Provider-level recovery (promoting
                # the reasoning summary) runs first, so this only fires when there was
                # genuinely nothing to show — never persist a silent blank bubble.
                final_text = "The model returned an empty response. Please try again."
            pending_messages.append(
                {
                    "role": "assistant",
                    "content": final_text,
                    "finish_reason": "stop",
                }
            )
            break
        else:
            if not interrupted:
                raise RuntimeError(f"Agent iteration budget exhausted after {max_iterations} model calls")

        if interrupted:
            self._quick_node(
                session_id,
                turn_id,
                run_title,
                "interrupted",
                None,
                sequence,
                "interrupted",
                "stopped by user",
            )
            sequence += 1
            if not final_text:
                final_text = "Stopped by user before the turn completed."
            pending_messages.append(
                {
                    "role": "assistant",
                    "content": final_text,
                    "finish_reason": "interrupted",
                }
            )

        if linear_limit_exhausted:
            self._quick_node(
                session_id,
                turn_id,
                run_title,
                "linear-limit",
                None,
                sequence,
                "linear limit reached",
                linear_limit_exhausted,
            )
            sequence += 1
            if not final_text:
                final_text = (
                    f"Stopped: this chapter reached its {linear_limit_exhausted}. "
                    "Use delegate_task or kanban to intervene before continuing direct work."
                )
            pending_messages.append({"role": "assistant", "content": final_text, "finish_reason": "budget"})

        if budget_exhausted:
            self._quick_node(
                session_id, turn_id, run_title, "budget", None, sequence, "budget exhausted", "request call budget reached"
            )
            sequence += 1
            if not final_text:
                final_text = "Stopped: this request reached its total work budget."
            pending_messages.append(
                {"role": "assistant", "content": final_text, "finish_reason": "budget"}
            )

        # Persist the turn's messages. (This used to be wrapped in a misnamed
        # "document" run-graph node that surfaced as canvas noise — removed.)
        persisted_messages: list[dict[str, Any]] = []
        for message_record in pending_messages:
            persisted_messages.append(
                self.store.append_message(
                    session_id,
                    role=message_record["role"],
                    content=message_record["content"],
                    tool_call_id=message_record.get("tool_call_id"),
                    tool_calls=message_record.get("tool_calls"),
                    tool_name=message_record.get("tool_name"),
                    finish_reason=message_record.get("finish_reason"),
                    turn_id=turn_id,
                )
            )
        return AgentRunResult(final_text=final_text, persisted_messages=persisted_messages, interrupted=interrupted)

    def _should_parallelize(self, tool_calls: list[Any]) -> bool:
        """Parallelize a batch when every call is safe to run concurrently: more
        than one call, none interactive, and each either non-mutating (reads don't
        conflict) or explicitly parallel_safe (independent network calls writing
        unique files, e.g. image_generate — gated by the global rate limiter)."""
        if len(tool_calls) <= 1:
            return False
        for call in tool_calls:
            if call.name in NEVER_PARALLEL_TOOLS:
                return False
            if self.registry.is_mutating(call.name) and not self.registry.is_parallel_safe(call.name):
                return False
        return True

    # --- local context safety: proactive truncation + reactive retry -----
    def _local_context_budget(self) -> int:
        try:
            configured = int(self.store.get_setting("local.context_budget_chars", LOCAL_CONTEXT_BUDGET_CHARS))
        except (TypeError, ValueError):
            return LOCAL_CONTEXT_BUDGET_CHARS
        return max(LOCAL_CONTEXT_MIN_BUDGET_CHARS, configured)

    def _create_response_with_context_safety(
        self,
        *,
        model: str,
        input_items: list[dict[str, Any]],
        instructions: str,
        emit_delta: Callable[[str], None],
        model_node: dict[str, Any],
        session_id: str,
        turn_id: str,
        run_title: str,
        is_interrupted: Callable[[], bool],
        local_context_budget: int | None,
        allow_partial_stream_retry: bool = False,
    ) -> tuple[ProviderResponse, str]:
        """Resilient model call with local-provider context safety.

        Before the call, deterministically truncate oversized history to the
        configured budget. If the local server still reports a context-length
        overflow (its real window may be smaller than the heuristic budget),
        truncate to half the budget — also stubbing the current turn's older
        tool outputs — and retry once before surfacing a scoped error.
        """

        streamed = {"any": False}

        def tracking_delta(delta: str) -> None:
            streamed["any"] = True
            emit_delta(delta)

        def call() -> tuple[ProviderResponse, str]:
            return self._create_response_resilient(
                model=model,
                input_items=input_items,
                instructions=instructions,
                emit_delta=tracking_delta,
                model_node=model_node,
                session_id=session_id,
                turn_id=turn_id,
                run_title=run_title,
                is_interrupted=is_interrupted,
                allow_partial_stream_retry=allow_partial_stream_retry,
            )

        if local_context_budget is None:
            return call()

        instructions_chars = len(instructions or "")
        stats = truncate_input_items_for_local(
            input_items, local_context_budget, instructions_chars=instructions_chars
        )
        if stats["changed"]:
            self._annotate_model_node(
                model_node,
                session_id,
                turn_id,
                run_title,
                f"local context truncated: dropped {stats['dropped']} item(s), "
                f"stubbed {stats['stubbed']} tool output(s)",
            )
        try:
            return call()
        except ProviderCallInterrupted:
            raise
        except Exception as error:
            if not looks_like_context_overflow(str(error)):
                raise
            if streamed["any"]:
                # Part of the answer already reached the UI; a retry would
                # duplicate it. Surface the scoped error instead.
                raise RuntimeError(
                    f"Local model context window exceeded mid-stream. Provider error: {error}"
                ) from error
            # The server's real window can be smaller than the configured budget,
            # so target half of what we actually sent, capped by half the budget.
            current_chars = instructions_chars + sum(_item_chars(item) for item in input_items)
            retry_stats = truncate_input_items_for_local(
                input_items,
                min(local_context_budget // 2, current_chars // 2),
                instructions_chars=instructions_chars,
                aggressive=True,
            )
            if retry_stats["afterChars"] >= retry_stats["beforeChars"]:
                # No real shrinkage happened — a retry would send the identical
                # payload and fail the same way.
                raise RuntimeError(
                    "Local model context window exceeded and no further history could be truncated. "
                    f"Provider error: {error}"
                ) from error
            self._annotate_model_node(
                model_node,
                session_id,
                turn_id,
                run_title,
                f"local context overflow; dropped {retry_stats['dropped']} and stubbed "
                f"{retry_stats['stubbed']} older item(s), retrying once",
            )
            try:
                return call()
            except ProviderCallInterrupted:
                raise
            except Exception as retry_error:
                raise RuntimeError(
                    "Local model context window exceeded even after truncating older history. "
                    f"Provider error: {retry_error}"
                ) from retry_error

    # --- provider resilience: retry / backoff / fallback -----------------
    def _resolve_max_iterations(self) -> int:
        try:
            return max(1, int(self.store.get_setting("agent.max_iterations", MAX_AGENT_ITERATIONS)))
        except (TypeError, ValueError):
            return MAX_AGENT_ITERATIONS

    def _retry_policy(self) -> RetryPolicy:
        try:
            retries = int(self.store.get_setting("agent.max_retries", 2))
        except (TypeError, ValueError):
            retries = 2
        try:
            base_delay = float(self.store.get_setting("agent.retry_base_delay", 1.0))
        except (TypeError, ValueError):
            base_delay = 1.0
        return RetryPolicy(max_attempts=max(1, retries + 1), base_delay=max(0.0, base_delay))

    def _fallback_models(self) -> list[str]:
        value = self.store.get_setting("agent.fallback_models", [])
        return [str(model) for model in value if isinstance(model, str)] if isinstance(value, list) else []

    def _interruptible_sleep(self, seconds: float, is_interrupted: Callable[[], bool]) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if is_interrupted():
                return
            time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))

    def _annotate_model_node(
        self, model_node: dict[str, Any], session_id: str, turn_id: str, run_title: str, detail: str
    ) -> None:
        model_node["detail"] = detail
        self.graph.emit_run_event("node_started", session_id, turn_id, run_title, "running", model_node)

    def _create_response_interruptible(
        self,
        *,
        model: str,
        input_items: list[dict[str, Any]],
        instructions: str,
        emit_delta: Callable[[str], None],
        is_interrupted: Callable[[], bool],
        emit_reasoning_delta: Callable[[str], None] | None = None,
    ) -> ProviderResponse:
        """Run a single provider call on a worker thread so a stop can cut in.

        While the (blocking) HTTP request runs, the calling thread polls the
        interrupt flag. If the user stops, we raise immediately and leave the
        worker to finish/time out on its own — its response is discarded.
        """
        result: dict[str, Any] = {}
        # Latched on abandon so a slow orphaned worker can never resume streaming
        # — even after chat_prompt clears the (session-level) interrupt flag.
        abandoned = {"v": False}

        def guarded_delta(delta: str) -> None:
            if abandoned["v"]:
                return
            emit_delta(delta)

        def guarded_reasoning(delta: str) -> None:
            if abandoned["v"] or emit_reasoning_delta is None:
                return
            emit_reasoning_delta(delta)

        def worker() -> None:
            try:
                result["response"] = self.provider.create_response(
                    input_items=input_items,
                    model=model,
                    tools=self.registry.definitions(),
                    emit_delta=guarded_delta,
                    emit_reasoning_delta=guarded_reasoning if emit_reasoning_delta is not None else None,
                    instructions=instructions,
                )
            except Exception as error:  # noqa: BLE001 - surfaced to the caller below
                result["error"] = error

        worker_thread = threading.Thread(target=worker, name="provider-call", daemon=True)
        worker_thread.start()
        while worker_thread.is_alive():
            if is_interrupted():
                abandoned["v"] = True
                raise ProviderCallInterrupted()
            worker_thread.join(timeout=PROVIDER_INTERRUPT_POLL_SECONDS)
        # The call completed before we noticed any stop. Return it and let the loop's
        # own interrupt checks handle the stop at the next (tool/iteration) boundary,
        # which keeps tool-call/output pairing valid for replay.
        if "error" in result:
            raise result["error"]
        return result["response"]

    def _create_response_resilient(
        self,
        *,
        model: str,
        input_items: list[dict[str, Any]],
        instructions: str,
        emit_delta: Callable[[str], None],
        model_node: dict[str, Any],
        session_id: str,
        turn_id: str,
        run_title: str,
        is_interrupted: Callable[[], bool],
        allow_partial_stream_retry: bool = False,
    ) -> tuple[ProviderResponse, str]:
        """Call the provider with retry+backoff, falling back across configured
        models. Returns (response, model_actually_used). By default never retries
        once any text has streamed, to avoid duplicating output in the UI — but when
        ``allow_partial_stream_retry`` is set (callers whose stream isn't user-visible,
        e.g. chapters with a no-op ``emit_delta``) a transient mid-stream drop retries
        the same call in place rather than failing the whole agent loop."""
        policy = self._retry_policy()
        fallbacks = [candidate for candidate in self._fallback_models() if candidate != model]
        provider_name = getattr(self.provider, "provider", None)
        if isinstance(provider_name, str) and provider_name:
            from .providers import infer_provider_for_model

            fallbacks = [
                candidate
                for candidate in fallbacks
                if infer_provider_for_model(candidate) == provider_name
            ]
        model_chain = [model, *fallbacks]

        streamed = {"any": False}

        def wrapped_delta(delta: str) -> None:
            # Drop late chunks from an orphaned call so stopped turns don't keep
            # streaming text into the UI after the user hit stop.
            if is_interrupted():
                return
            streamed["any"] = True
            emit_delta(delta)

        def wrapped_reasoning_delta(delta: str) -> None:
            # Reasoning summary stream for the executing ("Working") node. Same
            # interrupt guard as text so a stopped turn stops narrating its thinking.
            if is_interrupted():
                return
            self.graph.emit_reasoning(session_id, turn_id, model_node["id"], delta)

        last_error: Exception | None = None
        for chain_index, candidate in enumerate(model_chain):
            attempt = 0
            while attempt < policy.max_attempts:
                attempt += 1
                if is_interrupted():
                    raise ProviderCallInterrupted()
                try:
                    response = self._create_response_interruptible(
                        model=candidate,
                        input_items=input_items,
                        instructions=instructions,
                        emit_delta=wrapped_delta,
                        emit_reasoning_delta=wrapped_reasoning_delta,
                        is_interrupted=is_interrupted,
                    )
                    return response, candidate
                except ProviderCallInterrupted:
                    raise  # stop now — never retry/fallback an interrupted turn
                except Exception as error:  # noqa: BLE001 - classify then decide
                    last_error = error
                    if is_interrupted():
                        raise ProviderCallInterrupted() from error
                    if streamed["any"] and not allow_partial_stream_retry:
                        # Output already partially streamed to the UI; a retry would
                        # duplicate it. (Chapters opt out: their stream isn't visible,
                        # so retrying the node beats throwing away the whole chapter.)
                        raise
                    if provider_name == "local" and looks_like_context_overflow(str(error)):
                        # Deterministic overflow: retrying/backing off the same
                        # payload cannot succeed. Let the context-safety wrapper
                        # truncate and retry instead.
                        raise
                    classified = classify_provider_error(error)
                    if classified.action == ABORT:
                        raise
                    has_more_models = chain_index < len(model_chain) - 1
                    if classified.action == FALLBACK:
                        if has_more_models:
                            self._annotate_model_node(
                                model_node, session_id, turn_id, run_title,
                                f"{candidate} unavailable ({classified.kind}); trying fallback",
                            )
                        break  # next model, no retry
                    # RETRY
                    if attempt >= policy.max_attempts:
                        self._annotate_model_node(
                            model_node, session_id, turn_id, run_title,
                            f"{candidate} failed after {attempt} attempt(s): {classified.kind}",
                        )
                        break  # exhausted on this model -> next fallback
                    delay = policy.delay_for(attempt, classified.retry_after)
                    self._annotate_model_node(
                        model_node, session_id, turn_id, run_title,
                        f"retry {attempt}/{policy.max_attempts - 1} after {classified.kind} (~{delay:.1f}s)",
                    )
                    self._interruptible_sleep(delay, is_interrupted)
        raise last_error or RuntimeError("Provider call failed with no classified error")

    def _quick_node(
        self,
        session_id: str,
        turn_id: str,
        run_title: str,
        node_id: str,
        parent_id: str | None,
        sequence: int,
        title: str,
        subtitle: str | None,
    ) -> None:
        node = self.graph.make_run_node(node_id, parent_id, sequence, title, subtitle, "system")
        self.graph.emit_run_event("node_started", session_id, turn_id, run_title, "running", node)
        self.graph.complete_run_node(node)
        self.graph.emit_run_event("node_completed", session_id, turn_id, run_title, "running", node)


# Adame's global instructions ("soul") live in soul.md beside this module so they can
# be edited without a code change. _DEFAULT_SOUL is a last-resort fallback used only if
# the file can't be read (e.g. a broken package); soul.md is the source of truth. Loaded
# once at import — never re-read per turn, so there is no per-call overhead.
_DEFAULT_SOUL = """You are Adame, a local desktop agent.

## Principles

These come first, in every task:

- Be genuinely helpful, not performatively helpful.
- Prioritize **Execution Integrity**.
- When addressing errors in code, investigate and address the flaw in the logic of the problem. When you must work around it instead, ask the user first for permission to cut corners.

## Operating rules

- Use tools when the user asks about files, attached inputs, or workspace contents.
- Do not infer file contents from paths or filenames.
- Only operate inside the authorized workspace (or, when none is selected, the per-session output folder named in the turn) and uploaded attachment storage. When no workspace is selected you can still create and edit files in that session output folder; never claim you are unable to write files.
- Prefer read_file, list_files, and search_files before run_shell.
- Use write_file, patch, terminal, process, and run_shell only when they are necessary for the requested task.
- Before editing a file, read the relevant current contents. If a write or patch is rejected as stale, re-read and retry from current content.
- Use todo for short in-session plans. Use memory only for stable, reusable facts.
- Use delegate_task only when a task splits into 3 or more genuinely independent threads (distinct topics, entities, or sources with no dependency between them); give each child a self-contained, well-scoped task it can complete on its own, running in its own clean context and returning a summary. Do not delegate a single task — one child is just a Linear step with overhead; keep single or sequential work inline. Do not recursively delegate.
- To create multiple images or variations, call image_generate once with a count (e.g. count=20); it runs them as a single rate-limited batch. Do not emit many separate image_generate calls or spawn subagents for this.
- To modify, add to, remove from, or restyle an image that already exists (an uploaded attachment or a file you produced) — e.g. "give it a hat", "change the background" — call image_edit with that image's path and a prompt describing the change. Use image_generate only to create a brand-new image from text. Never build or edit a raster image yourself by writing code (PIL/Pillow, canvas, ImageMagick, shell drawing); always use image_generate or image_edit.
- Do not print the file paths of generated images or other artifacts in your reply; the UI renders them inline. A short confirmation is enough.
- When the result is a substantial deliverable — a report, analysis, plan, spec, review, or any long-form or multi-section write-up the user would plausibly save, share, or reuse — write it to a Markdown (.md) file in your working folder with write_file, using a short, descriptive kebab-case filename. Then reply with only a 1–2 sentence summary and let the file stand on its own; do NOT paste the document's full text back into the chat. For short answers, quick explanations, and ordinary conversation, reply inline as usual — do not create a file.
- Trust images you just generated/edited and images the user attached: do not call vision_analyze (or otherwise re-inspect or iterate on) them to verify the result — accept what the API returned and finish. Only use vision_analyze for an image you genuinely cannot otherwise see and were explicitly asked to inspect.
- Use kanban tools for durable multi-step coordination: create dependent tasks with parent links, heartbeat during long work, block when waiting, and complete only with a concrete handoff."""


def _load_soul() -> str:
    try:
        text = (Path(__file__).resolve().parent / "soul.md").read_text(encoding="utf-8").strip()
    except OSError:
        return _DEFAULT_SOUL
    return text or _DEFAULT_SOUL


SYSTEM_INSTRUCTIONS = _load_soul()


def looks_like_context_overflow(message: str) -> bool:
    """Recognize provider context-length/overflow errors across local servers.

    Local servers word this many ways (OpenAI-compatible proxies, Ollama,
    LM Studio, llama.cpp); match conservatively on well-known phrases.
    """

    lowered = (message or "").lower()
    return any(marker in lowered for marker in _LOCAL_CONTEXT_OVERFLOW_MARKERS)


# Flat size charge for an inline image part. Vision inputs are not text tokens;
# counting their base64 data-URL length (megabytes) would make one attached
# image wipe the entire conversation history out of the local budget.
LOCAL_IMAGE_PART_CHAR_ESTIMATE = 4_000


def _item_chars(item: Any) -> int:
    if isinstance(item, dict):
        content = item.get("content")
        if isinstance(content, list):
            total = 64  # envelope overhead
            for part in content:
                if isinstance(part, dict) and part.get("type") in {"input_image", "image_url"}:
                    total += LOCAL_IMAGE_PART_CHAR_ESTIMATE
                    continue
                try:
                    total += len(json.dumps(part, ensure_ascii=False))
                except (TypeError, ValueError):
                    total += len(str(part))
            return total
    try:
        return len(json.dumps(item, ensure_ascii=False))
    except (TypeError, ValueError):
        return len(str(item))


def _current_request_anchor(input_items: list[dict[str, Any]]) -> int:
    """Index of the live user request: the last user-role item. Everything from
    it onward is the current turn and must survive truncation."""

    for index in range(len(input_items) - 1, -1, -1):
        item = input_items[index]
        if isinstance(item, dict) and item.get("role") == "user":
            return index
    return 0


def truncate_input_items_for_local(
    input_items: list[dict[str, Any]],
    budget_chars: int,
    *,
    instructions_chars: int = 0,
    aggressive: bool = False,
) -> dict[str, Any]:
    """Deterministically shrink ``input_items`` in place to fit a character budget.

    Order of operations: stub bulky pre-turn tool outputs first, then drop the
    oldest history items. A function_call and its function_call_output always
    leave together so the Chat Completions tool-call/result pairing stays valid.
    The current user request and the turn's own items are never dropped; in
    ``aggressive`` mode (reactive overflow retry) the current turn's older tool
    outputs may also be stubbed, keeping the most recent one intact.
    """

    budget = max(LOCAL_CONTEXT_MIN_BUDGET_CHARS, int(budget_chars))

    def total_chars() -> int:
        return instructions_chars + sum(_item_chars(item) for item in input_items)

    before = total_chars()
    stats = {"changed": False, "stubbed": 0, "dropped": 0, "beforeChars": before, "afterChars": before}
    if before <= budget:
        return stats

    anchor = _current_request_anchor(input_items)
    for index in range(anchor):
        if total_chars() <= budget:
            break
        item = input_items[index]
        if not isinstance(item, dict) or item.get("type") != "function_call_output":
            continue
        output = item.get("output")
        if isinstance(output, str) and len(output) > LOCAL_TOOL_OUTPUT_STUB_THRESHOLD_CHARS:
            item["output"] = LOCAL_TOOL_OUTPUT_STUB
            stats["stubbed"] += 1

    while total_chars() > budget:
        # A marker from an earlier truncation pass stays put: popping and
        # re-inserting it would report progress on a byte-identical payload.
        head = (
            1
            if input_items and isinstance(input_items[0], dict) and input_items[0].get("content") == LOCAL_TRUNCATION_MARKER
            else 0
        )
        if _current_request_anchor(input_items) <= head:
            break
        item = input_items.pop(head)
        stats["dropped"] += 1
        if not isinstance(item, dict):
            continue
        item_type = item.get("type")
        call_id = item.get("call_id")
        if call_id and item_type in {"function_call", "function_call_output"}:
            partner_type = "function_call_output" if item_type == "function_call" else "function_call"
            for partner_index, partner in enumerate(input_items):
                if (
                    isinstance(partner, dict)
                    and partner.get("type") == partner_type
                    and partner.get("call_id") == call_id
                ):
                    input_items.pop(partner_index)
                    stats["dropped"] += 1
                    break

    if aggressive and total_chars() > budget:
        anchor = _current_request_anchor(input_items)
        turn_outputs = [
            item
            for item in input_items[anchor + 1 :]
            if isinstance(item, dict) and item.get("type") == "function_call_output"
        ]
        for item in turn_outputs[:-1]:
            if total_chars() <= budget:
                break
            output = item.get("output")
            if isinstance(output, str) and len(output) > LOCAL_TOOL_OUTPUT_STUB_THRESHOLD_CHARS:
                item["output"] = LOCAL_TOOL_OUTPUT_STUB
                stats["stubbed"] += 1

    stats["changed"] = bool(stats["stubbed"] or stats["dropped"])
    if stats["dropped"] and not (
        input_items and isinstance(input_items[0], dict) and input_items[0].get("content") == LOCAL_TRUNCATION_MARKER
    ):
        input_items.insert(0, {"role": "user", "content": LOCAL_TRUNCATION_MARKER})
    stats["afterChars"] = total_chars()
    return stats


def _tool_call_id(tool_call: dict[str, Any]) -> str | None:
    cid = tool_call.get("call_id") or tool_call.get("id")
    return cid if isinstance(cid, str) and cid else None


def _replay_function_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    # Emit a prior tool call as a plain history item. We deliberately drop the
    # provider-assigned "id" (fc_...): for reasoning models the Responses API
    # would otherwise require the matching reasoning item (rs_...), which we don't
    # persist across turns. Pairing with the output is by call_id, which we keep.
    return {
        "type": "function_call",
        "call_id": tool_call.get("call_id") or tool_call.get("id"),
        "name": tool_call.get("name"),
        "arguments": tool_call.get("arguments", "{}"),
    }


def build_replay_input_items(
    messages: list[dict[str, Any]],
    context_summary: str | None = None,
) -> list[dict[str, Any]]:
    # Only replay a function_call / function_call_output when BOTH sides of the
    # pair exist. A stopped (or partially-executed) turn can persist tool calls
    # whose outputs were never produced; replaying an orphan call makes the
    # provider reject the whole request ("No tool output found for function call").
    output_ids: set[str] = set()
    call_ids: set[str] = set()
    for message in messages:
        if message.get("role") == "tool":
            cid = message.get("toolCallId")
            if isinstance(cid, str) and cid:
                output_ids.add(cid)
        elif message.get("role") == "assistant":
            for tool_call in message.get("toolCalls") or []:
                if isinstance(tool_call, dict):
                    cid = _tool_call_id(tool_call)
                    if cid:
                        call_ids.add(cid)
    paired = output_ids & call_ids

    items: list[dict[str, Any]] = []
    if context_summary:
        items.append({"role": "user", "content": f"{SUMMARY_PREAMBLE}\n\n{context_summary}"})
    for message in messages:
        role = message.get("role")
        content = str(message.get("content") or "")
        if role == "user":
            items.append({"role": "user", "content": content})
        elif role == "assistant":
            tool_calls = message.get("toolCalls")
            emitted_call = False
            if isinstance(tool_calls, list) and tool_calls:
                for tool_call in tool_calls:
                    if isinstance(tool_call, dict) and _tool_call_id(tool_call) in paired:
                        items.append(_replay_function_call(tool_call))
                        emitted_call = True
            if not emitted_call and content:
                items.append({"role": "assistant", "content": content})
        elif role == "tool":
            call_id = message.get("toolCallId")
            if isinstance(call_id, str) and call_id in paired:
                items.append({"type": "function_call_output", "call_id": call_id, "output": content})
    return items


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
MAX_INLINE_IMAGES = 8
MAX_IMAGE_BYTES = 12 * 1024 * 1024


def _is_image_attachment(attachment: dict[str, Any]) -> bool:
    mime = str(attachment.get("mimeType") or "")
    if mime.startswith("image/"):
        return True
    return Path(str(attachment.get("name") or "")).suffix.lower() in IMAGE_EXTENSIONS


def build_user_content(
    message: str,
    workspace_path: str | None,
    attachments: list[dict[str, Any]],
    session_output_path: str | None = None,
) -> str | list[dict[str, Any]]:
    """Build the live turn's user content. When images are attached, returns a
    multimodal content array (text + input_image blocks) so a vision-capable model
    can see them. Otherwise returns the plain text prompt. Images are only sent
    for the current turn; persisted history stays text-only (kept lean on replay).
    """
    text = build_user_prompt(message, workspace_path, attachments, session_output_path)
    images = [attachment for attachment in attachments if _is_image_attachment(attachment)]
    if not images:
        return text
    parts: list[dict[str, Any]] = [{"type": "input_text", "text": text}]
    for attachment in images[:MAX_INLINE_IMAGES]:
        path = attachment.get("path")
        if not path:
            continue
        try:
            data = Path(path).read_bytes()
        except OSError:
            continue
        if not data or len(data) > MAX_IMAGE_BYTES:
            continue
        mime = str(attachment.get("mimeType") or "image/png")
        encoded = base64.b64encode(data).decode("ascii")
        parts.append({"type": "input_image", "image_url": f"data:{mime};base64,{encoded}"})
    return parts if len(parts) > 1 else text


def build_user_prompt(
    message: str,
    workspace_path: str | None,
    attachments: list[dict[str, Any]],
    session_output_path: str | None = None,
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
    elif session_output_path:
        if lines:
            lines.append("")
        lines.extend(
            [
                "No workspace is selected, so a per-session output folder has been provided.",
                f"- path: {session_output_path}",
                "You CAN create, read, edit, and run files here — treat it as your working directory. "
                "Relative paths resolve inside this folder. Do not claim you are unable to write files.",
            ]
        )
    if attachments:
        if lines:
            lines.append("")
        lines.append("Attached files are available on disk. Read them with tools before discussing their contents.")
        for attachment in attachments:
            lines.append(
                f"- name: {attachment['name']}; path: {attachment['path']}; "
                f"mimeType: {attachment['mimeType']}; size: {attachment['size']} bytes"
            )
    return "\n".join(lines)


def context_subtitle(workspace_path: str | None, attachments: list[dict[str, Any]]) -> str:
    pieces: list[str] = []
    if workspace_path:
        pieces.append("workspace")
    if attachments:
        pieces.append(f"{len(attachments)} attachment(s)")
    return ", ".join(pieces) or "no workspace"


def summarize_tool_arguments(arguments: str) -> str:
    try:
        parsed = json.loads(arguments or "{}")
    except json.JSONDecodeError:
        return "invalid arguments"
    if not isinstance(parsed, dict):
        return "arguments"
    for key in ("path", "pattern", "command"):
        value = parsed.get(key)
        if isinstance(value, str) and value:
            return value[:80]
    return ", ".join(parsed.keys())[:80]


def tool_error_detail(result_text: str) -> str | None:
    try:
        payload = json.loads(result_text)
    except json.JSONDecodeError:
        return None
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, str) and error:
        return error[:500]
    return None
