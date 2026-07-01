from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .filesystem import clamp_int, optional_string, require_permission, require_string, resolve_workspace_path
from .registry import ToolContext, ToolRegistry, openai_usable


MAX_CODE_OUTPUT = 40_000


def register_productivity_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="skills_list",
        description="List available Adame skills from user skills.",
        parameters={"type": "object", "properties": {"query": {"type": "string"}}},
        handler=skills_list,
        category="skills",
    )
    registry.register(
        name="skill_view",
        description="Read a skill document by name.",
        parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        handler=skill_view,
        category="skills",
    )
    registry.register(
        name="skill_use",
        description=(
            "Load a skill's full instructions and bundled resources (scripts, references, templates) on demand. "
            "Call this when a task matches a skill from the catalog; then follow its instructions, running any "
            "bundled scripts by their absolute path with terminal or execute_code."
        ),
        parameters={"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        handler=skill_use,
        category="skills",
    )
    registry.register(
        name="skill_manage",
        description="Create, update, or delete a user skill in Adame app data.",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "update", "delete"]},
                "name": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["action", "name"],
        },
        handler=skill_manage,
        mutating=True,
        category="skills",
        approval="ask",
    )
    registry.register(
        name="memory",
        description="Add, search, list, or delete local Adame memory notes.",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "search", "list", "delete"]},
                "content": {"type": "string"},
                "query": {"type": "string"},
                "id": {"type": "string"},
                "target": {"type": "string", "enum": ["memory", "user"]},
                "tags": {"type": "array", "items": {"type": "string"}},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["action"],
        },
        handler=memory_tool,
        mutating=True,
        category="memory",
    )
    registry.register(
        name="session_search",
        description="Search persisted Adame sessions, messages, and tool results.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer", "default": 20},
            },
            "required": ["query"],
        },
        handler=session_search,
        category="memory",
    )
    registry.register(
        name="todo",
        description="Create, list, update, complete, or delete per-session todos.",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "update", "complete", "delete"]},
                "id": {"type": "string"},
                "title": {"type": "string"},
                "status": {"type": "string"},
            },
            "required": ["action"],
        },
        handler=todo_tool,
        mutating=True,
        category="planning",
    )
    registry.register(
        name="clarify",
        description=(
            "Ask the user a clarifying question before continuing. Optionally supply 2-4 short "
            "candidate answers in 'options'; the user can pick one, type their own, or skip."
        ),
        parameters={
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional 2-4 short candidate answers to offer as choices.",
                },
            },
            "required": ["question"],
        },
        handler=clarify,
        category="planning",
    )
    registry.register(
        name="execute_code",
        description="Execute small Python or JavaScript code in the selected workspace with timeout and output limits.",
        parameters={
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["python", "javascript"]},
                "code": {"type": "string"},
                "timeout": {"type": "integer", "default": 30},
            },
            "required": ["language", "code"],
        },
        handler=execute_code,
        mutating=True,
        category="delegation",
        approval="ask",
    )
    registry.register(
        name="delegate_task",
        description=(
            "Run one or more bounded subtasks as child agents. Each child runs with a "
            "restricted toolset (allowedTools, intersected with what you can use) and its "
            "work appears nested in the run graph. Use 'tasks' to run several in parallel. "
            "Use this only when a task splits into 3 or more genuinely independent threads "
            "(distinct topics, entities, or sources with no dependency between them); give "
            "each a self-contained, well-scoped task it can complete on its own, and it "
            "returns a summary that keeps the parent uncluttered. Do not delegate a single "
            "task — one child is just a Linear step with overhead; keep single or sequential "
            "work inline."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {"type": "string", "description": "A single subtask to delegate."},
                "tasks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Multiple subtasks to run in parallel (alternative to task).",
                },
                "allowedTools": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Restrict the child to these tool names. Defaults to all non-delegation tools.",
                },
                "role": {
                    "type": "string",
                    "enum": ["leaf", "orchestrator"],
                    "description": "leaf (default) cannot delegate further; orchestrator may, within the depth limit.",
                },
            },
        },
        handler=delegate_task,
        category="delegation",
    )


def skills_list(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    from ..skills import discover_enabled_skills

    query = (optional_string(args.get("query")) or "").lower()
    skills = []
    for skill in discover_enabled_skills(context.data_dir):
        haystack = f"{skill.name} {skill.description}".lower()
        if query and query not in haystack:
            continue
        skills.append(skill.to_dict())
    return {"skills": skills[:200]}


def skill_view(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    from ..skills import find_skill

    name = require_string(args, "name")
    skill = find_skill(context.data_dir, name)
    if skill is None:
        return {"error": f"Skill not found: {name}"}
    return {
        "name": skill.name,
        "source": skill.source,
        "path": str(skill.skill_md),
        "content": skill.skill_md.read_text(encoding="utf-8", errors="replace"),
    }


def skill_use(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    from ..skills import bundled_files, find_skill

    name = require_string(args, "name")
    skill = find_skill(context.data_dir, name)
    if skill is None:
        return {"error": f"Skill not found: {name}. Call skills_list to see available skills."}
    files = bundled_files(skill.directory)
    return {
        "name": skill.name,
        "source": skill.source,
        "directory": str(skill.directory),
        "content": skill.skill_md.read_text(encoding="utf-8", errors="replace"),
        "files": files,
        "note": (
            "Follow these instructions. Run any bundled script by its absolute path "
            "(e.g. terminal: python3 <path>) and read references/templates with read_file."
        )
        if files
        else "Follow these instructions.",
    }


def skill_manage(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    from ..skills import safe_skill_name

    action = require_string(args, "action")
    name = safe_skill_name(require_string(args, "name"))
    root = user_skills_root(context)
    path = root / name / "SKILL.md"
    if action in {"create", "update"}:
        content = require_string(args, "content")
        approval = require_permission(
            context,
            tool_name="skill_manage",
            summary=f"{action.title()} skill {name}",
            detail=content[:1000],
            arguments={"action": action, "name": name},
        )
        if approval is not None:
            return approval
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        from ..skills import write_provenance

        write_provenance(path.parent, created_by="agent")
        return {"name": name, "path": str(path), "action": action, "source": "agent"}
    if action == "delete":
        approval = require_permission(
            context,
            tool_name="skill_manage",
            summary=f"Delete skill {name}",
            detail=str(path),
            arguments={"action": action, "name": name},
        )
        if approval is not None:
            return approval
        if path.is_file():
            path.unlink()
            return {"name": name, "deleted": True}
        return {"error": f"User skill not found: {name}"}
    return {"error": f"Unsupported skill action: {action}"}


def memory_tool(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    store = require_store(context)
    action = require_string(args, "action")
    if action == "add":
        content = require_string(args, "content")
        tags = args.get("tags") if isinstance(args.get("tags"), list) else []
        target = optional_string(args.get("target")) or "memory"
        return {"memory": store.add_memory(content, [str(tag) for tag in tags], target=target)}
    if action in {"search", "list"}:
        query = optional_string(args.get("query")) or ""
        limit = clamp_int(args.get("limit", 20), 1, 100)
        return {"memories": store.search_memory(query, limit)}
    if action == "delete":
        memory_id = require_string(args, "id")
        return {"deleted": store.delete_memory(memory_id), "id": memory_id}
    return {"error": f"Unsupported memory action: {action}"}


def session_search(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    store = require_store(context)
    query = require_string(args, "query")
    limit = clamp_int(args.get("limit", 20), 1, 100)
    return {"matches": store.search_sessions(query, limit)}


def todo_tool(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    store = require_store(context)
    action = require_string(args, "action")
    if action == "add":
        return {"todo": store.add_todo(context.session_id, require_string(args, "title"))}
    if action == "list":
        return {"todos": store.list_todos(context.session_id)}
    if action in {"update", "complete"}:
        todo_id = require_string(args, "id")
        status = "completed" if action == "complete" else optional_string(args.get("status"))
        title = optional_string(args.get("title"))
        return {"todo": store.update_todo(todo_id, title=title, status=status)}
    if action == "delete":
        todo_id = require_string(args, "id")
        return {"deleted": store.delete_todo(todo_id), "id": todo_id}
    return {"error": f"Unsupported todo action: {action}"}


def clarify(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    question = require_string(args, "question")
    raw_options = args.get("options")
    options = [str(opt) for opt in raw_options if isinstance(opt, str) and opt.strip()][:4] if isinstance(raw_options, list) else []
    if context.main_requester is None:
        return {"requiresClarification": True, "question": question, "options": options, "error": "No clarification UI handler is available."}
    request_id = uuid.uuid4().hex
    response = context.main_requester(
        "clarify/request",
        {"sessionId": context.session_id, "question": question, "options": options, "requestId": request_id},
    )
    return {"question": question, "answer": response.get("answer"), "cancelled": response.get("cancelled", False)}


def execute_code(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    language = require_string(args, "language")
    code = require_string(args, "code")
    timeout = clamp_int(args.get("timeout", 30), 1, 30)
    workdir = resolve_workspace_path(".", context)
    approval = require_permission(
        context,
        tool_name="execute_code",
        summary=f"Execute {language} code",
        detail=code[:1000],
        arguments={"language": language, "timeout": timeout},
    )
    if approval is not None:
        return approval
    if language == "python":
        return run_code([sys.executable, "-I", "-c", code], workdir, timeout)
    if language == "javascript":
        with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as file:
            file.write(code)
            temp_path = Path(file.name)
        try:
            return run_code(["node", str(temp_path)], workdir, timeout)
        finally:
            temp_path.unlink(missing_ok=True)
    return {"error": f"Unsupported language: {language}"}


DELEGATE_LEAF_BLOCKED = {"delegate_task", "clarify"}
DELEGATE_ORCHESTRATOR_BLOCKED = {"clarify"}
MAX_DELEGATE_BATCH = 4
MAX_DELEGATE_CONCURRENCY = 3


def _delegate_max_depth(store: Any) -> int:
    if store is None:
        return 3
    try:
        return max(1, int(store.get_setting("delegation.max_depth", 3)))
    except (TypeError, ValueError):
        return 3


def _subagent_cap(store: Any) -> int:
    """Iteration cap for subagents (delegate/kanban workers) — lower than the
    top-level agent so nested fan-out can't multiply into a runaway budget."""
    if store is None:
        return 80
    try:
        return max(1, int(store.get_setting("agent.subagent_max_iterations", 80)))
    except (TypeError, ValueError):
        return 80


def _child_registry(allowed_tools: Any, role: str, *, can_delegate_further: bool):
    from .filesystem import create_workspace_registry

    base = create_workspace_registry()
    names = set(base.names())
    if isinstance(allowed_tools, list) and allowed_tools:
        requested = {str(name) for name in allowed_tools}
        names = names & requested  # intersection: a child can never gain a tool the app lacks
    blocked = DELEGATE_ORCHESTRATOR_BLOCKED if (role == "orchestrator" and can_delegate_further) else DELEGATE_LEAF_BLOCKED
    names = names - blocked
    return base.subset(names)


def _local_base_url(store: Any) -> str | None:
    value = store.get_setting("local.base_url", None) if store is not None else None
    if isinstance(value, str) and value.strip():
        return value.strip()
    # Mirror server_core._resolve_local_base_url: env-only deployments must work
    # for delegated children too.
    env_value = os.environ.get("LOCAL_BASE_URL", "")
    return env_value.strip() or None


def _tools_used(store: Any, session_id: str) -> list[str]:
    if store is None:
        return []
    try:
        messages = store.get_session(session_id)["messages"]
    except Exception:
        return []
    used: list[str] = []
    for message in messages:
        if message.get("role") == "tool" and message.get("toolName") and message["toolName"] not in used:
            used.append(message["toolName"])
    return used


def _run_one_delegate(
    task: str,
    role: str,
    child_registry,
    context: ToolContext,
    batch_id: str | None = None,
    batch_size: int | None = None,
) -> dict[str, Any]:
    from ..agent_runner import AgentRunner, ChildGraphEmitter
    from ..auxiliary import AuxiliaryClient
    from ..providers import DEFAULT_OPENAI_MODEL, create_provider, infer_provider_for_model

    store = context.store
    delegate_id = uuid.uuid4().hex
    child_session = store.create_session(
        title=f"Delegate {task[:48]}",
        workspace_path=context.workspace_path,
        parent_session_id=context.session_id,
        source="delegate",
    )

    subagent_node = None
    child_graph: Any = NoopRunGraph()
    if context.graph is not None:
        subagent_node = context.graph.make_run_node(
            f"subagent-{delegate_id}", None, 0, f"delegate: {task[:40]}", role, "subagent"
        )
        if batch_id is not None:
            # Tag siblings spawned in the same parallel batch so the canvas can
            # group them into one "parallel xN" column instead of a flat row.
            subagent_node["batchId"] = batch_id
            subagent_node["batchSize"] = batch_size
        context.graph.emit_run_event(
            "node_started", context.session_id, context.turn_id or "", context.run_title or "", "running", subagent_node
        )
        child_graph = ChildGraphEmitter(
            context.graph,
            parent_session_id=context.session_id,
            parent_turn_id=context.turn_id or "",
            parent_run_title=context.run_title or "",
            subagent_node=subagent_node,
            prefix=f"d{delegate_id[:6]}-",
        )

    child_model = context.model or DEFAULT_OPENAI_MODEL
    child_provider_name = infer_provider_for_model(child_model, context.provider)
    if child_provider_name == "local":
        # Only an explicitly local key may reach the local endpoint; an OpenAI/
        # Anthropic fallback would leak that secret to the configured base URL.
        child_api_key = context.main_api_key
    elif child_provider_name == "anthropic":
        child_api_key = context.main_api_key or context.anthropic_api_key
    else:
        child_api_key = context.main_api_key or context.openai_api_key or context.api_key
    child_base_url = _local_base_url(store) if child_provider_name == "local" else None
    if child_provider_name == "local" and not child_base_url:
        error_detail = "Local provider base URL is required for delegation; configure local.base_url in settings."
        if subagent_node is not None:
            context.graph.fail_run_node(subagent_node, error_detail)
            context.graph.emit_run_event(
                "node_failed", context.session_id, context.turn_id or "", context.run_title or "", "running", subagent_node
            )
        return {
            "delegateId": delegate_id,
            "task": task,
            "status": "failed",
            "error": error_detail,
            "childSessionId": child_session["id"],
            "workspacePath": context.workspace_path,
        }
    runner = AgentRunner(
        store=store,
        provider=create_provider(
            provider=child_provider_name,
            model=child_model,
            api_key=child_api_key,
            base_url=child_base_url,
            max_mode=context.max_mode,
        ),
        graph=child_graph,
        permission_requester=context.permission_requester,
        main_requester=context.main_requester,
        registry=child_registry,
        auxiliary=AuxiliaryClient(store=store) if store is not None else None,
    )
    try:
        run = runner.run(
            session_id=child_session["id"],
            turn_id=f"delegate-{delegate_id}",
            run_title=task[:80],
            message=task,
            persisted_user_content=task,
            model=child_model,
            workspace_path=context.workspace_path,
            attachments=[],
            execution_auth_mode=context.execution_auth_mode,
            api_key=context.api_key,
            emit_delta=lambda _delta: None,
            delegation_depth=context.delegation_depth + 1,
            interrupt_check=context.interrupt_check,
            max_iterations_override=_subagent_cap(store),
            call_budget=context.call_budget,
            provider_name=child_provider_name,
            main_api_key=child_api_key,
            openai_api_key=context.openai_api_key,
            anthropic_api_key=context.anthropic_api_key,
            image_api_key=context.image_api_key,
            max_mode=context.max_mode,
        )
        if subagent_node is not None:
            context.graph.complete_run_node(subagent_node)
            context.graph.emit_run_event(
                "node_completed", context.session_id, context.turn_id or "", context.run_title or "", "running", subagent_node
            )
        return {
            "delegateId": delegate_id,
            "task": task,
            "status": "interrupted" if run.interrupted else "completed",
            "result": run.final_text,
            "toolsUsed": _tools_used(store, child_session["id"]),
            "childSessionId": child_session["id"],
            "workspacePath": context.workspace_path,
        }
    except Exception as error:
        if subagent_node is not None:
            context.graph.fail_run_node(subagent_node, str(error))
            context.graph.emit_run_event(
                "node_failed", context.session_id, context.turn_id or "", context.run_title or "", "running", subagent_node
            )
        return {
            "delegateId": delegate_id,
            "task": task,
            "status": "failed",
            "error": str(error),
            "childSessionId": child_session["id"],
            "workspacePath": context.workspace_path,
        }


def delegate_task(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    store = context.store
    if store is None:
        return {"error": "Delegation requires a persistent store."}

    max_depth = _delegate_max_depth(store)
    if context.delegation_depth >= max_depth:
        return {"error": f"Delegation depth limit reached ({max_depth}); nested delegation is blocked."}

    tasks: list[str] = []
    if isinstance(args.get("tasks"), list):
        tasks = [str(item).strip() for item in args["tasks"] if isinstance(item, str) and item.strip()]
    if not tasks:
        single = optional_string(args.get("task"))
        if single:
            tasks = [single]
    if not tasks:
        return {"error": "Provide 'task' or a non-empty 'tasks' array."}
    if len(tasks) > MAX_DELEGATE_BATCH:
        return {"error": f"At most {MAX_DELEGATE_BATCH} subtasks can be delegated at once."}

    role = (optional_string(args.get("role")) or "leaf").lower()
    if role not in {"leaf", "orchestrator"}:
        role = "leaf"
    can_delegate_further = context.delegation_depth + 1 < max_depth
    child_registry = _child_registry(args.get("allowedTools"), role, can_delegate_further=can_delegate_further)

    from ..providers import DEFAULT_OPENAI_MODEL, infer_provider_for_model

    selected_provider_name = infer_provider_for_model(context.model or DEFAULT_OPENAI_MODEL, context.provider)
    selected_provider_key = context.main_api_key or (
        context.anthropic_api_key if context.provider == "anthropic" else context.openai_api_key or context.api_key
    )
    # Local readiness is Base URL + model, not an API key — a configured local
    # endpoint runs delegated children keylessly, and a stray cloud key must not
    # make an unconfigured local provider look ready.
    if selected_provider_name == "local":
        can_execute = _local_base_url(store) is not None
    elif selected_provider_name == "openai":
        # OpenAI children run on an explicit key OR the ambient "Sign in with ChatGPT"
        # token (OpenAIProvider falls back to it); without this delegate_task silently
        # queued instead of executing on an OAuth-only login.
        can_execute = bool(selected_provider_key) or openai_usable(context)
    else:
        can_execute = bool(selected_provider_key)
    if not can_execute:
        # Selected main provider can't run children: record child sessions but do not execute.
        queued = []
        for task in tasks:
            child = store.create_session(
                title=f"Delegate {task[:48]}",
                workspace_path=context.workspace_path,
                parent_session_id=context.session_id,
                source="delegate",
            )
            store.append_message(child["id"], role="user", content=task)
            queued.append({"task": task, "status": "queued", "childSessionId": child["id"]})
        reason = (
            "Local provider base URL is not configured."
            if selected_provider_name == "local"
            else "No API key available in tool context."
        )
        return {"status": "queued", "reason": reason, "results": queued}

    if len(tasks) == 1:
        return _run_one_delegate(tasks[0], role, child_registry, context)

    batch_id = uuid.uuid4().hex
    results: list[dict[str, Any]] = [{} for _ in tasks]
    with ThreadPoolExecutor(max_workers=min(len(tasks), MAX_DELEGATE_CONCURRENCY)) as pool:
        futures = {
            pool.submit(_run_one_delegate, task, role, child_registry, context, batch_id, len(tasks)): index
            for index, task in enumerate(tasks)
        }
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return {
        "status": "completed",
        "delegated": len(results),
        "succeeded": sum(1 for item in results if item.get("status") == "completed"),
        "results": results,
    }


class NoopRunGraph:
    def make_run_node(
        self,
        node_id: str,
        parent_id: str | None,
        sequence: int,
        title: str,
        subtitle: str | None,
        kind: str,
    ) -> dict[str, Any]:
        return {
            "id": node_id,
            "parentId": parent_id,
            "sequence": sequence,
            "title": title,
            "subtitle": subtitle,
            "kind": kind,
            "status": "running",
            "startedAt": time.time(),
            "completedAt": None,
            "durationMs": None,
            "detail": None,
        }

    def complete_run_node(self, node: dict[str, Any]) -> None:
        node["status"] = "completed"
        node["completedAt"] = time.time()

    def fail_run_node(self, node: dict[str, Any], detail: str) -> None:
        node["status"] = "failed"
        node["completedAt"] = time.time()
        node["detail"] = detail

    def emit_run_event(
        self,
        event_type: str,
        session_id: str,
        turn_id: str,
        title: str,
        status: str,
        node: dict[str, Any] | None = None,
    ) -> None:
        return None

    def emit_reasoning(self, session_id: str, turn_id: str, node_id: str, delta: str) -> None:
        return None


def run_code(command: list[str], workdir: Path, timeout: int) -> dict[str, Any]:
    try:
        completed = subprocess.run(command, cwd=str(workdir), text=True, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        return {
            "error": f"Code execution timed out after {timeout}s",
            "stdout": (error.stdout or "")[-MAX_CODE_OUTPUT:] if isinstance(error.stdout, str) else "",
            "stderr": (error.stderr or "")[-MAX_CODE_OUTPUT:] if isinstance(error.stderr, str) else "",
        }
    return {
        "exitCode": completed.returncode,
        "stdout": completed.stdout[-MAX_CODE_OUTPUT:],
        "stderr": completed.stderr[-MAX_CODE_OUTPUT:],
        "truncated": len(completed.stdout) > MAX_CODE_OUTPUT or len(completed.stderr) > MAX_CODE_OUTPUT,
    }


def user_skills_root(context: ToolContext) -> Path:
    return Path(context.data_dir or ".").resolve() / "skills"



def require_store(context: ToolContext):
    if context.store is None:
        raise RuntimeError("Store is unavailable in tool context")
    return context.store
