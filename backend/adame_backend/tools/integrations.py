from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .filesystem import clamp_int, optional_string, require_permission, require_string
from .registry import ToolContext, ToolRegistry, openai_usable


def register_integration_tools(registry: ToolRegistry) -> None:
    registry.register(
        name="cronjob",
        description="Create, list, update, delete, or trigger local Adame cron-style jobs.",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "list", "update", "delete", "trigger"]},
                "id": {"type": "string"},
                "name": {"type": "string"},
                "prompt": {"type": "string"},
                "schedule": {"type": "string"},
                "status": {"type": "string"},
            },
            "required": ["action"],
        },
        handler=cronjob,
        mutating=True,
        category="automation",
        approval="ask",
    )
    registry.register(
        name="send_message",
        description="Send a message through a configured platform, or write to the local Adame message log.",
        parameters={
            "type": "object",
            "properties": {
                "channel": {"type": "string", "description": "local_log or a configured platform name."},
                "recipient": {"type": "string"},
                "message": {"type": "string"},
            },
            "required": ["channel", "message"],
        },
        handler=send_message,
        mutating=True,
        category="integration",
        approval="ask",
    )
    for name, handler, description in [
        ("ha_list_entities", ha_list_entities, "List Home Assistant entities."),
        ("ha_get_state", ha_get_state, "Get a Home Assistant entity state."),
        ("ha_list_services", ha_list_services, "List Home Assistant services."),
        ("ha_call_service", ha_call_service, "Call a Home Assistant service."),
    ]:
        registry.register(
            name=name,
            description=description,
            parameters={"type": "object", "properties": {"entityId": {"type": "string"}, "domain": {"type": "string"}, "service": {"type": "string"}, "data": {"type": "object"}}},
            handler=handler,
            mutating=name == "ha_call_service",
            category="integration",
            approval="ask" if name == "ha_call_service" else "never",
            availability_check=homeassistant_available,
        )
    register_kanban_tools(registry)


def cronjob(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    store = require_store(context)
    action = require_string(args, "action")
    if action == "list":
        return {"jobs": store.list_cronjobs()}
    if action in {"create", "update"}:
        approval = require_permission(
            context,
            tool_name="cronjob",
            summary=f"{action.title()} cronjob",
            detail=str(args),
            arguments=args,
        )
        if approval is not None:
            return approval
        return {
            "job": store.upsert_cronjob(
                name=require_string(args, "name"),
                prompt=require_string(args, "prompt"),
                schedule=require_string(args, "schedule"),
                status=optional_string(args.get("status")) or "active",
                job_id=optional_string(args.get("id")) if action == "update" else None,
            )
        }
    if action == "delete":
        approval = require_permission(context, tool_name="cronjob", summary="Delete cronjob", detail=str(args), arguments=args)
        if approval is not None:
            return approval
        job_id = require_string(args, "id")
        return {"deleted": store.delete_cronjob(job_id), "id": job_id}
    if action == "trigger":
        job_id = require_string(args, "id")
        matches = [job for job in store.list_cronjobs() if job["id"] == job_id]
        if not matches:
            return {"error": f"Cronjob not found: {job_id}"}
        job = matches[0]
        if not openai_usable(context):
            return {"triggered": False, "job": job, "error": "Running a cron job now requires an OpenAI API key or Sign in with ChatGPT."}
        import uuid as _uuid

        from ..agent_runner import AgentRunner
        from ..providers import DEFAULT_OPENAI_MODEL, OpenAIProvider
        from .filesystem import create_workspace_registry
        from .productivity import NoopRunGraph

        child = store.create_session(title=f"Cron: {job['name'][:48]}", source="cron", workspace_path=context.workspace_path)
        runner = AgentRunner(
            store=store,
            provider=OpenAIProvider(api_key=context.api_key),
            graph=NoopRunGraph(),
            registry=create_workspace_registry(),
            permission_requester=context.permission_requester,
            main_requester=context.main_requester,
        )
        run = runner.run(
            session_id=child["id"],
            turn_id=_uuid.uuid4().hex,
            run_title=job["name"][:80],
            message=job["prompt"],
            persisted_user_content=job["prompt"],
            model=DEFAULT_OPENAI_MODEL,
            workspace_path=context.workspace_path,
            attachments=[],
            execution_auth_mode=context.execution_auth_mode,
            api_key=context.api_key,
            image_api_key=context.image_api_key,
            emit_delta=lambda _delta: None,
        )
        store.mark_cronjob_run(job_id)
        return {"triggered": True, "job": job, "result": run.final_text}
    return {"error": f"Unsupported cronjob action: {action}"}


def send_message(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    channel = require_string(args, "channel")
    message = require_string(args, "message")
    recipient = optional_string(args.get("recipient"))
    approval = require_permission(
        context,
        tool_name="send_message",
        summary=f"Send message to {channel}",
        detail=message,
        arguments={"channel": channel, "recipient": recipient},
    )
    if approval is not None:
        return approval
    if channel != "local_log":
        return {"error": f"Messaging channel is not configured: {channel}", "configuredChannels": ["local_log"]}
    if context.store is not None:
        context.store.add_memory(f"Sent local_log message to {recipient or 'default'}: {message}", ["message", "local_log"])
    return {"sent": True, "channel": channel, "recipient": recipient, "message": message}


def homeassistant_available(context: ToolContext) -> tuple[bool, str | None]:
    store = context.store
    if store is None:
        return False, "Store is unavailable."
    url = store.get_setting("homeassistant.url", None)
    token = store.get_setting("homeassistant.token", None)
    if not url or not token:
        return False, "Home Assistant URL/token are not configured."
    return True, None


def ha_list_entities(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    return {"entities": ha_request(context, "/api/states")}


def ha_get_state(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    entity_id = require_string(args, "entityId")
    return {"state": ha_request(context, f"/api/states/{urllib.parse.quote(entity_id)}")}


def ha_list_services(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    return {"services": ha_request(context, "/api/services")}


def ha_call_service(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    domain = require_string(args, "domain")
    service = require_string(args, "service")
    data = args.get("data") if isinstance(args.get("data"), dict) else {}
    approval = require_permission(
        context,
        tool_name="ha_call_service",
        summary=f"Call Home Assistant {domain}.{service}",
        detail=json.dumps(data, ensure_ascii=False),
        arguments={"domain": domain, "service": service, "data": data},
    )
    if approval is not None:
        return approval
    return {"result": ha_request(context, f"/api/services/{domain}/{service}", data=data)}


def ha_request(context: ToolContext, path: str, data: dict[str, Any] | None = None) -> Any:
    store = require_store(context)
    base_url = str(store.get_setting("homeassistant.url", "")).rstrip("/")
    token = str(store.get_setting("homeassistant.token", ""))
    request = urllib.request.Request(
        base_url + path,
        data=json.dumps(data).encode("utf-8") if data is not None else None,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Home Assistant HTTP {error.code}: {detail}") from error


def register_kanban_tools(registry: ToolRegistry) -> None:
    mapping = {
        "kanban_show": kanban_show,
        "kanban_list": kanban_list,
        "kanban_create": kanban_create,
        "kanban_complete": lambda args, context: kanban_update(args, context, "done"),
        "kanban_block": lambda args, context: kanban_update(args, context, "blocked"),
        "kanban_unblock": lambda args, context: kanban_update(args, context, "ready"),
        "kanban_heartbeat": lambda args, context: kanban_comment(args, context, heartbeat=True),
        "kanban_comment": kanban_comment,
        "kanban_link": kanban_link,
        "kanban_dispatch": kanban_dispatch,
    }
    for name, handler in mapping.items():
        registry.register(
            name=name,
            description=f"{name.replace('_', ' ')} for local Adame kanban coordination.",
            parameters={
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "detail": {"type": "string"},
                    "parentId": {"type": "string"},
                    "targetId": {"type": "string"},
                    "status": {"type": "string"},
                    "priority": {"type": "integer"},
                    "assignee": {"type": "string"},
                    "boardId": {"type": "string"},
                    "limit": {"type": "integer"},
                    "workerId": {"type": "string"},
                    "leaseSeconds": {"type": "integer"},
                    "workspacePath": {"type": "string"},
                    "branchName": {"type": "string"},
                },
            },
            handler=handler,
            mutating=name not in {"kanban_show", "kanban_list"},
            category="kanban",
        )
    registry.register(
        name="kanban_decompose",
        description=(
            "Split a goal into a dependency-ordered task graph on the kanban board using a cheap model. "
            "Returns the created tasks. Follow with kanban_run to execute them."
        ),
        parameters={
            "type": "object",
            "properties": {
                "goal": {"type": "string"},
                "detail": {"type": "string"},
                "assignees": {"type": "array", "items": {"type": "string"}},
                "defaultAssignee": {"type": "string"},
                "boardId": {"type": "string"},
            },
            "required": ["goal"],
        },
        handler=kanban_decompose,
        mutating=True,
        category="kanban",
    )
    registry.register(
        name="kanban_run",
        description=(
            "Execute ready kanban tasks by spawning worker sub-agents, respecting dependencies, a "
            "concurrency cap, and a failure circuit-breaker. By default drains the board until no work remains."
        ),
        parameters={
            "type": "object",
            "properties": {
                "boardId": {"type": "string"},
                "drain": {"type": "boolean", "default": True},
            },
        },
        handler=kanban_run,
        mutating=True,
        category="kanban",
    )


def kanban_show(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    task_id = optional_string(args.get("id"))
    if task_id:
        return {"task": require_store(context).get_kanban_task(task_id)}
    return kanban_list(args, context)


def kanban_list(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    return {
        "tasks": require_store(context).list_kanban_tasks(
            board_id=optional_string(args.get("boardId")) or "default",
            status=optional_string(args.get("status")),
            assignee=optional_string(args.get("assignee")),
            limit=clamp_int(args.get("limit", 100), 1, 200),
        )
    }


def kanban_create(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    return {
        "task": require_store(context).add_kanban_task(
            require_string(args, "title"),
            optional_string(args.get("detail")),
            optional_string(args.get("parentId")),
            board_id=optional_string(args.get("boardId")) or "default",
            status=optional_string(args.get("status")) or "ready",
            priority=clamp_int(args.get("priority", 0), -100, 100),
            assignee=optional_string(args.get("assignee")),
            workspace_path=optional_string(args.get("workspacePath")) or context.workspace_path,
            branch_name=optional_string(args.get("branchName")),
        )
    }


def kanban_update(args: dict[str, Any], context: ToolContext, status: str) -> dict[str, Any]:
    detail = optional_string(args.get("detail"))
    return {
        "task": require_store(context).update_kanban_task(
            require_string(args, "id"),
            status,
            detail,
            blocked_reason=detail if status == "blocked" else None,
        )
    }


def kanban_comment(args: dict[str, Any], context: ToolContext, heartbeat: bool = False) -> dict[str, Any]:
    task_id = require_string(args, "id")
    detail = optional_string(args.get("detail")) or ("heartbeat" if heartbeat else "")
    comment = require_store(context).add_kanban_comment(task_id, detail, kind="heartbeat" if heartbeat else "comment")
    task = require_store(context).get_kanban_task(task_id)
    return {"task": task, "comment": comment, "heartbeat": heartbeat}


def kanban_link(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    parent_id = require_string(args, "id")
    child_id = require_string(args, "targetId")
    return {"link": require_store(context).add_kanban_link(parent_id, child_id, board_id=optional_string(args.get("boardId")) or "default")}


def kanban_dispatch(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    claimed = require_store(context).claim_kanban_tasks(
        board_id=optional_string(args.get("boardId")) or "default",
        worker_id=optional_string(args.get("workerId")) or f"adame-{context.session_id}",
        limit=clamp_int(args.get("limit", 1), 1, 10),
        lease_seconds=clamp_int(args.get("leaseSeconds", 900), 60, 86_400),
    )
    return {
        "claimed": claimed,
        "workerPrompt": KANBAN_WORKER_PROMPT if claimed else None,
    }


KANBAN_WORKER_PROMPT = (
    "Kanban worker lifecycle: call kanban_show for the assigned task, work only in the assigned workspace, "
    "post kanban_heartbeat during long work, use kanban_block when waiting on input, and use kanban_complete "
    "only when the task is terminally complete with a concise handoff."
)

# Workers must not recursively spawn more swarms or block on the user.
KANBAN_WORKER_BLOCKED = {"kanban_run", "kanban_decompose", "delegate_task", "clarify"}


def _kanban_worker_cap(store: Any) -> int:
    if store is None:
        return 80
    try:
        return max(1, int(store.get_setting("agent.subagent_max_iterations", 80)))
    except (TypeError, ValueError):
        return 80


def kanban_decompose(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    store = require_store(context)
    goal = require_string(args, "goal")
    if context.auxiliary is None or not context.auxiliary.available(context.api_key):
        return {"error": "Decomposition requires an auxiliary model and an API key."}
    from ..kanban_decompose import commit_plan, plan_decomposition

    assignees = args.get("assignees") if isinstance(args.get("assignees"), list) else None
    default_assignee = optional_string(args.get("defaultAssignee")) or "worker"
    board_id = optional_string(args.get("boardId")) or "default"
    try:
        plan = plan_decomposition(
            context.auxiliary,
            goal=goal,
            body=optional_string(args.get("detail")) or "",
            assignees=[str(a) for a in assignees] if assignees else [default_assignee],
            default_assignee=default_assignee,
            api_key=context.api_key,
        )
    except ValueError as error:
        return {"error": str(error)}
    created = commit_plan(store, plan, board_id=board_id, workspace_path=context.workspace_path)
    return {
        "fanout": plan["fanout"],
        "rationale": plan.get("rationale"),
        "created": [{"id": task["id"], "title": task["title"], "assignee": task.get("assignee")} for task in created],
    }


def kanban_run(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    store = require_store(context)
    if not openai_usable(context):
        return {"error": "Running kanban workers requires an OpenAI API key or Sign in with ChatGPT."}
    from ..kanban_dispatch import KanbanDispatcher

    board_id = optional_string(args.get("boardId")) or "default"
    drain = args.get("drain", True)
    max_concurrent = clamp_int(store.get_setting("kanban.max_concurrent", 2), 1, 8)
    failure_limit = clamp_int(store.get_setting("kanban.failure_limit", 2), 1, 10)
    dispatcher = KanbanDispatcher(
        store,
        _make_kanban_worker_runner(context),
        max_concurrent=max_concurrent,
        failure_limit=failure_limit,
    )
    return dispatcher.drain(board_id) if drain else dispatcher.tick(board_id)


def _make_kanban_worker_runner(context: ToolContext):
    import uuid

    from ..agent_runner import AgentRunner, ChildGraphEmitter
    from ..providers import DEFAULT_OPENAI_MODEL, OpenAIProvider
    from .filesystem import create_workspace_registry
    from .productivity import NoopRunGraph

    base = create_workspace_registry()
    worker_registry = base.subset(set(base.names()) - KANBAN_WORKER_BLOCKED)

    def run_worker(task: dict[str, Any], worker_context: str) -> dict[str, Any]:
        store = require_store(context)
        workspace_path = task.get("workspacePath") or context.workspace_path
        worker_session = store.create_session(
            title=f"Kanban: {task['title'][:48]}", workspace_path=workspace_path, source="kanban"
        )
        run_id = uuid.uuid4().hex
        subagent_node = None
        child_graph: Any = NoopRunGraph()
        if context.graph is not None:
            subagent_node = context.graph.make_run_node(
                f"kanban-{run_id}", None, 0, f"kanban: {task['title'][:40]}", task.get("assignee") or "worker", "subagent"
            )
            context.graph.emit_run_event(
                "node_started", context.session_id, context.turn_id or "", context.run_title or "", "running", subagent_node
            )
            child_graph = ChildGraphEmitter(
                context.graph,
                parent_session_id=context.session_id,
                parent_turn_id=context.turn_id or "",
                parent_run_title=context.run_title or "",
                subagent_node=subagent_node,
                prefix=f"k{run_id[:6]}-",
            )
        runner = AgentRunner(
            store=store,
            provider=OpenAIProvider(api_key=context.api_key),
            graph=child_graph,
            permission_requester=context.permission_requester,
            main_requester=context.main_requester,
            registry=worker_registry,
            auxiliary=context.auxiliary,
            permission_policy=context.permission_policy,
        )
        message = (
            f"{worker_context}\n\n"
            "Work this kanban task to completion using the available tools. "
            "End with a concise handoff summary of what you did and produced."
        )
        try:
            run = runner.run(
                session_id=worker_session["id"],
                turn_id=f"kanban-{run_id}",
                run_title=task["title"][:80],
                message=message,
                persisted_user_content=f"Kanban task: {task['title']}",
                model=DEFAULT_OPENAI_MODEL,
                workspace_path=workspace_path,
                attachments=[],
                execution_auth_mode=context.execution_auth_mode,
                api_key=context.api_key,
                image_api_key=context.image_api_key,
                emit_delta=lambda _delta: None,
                interrupt_check=context.interrupt_check,
                max_iterations_override=_kanban_worker_cap(store),
                call_budget=context.call_budget,
            )
            if subagent_node is not None:
                context.graph.complete_run_node(subagent_node)
                context.graph.emit_run_event(
                    "node_completed", context.session_id, context.turn_id or "", context.run_title or "", "running", subagent_node
                )
            return {"ok": not run.interrupted, "summary": run.final_text}
        except Exception as error:  # noqa: BLE001
            if subagent_node is not None:
                context.graph.fail_run_node(subagent_node, str(error))
                context.graph.emit_run_event(
                    "node_failed", context.session_id, context.turn_id or "", context.run_title or "", "running", subagent_node
                )
            return {"ok": False, "error": str(error)}

    return run_worker


def require_store(context: ToolContext):
    if context.store is None:
        raise RuntimeError("Store is unavailable in tool context")
    return context.store
