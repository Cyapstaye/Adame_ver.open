"""LLM-driven task decomposition.

Ports Adame's decompose: the auxiliary model turns a goal into a small task graph
returned as JSON ({fanout, tasks:[{title, body, assignee, parents:[0-based sibling
indices]}]}). Parent refs are offsets into the sibling list (no ids exist yet),
unknown assignees fall back to a default (nothing is ever unassigned), and the
graph is cycle-checked (Kahn) before it can be committed.

The plan is returned without writing, so the GUI can show an editable DAG preview
before committing it to the board.
"""

from __future__ import annotations

import json
from typing import Any

SYSTEM_PROMPT = """You break a goal into a small DAG of concrete, independently-actionable subtasks for AI worker agents.

Return ONE JSON object, no prose, with this shape:
{
  "fanout": true,
  "rationale": "one sentence",
  "tasks": [
    {"title": "short imperative", "body": "what to do and what 'done' means", "assignee": "<role>", "parents": [<indices of tasks that must finish first>]}
  ]
}

Rules:
- "parents" are 0-based indices into THIS tasks array (a task depends on those completing first). Use [] for tasks that can start immediately.
- Keep it minimal: only split when subtasks are genuinely independent or sequential. If the goal is a single unit of work, return {"fanout": false}.
- Never create a cycle. Never reference an index out of range or a task's own index.
- Assign each task to one of the provided roles; if unsure, use the default role."""


def _extract_json_blob(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        # strip a ```json ... ``` fence
        text = text.split("```", 2)[1] if text.count("```") >= 2 else text.strip("`")
        if text.lstrip().startswith("json"):
            text = text.lstrip()[4:]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Decomposition response did not contain a JSON object.")
    return json.loads(text[start : end + 1])


def _normalize_assignee(value: Any, assignees: list[str], default_assignee: str) -> str:
    if isinstance(value, str) and value in assignees:
        return value
    return default_assignee


def _clean_parents(parents: Any, index: int, count: int) -> list[int]:
    if not isinstance(parents, list):
        return []
    cleaned: list[int] = []
    for parent in parents:
        if isinstance(parent, bool):
            continue
        if isinstance(parent, int) and 0 <= parent < count and parent != index and parent not in cleaned:
            cleaned.append(parent)
    return cleaned


def has_cycle(num_nodes: int, edges: list[tuple[int, int]]) -> bool:
    """edges = (parent, child). True if the graph has a cycle (Kahn's algorithm)."""
    indegree = [0] * num_nodes
    adjacency: dict[int, list[int]] = {i: [] for i in range(num_nodes)}
    for parent, child in edges:
        adjacency[parent].append(child)
        indegree[child] += 1
    queue = [i for i in range(num_nodes) if indegree[i] == 0]
    visited = 0
    while queue:
        node = queue.pop()
        visited += 1
        for nxt in adjacency[node]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    return visited != num_nodes


def plan_decomposition(
    auxiliary: Any,
    *,
    goal: str,
    body: str = "",
    assignees: list[str] | None = None,
    default_assignee: str = "worker",
    api_key: str | None = None,
) -> dict[str, Any]:
    assignees = assignees or [default_assignee]
    if default_assignee not in assignees:
        assignees = [*assignees, default_assignee]

    user = (
        f"Goal: {goal[:400]}\n\n"
        f"Detail: {body[:4000]}\n\n"
        f"Available roles: {', '.join(assignees)}\n"
        f"Default role: {default_assignee}"
    )
    raw = auxiliary.call(task="decompose", system=SYSTEM_PROMPT, user=user, api_key=api_key, max_tokens=2_000)
    data = _extract_json_blob(raw)

    if not data.get("fanout") or not isinstance(data.get("tasks"), list) or not data["tasks"]:
        return {
            "fanout": False,
            "tasks": [{"title": goal[:120], "body": body, "assignee": default_assignee, "parents": []}],
        }

    raw_tasks = [task for task in data["tasks"] if isinstance(task, dict) and task.get("title")]
    count = len(raw_tasks)
    tasks: list[dict[str, Any]] = []
    edges: list[tuple[int, int]] = []
    for index, task in enumerate(raw_tasks):
        parents = _clean_parents(task.get("parents"), index, count)
        for parent in parents:
            edges.append((parent, index))
        tasks.append(
            {
                "title": str(task["title"])[:200],
                "body": str(task.get("body") or "")[:4000],
                "assignee": _normalize_assignee(task.get("assignee"), assignees, default_assignee),
                "parents": parents,
            }
        )

    if has_cycle(count, edges):
        raise ValueError("Decomposition produced a cyclic task graph; refusing to commit.")

    return {"fanout": True, "rationale": str(data.get("rationale") or ""), "tasks": tasks}


def commit_plan(
    store: Any,
    plan: dict[str, Any],
    *,
    board_id: str = "default",
    workspace_path: str | None = None,
) -> list[dict[str, Any]]:
    """Write a (validated) plan to the board: create tasks, then sibling links.

    All tasks start 'ready'; the claim-time dependency gate enforces ordering.
    """
    tasks = plan.get("tasks") or []
    created: list[dict[str, Any]] = []
    for task in tasks:
        created.append(
            store.add_kanban_task(
                str(task["title"]),
                detail=task.get("body"),
                board_id=board_id,
                status="ready",
                assignee=task.get("assignee"),
                workspace_path=workspace_path,
            )
        )
    for index, task in enumerate(tasks):
        for parent_index in task.get("parents", []):
            if 0 <= parent_index < len(created):
                store.add_kanban_link(created[parent_index]["id"], created[index]["id"], board_id=board_id)
    return created
