"""Kanban dispatcher.

Adame's claim/lease/dependency logic already exists in the Store; this adds the loop on top, running workers IN-PROCESS (not detached
subprocesses) so their work is visible in the run-graph.

``run_worker`` is injected so the executor (an AgentRunner-based child run, or a
fake in tests) is decoupled from scheduling.
"""

from __future__ import annotations

import os
from typing import Any, Callable

DEFAULT_MAX_CONCURRENT = 2
DEFAULT_FAILURE_LIMIT = 2

# run_worker(task: dict, worker_context: str) -> {"ok": bool, "summary": str|None, "error": str|None}
WorkerRunner = Callable[[dict[str, Any], str], dict[str, Any]]


class KanbanDispatcher:
    def __init__(
        self,
        store: Any,
        run_worker: WorkerRunner,
        *,
        max_concurrent: int = DEFAULT_MAX_CONCURRENT,
        failure_limit: int = DEFAULT_FAILURE_LIMIT,
    ) -> None:
        self.store = store
        self.run_worker = run_worker
        self.max_concurrent = max(1, max_concurrent)
        self.failure_limit = max(1, failure_limit)

    def tick(self, board_id: str = "default", worker_id: str | None = None) -> dict[str, Any]:
        """Claim and run up to the concurrency cap of ready tasks once."""
        worker_id = worker_id or f"adame-dispatch-{os.getpid()}"
        running = self.store.count_running_tasks(board_id)
        capacity = max(0, self.max_concurrent - running)
        if capacity == 0:
            return {"claimed": 0, "ran": 0, "results": [], "reason": "at concurrency cap"}

        claimed = self.store.claim_kanban_tasks(board_id=board_id, worker_id=worker_id, limit=capacity)
        results: list[dict[str, Any]] = []
        for task in claimed:
            task_id = task["id"]
            try:
                worker_context = self.store.build_worker_context(task_id)
            except Exception as error:  # noqa: BLE001
                worker_context = task.get("detail") or task.get("title") or ""
                _ = error
            try:
                outcome = self.run_worker(task, worker_context)
            except Exception as error:  # noqa: BLE001
                outcome = {"ok": False, "error": str(error)}

            if outcome.get("ok"):
                self.store.update_kanban_task(task_id, "done", detail=outcome.get("summary") or "completed")
                results.append({"taskId": task_id, "status": "done"})
                continue

            attempts = int(task.get("attemptCount") or 0)
            error_text = outcome.get("error") or "worker failed"
            if attempts >= self.failure_limit:
                self.store.update_kanban_task(
                    task_id, "blocked", detail=f"Circuit breaker: gave up after {attempts} attempts. {error_text}"
                )
                results.append({"taskId": task_id, "status": "blocked", "reason": "circuit_breaker"})
            else:
                self.store.requeue_kanban_task(task_id, error=error_text)
                results.append({"taskId": task_id, "status": "ready", "retry": True})
        return {"claimed": len(claimed), "ran": len(claimed), "results": results}

    def drain(self, board_id: str = "default", max_ticks: int = 50) -> dict[str, Any]:
        """Run ticks until no work is claimable or max_ticks reached."""
        all_results: list[dict[str, Any]] = []
        ticks = 0
        for _ in range(max_ticks):
            ticks += 1
            outcome = self.tick(board_id)
            all_results.extend(outcome["results"])
            if outcome["claimed"] == 0:
                break
        return {"ticks": ticks, "results": all_results}
