"""Phased-execution orchestrator (additive, behind a kill switch).

Wraps a normal chat turn: a router decides whether the request is multi-step; if
so a refiner produces ordered chapters; each chapter runs as an *isolated* agent
turn (fresh context) with a smaller iteration cap; after each, a gate verifies the
chapter's claimed artifacts exist before the next runs; finally the chapter
summaries are synthesized into one answer.

Recursion: a chapter can itself be phased, bounded by its own depth counter
(max 4). Leaf execution is delegated to a ``run_leaf`` callback so this module
stays decoupled from the agent runner and is easy to test.

``run_leaf(message, depth, phased) -> {"final_text", "interrupted"}``
``emit_event(event: dict) -> None`` (optional, for run-graph visibility)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

from .evaluate import build_fix_feedback
from .plan import parse_handoff, verify_gate
from .planner import generate_criteria, is_media_batch_request, plan_chapter_execution, refine, route

MAX_DEPTH_CAP = 4  # hard ceiling regardless of settings (per product decision)


@dataclass
class PreExecConfig:
    enabled: bool = False
    max_depth: int = 4
    max_leaves: int = 8
    chapter_max_iterations: int = 60
    chapter_planning_enabled: bool = True
    chapter_eval_enabled: bool = True
    chapter_eval_max_attempts: int = 3


def load_config(store: Any) -> PreExecConfig:
    def _int(key: str, default: int) -> int:
        try:
            return int(store.get_setting(key, default))
        except (TypeError, ValueError):
            return default

    return PreExecConfig(
        enabled=bool(store.get_setting("pre_execution.enabled", False)),
        max_depth=max(1, min(MAX_DEPTH_CAP, _int("pre_execution.max_depth", 4))),
        max_leaves=max(2, min(16, _int("pre_execution.max_leaves", 8))),
        chapter_max_iterations=max(1, _int("pre_execution.chapter_max_iterations", 60)),
        chapter_planning_enabled=bool(store.get_setting("pre_execution.chapter_planning_enabled", True)),
        chapter_eval_enabled=bool(store.get_setting("pre_execution.chapter_eval_enabled", True)),
        chapter_eval_max_attempts=max(1, min(5, _int("pre_execution.chapter_eval_max_attempts", 3))),
    )


def format_attachment_manifest(source_attachments: list[dict[str, Any]] | None) -> str:
    """Return a metadata-only manifest for original user attachments.

    Child chapters intentionally do not receive the full parent turn or live
    ``attachments`` payload because that can inline images/multimodal content and
    contaminate isolated chapter context. This manifest is only a source/capability
    reference: file contents are never included here, and a chapter must still read
    any needed source file with tools before relying on it.
    """
    if not source_attachments:
        return ""
    lines = [
        "",
        "Original source attachments are available on disk. Use them only if your chapter requires the original source material:",
    ]
    for attachment in source_attachments:
        if not isinstance(attachment, dict):
            continue
        name = str(attachment.get("name") or "")
        path = str(attachment.get("path") or "")
        if not path:
            continue
        mime_type = str(attachment.get("mimeType") or attachment.get("mime_type") or "")
        size = attachment.get("size")
        size_text = f"{size} bytes" if size is not None else "unknown size"
        lines.append(f"- name: {name}; path: {path}; mimeType: {mime_type}; size: {size_text}")
    return "\n".join(lines) if len(lines) > 2 else ""


CHAPTER_HANDOFF = (
    "\n\nWhen finished, end your reply with:\n"
    "<chapter_handoff>summary: <what you did and produced>; "
    "artifacts: <comma-separated file paths you created, or none></chapter_handoff>"
)


def _compose_context(
    instruction: str,
    prior: list[tuple[str, str]],
    source_attachments: list[dict[str, Any]] | None = None,
) -> str:
    parts = [instruction]
    manifest = format_attachment_manifest(source_attachments)
    if manifest:
        parts.append(manifest)
    if prior:
        parts.append("\n\nResults of prior steps (for context):")
        for title, summary in prior:
            parts.append(f"- {title}: {summary}")
    return "\n".join(parts)


def _assemble_execution_prompt(
    context: str,
    plan: str,
    *,
    with_handoff: bool,
    prev_output: str = "",
    fix_feedback: str = "",
) -> str:
    parts = [context]
    if plan.strip():
        parts.append(
            "\n\nExecution plan for this chapter:\n"
            f"{plan.strip()}\n\n"
            "Use this as the initial strategy. If evidence during execution contradicts it, "
            "adjust and explain in your handoff. Do not split this into further chapters."
        )
    if fix_feedback.strip():
        # Re-attempt: the prior output plus targeted gaps from the eval. Kept before the
        # handoff marker so the handoff stays last.
        parts.append(
            "\n\nThis is a re-attempt. Your previous output was:\n"
            f"{prev_output.strip()[:4000]}\n\n"
            f"{fix_feedback.strip()}"
        )
    if with_handoff:
        parts.append(CHAPTER_HANDOFF)
    return "".join(parts)


def _should_plan(message: str, depth: int, config: PreExecConfig, *, reason: str) -> bool:
    if not config.chapter_planning_enabled:
        return False
    if is_media_batch_request(message):
        return False
    if depth > 0:
        return True
    return reason == "refine_collapsed"


def _run_current_chapter(
    message: str,
    *,
    depth: int,
    config: PreExecConfig,
    auxiliary: Any,
    api_key: str | None,
    run_leaf: Callable[[str, int, bool], dict[str, Any]],
    emit: Callable[[dict[str, Any]], None],
    reason: str,
    run_eval: Callable[[str, list[str], str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    plan = ""
    if _should_plan(message, depth, config, reason=reason):
        emit({"type": "chapter_plan_started", "depth": depth, "reason": reason})
        plan = plan_chapter_execution(auxiliary, message, api_key)
        emit({"type": "chapter_plan_completed", "depth": depth, "plan": plan, "reason": reason})

    # Eval&iterate applies to real chapter leaves (depth>0) that have a plan. Generate a
    # held-out success-criteria checklist (from the plan + instruction, never shown to the
    # executor), run the chapter, then independently evaluate the output. On failure, feed
    # targeted fixes back and re-run — up to a cap, with a no-progress guard. The first
    # attempt is fully blind; retries see only the eval's fix feedback, not the criteria.
    eval_on = (
        config.chapter_eval_enabled
        and depth > 0
        and run_eval is not None
        and bool(plan.strip())
        and not is_media_batch_request(message)
    )
    criteria = generate_criteria(auxiliary, message, plan, api_key) if eval_on else []
    eval_on = eval_on and bool(criteria)

    prev_output = ""
    fix_feedback = ""
    prev_fail_count: int | None = None
    result: dict[str, Any] = {"final_text": "", "interrupted": False, "phased": False}
    max_attempts = config.chapter_eval_max_attempts if eval_on else 1
    for attempt in range(1, max_attempts + 1):
        full = _assemble_execution_prompt(
            message, plan, with_handoff=depth > 0, prev_output=prev_output, fix_feedback=fix_feedback
        )
        result = run_leaf(full, depth, depth > 0)
        result["phased"] = False
        if not eval_on or result.get("interrupted") or result.get("failed"):
            break
        output = str(result.get("final_text") or "")
        emit({"type": "chapter_eval_started", "depth": depth, "attempt": attempt})
        verdict = run_eval(message, criteria, output, depth) or {}
        emit({"type": "chapter_eval_completed", "depth": depth, "attempt": attempt, "verdict": verdict})
        if verdict.get("passed", True):
            break
        fails = len(verdict.get("failed_criteria") or [])
        # No-progress guard: stop iterating once the failing-criteria count stops shrinking.
        if prev_fail_count is not None and fails >= prev_fail_count:
            break
        prev_fail_count = fails
        if attempt < max_attempts:
            prev_output = output
            fix_feedback = build_fix_feedback(verdict)
    return result


def _synthesize(results: list[dict[str, str]], *, halted: str | None = None, interrupted: bool = False) -> str:
    lines: list[str] = []
    if halted:
        lines.append(f"Stopped: a step failed verification — {halted}")
    elif interrupted:
        lines.append("Stopped by user before all steps completed.")
    lines.append("Steps attempted:" if (halted or interrupted) else "Completed all steps:")
    for result in results:
        lines.append(f"\n## {result['title']}\n{result['summary']}")
    return "\n".join(lines)


def run_with_orchestration(
    *,
    message: str,
    store: Any,
    auxiliary: Any,
    api_key: str | None,
    run_leaf: Callable[[str, int, bool], dict[str, Any]],
    emit_event: Callable[[dict[str, Any]], None] | None = None,
    workspace_path: str | None = None,
    source_attachments: list[dict[str, Any]] | None = None,
    force_enabled: bool = False,
    run_eval: Callable[[str, list[str], str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    config = load_config(store)
    # MAX mode turns phased pre-execution on for this turn regardless of the stored
    # setting (which remains the fallback when MAX is off).
    if force_enabled and not config.enabled:
        config = replace(config, enabled=True)
    emit = emit_event or (lambda _event: None)
    if not config.enabled or auxiliary is None or not auxiliary.available(api_key):
        result = run_leaf(message, 0, False)
        result["phased"] = False
        return result
    return _orchestrate(
        message,
        depth=0,
        config=config,
        auxiliary=auxiliary,
        api_key=api_key,
        run_leaf=run_leaf,
        emit=emit,
        workspace_path=workspace_path,
        source_attachments=source_attachments,
        run_eval=run_eval,
    )


def _orchestrate(
    message: str,
    *,
    depth: int,
    config: PreExecConfig,
    auxiliary: Any,
    api_key: str | None,
    run_leaf: Callable[[str, int, bool], dict[str, Any]],
    emit: Callable[[dict[str, Any]], None],
    workspace_path: str | None,
    source_attachments: list[dict[str, Any]] | None,
    run_eval: Callable[[str, list[str], str, int], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if depth >= config.max_depth:
        # max_depth is clamped to at least 1, so this branch is only reachable
        # for actual chapter depth; depth > 0 preserves the prior handoff flag.
        return _run_current_chapter(
            message,
            depth=depth,
            config=config,
            auxiliary=auxiliary,
            api_key=api_key,
            run_leaf=run_leaf,
            emit=emit,
            reason="max_depth",
            run_eval=run_eval,
        )

    decision = route(auxiliary, message, api_key)
    if not decision["phased"]:
        return _run_current_chapter(
            message,
            depth=depth,
            config=config,
            auxiliary=auxiliary,
            api_key=api_key,
            run_leaf=run_leaf,
            emit=emit,
            reason="router_not_phased",
            run_eval=run_eval,
        )

    chapters = refine(auxiliary, message, api_key, config.max_leaves)
    if len(chapters) <= 1:
        return _run_current_chapter(
            message,
            depth=depth,
            config=config,
            auxiliary=auxiliary,
            api_key=api_key,
            run_leaf=run_leaf,
            emit=emit,
            reason="refine_collapsed",
            run_eval=run_eval,
        )

    emit({"type": "plan_started", "depth": depth, "chapters": [chapter.title for chapter in chapters]})
    prior: list[tuple[str, str]] = []
    results: list[dict[str, str]] = []
    for index, chapter in enumerate(chapters):
        emit({"type": "chapter_started", "depth": depth, "index": index, "title": chapter.title})
        leaf = _orchestrate(
            _compose_context(chapter.instruction, prior, source_attachments),
            depth=depth + 1,
            config=config,
            auxiliary=auxiliary,
            api_key=api_key,
            run_leaf=run_leaf,
            emit=emit,
            workspace_path=workspace_path,
            source_attachments=source_attachments,
            run_eval=run_eval,
        )
        handoff = parse_handoff(str(leaf.get("final_text") or ""))
        results.append({"title": chapter.title, "summary": str(handoff["summary"])})

        ok, reason = verify_gate(handoff, workspace_path)
        # A chapter that exhausted its revert+retry attempts (leaf "failed") halts the
        # run rather than letting the next chapter build on a broken result — the same
        # treatment as a failed artifact gate. ``failed`` is propagated so a halt deep
        # in the recursion bubbles up instead of reading as a completed chapter.
        if leaf.get("failed") or not ok:
            halt_reason = reason or str(leaf.get("final_text") or "chapter execution failed")
            emit({"type": "chapter_failed", "depth": depth, "index": index, "title": chapter.title, "reason": halt_reason})
            return {"final_text": _synthesize(results, halted=halt_reason), "interrupted": bool(leaf.get("interrupted")), "phased": True, "failed": True}
        emit({"type": "chapter_completed", "depth": depth, "index": index, "title": chapter.title})

        if leaf.get("interrupted"):
            return {"final_text": _synthesize(results, interrupted=True), "interrupted": True, "phased": True}
        prior.append((chapter.title, str(handoff["summary"])))

    return {"final_text": _synthesize(results), "interrupted": False, "phased": True}
