"""Router (phased vs passthrough) and refiner (build the chapter plan).

Both use the auxiliary (cheap) model, keyed by task name. Failures degrade
safely to "not phased" / "no chapters" so a flaky aux model never blocks a turn.
"""

from __future__ import annotations

import json
import re
from typing import Any

from .plan import PlanChapter

ROUTER_SYSTEM = """Decide whether a user request is a genuinely multi-step task that benefits from being split into ordered, self-contained chapters (e.g. "first design X, then implement it, then test it"), versus a single request best handled in one pass.

Do NOT phase media-batch requests: if the user asks to generate multiple images / variations / logos / illustrations, route to {"phased": false}. The image_generate tool already batches internally with a count; splitting across chapters or delegates makes the batch slower and fragments the gallery.

Respond with ONE JSON object: {"phased": true|false, "reason": "<one short sentence>"}.
Default to false for simple questions, single edits, or anything that isn't clearly sequential multi-step work."""

REFINER_SYSTEM = """Split the task into an ordered list of self-contained chapters. Each chapter must be runnable on its own given the SUMMARIES of prior chapters (it will run with fresh context). Keep the list minimal — only split where steps are genuinely sequential.

Media-batch invariant: if the task includes generating multiple images / variations / logos / illustrations, do not split that generation across chapters and do not create delegate-style subwork. Return one chapter that instructs the agent to call image_generate exactly once with count=N.

Respond with ONE JSON object: {"chapters": [{"title": "<short>", "instruction": "<what to do, and what 'done' looks like>"}]}.
Return a single chapter if the task isn't really multi-step."""

CHAPTER_PLAN_SYSTEM = """Create a concise execution plan for the current chapter.
This is not chapter decomposition. Do not split the work into child chapters.
Use the provided current chapter context, including prior chapter summaries if present.
If the chapter's work splits into 3 or more genuinely independent threads — e.g. per-country, per-entity, or per-source research with no dependency between them — plan to run them concurrently with delegate_task, one self-contained, well-scoped task per thread (clear goal, what "done" looks like, what to return), instead of working through them sequentially. This is delegation within the chapter, NOT chapter decomposition. Keep single or genuinely sequential work inline.
Return one JSON object: {"plan": "<short actionable checklist>"}.
The plan should emphasize evidence gathering, tool/file inspection where needed,
validation, and not cutting corners. If the chapter is trivial, return a very short plan.
"""

CRITERIA_SYSTEM = """You write the success criteria a finished chapter must meet. They are checked LATER by an independent evaluator that can read files and re-inspect the source. The executing agent never sees these criteria, so write them to catch work that quietly fell short of the plan.

Derive the criteria from the chapter instruction and its execution plan. Cover two things:
1. Completeness — every concrete thing the instruction/plan calls for is actually present and correct. For anything countable or enumerable (errors to fix, items to find, files to produce), phrase the criterion as a verification procedure the evaluator runs against the SOURCE ("independently re-derive X from the source and confirm the output covers all of it"), not a vague check — the common failure is the output silently covering fewer than it should.
2. Output format — the result is in the exact shape the instruction/plan requires (file(s), structure, fields, format).

Each criterion must be concrete and independently verifiable from the source/workspace. Do not write criteria about process or effort, only about the finished result.

Respond with ONE JSON object: {"criteria": ["<criterion 1>", "<criterion 2>", ...]}.
Keep it tight — only what genuinely defines "done" for this chapter."""


MEDIA_TERMS = re.compile(
    r"\b(image|images|picture|pictures|photo|photos|illustration|illustrations|logo|logos|"
    r"icon|icons|poster|posters|sticker|stickers|avatar|avatars)\b",
    re.IGNORECASE,
)
MEDIA_BATCH_TERMS = re.compile(
    r"\b(multiple|several|many|batch|variations?|versions?|options?|set of|series of)\b",
    re.IGNORECASE,
)
MEDIA_COUNT = re.compile(
    r"\b(?:[2-9]|[1-9]\d{1,2}|500|two|three|four|five|six|seven|eight|nine|ten|"
    r"dozen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred)\b",
    re.IGNORECASE,
)


def is_media_batch_request(message: str) -> bool:
    """Detect obvious multi-image generation requests that must stay as one
    image_generate(count=N) batch instead of being phased into chapters."""
    text = message or ""
    if not MEDIA_TERMS.search(text):
        return False
    return bool(MEDIA_BATCH_TERMS.search(text) or MEDIA_COUNT.search(text))


def _extract_json(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1]
            if text.lstrip().lower().startswith("json"):
                text = text.lstrip()[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("no JSON object found")
    return json.loads(text[start : end + 1])


def route(auxiliary: Any, message: str, api_key: str | None) -> dict[str, Any]:
    if is_media_batch_request(message):
        return {"phased": False, "reason": "media batch should run as one image_generate count batch"}
    try:
        raw = auxiliary.call(
            task="pre_execution_router",
            system=ROUTER_SYSTEM,
            user=message[:4000],
            api_key=api_key,
            max_tokens=200,
        )
        data = _extract_json(raw)
        return {"phased": bool(data.get("phased")), "reason": str(data.get("reason") or "")}
    except Exception:
        return {"phased": False, "reason": "router unavailable"}


def refine(auxiliary: Any, message: str, api_key: str | None, max_leaves: int) -> list[PlanChapter]:
    try:
        raw = auxiliary.call(
            task="pre_execution_refiner",
            system=REFINER_SYSTEM,
            user=message[:8000],
            api_key=api_key,
            max_tokens=1_500,
        )
        data = _extract_json(raw)
    except Exception:
        return []
    chapters: list[PlanChapter] = []
    for entry in data.get("chapters") or []:
        if not isinstance(entry, dict):
            continue
        title = str(entry.get("title") or "").strip()
        instruction = str(entry.get("instruction") or "").strip()
        if title and instruction:
            chapters.append(PlanChapter(title=title[:120], instruction=instruction))
        if len(chapters) >= max_leaves:
            break
    return chapters


def generate_criteria(auxiliary: Any, instruction: str, plan: str, api_key: str | None) -> list[str]:
    """Derive the success-criteria checklist a chapter's output must meet.

    Generated from the plan + instruction (never from the output) and never shown to
    the executing agent, so the later eval is a held-out check. Fail-soft: an empty
    list means "no criteria" and the caller skips evaluation rather than blocking.
    """
    try:
        raw = auxiliary.call(
            task="pre_execution_criteria",
            system=CRITERIA_SYSTEM,
            user=f"Chapter instruction:\n{instruction[:4000]}\n\nExecution plan:\n{plan[:4000]}",
            api_key=api_key,
            max_tokens=800,
        )
        data = _extract_json(raw)
    except Exception:
        return []
    items = [str(c).strip() for c in (data.get("criteria") or []) if str(c).strip()]
    return items[:20]


def plan_chapter_execution(auxiliary: Any, message: str, api_key: str | None) -> str:
    """Return a short just-in-time execution plan for the current chapter.

    This is deliberately fail-soft: planning is advisory and must never block
    the chapter from executing.
    """
    try:
        raw = auxiliary.call(
            task="pre_execution_chapter_plan",
            system=CHAPTER_PLAN_SYSTEM,
            user=message[:8000],
            api_key=api_key,
            max_tokens=800,
        )
        data = _extract_json(raw)
        plan = str(data.get("plan") or "").strip()
        return plan[:4000]
    except Exception:
        return ""
