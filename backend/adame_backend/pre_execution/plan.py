"""Pre-execution plan data, handoff parsing, and the integrity gate.

A chapter is a self-contained step. When a chapter agent finishes it emits a
``<chapter_handoff>`` block declaring a summary and any artifacts it created. The
gate verifies those *claimed* artifacts actually exist on disk before the next
chapter runs — the "don't trust the LLM's self-report" principle.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

MAX_SUMMARY_CHARS = 800
MAX_ARTIFACTS = 20


@dataclass
class PlanChapter:
    title: str
    instruction: str


def parse_handoff(text: str) -> dict[str, object]:
    """Extract {summary, artifacts} from a chapter agent's final text."""
    text = text or ""
    match = re.search(r"<chapter_handoff>(.*?)</chapter_handoff>", text, re.DOTALL | re.IGNORECASE)
    if not match:
        return {"summary": text.strip()[:MAX_SUMMARY_CHARS], "artifacts": []}
    block = match.group(1)
    # Split on the 'artifacts:' marker so the summary doesn't swallow the artifact list.
    marker = re.search(r"artifacts:", block, re.IGNORECASE)
    summary_part = block[: marker.start()] if marker else block
    artifacts_part = block[marker.end():] if marker else ""

    summary_match = re.search(r"summary:\s*(.*)", summary_part, re.IGNORECASE | re.DOTALL)
    summary = (summary_match.group(1) if summary_match else summary_part).strip().strip(";").strip()
    summary = summary[:MAX_SUMMARY_CHARS]

    artifacts: list[str] = []
    for raw in re.split(r"[,\n]", artifacts_part):
        candidate = raw.strip().strip(";").strip()
        if candidate and candidate.lower() not in {"none", "n/a", "-"}:
            artifacts.append(candidate)
    return {"summary": summary, "artifacts": artifacts[:MAX_ARTIFACTS]}


def verify_gate(handoff: dict[str, object], workspace_path: str | None) -> tuple[bool, str | None]:
    """Fail if the chapter claimed artifacts that don't exist on disk."""
    artifacts = handoff.get("artifacts") or []
    if not artifacts:
        return True, None
    missing: list[str] = []
    for path_str in artifacts:  # type: ignore[assignment]
        candidate = Path(str(path_str))
        if not candidate.is_absolute() and workspace_path:
            candidate = Path(workspace_path) / str(path_str)
        try:
            exists = candidate.exists()
        except OSError:
            exists = False
        if not exists:
            missing.append(str(path_str))
    if missing:
        return False, f"claimed artifact(s) that do not exist: {', '.join(missing)}"
    return True, None
