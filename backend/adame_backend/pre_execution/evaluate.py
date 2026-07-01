"""Chapter eval: judge a leaf chapter's output against its success criteria, and
turn a failing verdict into targeted fix instructions for the next iteration.

The eval itself is a real tool-using agent turn (driven by the server, not a cheap
auxiliary call) because completeness checks must independently re-inspect the source —
you cannot tell "3 of 4 errors fixed" from the output text alone. This module only
owns the prompt, the verdict contract, and the fix meta-prompt; running the turn is
the caller's job (it injects the ``run_eval`` callback).
"""

from __future__ import annotations

import json
import re
from typing import Any

EVAL_SYSTEM = """You are an independent evaluator. A chapter has produced an output; decide whether it ACTUALLY meets its success criteria — not whether it looks plausible.

Do NOT trust the output's own claims. Use your tools to independently re-inspect the source material and workspace and verify each criterion yourself. For completeness criteria (e.g. "all N errors fixed", "every item listed"), re-derive the answer from the source and compare against the output — your job is to find what it missed.

When done, end your reply with exactly one line and nothing after it:
<eval_verdict>{"passed": true|false, "failed_criteria": ["<each criterion not met>"], "evidence": "<what you found, especially anything the output missed>", "severity": "patchable"|"structural", "fix": "<targeted instructions to close the gaps>"}</eval_verdict>

passed is true only when EVERY criterion is met. Use severity "patchable" when the gaps can be fixed by editing the existing output, "structural" when the output is fundamentally wrong and should be redone."""

_VERDICT_RE = re.compile(r"<eval_verdict>(.*?)</eval_verdict>", re.DOTALL)


def build_eval_prompt(instruction: str, criteria: list[str], output: str) -> str:
    """The user message for the eval agent turn."""
    criteria_block = "\n".join(f"- {c}" for c in criteria)
    return (
        f"Chapter instruction:\n{instruction}\n\n"
        f"Success criteria to verify:\n{criteria_block}\n\n"
        f"The chapter's output to evaluate:\n{output}\n\n"
        "Independently verify each criterion against the source/workspace using your tools, "
        "then emit the verdict line."
    )


def parse_verdict(text: str) -> dict[str, Any]:
    """Extract the ``<eval_verdict>`` JSON. Fail-soft: anything unparseable counts as a
    PASS (``parsed=False``) so a flaky evaluator never wedges a chapter — the same
    fail-open posture as the router/planner."""
    match = _VERDICT_RE.search(text or "")
    if not match:
        return _passthrough(parsed=False)
    try:
        data = json.loads(match.group(1).strip())
    except (json.JSONDecodeError, ValueError):
        return _passthrough(parsed=False)
    severity = str(data.get("severity") or "patchable").strip().lower()
    if severity not in {"patchable", "structural"}:
        severity = "patchable"
    return {
        "passed": bool(data.get("passed", True)),
        "failed_criteria": [str(c).strip() for c in (data.get("failed_criteria") or []) if str(c).strip()],
        "evidence": str(data.get("evidence") or "").strip(),
        "severity": severity,
        "fix": str(data.get("fix") or "").strip(),
        "parsed": True,
    }


def _passthrough(*, parsed: bool) -> dict[str, Any]:
    return {"passed": True, "failed_criteria": [], "evidence": "", "severity": "patchable", "fix": "", "parsed": parsed}


def build_fix_feedback(verdict: dict[str, Any]) -> str:
    """Turn a failing verdict into the fix meta-prompt fed to the next attempt.

    Four parts, by design: (1) which criteria failed, (2) the evidence of what was
    missed, (3) patch-don't-restart, (4) don't regress what already passed.
    """
    parts = ["The previous attempt did not meet these success criteria:"]
    for criterion in verdict.get("failed_criteria") or []:
        parts.append(f"- {criterion}")
    if verdict.get("evidence"):
        parts.append(f"\nWhat was missed: {verdict['evidence']}")
    if verdict.get("fix"):
        parts.append(f"\nHow to fix: {verdict['fix']}")
    parts.append(
        "\nPatch your PREVIOUS output to close exactly these gaps — do not start over from "
        "scratch, and do not change anything that already satisfied the other criteria."
    )
    return "\n".join(parts)
