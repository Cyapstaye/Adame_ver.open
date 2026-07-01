"""Non-destructive tool-result storage.

Layering:
  1. Per-tool caps live inside each tool (terminal/read_file/etc) - unchanged.
  2. Per-result offload: ``maybe_persist`` writes the full result to
     ``<data_dir>/results/<session>/<ref>.txt`` and returns a ``<persisted-output>``
     JSON block (preview + path + read hint).
  3. Per-turn budget: ``enforce_turn_budget`` spills the largest non-persisted
     results of a turn until the aggregate is under budget.
"""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path
from typing import Any

# Defaults (chars). A single result over this is offloaded; the per-turn total is
# capped separately. Both can be raised per-tool via the registry result_budget.
DEFAULT_PER_RESULT_THRESHOLD = 100_000
DEFAULT_TURN_BUDGET = 200_000
PREVIEW_CHARS = 1_500

# Tools whose output must never be offloaded: read_file would create a
# read -> persist -> read loop, and result-reading tools must stay inline.
PINNED_INF = {"read_file", "read_tool_result"}


def results_root(data_dir: str | None) -> Path | None:
    if not data_dir:
        return None
    return Path(data_dir).resolve() / "results"


def threshold_for(tool_name: str, registry_budget: int | None) -> float:
    """Resolve the offload threshold: pinned > registry budget > default."""
    if tool_name in PINNED_INF:
        return math.inf
    if registry_budget and registry_budget > 0:
        return float(registry_budget)
    return float(DEFAULT_PER_RESULT_THRESHOLD)


def generate_preview(text: str, limit: int = PREVIEW_CHARS) -> tuple[str, bool]:
    """Return (preview, has_more). Cut at a newline boundary when reasonable."""
    if len(text) <= limit:
        return text, False
    cut = text[:limit]
    newline = cut.rfind("\n")
    if newline > limit // 2:
        cut = cut[:newline]
    return cut, True


def _safe_segment(value: str, fallback: str, *, max_len: int) -> str:
    cleaned = "".join(char if (char.isalnum() or char in "-_") else "_" for char in (value or ""))
    cleaned = cleaned.strip("_")
    return (cleaned or fallback)[:max_len]


def persist_path(root: Path, session_id: str, ref_id: str) -> Path:
    safe_session = _safe_segment(session_id, "session", max_len=80)
    safe_ref = _safe_segment(ref_id, uuid.uuid4().hex, max_len=120)
    return root / safe_session / f"{safe_ref}.txt"


def _build_block(
    *,
    tool_name: str,
    path: Path,
    original_chars: int,
    preview: str,
    has_more: bool,
    ref_id: str,
) -> dict[str, Any]:
    return {
        "success": True,
        "persisted": True,
        "tool": tool_name,
        "resultId": ref_id,
        "resultPath": str(path),
        "originalChars": original_chars,
        "preview": preview,
        "previewTruncated": has_more,
        "note": (
            f"Full output ({original_chars} chars) saved to disk to protect the context window. "
            f"Read more with read_file on resultPath using offset/limit."
        ),
    }


def _inline_truncate(text: str, budget: int) -> str:
    """Last-resort truncation when no data_dir is available to offload to."""
    payload = {
        "success": False,
        "error": "Tool result exceeded the size limit and could not be offloaded.",
        "truncated": True,
        "originalChars": len(text),
        "content": text[: max(budget, 0)],
    }
    return json.dumps(payload, ensure_ascii=False)


def maybe_persist(
    text: str,
    *,
    tool_name: str,
    ref_id: str,
    data_dir: str | None,
    session_id: str,
    threshold: float,
) -> tuple[str, dict[str, Any] | None]:
    """Offload ``text`` if it exceeds ``threshold``.

    Returns ``(in_context_text, meta)`` where ``meta`` is None when nothing was
    offloaded. ``in_context_text`` is always a JSON string suitable as a tool
    result.
    """
    if text is None:
        return text, None
    if len(text) <= threshold:
        return text, None

    root = results_root(data_dir)
    if root is None:
        budget = int(threshold) if math.isfinite(threshold) else DEFAULT_PER_RESULT_THRESHOLD
        return _inline_truncate(text, budget), None

    ref = ref_id or uuid.uuid4().hex
    path = persist_path(root, session_id, ref)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError:
        budget = int(threshold) if math.isfinite(threshold) else DEFAULT_PER_RESULT_THRESHOLD
        return _inline_truncate(text, budget), None

    preview, has_more = generate_preview(text)
    block = _build_block(
        tool_name=tool_name,
        path=path,
        original_chars=len(text),
        preview=preview,
        has_more=has_more,
        ref_id=ref,
    )
    meta = {
        "path": str(path),
        "originalChars": len(text),
        "toolName": tool_name,
        "refId": ref,
    }
    return json.dumps(block, ensure_ascii=False), meta


class TurnResultRecord:
    """A mutable handle to a single tool result within one model turn.

    Holds references to the persisted-message dict and the provider input-item
    dict so ``enforce_turn_budget`` can rewrite the in-context text in both
    places at once.
    """

    __slots__ = ("tool_name", "ref_id", "pending_message", "input_item", "persisted")

    def __init__(
        self,
        *,
        tool_name: str,
        ref_id: str,
        pending_message: dict[str, Any],
        input_item: dict[str, Any],
        persisted: bool,
    ) -> None:
        self.tool_name = tool_name
        self.ref_id = ref_id
        self.pending_message = pending_message
        self.input_item = input_item
        self.persisted = persisted

    @property
    def text(self) -> str:
        return str(self.pending_message.get("content") or "")

    def rewrite(self, new_text: str) -> None:
        self.pending_message["content"] = new_text
        self.input_item["output"] = new_text
        self.persisted = True


def enforce_turn_budget(
    records: list[TurnResultRecord],
    *,
    data_dir: str | None,
    session_id: str,
    turn_budget: int = DEFAULT_TURN_BUDGET,
) -> int:
    """Spill the largest non-persisted results until the turn total is under budget.

    Returns the number of additional results spilled.
    """
    total = sum(len(record.text) for record in records)
    if total <= turn_budget:
        return 0

    spillable = [
        record
        for record in records
        if not record.persisted and record.tool_name not in PINNED_INF
    ]
    spillable.sort(key=lambda record: len(record.text), reverse=True)

    spilled = 0
    for record in spillable:
        if total <= turn_budget:
            break
        text = record.text
        new_text, meta = maybe_persist(
            text,
            tool_name=record.tool_name,
            ref_id=record.ref_id,
            data_dir=data_dir,
            session_id=session_id,
            threshold=0,
        )
        if meta is None:
            continue
        record.rewrite(new_text)
        total -= len(text) - len(new_text)
        spilled += 1
    return spilled
