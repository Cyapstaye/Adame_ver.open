"""Context-window compaction.

Adame replays its history from SQLite every turn, so compaction here persists a per-session
summary + a cutoff message id; the replay view is "summary + messages after the
cutoff", while the full history stays in the DB for the UI.

Trigger: preflight, at the start of a turn, best-effort (never breaks the turn if
the auxiliary model is unavailable).
"""

from __future__ import annotations

from typing import Any

CHARS_PER_TOKEN = 4
DEFAULT_THRESHOLD_TOKENS = 48_000
DEFAULT_PROTECT_LAST_N = 12
SUMMARY_MAX_TOKENS = 1_500

SUMMARY_PREAMBLE = (
    "[Context summary of earlier conversation, for reference only. Resume from "
    "'## Active Task'. The most recent messages appear after this summary and are "
    "authoritative where they conflict.]"
)

SUMMARY_SYSTEM = """You compress a long AI-agent conversation into a faithful, compact briefing so the agent can keep working without the full transcript.

Rules:
- Preserve concrete facts: decisions made, file paths touched, commands run and their outcomes, values discovered, and what the user actually asked for.
- Do NOT invent anything. If something is unknown, omit it.
- Be terse. No preamble, no meta commentary.

Output these sections (omit a section only if genuinely empty):
## Active Task
## Goal
## Completed Actions
## Current State
## Relevant Files
## Open Questions
## Remaining Work
## Critical Context"""


def estimate_tokens(text: str) -> int:
    return max(0, len(text) // CHARS_PER_TOKEN)


def _message_text(message: dict[str, Any]) -> str:
    parts = [str(message.get("content") or "")]
    tool_calls = message.get("toolCalls")
    if tool_calls:
        parts.append(str(tool_calls))
    return "\n".join(parts)


def replay_token_estimate(summary: str | None, messages: list[dict[str, Any]]) -> int:
    total = estimate_tokens(summary) if summary else 0
    for message in messages:
        total += estimate_tokens(_message_text(message))
    return total


def serialize_messages(messages: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for message in messages:
        role = message.get("role", "?")
        tool_name = message.get("toolName")
        prefix = f"{role}" + (f" [{tool_name}]" if tool_name else "")
        body = _message_text(message).strip()
        if body:
            lines.append(f"{prefix}: {body}")
    return "\n".join(lines)


def build_fold_prompt(prior_summary: str | None, fold: list[dict[str, Any]]) -> str:
    folded = serialize_messages(fold)
    if prior_summary:
        return (
            "Update the existing summary by folding in the new messages below. "
            "Keep everything still relevant; drop nothing important.\n\n"
            f"=== EXISTING SUMMARY ===\n{prior_summary}\n\n"
            f"=== NEW MESSAGES TO FOLD IN ===\n{folded}"
        )
    return f"Summarize this conversation so far:\n\n{folded}"


def threshold_tokens(store: Any) -> int:
    if store is None:
        return DEFAULT_THRESHOLD_TOKENS
    value = store.get_setting("context.threshold_tokens", DEFAULT_THRESHOLD_TOKENS)
    try:
        return max(2_000, int(value))
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD_TOKENS


def protect_last_n(store: Any) -> int:
    if store is None:
        return DEFAULT_PROTECT_LAST_N
    value = store.get_setting("context.protect_last_n", DEFAULT_PROTECT_LAST_N)
    try:
        return max(2, int(value))
    except (TypeError, ValueError):
        return DEFAULT_PROTECT_LAST_N


def context_status(store: Any, session_id: str) -> dict[str, Any]:
    messages, summary = store.replay_messages(session_id)
    tokens = replay_token_estimate(summary, messages)
    limit = threshold_tokens(store)
    _summary, cutoff = store.get_context_summary(session_id)
    return {
        "replayTokens": tokens,
        "thresholdTokens": limit,
        "usagePercent": round(100 * tokens / limit, 1) if limit else 0.0,
        "hasSummary": bool(summary),
        "compactedThroughId": cutoff,
        "replayMessageCount": len(messages),
    }


def maybe_compact(
    store: Any,
    session_id: str,
    auxiliary: Any,
    api_key: str | None,
) -> dict[str, Any] | None:
    """Fold the foldable prefix into a summary if the replay exceeds threshold.

    Best-effort: returns a status dict when compaction happened, else None. Never
    raises (a failing auxiliary model must not break the turn).
    """
    if auxiliary is None or not auxiliary.available(api_key):
        return None

    messages, summary = store.replay_messages(session_id)
    limit = threshold_tokens(store)
    before = replay_token_estimate(summary, messages)
    if before < limit:
        return None

    keep = protect_last_n(store)
    if len(messages) <= keep + 1:
        return None

    fold = messages[: len(messages) - keep]
    if not fold:
        return None
    new_cutoff_id = int(fold[-1]["id"])

    try:
        new_summary = auxiliary.call(
            task="compression",
            system=SUMMARY_SYSTEM,
            user=build_fold_prompt(summary, fold),
            api_key=api_key,
            max_tokens=SUMMARY_MAX_TOKENS,
        )
    except Exception:
        return None
    if not new_summary:
        return None

    store.set_context_summary(session_id, new_summary, new_cutoff_id)
    tail = messages[len(fold):]
    after = replay_token_estimate(new_summary, tail)
    return {
        "beforeTokens": before,
        "afterTokens": after,
        "summarizedMessages": len(fold),
        "thresholdTokens": limit,
    }


# --- in-memory mid-run fold ------------------------------------------------
# ``maybe_compact`` runs once at the start of a turn against *persisted* messages.
# A chapter starts from an empty session, so that check sees ~0 tokens and never
# fires — yet the chapter then runs dozens of iterations whose in-memory request
# (``input_items``) grows unbounded, making deep model calls large, slow, fragile
# (mid-stream drops), and un-retryable (the retry re-sends the same huge request).
# This folds the in-memory items mid-loop instead, against the same threshold.


def _input_item_text(item: dict[str, Any]) -> str:
    """Best-effort text of one provider input item, for sizing + serialization."""
    kind = item.get("type")
    if kind == "function_call":
        return f"{item.get('name') or 'tool'}({item.get('arguments') or ''})"
    if kind == "function_call_output":
        return str(item.get("output") or "")
    if kind == "reasoning":
        return ""  # ephemeral; not worth summarizing
    content = item.get("content")
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict):
                parts.append(str(part.get("text") or part.get("output") or ""))
            else:
                parts.append(str(part))
        return "\n".join(parts)
    return str(content or "")


def estimate_input_items_tokens(items: list[dict[str, Any]]) -> int:
    return sum(estimate_tokens(_input_item_text(item)) for item in items)


def _serialize_input_items(items: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for item in items:
        kind = item.get("type")
        if kind == "function_call":
            lines.append(f"assistant called {item.get('name') or 'tool'}({item.get('arguments') or ''})")
        elif kind == "function_call_output":
            body = str(item.get("output") or "").strip()
            if body:
                lines.append(f"tool result: {body}")
        elif kind == "reasoning":
            continue
        else:
            body = _input_item_text(item).strip()
            if body:
                lines.append(f"{item.get('role') or '?'}: {body}")
    return "\n".join(lines)


def _safe_fold_cut(items: list[dict[str, Any]], desired_cut: int) -> int:
    """Move ``desired_cut`` earlier so it never splits a function_call from its
    function_call_output — a straddled pair makes the provider reject the request."""
    call_idx: dict[str, int] = {}
    out_idx: dict[str, int] = {}
    for index, item in enumerate(items):
        cid = item.get("call_id") or item.get("id")
        if not isinstance(cid, str):
            continue
        if item.get("type") == "function_call":
            call_idx[cid] = index
        elif item.get("type") == "function_call_output":
            out_idx[cid] = index
    cut = desired_cut
    while cut > 0:
        straddled = False
        for cid, ci in call_idx.items():
            oi = out_idx.get(cid)
            if oi is None:
                continue
            lo, hi = (ci, oi) if ci < oi else (oi, ci)
            if lo < cut <= hi:
                cut = lo  # fold the whole pair, or keep the whole pair in the tail
                straddled = True
                break
        if not straddled:
            break
    return cut


def _fold_prompt_from_text(prior_summary: str | None, folded_text: str) -> str:
    if prior_summary:
        return (
            "Update the existing summary by folding in the new messages below. "
            "Keep everything still relevant; drop nothing important.\n\n"
            f"=== EXISTING SUMMARY ===\n{prior_summary}\n\n"
            f"=== NEW MESSAGES TO FOLD IN ===\n{folded_text}"
        )
    return f"Summarize this conversation so far:\n\n{folded_text}"


def fold_input_items_if_needed(
    items: list[dict[str, Any]],
    *,
    store: Any,
    auxiliary: Any,
    api_key: str | None,
    threshold: int | None = None,
    keep_last: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Fold the in-memory ``input_items`` prefix into a summary when it exceeds the
    threshold. Returns ``(new_items, status|None)``; ``status`` is non-None only when a
    fold happened. Best-effort: any unavailability/failure returns the items unchanged.
    """
    if auxiliary is None or not auxiliary.available(api_key):
        return items, None
    limit = threshold if threshold is not None else threshold_tokens(store)
    before = estimate_input_items_tokens(items)
    if before < limit:
        return items, None
    keep = keep_last if keep_last is not None else protect_last_n(store)

    # An existing in-memory summary (from a prior fold or the replay) is the first
    # item; fold the new prefix INTO it rather than stacking summaries.
    prior_summary: str | None = None
    body = items
    if items and items[0].get("role") == "user" and str(items[0].get("content") or "").startswith(SUMMARY_PREAMBLE):
        prior_summary = str(items[0]["content"])[len(SUMMARY_PREAMBLE):].strip()
        body = items[1:]
    if len(body) <= keep + 1:
        return items, None

    cut = _safe_fold_cut(body, len(body) - keep)
    if cut <= 0:
        return items, None
    fold, tail = body[:cut], body[cut:]
    folded_text = _serialize_input_items(fold)
    if not folded_text.strip():
        return items, None
    try:
        new_summary = auxiliary.call(
            task="compression",
            system=SUMMARY_SYSTEM,
            user=_fold_prompt_from_text(prior_summary, folded_text),
            api_key=api_key,
            max_tokens=SUMMARY_MAX_TOKENS,
        )
    except Exception:
        return items, None
    if not new_summary:
        return items, None

    new_items = [{"role": "user", "content": f"{SUMMARY_PREAMBLE}\n\n{new_summary}"}, *tail]
    after = estimate_input_items_tokens(new_items)
    return new_items, {
        "beforeTokens": before,
        "afterTokens": after,
        "summarizedItems": len(fold),
        "thresholdTokens": limit,
    }
