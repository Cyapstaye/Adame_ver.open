from __future__ import annotations

import difflib
import json
import os
import py_compile
import re
import tomllib
from contextlib import ExitStack
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from . import file_state
from .filesystem import (
    BINARY_EXTENSIONS,
    blocked_sensitive_write_reason,
    capture_edit_baseline,
    display_path,
    record_file_write,
    require_permission,
    resolve_workspace_path,
    stale_write_warning,
)
from .registry import ToolContext, ToolRegistry


UNICODE_MAP = {
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
    "\u2014": "--",
    "\u2013": "-",
    "\u2026": "...",
    "\u00a0": " ",
}


class OperationType(str, Enum):
    ADD = "add"
    UPDATE = "update"
    DELETE = "delete"
    MOVE = "move"


@dataclass(frozen=True)
class HunkLine:
    prefix: str
    content: str


@dataclass
class Hunk:
    context_hint: str | None = None
    lines: list[HunkLine] = field(default_factory=list)


@dataclass
class PatchOperation:
    operation: OperationType
    file_path: str
    new_path: str | None = None
    hunks: list[Hunk] = field(default_factory=list)


@dataclass
class FileChange:
    path: Path
    original: str | None
    updated: str | None
    operation: OperationType
    display_name: str
    previous_path: Path | None = None
    previous_display_name: str | None = None
    match_count: int = 0
    strategy: str | None = None


@dataclass
class PatchPlan:
    changes: list[FileChange] = field(default_factory=list)
    match_count: int = 0
    strategy: str | None = None


def register_patch_tool(registry: ToolRegistry) -> None:
    registry.register(
        name="patch",
        description=(
            "Targeted file edits. Replace mode updates one file with robust fuzzy matching. "
            "Patch mode applies V4A multi-file patches with validate-before-write semantics. "
            "Use dry_run=true to preview validation and unified diff without writing."
        ),
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["replace", "patch"],
                    "description": "Edit mode. Defaults to replace.",
                    "default": "replace",
                },
                "path": {"type": "string", "description": "Required for replace mode. Workspace-relative path."},
                "old_string": {"type": "string", "description": "Required for replace mode. Unique text to replace."},
                "new_string": {"type": "string", "description": "Required for replace mode. Replacement text."},
                "old": {"type": "string", "description": "Compatibility alias for old_string."},
                "new": {"type": "string", "description": "Compatibility alias for new_string."},
                "replace_all": {"type": "boolean", "description": "Replace every match instead of requiring uniqueness.", "default": False},
                "patch": {"type": "string", "description": "Required for patch mode. V4A patch content."},
                "dry_run": {"type": "boolean", "description": "Validate and return diff without writing.", "default": False},
            },
        },
        handler=patch_tool,
        mutating=True,
        category="file",
        approval="ask",
    )


def patch_tool(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    mode = str(args.get("mode") or "replace")
    dry_run = bool(args.get("dry_run", False))

    try:
        if mode == "replace":
            result = build_replace_plan(args, context)
        elif mode == "patch":
            result = build_v4a_plan(args, context)
        else:
            return base_result(mode=mode, dry_run=dry_run, error=f"Unknown patch mode: {mode}")
    except Exception as error:
        return base_result(mode=mode, dry_run=dry_run, error=str(error))

    if "error" in result:
        result["dryRun"] = dry_run
        return result

    plan: PatchPlan = result.pop("_plan")
    diff = combined_diff(plan)
    response = base_result(
        mode=mode,
        dry_run=dry_run,
        diff=diff,
        files_modified=files_for_operation(plan, OperationType.UPDATE),
        files_created=files_for_operation(plan, OperationType.ADD),
        files_deleted=files_for_operation(plan, OperationType.DELETE),
        files_moved=files_moved(plan),
        match_count=plan.match_count,
        strategy=plan.strategy,
        validation=[],
        warnings=[],
    )
    if dry_run:
        return response

    stale_warnings = [warning for warning in (stale_write_warning(change.path, context) for change in plan.changes if change.operation != OperationType.ADD) if warning]
    if stale_warnings:
        return base_result(
            mode=mode,
            dry_run=dry_run,
            diff=diff,
            files_modified=response["filesModified"],
            files_created=response["filesCreated"],
            files_deleted=response["filesDeleted"],
            files_moved=response["filesMoved"],
            match_count=plan.match_count,
            strategy=plan.strategy,
            error=stale_warnings[0],
            hint="Re-read the changed file and retry the patch with current context.",
        )

    approval = require_permission(
        context,
        tool_name="patch",
        summary=f"Patch {len(plan.changes)} file change(s)",
        detail=diff[:4_000],
        arguments={
            "mode": mode,
            "files": response["filesModified"] + response["filesCreated"] + response["filesDeleted"],
            "filesMoved": response["filesMoved"],
            "matchCount": plan.match_count,
        },
    )
    if approval is not None:
        return base_result(mode=mode, dry_run=dry_run, error=approval.get("error") or "Permission denied for patch")

    for change in plan.changes:
        capture_edit_baseline(change.path, context)
    write_error = apply_plan(plan)
    if write_error:
        response["success"] = False
        response["error"] = write_error
        return response

    verify_error = verify_plan(plan)
    if verify_error:
        response["success"] = False
        response["error"] = verify_error
        return response

    validation = run_light_validation(plan)
    for change in plan.changes:
        if change.operation != OperationType.DELETE:
            record_file_write(change.path, context, "patch")
    response["validation"] = validation
    warnings = [item["error"] for item in validation if not item.get("ok", False) and item.get("error")]
    response["warnings"] = warnings
    return response


def build_replace_plan(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    path_value = require_nonempty(args.get("path"), "path")
    old = alias_string(args, "old_string", "old")
    new = alias_string(args, "new_string", "new", allow_empty=True)
    if old is None or old == "":
        return base_result(mode="replace", error="old_string cannot be empty", hint="Call read_file and pass the exact current text as old_string.")
    if new is None:
        return base_result(mode="replace", error="new_string is required")
    if old == new:
        return base_result(mode="replace", error="old_string and new_string are identical")

    path = resolve_workspace_path(path_value, context)
    binary_error = validate_text_target(path, context, must_exist=True)
    if binary_error:
        return base_result(mode="replace", error=binary_error)

    original_raw = read_text_preserve_endings(path)
    line_ending = detect_line_ending(original_raw)
    original = normalize_to_lf(original_raw)
    old = normalize_to_lf(old)
    new = normalize_to_lf(new)
    if old == new:
        return base_result(mode="replace", error="old_string and new_string are identical")
    replace_all = bool(args.get("replace_all", False))

    match = fuzzy_find_and_replace(original, old, new, replace_all=replace_all)
    if match.error:
        return base_result(
            mode="replace",
            error=match.error,
            hint=match.hint,
            match_count=match.match_count,
            strategy=match.strategy,
        )

    updated = normalize_from_lf(match.content, line_ending)
    plan = PatchPlan(
        changes=[
            FileChange(
                path=path,
                original=original_raw,
                updated=updated,
                operation=OperationType.UPDATE,
                display_name=display_path(path, context),
                match_count=match.match_count,
                strategy=match.strategy,
            )
        ],
        match_count=match.match_count,
        strategy=match.strategy,
    )
    return {"_plan": plan}


def build_v4a_plan(args: dict[str, Any], context: ToolContext) -> dict[str, Any]:
    patch_content = require_nonempty(args.get("patch"), "patch")
    operations, parse_error = parse_v4a_patch(patch_content)
    if parse_error:
        return base_result(mode="patch", error=parse_error)
    if not operations:
        return base_result(mode="patch", error="Patch contains no operations")

    originals: dict[Path, str | None] = {}
    simulated: dict[Path, str | None] = {}
    changes: dict[Path, FileChange] = {}
    total_matches = 0
    strategies: list[str] = []

    for op in operations:
        path_error = validate_patch_header_path(op.file_path)
        if path_error:
            return base_result(mode="patch", error=path_error)
        path = resolve_workspace_path(op.file_path, context)

        if op.operation in {OperationType.UPDATE, OperationType.DELETE, OperationType.MOVE}:
            target_error = validate_text_target(path, context, must_exist=path not in simulated)
            if target_error:
                return base_result(mode="patch", error=target_error)

        if op.operation == OperationType.ADD:
            target_error = validate_text_target(path, context, must_exist=False)
            if target_error:
                return base_result(mode="patch", error=target_error)
            if path.exists() or simulated.get(path) is not None:
                return base_result(mode="patch", error=f"Add file target already exists: {op.file_path}")
            content = add_file_content(op)
            originals.setdefault(path, None)
            simulated[path] = content
            changes[path] = FileChange(path, None, content, OperationType.ADD, display_path(path, context))
            continue

        if op.operation == OperationType.DELETE:
            original = get_simulated_content(path, originals, simulated)
            if original is None:
                return base_result(mode="patch", error=f"Delete target does not exist: {op.file_path}")
            simulated[path] = None
            changes[path] = FileChange(path, original, None, OperationType.DELETE, display_path(path, context))
            continue

        if op.operation == OperationType.MOVE:
            if not op.new_path:
                return base_result(mode="patch", error=f"Move operation missing destination for {op.file_path}")
            new_path_error = validate_patch_header_path(op.new_path)
            if new_path_error:
                return base_result(mode="patch", error=new_path_error)
            new_path = resolve_workspace_path(op.new_path, context)
            new_path_error = validate_text_target(new_path, context, must_exist=False)
            if new_path_error:
                return base_result(mode="patch", error=new_path_error)
            if new_path.exists() or simulated.get(new_path) is not None:
                return base_result(mode="patch", error=f"Move destination already exists: {op.new_path}")
            original = get_simulated_content(path, originals, simulated)
            if original is None:
                return base_result(mode="patch", error=f"Move source does not exist: {op.file_path}")
            originals.setdefault(new_path, None)
            simulated[path] = None
            simulated[new_path] = original
            changes[new_path] = FileChange(
                new_path,
                original,
                original,
                OperationType.MOVE,
                display_path(new_path, context),
                previous_path=path,
                previous_display_name=display_path(path, context),
            )
            continue

        if op.operation == OperationType.UPDATE:
            original = get_simulated_content(path, originals, simulated)
            if original is None:
                return base_result(mode="patch", error=f"Update target does not exist: {op.file_path}")
            line_ending = detect_line_ending(original)
            current = normalize_to_lf(original)
            previous_change = changes.get(path)
            operation_match_count = 0
            for hunk in op.hunks:
                hunk_result = apply_hunk(current, hunk)
                if hunk_result.error:
                    return base_result(mode="patch", error=f"{op.file_path}: {hunk_result.error}", hint=hunk_result.hint)
                current = hunk_result.content
                total_matches += hunk_result.match_count
                operation_match_count += hunk_result.match_count
                if hunk_result.strategy:
                    strategies.append(hunk_result.strategy)
            updated = normalize_from_lf(current, line_ending)
            simulated[path] = updated
            original_for_diff = previous_change.original if previous_change else originals[path]
            operation = previous_change.operation if previous_change and previous_change.operation in {OperationType.ADD, OperationType.MOVE} else OperationType.UPDATE
            changes[path] = FileChange(
                path,
                original_for_diff,
                updated,
                operation,
                display_path(path, context),
                previous_path=previous_change.previous_path if previous_change else None,
                previous_display_name=previous_change.previous_display_name if previous_change else None,
                match_count=operation_match_count,
                strategy=strategies[-1] if strategies else None,
            )

    plan = PatchPlan(changes=list(changes.values()), match_count=total_matches, strategy=",".join(sorted(set(strategies))) or None)
    return {"_plan": plan}


def parse_v4a_patch(patch_content: str) -> tuple[list[PatchOperation], str | None]:
    lines = patch_content.split("\n")
    start_idx = 0
    end_idx = len(lines)
    for index, line in enumerate(lines):
        if line.strip() in {"*** Begin Patch", "***Begin Patch"}:
            start_idx = index + 1
        elif line.strip() in {"*** End Patch", "***End Patch"}:
            end_idx = index
            break

    operations: list[PatchOperation] = []
    current_op: PatchOperation | None = None
    current_hunk: Hunk | None = None

    def flush_current() -> None:
        nonlocal current_op, current_hunk
        if current_op is None:
            return
        if current_hunk is not None and current_hunk.lines:
            current_op.hunks.append(current_hunk)
        operations.append(current_op)
        current_op = None
        current_hunk = None

    for line in lines[start_idx:end_idx]:
        update_match = re.match(r"^\*\*\*\s*Update\s+File:\s*(.+)$", line)
        add_match = re.match(r"^\*\*\*\s*Add\s+File:\s*(.+)$", line)
        delete_match = re.match(r"^\*\*\*\s*Delete\s+File:\s*(.+)$", line)
        move_match = re.match(r"^\*\*\*\s*Move\s+File:\s*(.+?)\s*->\s*(.+)$", line)

        if update_match:
            flush_current()
            current_op = PatchOperation(OperationType.UPDATE, update_match.group(1).strip())
            continue
        if add_match:
            flush_current()
            current_op = PatchOperation(OperationType.ADD, add_match.group(1).strip())
            current_hunk = Hunk()
            continue
        if delete_match:
            flush_current()
            operations.append(PatchOperation(OperationType.DELETE, delete_match.group(1).strip()))
            continue
        if move_match:
            flush_current()
            operations.append(PatchOperation(OperationType.MOVE, move_match.group(1).strip(), move_match.group(2).strip()))
            continue
        if line.startswith("@@"):
            if current_op is None:
                return [], "Patch hunk appears before a file operation"
            if current_hunk is not None and current_hunk.lines:
                current_op.hunks.append(current_hunk)
            hint_match = re.match(r"@@\s*(.*?)\s*@@", line)
            current_hunk = Hunk(hint_match.group(1).strip() if hint_match else None)
            continue
        if current_op is None:
            continue
        if current_hunk is None:
            current_hunk = Hunk()
        if line.startswith("+"):
            current_hunk.lines.append(HunkLine("+", line[1:]))
        elif line.startswith("-"):
            current_hunk.lines.append(HunkLine("-", line[1:]))
        elif line.startswith(" "):
            current_hunk.lines.append(HunkLine(" ", line[1:]))
        elif line.startswith("\\"):
            continue
        else:
            current_hunk.lines.append(HunkLine(" ", line))

    flush_current()
    errors: list[str] = []
    for op in operations:
        if not op.file_path:
            errors.append("Operation with empty file path")
        if op.operation == OperationType.UPDATE and not op.hunks:
            errors.append(f"UPDATE {op.file_path!r}: no hunks found")
        if op.operation == OperationType.ADD and not op.hunks:
            errors.append(f"ADD {op.file_path!r}: no content found")
        if op.operation == OperationType.MOVE and not op.new_path:
            errors.append(f"MOVE {op.file_path!r}: missing destination")
    if errors:
        return [], "Patch parse error: " + "; ".join(errors)
    return operations, None


def apply_hunk(content: str, hunk: Hunk) -> "FuzzyResult":
    search_lines = [line.content for line in hunk.lines if line.prefix in {" ", "-"}]
    replace_lines = [line.content for line in hunk.lines if line.prefix in {" ", "+"}]
    if search_lines:
        return fuzzy_find_and_replace(content, "\n".join(search_lines), "\n".join(replace_lines), replace_all=False)

    insert_text = "\n".join(replace_lines)
    if not insert_text:
        return FuzzyResult(content=content, match_count=0, strategy="addition_only")
    if hunk.context_hint:
        positions = all_occurrences(content, hunk.context_hint)
        if len(positions) == 0:
            return FuzzyResult(
                content=content,
                match_count=0,
                error=f"Addition-only hunk context hint not found: {hunk.context_hint}",
                hint="Use a context line that appears exactly once, or include surrounding context and removed lines.",
            )
        if len(positions) > 1:
            return FuzzyResult(
                content=content,
                match_count=len(positions),
                error=f"Addition-only hunk context hint is ambiguous: {hunk.context_hint}",
                hint="Use a more unique context hint.",
            )
        position = positions[0]
        line_end = content.find("\n", position)
        if line_end == -1:
            updated = content.rstrip("\n") + "\n" + insert_text
        else:
            updated = content[: line_end + 1] + insert_text + "\n" + content[line_end + 1 :]
        return FuzzyResult(content=updated, match_count=1, strategy="addition_hint")
    return FuzzyResult(content=content.rstrip("\n") + "\n" + insert_text + "\n", match_count=1, strategy="addition_append")


@dataclass
class FuzzyResult:
    content: str
    match_count: int = 0
    strategy: str | None = None
    error: str | None = None
    hint: str | None = None


def fuzzy_find_and_replace(content: str, old: str, new: str, *, replace_all: bool) -> FuzzyResult:
    strategies: list[tuple[str, Callable[[str, str], list[tuple[int, int]]]]] = [
        ("exact", strategy_exact),
        ("line_trimmed", strategy_line_trimmed),
        ("whitespace_normalized", strategy_whitespace_normalized),
        ("indentation_flexible", strategy_indentation_flexible),
        ("escape_normalized", strategy_escape_normalized),
        ("trimmed_boundary", strategy_trimmed_boundary),
        ("unicode_normalized", strategy_unicode_normalized),
        ("block_anchor", strategy_block_anchor),
        ("context_aware", strategy_context_aware),
    ]
    for strategy_name, strategy in strategies:
        effective_old = unescape_pattern(old) if strategy_name == "escape_normalized" else old
        matches = strategy(content, old)
        if not matches:
            continue
        if len(matches) > 1 and not replace_all:
            return FuzzyResult(
                content=content,
                match_count=len(matches),
                strategy=strategy_name,
                error=f"Found {len(matches)} matches for old_string.",
                hint="Provide more surrounding context to make old_string unique, or use replace_all=true.",
            )
        if strategy_name != "exact":
            drift_error = detect_escape_drift(content, matches, old, new)
            if drift_error:
                return FuzzyResult(content=content, match_count=0, strategy=strategy_name, error=drift_error)
        effective_new = new
        if strategy_name == "escape_normalized":
            effective_new = unescape_pattern(effective_new)
        elif strategy_name != "exact":
            effective_new = maybe_unescape_new_string(effective_new, content, matches)
        updated = apply_replacements(content, matches, effective_new, old_for_reindent=effective_old if strategy_name != "exact" else None)
        return FuzzyResult(content=updated, match_count=len(matches), strategy=strategy_name)
    return FuzzyResult(
        content=content,
        error="Could not find a match for old_string in the file.",
        hint=build_no_match_hint(old, content),
    )


def detect_escape_drift(content: str, matches: list[tuple[int, int]], old: str, new: str) -> str | None:
    if "\\'" not in new and '\\"' not in new:
        return None
    matched_regions = "".join(content[start:end] for start, end in matches)
    for suspect in ("\\'", '\\"'):
        if suspect in new and suspect in old and suspect not in matched_regions:
            plain = suspect[1]
            return (
                f"Escape-drift detected: old_string and new_string contain the literal sequence {suspect!r}, "
                f"but the matched region does not. Re-read the file and pass {plain!r} characters without "
                "spurious backslash escaping."
            )
    return None


def strategy_exact(content: str, pattern: str) -> list[tuple[int, int]]:
    return [(start, start + len(pattern)) for start in all_occurrences(content, pattern)]


def strategy_line_trimmed(content: str, pattern: str) -> list[tuple[int, int]]:
    pattern_lines = pattern.split("\n")
    return line_window_matches(content, pattern_lines, lambda left, right: left.strip() == right.strip())


def strategy_whitespace_normalized(content: str, pattern: str) -> list[tuple[int, int]]:
    pattern_lines = pattern.split("\n")
    return line_window_matches(content, pattern_lines, lambda left, right: normalize_space(left) == normalize_space(right))


def strategy_indentation_flexible(content: str, pattern: str) -> list[tuple[int, int]]:
    pattern_lines = pattern.split("\n")
    return line_window_matches(content, pattern_lines, lambda left, right: left.lstrip() == right.lstrip())


def strategy_escape_normalized(content: str, pattern: str) -> list[tuple[int, int]]:
    return strategy_exact(content, unescape_pattern(pattern))


def strategy_trimmed_boundary(content: str, pattern: str) -> list[tuple[int, int]]:
    pattern_lines = pattern.split("\n")
    if not pattern_lines:
        return []

    def compare(left: str, right: str, index: int, last: int) -> bool:
        if index == 0 or index == last:
            return left.strip() == right.strip()
        return left == right

    return line_window_matches_indexed(content, pattern_lines, compare)


def strategy_unicode_normalized(content: str, pattern: str) -> list[tuple[int, int]]:
    normalized_content = unicode_normalize(content)
    normalized_pattern = unicode_normalize(pattern)
    if normalized_content == content and normalized_pattern == pattern:
        return []
    normalized_matches = strategy_exact(normalized_content, normalized_pattern)
    if not normalized_matches:
        normalized_matches = strategy_line_trimmed(normalized_content, normalized_pattern)
    return map_normalized_matches(content, normalized_content, normalized_matches)


def strategy_block_anchor(content: str, pattern: str) -> list[tuple[int, int]]:
    normalized_pattern = unicode_normalize(pattern)
    normalized_content = unicode_normalize(content)
    pattern_lines = normalized_pattern.split("\n")
    if len(pattern_lines) < 2:
        return []
    normalized_lines = normalized_content.split("\n")
    original_lines = content.split("\n")
    first_line = pattern_lines[0].strip()
    last_line = pattern_lines[-1].strip()
    candidates = [
        index
        for index in range(len(normalized_lines) - len(pattern_lines) + 1)
        if normalized_lines[index].strip() == first_line
        and normalized_lines[index + len(pattern_lines) - 1].strip() == last_line
    ]
    threshold = 0.50 if len(candidates) == 1 else 0.70
    matches: list[tuple[int, int]] = []
    for index in candidates:
        if len(pattern_lines) <= 2:
            similarity = 1.0
        else:
            content_middle = "\n".join(normalized_lines[index + 1 : index + len(pattern_lines) - 1])
            pattern_middle = "\n".join(pattern_lines[1:-1])
            similarity = difflib.SequenceMatcher(a=content_middle, b=pattern_middle, autojunk=False).ratio()
        if similarity >= threshold:
            matches.append(calculate_line_positions(original_lines, index, index + len(pattern_lines), len(content)))
    return matches


def strategy_context_aware(content: str, pattern: str) -> list[tuple[int, int]]:
    pattern_lines = pattern.split("\n")
    content_lines = content.split("\n")
    if not pattern_lines:
        return []
    matches: list[tuple[int, int]] = []
    for index in range(len(content_lines) - len(pattern_lines) + 1):
        window = content_lines[index : index + len(pattern_lines)]
        high_similarity_count = 0
        for pattern_line, content_line in zip(pattern_lines, window):
            similarity = difflib.SequenceMatcher(a=pattern_line.strip(), b=content_line.strip(), autojunk=False).ratio()
            if similarity >= 0.80:
                high_similarity_count += 1
        if high_similarity_count >= len(pattern_lines) * 0.5:
            matches.append(calculate_line_positions(content_lines, index, index + len(pattern_lines), len(content)))
    return matches


def line_window_matches(content: str, pattern_lines: list[str], compare: Callable[[str, str], bool]) -> list[tuple[int, int]]:
    return line_window_matches_indexed(content, pattern_lines, lambda left, right, _index, _last: compare(left, right))


def line_window_matches_indexed(
    content: str,
    pattern_lines: list[str],
    compare: Callable[[str, str, int, int], bool],
) -> list[tuple[int, int]]:
    lines = split_lines_no_endings(content)
    if not pattern_lines or len(pattern_lines) > len(lines):
        return []
    offsets = line_offsets(content)
    matches: list[tuple[int, int]] = []
    last = len(pattern_lines) - 1
    for index in range(0, len(lines) - len(pattern_lines) + 1):
        window = lines[index : index + len(pattern_lines)]
        if all(compare(left, right, inner_index, last) for inner_index, (left, right) in enumerate(zip(window, pattern_lines))):
            start = offsets[index]
            end = offsets[index + len(pattern_lines)] - (1 if index + len(pattern_lines) < len(offsets) else 0)
            matches.append((start, end))
    return matches


def scored_line_windows(content: str, pattern_lines: list[str], *, min_score: float, anchor: bool) -> list[tuple[int, int]]:
    lines = split_lines_no_endings(content)
    if not pattern_lines or not lines:
        return []
    offsets = line_offsets(content)
    candidates: list[tuple[float, tuple[int, int]]] = []
    sizes = range(max(1, len(pattern_lines) - 2), min(len(lines), len(pattern_lines) + 2) + 1)
    pattern_text = "\n".join(pattern_lines)
    for size in sizes:
        for index in range(0, len(lines) - size + 1):
            window = lines[index : index + size]
            if anchor and (window[0].strip() != pattern_lines[0].strip() or window[-1].strip() != pattern_lines[-1].strip()):
                continue
            score = difflib.SequenceMatcher(a=normalize_space(pattern_text), b=normalize_space("\n".join(window)), autojunk=False).ratio()
            if score >= min_score:
                start = offsets[index]
                end = offsets[index + size] - (1 if index + size < len(offsets) else 0)
                candidates.append((score, (start, end)))
    if not candidates:
        return []
    best = max(score for score, _match in candidates)
    return [match for score, match in candidates if score >= best - 0.03]


def calculate_line_positions(content_lines: list[str], start_line: int, end_line: int, content_length: int) -> tuple[int, int]:
    start_pos = sum(len(line) + 1 for line in content_lines[:start_line])
    end_pos = sum(len(line) + 1 for line in content_lines[:end_line]) - 1
    return start_pos, min(content_length, end_pos)


def apply_replacements(content: str, matches: list[tuple[int, int]], new: str, *, old_for_reindent: str | None) -> str:
    updated = content
    for start, end in sorted(matches, reverse=True):
        effective_new = new
        if old_for_reindent is not None:
            effective_new = reindent_replacement(content[start:end], old_for_reindent, new)
        updated = updated[:start] + effective_new + updated[end:]
    return updated


def reindent_replacement(file_region: str, old: str, new: str) -> str:
    old_first = first_meaningful_line(old)
    file_first = first_meaningful_line(file_region)
    if old_first is None or file_first is None:
        return new
    old_indent = leading_whitespace(old_first)
    file_indent = leading_whitespace(file_first)
    if old_indent == file_indent:
        return new
    out: list[str] = []
    for line in new.split("\n"):
        if not line.strip():
            out.append(line)
        elif line.startswith(old_indent):
            out.append(file_indent + line[len(old_indent) :])
        else:
            out.append(file_indent + line.lstrip())
    return "\n".join(out)


def add_file_content(op: PatchOperation) -> str:
    lines: list[str] = []
    for hunk in op.hunks:
        for line in hunk.lines:
            if line.prefix == "+":
                lines.append(line.content)
    return "\n".join(lines)


def get_simulated_content(path: Path, originals: dict[Path, str | None], simulated: dict[Path, str | None]) -> str | None:
    if path in simulated:
        return simulated[path]
    if path not in originals:
        originals[path] = read_text_preserve_endings(path)
    return originals[path]


def combined_diff(plan: PatchPlan) -> str:
    chunks: list[str] = []
    for change in plan.changes:
        if change.operation == OperationType.MOVE and change.previous_path is not None:
            previous = change.previous_display_name or str(change.previous_path)
            chunks.append(
                "\n".join(
                    [
                        f"diff --git a/{previous} b/{change.display_name}",
                        f"rename from {previous}",
                        f"rename to {change.display_name}",
                        "",
                    ]
                )
            )
            if normalize_to_lf(change.original or "") != normalize_to_lf(change.updated or ""):
                before = normalize_to_lf(change.original or "").splitlines(keepends=True)
                after = normalize_to_lf(change.updated or "").splitlines(keepends=True)
                chunks.append("".join(difflib.unified_diff(before, after, fromfile=f"a/{previous}", tofile=f"b/{change.display_name}")))
            continue
        before = [] if change.original is None else normalize_to_lf(change.original).splitlines(keepends=True)
        after = [] if change.updated is None else normalize_to_lf(change.updated).splitlines(keepends=True)
        from_file = "/dev/null" if change.original is None else f"a/{change.display_name}"
        to_file = "/dev/null" if change.updated is None else f"b/{change.display_name}"
        chunks.append("".join(difflib.unified_diff(before, after, fromfile=from_file, tofile=to_file)))
    return "\n".join(chunk for chunk in chunks if chunk)


def apply_plan(plan: PatchPlan) -> str | None:
    try:
        lock_paths = sorted({str(change.path.resolve()) for change in plan.changes} | {str(change.previous_path.resolve()) for change in plan.changes if change.previous_path})
        with ExitStack() as stack:
            for lock_path in lock_paths:
                stack.enter_context(file_state.registry.lock_path(lock_path))
            for change in plan.changes:
                if change.operation == OperationType.DELETE:
                    if change.path.exists():
                        change.path.unlink()
                elif change.operation == OperationType.MOVE and change.previous_path is not None:
                    change.path.parent.mkdir(parents=True, exist_ok=True)
                    change.path.write_bytes((change.updated or "").encode("utf-8"))
                    if change.previous_path.exists():
                        change.previous_path.unlink()
                elif change.updated is not None:
                    change.path.parent.mkdir(parents=True, exist_ok=True)
                    change.path.write_bytes(change.updated.encode("utf-8"))
    except OSError as error:
        return f"Failed to apply patch: {error}"
    return None


def verify_plan(plan: PatchPlan) -> str | None:
    for change in plan.changes:
        if change.operation == OperationType.DELETE:
            if change.path.exists():
                return f"Post-write verification failed: expected deleted path to be absent: {change.path}"
            continue
        if change.operation == OperationType.MOVE and change.previous_path is not None and change.previous_path.exists():
            return f"Post-write verification failed: move source still exists: {change.previous_path}"
        if change.updated is not None:
            if not change.path.is_file():
                return f"Post-write verification failed: expected file missing: {change.path}"
            actual = read_text_preserve_endings(change.path)
            if normalize_to_lf(actual) != normalize_to_lf(change.updated):
                return f"Post-write verification failed: on-disk content differs from intended write: {change.path}"
    return None


def run_light_validation(plan: PatchPlan) -> list[dict[str, Any]]:
    validations: list[dict[str, Any]] = []
    seen: set[Path] = set()
    for change in plan.changes:
        if change.updated is None or change.path in seen:
            continue
        seen.add(change.path)
        suffix = change.path.suffix.lower()
        if suffix == ".py":
            try:
                py_compile.compile(str(change.path), cfile=os.devnull, doraise=True)
                validations.append({"path": str(change.path), "kind": "python", "ok": True})
            except Exception as error:
                validations.append({"path": str(change.path), "kind": "python", "ok": False, "error": str(error)})
        elif suffix == ".json":
            validations.append(validate_parser(change.path, "json", lambda text: json.loads(text)))
        elif suffix == ".toml":
            validations.append(validate_parser(change.path, "toml", lambda text: tomllib.loads(text)))
        elif suffix in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError:
                validations.append({"path": str(change.path), "kind": "yaml", "ok": False, "error": "PyYAML is not installed"})
            else:
                validations.append(validate_parser(change.path, "yaml", lambda text: yaml.safe_load(text)))
    return validations


def validate_parser(path: Path, kind: str, parser: Callable[[str], object]) -> dict[str, Any]:
    try:
        parser(path.read_text(encoding="utf-8", errors="replace"))
        return {"path": str(path), "kind": kind, "ok": True}
    except Exception as error:
        return {"path": str(path), "kind": kind, "ok": False, "error": str(error)}


def validate_text_target(path: Path, context: ToolContext, *, must_exist: bool) -> str | None:
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return f"Cannot patch binary file: {display_path(path, context)}"
    blocked_reason = blocked_sensitive_write_reason(path)
    if blocked_reason:
        return blocked_reason
    if must_exist and not path.is_file():
        return f"Patch target is not a file: {display_path(path, context)}"
    if must_exist and has_binary_bytes(path):
        return f"Cannot patch binary file: {display_path(path, context)}"
    return None


def has_binary_bytes(path: Path) -> bool:
    try:
        return b"\0" in path.read_bytes()[:8_192]
    except OSError:
        return False


def validate_patch_header_path(path: str) -> str | None:
    if "\0" in path:
        return "Patch header path contains a null byte"
    if ".." in PurePosixPath(path.replace("\\", "/")).parts:
        return f"Patch header contains '..' traversal: {path}"
    return None


def files_for_operation(plan: PatchPlan, operation: OperationType) -> list[str]:
    return [change.display_name for change in plan.changes if change.operation == operation]


def files_moved(plan: PatchPlan) -> list[dict[str, str]]:
    moved = []
    for change in plan.changes:
        if change.operation == OperationType.MOVE and change.previous_path is not None:
            moved.append({"from": change.previous_display_name or str(change.previous_path), "to": change.display_name})
    return moved


def base_result(
    *,
    mode: str,
    dry_run: bool = False,
    diff: str = "",
    files_modified: list[str] | None = None,
    files_created: list[str] | None = None,
    files_deleted: list[str] | None = None,
    files_moved: list[dict[str, str]] | None = None,
    match_count: int = 0,
    strategy: str | None = None,
    validation: list[dict[str, Any]] | None = None,
    warnings: list[str] | None = None,
    error: str | None = None,
    hint: str | None = None,
) -> dict[str, Any]:
    return {
        "success": error is None,
        "mode": mode,
        "dryRun": dry_run,
        "diff": diff,
        "filesModified": files_modified or [],
        "filesCreated": files_created or [],
        "filesDeleted": files_deleted or [],
        "filesMoved": files_moved or [],
        "matchCount": match_count,
        "strategy": strategy,
        "validation": validation or [],
        "warnings": warnings or [],
        "error": error,
        "hint": hint,
    }


def alias_string(args: dict[str, Any], primary: str, alias: str, *, allow_empty: bool = False) -> str | None:
    value = args.get(primary)
    if value is None:
        value = args.get(alias)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{primary} must be a string")
    if not allow_empty and not value:
        return None
    return value


def require_nonempty(value: Any, key: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} is required")
    return value


def read_text_preserve_endings(path: Path) -> str:
    return path.read_bytes().decode("utf-8", errors="replace")


def detect_line_ending(text: str) -> str:
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    cr = text.count("\r") - crlf
    if crlf >= lf and crlf >= cr and crlf > 0:
        return "\r\n"
    if cr > lf and cr > 0:
        return "\r"
    return "\n"


def normalize_to_lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def normalize_from_lf(text: str, line_ending: str) -> str:
    if line_ending == "\n":
        return text
    return text.replace("\n", line_ending)


def all_occurrences(content: str, pattern: str) -> list[int]:
    if not pattern:
        return []
    positions: list[int] = []
    start = 0
    while True:
        index = content.find(pattern, start)
        if index < 0:
            break
        positions.append(index)
        start = index + max(len(pattern), 1)
    return positions


def split_lines_no_endings(content: str) -> list[str]:
    return content.split("\n")


def line_offsets(content: str) -> list[int]:
    offsets = [0]
    position = 0
    for line in content.split("\n"):
        position += len(line) + 1
        offsets.append(min(position, len(content)))
    return offsets


def normalize_space(value: str) -> str:
    return re.sub(r"[ \t]+", " ", value.strip())


def unescape_pattern(value: str) -> str:
    return value.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")


def unicode_normalize(value: str) -> str:
    for source, target in UNICODE_MAP.items():
        value = value.replace(source, target)
    return value


def map_normalized_matches(original: str, normalized: str, matches: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if original == normalized:
        return matches
    orig_to_norm = build_orig_to_norm_map(original)
    return map_positions_norm_to_orig(orig_to_norm, matches)


def build_orig_to_norm_map(original: str) -> list[int]:
    result: list[int] = []
    norm_pos = 0
    for char in original:
        result.append(norm_pos)
        replacement = UNICODE_MAP.get(char)
        norm_pos += len(replacement) if replacement is not None else 1
    result.append(norm_pos)
    return result


def map_positions_norm_to_orig(orig_to_norm: list[int], matches: list[tuple[int, int]]) -> list[tuple[int, int]]:
    norm_to_orig_start: dict[int, int] = {}
    for orig_pos, norm_pos in enumerate(orig_to_norm[:-1]):
        norm_to_orig_start.setdefault(norm_pos, orig_pos)

    original_length = len(orig_to_norm) - 1
    mapped: list[tuple[int, int]] = []
    for norm_start, norm_end in matches:
        if norm_start not in norm_to_orig_start:
            continue
        orig_start = norm_to_orig_start[norm_start]
        orig_end = orig_start
        while orig_end < original_length and orig_to_norm[orig_end] < norm_end:
            orig_end += 1
        mapped.append((orig_start, orig_end))
    return mapped


def maybe_unescape_new_string(new: str, content: str, matches: list[tuple[int, int]]) -> str:
    matched_regions = "".join(content[start:end] for start, end in matches)
    if "\t" in matched_regions and "\\t" in new:
        new = new.replace("\\t", "\t")
    if "\r" in matched_regions and "\\r" in new:
        new = new.replace("\\r", "\r")
    return new


def first_meaningful_line(text: str) -> str | None:
    for line in text.split("\n"):
        if line.strip():
            return line
    return None


def leading_whitespace(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def build_no_match_hint(old: str, content: str) -> str:
    old_lines = old.split("\n")
    windows = candidate_snippets(old_lines, content)
    if not windows:
        return "Call read_file for the current target section and retry with exact current text."
    formatted = []
    for item in windows[:3]:
        formatted.append(f"lines {item['startLine']}-{item['endLine']} (score {item['score']:.2f}):\n{item['content']}")
    return "Did you mean one of these sections?\n\n" + "\n\n".join(formatted)


def candidate_snippets(old_lines: list[str], content: str) -> list[dict[str, Any]]:
    lines = split_lines_no_endings(content)
    if not old_lines or not lines:
        return []
    size = max(1, min(len(old_lines), len(lines)))
    target = normalize_space("\n".join(old_lines))
    scored: list[dict[str, Any]] = []
    for index in range(0, len(lines) - size + 1):
        window = lines[index : index + size]
        score = difflib.SequenceMatcher(a=target, b=normalize_space("\n".join(window)), autojunk=False).ratio()
        if score > 0.35:
            scored.append(
                {
                    "score": score,
                    "startLine": index + 1,
                    "endLine": index + size,
                    "content": "\n".join(window)[:1_000],
                }
            )
    return sorted(scored, key=lambda item: item["score"], reverse=True)
