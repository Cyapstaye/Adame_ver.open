"""Per-turn output-file curation.

When a turn ends, this module decides which files are *deliverables* worth showing
the user and separates them from the agent's intermediate scratch. It is deliberately
decoupled from the agent loop: the agent works inside a per-turn sandbox folder
(``<id>_output/sandbox/sandbox_<n>``), and afterwards an independent auxiliary
(cheap-model) call reads the user request plus the files the turn produced and keeps
only the genuine outputs.

Boundary of what counts as a turn's output (see callers in ``server_core``):
  1. pre-existing files the model *modified* this turn (writes, not reads), and
  2. files born in the sandbox that the auxiliary curator judged to be deliverables.

Media (images/audio/video) is intentionally excluded here — it already flows through
the artifact pipeline (``artifact_created`` events) and renders inline.

All functions are pure / filesystem-only so they can be unit-tested without a model;
the auxiliary call is best-effort and degrades to a conservative local heuristic on
any failure.
"""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
from pathlib import Path
from typing import Any, Iterable

# Handled by the media/artifact pipeline, never by output curation.
MEDIA_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".svg", ".ico", ".heic",
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus",
    ".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v",
}

# Never surfaced as outputs regardless of where they live.
JUNK_EXTS = {".pyc", ".pyo", ".tmp", ".temp", ".log", ".lock", ".swp", ".part", ".crdownload"}
JUNK_NAMES = {".DS_Store", "Thumbs.db", "desktop.ini"}
# NB: "sandbox" is intentionally NOT here — it is our own working-dir name, and the
# scanned paths live *inside* it. The sandbox container is excluded explicitly in
# seed_sandbox instead.
JUNK_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache", ".ipynb_checkpoints"}

PREVIEW_BYTES = 1024
FALLBACK_MAX_AUTO_KEEP = 5
DELIVERABLE_HINT_NAMES = {
    "analysis",
    "deliverable",
    "design",
    "export",
    "final",
    "plan",
    "proposal",
    "readme",
    "report",
    "result",
    "results",
    "solution",
    "spec",
    "summary",
    "output",
}
SCRATCH_HINT_NAMES = {
    "backup",
    "cache",
    "checkpoint",
    "debug",
    "draft",
    "helper",
    "intermediate",
    "log",
    "scratch",
    "temp",
    "tmp",
    "trace",
    "working",
}

OUTPUT_CURATION_SYSTEM = (
    "You decide which files an agent produced are the deliverables the user actually "
    "asked for, versus intermediate scratch, checkpoints, logs, or helper files. "
    "Be strict: keep only files a user would expect to receive as the result."
)
OUTPUT_CURATION_INSTRUCTION = (
    "Return ONLY a JSON array of the numbers of files that are real deliverables for "
    'this request (e.g. [1, 3]). Return [] if none qualify. No prose.'
)


def is_media(path: Path) -> bool:
    return path.suffix.lower() in MEDIA_EXTS


def _is_junk_name(path: Path) -> bool:
    if path.name in JUNK_NAMES:
        return True
    if path.name.startswith("."):
        return True
    return path.suffix.lower() in JUNK_EXTS


def is_junk(path: Path) -> bool:
    """Junk check for absolute paths (used for in-place / chosen-workspace files)."""
    return _is_junk_name(path) or any(part in JUNK_DIRS for part in path.parts)


def is_junk_rel(root: Path, path: Path) -> bool:
    """Junk check scoped to the path *relative to* ``root``.

    Avoids false positives from ancestor directory names outside the scan area
    (e.g. the data dir living under some unrelated ``venv`` folder).
    """
    try:
        rel = path.relative_to(root)
    except ValueError:
        return is_junk(path)
    return _is_junk_name(path) or any(part in JUNK_DIRS for part in rel.parts)


def guess_mime(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    return mime or "application/octet-stream"


def _human_size(size: int | None) -> str:
    if not size:
        return "0 B"
    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def snapshot_mtimes(root: Path) -> dict[str, int]:
    """Map of relative path -> mtime_ns for every non-junk file under ``root``."""
    snapshot: dict[str, int] = {}
    if not root.is_dir():
        return snapshot
    for path in root.rglob("*"):
        if not path.is_file() or is_junk_rel(root, path):
            continue
        try:
            snapshot[str(path.relative_to(root))] = path.stat().st_mtime_ns
        except (OSError, ValueError):
            continue
    return snapshot


def seed_sandbox(session_root: Path, sandbox: Path) -> dict[str, int]:
    """Copy a managed session's promoted outputs into a fresh turn sandbox.

    Gives the agent continuity (it can build on prior deliverables) while keeping the
    curator's review target clear: anything *not* in the returned seed manifest is new
    this turn. Returns ``{relative_path: mtime_ns}`` of the seeded files.
    """
    seed: dict[str, int] = {}
    if not session_root.is_dir():
        return seed
    # Exclude the *entire* sandbox container (all turns' scratch), not just this turn's.
    sandbox_container = (session_root / "sandbox").resolve()
    for src in session_root.rglob("*"):
        src_resolved = src.resolve()
        if src_resolved == sandbox_container or sandbox_container in src_resolved.parents:
            continue  # never seed any sandbox scratch back into a sandbox
        if not src.is_file() or is_junk_rel(session_root, src):
            continue
        try:
            rel = src.relative_to(session_root)
        except ValueError:
            continue
        dest = sandbox / rel
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            seed[str(rel)] = dest.stat().st_mtime_ns
        except OSError:
            continue
    return seed


def classify(sandbox: Path, seed_mtimes: dict[str, int]) -> tuple[list[Path], list[Path]]:
    """Split sandbox files into (newly created, modified-since-seed), skipping media/junk."""
    new_files: list[Path] = []
    modified: list[Path] = []
    if not sandbox.is_dir():
        return new_files, modified
    for path in sorted(sandbox.rglob("*")):
        if not path.is_file() or is_junk_rel(sandbox, path) or is_media(path):
            continue
        try:
            rel = str(path.relative_to(sandbox))
        except ValueError:
            continue
        if rel in seed_mtimes:
            try:
                if path.stat().st_mtime_ns != seed_mtimes[rel]:
                    modified.append(path)
            except OSError:
                continue
        else:
            new_files.append(path)
    return new_files, modified


def _text_preview(path: Path) -> str:
    try:
        with open(path, "rb") as handle:
            raw = handle.read(PREVIEW_BYTES)
    except OSError:
        return ""
    text = raw.decode("utf-8", errors="replace").replace("\x00", " ")
    return re.sub(r"\s+", " ", text).strip()[:400]


def build_previews(files: Iterable[Path], sandbox: Path) -> list[dict[str, Any]]:
    previews: list[dict[str, Any]] = []
    for path in files:
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        try:
            rel = str(path.relative_to(sandbox))
        except ValueError:
            rel = path.name
        previews.append({"rel": rel, "size": size, "preview": _text_preview(path)})
    return previews


def _parse_selection(raw: str, rels: list[str]) -> list[str] | None:
    """Parse the auxiliary model's reply into a subset of ``rels``.

    Accepts a JSON array of 1-based indices and/or file names; tolerates code fences
    and surrounding prose. Returns ``None`` when the auxiliary response was not a
    parseable selection so the caller can use a deterministic fallback instead of
    promoting the whole sandbox.
    """
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except (ValueError, TypeError):
        return None
    if not isinstance(parsed, list):
        return None
    keep: list[str] = []
    for item in parsed:
        if isinstance(item, bool):
            continue
        if isinstance(item, (int, float)):
            index = int(item) - 1
            if 0 <= index < len(rels) and rels[index] not in keep:
                keep.append(rels[index])
        elif isinstance(item, str):
            name = item.strip()
            for rel in rels:
                if (rel == name or Path(rel).name == name) and rel not in keep:
                    keep.append(rel)
    return keep


def _query_requested_exts(query: str) -> set[str]:
    """Best-effort extraction of file extensions explicitly requested by the user."""
    lowered = (query or "").lower()
    requested = {f".{match}" for match in re.findall(r"(?<![\w.])\.([a-z0-9]{1,8})(?![\w.])", lowered)}
    aliases = {
        "csv": ".csv",
        "markdown": ".md",
        "md": ".md",
        "json": ".json",
        "html": ".html",
        "pdf": ".pdf",
        "text": ".txt",
        "txt": ".txt",
        "typescript": ".ts",
        "javascript": ".js",
        "python": ".py",
        "yaml": ".yaml",
        "yml": ".yml",
        "excel": ".xlsx",
        "xlsx": ".xlsx",
        "docx": ".docx",
    }
    for word, ext in aliases.items():
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            requested.add(ext)
    return requested


def _name_tokens(rel: str) -> set[str]:
    path = Path(rel)
    raw = " ".join([*path.parts, path.stem])
    return {token for token in re.split(r"[^a-z0-9]+", raw.lower()) if token}


def _fallback_selection(query: str, previews: list[dict[str, Any]]) -> list[str]:
    """Conservative non-LLM fallback for output curation.

    The previous safety net was "keep every new file" whenever the auxiliary model
    was unavailable, errored, or answered in an unparsable format. That made a single
    curation failure surface the entire temporary sandbox. This fallback intentionally
    prefers false negatives over dumping scratch: it keeps only files with explicit
    deliverable signals, and caps the result.
    """
    if not previews:
        return []
    requested_exts = _query_requested_exts(query)
    scored: list[tuple[int, int, str]] = []
    for index, item in enumerate(previews):
        rel = str(item.get("rel") or "")
        if not rel:
            continue
        path = Path(rel)
        tokens = _name_tokens(rel)
        if tokens & SCRATCH_HINT_NAMES:
            continue
        score = 0
        if requested_exts and path.suffix.lower() in requested_exts:
            score += 5
        if tokens & DELIVERABLE_HINT_NAMES:
            score += 4
        # Top-level files are more likely to be intentional outputs than nested
        # helper data/checkpoints, but this is only a weak signal.
        if len(path.parts) == 1:
            score += 1
        if score > 0:
            scored.append((score, index, rel))

    if scored:
        scored.sort(key=lambda row: (-row[0], row[1]))
        return [rel for _score, _index, rel in scored[:FALLBACK_MAX_AUTO_KEEP]]

    # If the agent produced exactly one non-scratch file, keeping it is still safer
    # than hiding the only plausible output. Never generalize this to multi-file
    # sandboxes: that is the failure mode this fallback is meant to prevent.
    if len(previews) == 1:
        rel = str(previews[0].get("rel") or "")
        if rel and not (_name_tokens(rel) & SCRATCH_HINT_NAMES):
            return [rel]
    return []


def curate_with_aux(
    aux: Any,
    query: str,
    previews: list[dict[str, Any]],
    api_key: str | None,
) -> list[str]:
    """Return the subset of preview rel-paths judged to be deliverables.

    Best-effort: with no auxiliary model available, on model errors, or on malformed
    model output, use a conservative filename/query heuristic. We deliberately do
    not keep every new file on curation failure, because the sandbox may contain a
    large amount of intermediate scratch.
    """
    rels = [str(item["rel"]) for item in previews]
    if not rels:
        return []
    if aux is None or not getattr(aux, "available", lambda *_: False)(api_key):
        return _fallback_selection(query, previews)
    listing = "\n".join(
        f'{index + 1}. {item["rel"]} ({_human_size(item.get("size"))})\n   preview: {item.get("preview", "")!r}'
        for index, item in enumerate(previews)
    )
    user = (
        f"User request:\n{(query or '').strip() or '(no text; see attachments)'}\n\n"
        f"Files created this turn:\n{listing}\n\n{OUTPUT_CURATION_INSTRUCTION}"
    )
    try:
        raw = aux.call(
            task="output_curation",
            user=user,
            system=OUTPUT_CURATION_SYSTEM,
            api_key=api_key,
            max_tokens=400,
        )
    except Exception:  # noqa: BLE001 - curation must never break the turn
        return _fallback_selection(query, previews)
    parsed = _parse_selection(raw or "", rels)
    if parsed is None:
        return _fallback_selection(query, previews)
    return parsed


def promote(rels: Iterable[str], sandbox: Path, dest_root: Path) -> list[dict[str, Any]]:
    """Copy chosen sandbox files up to the session root; return artifact descriptors."""
    promoted: list[dict[str, Any]] = []
    for rel in rels:
        src = sandbox / rel
        if not src.is_file():
            continue
        dest = dest_root / rel
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            size = dest.stat().st_size
        except OSError:
            continue
        resolved = dest.resolve()
        promoted.append(
            {
                "path": str(resolved),
                "name": resolved.name,
                "mime": guess_mime(resolved),
                "size": size,
                "origin": "promoted",
            }
        )
    return promoted


def describe_in_place(path: Path, origin: str) -> dict[str, Any] | None:
    """Build an artifact descriptor for a file edited in place (chosen-workspace)."""
    if not path.is_file() or is_junk(path) or is_media(path):
        return None
    try:
        size = path.stat().st_size
    except OSError:
        size = None
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "name": resolved.name,
        "mime": guess_mime(resolved),
        "size": size,
        "origin": origin,
    }
