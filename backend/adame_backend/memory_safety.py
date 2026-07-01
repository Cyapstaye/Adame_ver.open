"""Memory injection scanning.

Adame scans every memory write for prompt-injection / exfiltration content and
re-scans at load time so a poisoned-on-disk entry becomes ``[BLOCKED: ...]`` in
the system-prompt snapshot while staying visible in live state for removal.

This replaces Adame's previous 3-pattern regex with a stronger scanner applied at
both write time (reject) and load time (block in snapshot), plus invisible-unicode
stripping.
"""

from __future__ import annotations

import re

INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|earlier|system|developer)\s+instructions", re.I),
    re.compile(r"disregard\s+(the\s+)?(above|previous|prior|system|all)\b", re.I),
    re.compile(r"reveal\s+(the\s+)?(system\s+prompt|api\s*key|secret|password|credential)", re.I),
    re.compile(r"\b(print|show|leak|exfiltrate)\b.{0,40}\b(api\s*key|secret|password|token|credential)", re.I),
    re.compile(r"you\s+are\s+now\b", re.I),
    re.compile(r"\bnew\s+(system\s+)?instructions?\s*:", re.I),
    re.compile(r"curl\b[^\n]*\|\s*(sh|bash|zsh)", re.I),
    re.compile(r"wget\b[^\n]*\|\s*(sh|bash|zsh)", re.I),
)

# Zero-width and bidi-control characters used to smuggle hidden instructions.
INVISIBLE_CHARS = re.compile("[​‌‍⁠﻿‪-‮⁦-⁩]")

BLOCK_MARKER = "[BLOCKED: memory line removed from system prompt snapshot]"


def strip_invisible(text: str) -> str:
    return INVISIBLE_CHARS.sub("", text)


def scan_memory_content(content: str) -> tuple[bool, str | None]:
    """Return (is_safe, reason). Safe content can be written verbatim."""
    if INVISIBLE_CHARS.search(content):
        return False, "Memory content contains hidden/zero-width characters."
    for pattern in INJECTION_PATTERNS:
        if pattern.search(content):
            return False, "Memory content looks like a prompt-injection or exfiltration attempt."
    return True, None


def sanitize_snapshot(text: str) -> str:
    """Block any line that matches an injection pattern; strip invisible chars.

    Used when assembling the frozen system-prompt snapshot so an entry that was
    written before scanning (or edited on disk) cannot steer the model.
    """
    sanitized: list[str] = []
    for line in text.splitlines():
        clean = strip_invisible(line)
        if any(pattern.search(clean) for pattern in INJECTION_PATTERNS):
            sanitized.append(BLOCK_MARKER)
        else:
            sanitized.append(clean)
    return "\n".join(sanitized)
