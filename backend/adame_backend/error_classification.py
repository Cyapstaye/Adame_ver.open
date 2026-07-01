"""Provider error classification + retry policy.

Ports Adame's failure-handling shape: classify a provider exception into an
action (retry with backoff / fall back to another model / abort), then drive a
retry+fallback loop around the model call. Transient failures (rate limits, 5xx,
network blips, stream drops) recover automatically; auth/bad-request errors abort
immediately; model-specific errors (404) fall through to a fallback model.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

# What the caller should do with a failed provider call.
RETRY = "retry"  # transient: back off and try the same model again
FALLBACK = "fallback"  # model-specific: try the next configured model, no retry
ABORT = "abort"  # fatal: auth / malformed request / unknown — surface immediately

# HTTP status -> action
_RETRY_CODES = {408, 409, 425, 429, 500, 502, 503, 504}
_FALLBACK_CODES = {404}
_ABORT_CODES = {400, 401, 403, 422}

_NETWORK_MARKERS = ("request failed", "timed out", "timeout", "connection", "reset by peer", "temporarily")
_STREAM_MARKERS = ("stream error", "stream interrupted", "incomplete chunked read")


@dataclass(frozen=True)
class ClassifiedError:
    action: str
    kind: str
    message: str
    retry_after: float | None = None


def _parse_retry_after(message: str) -> float | None:
    match = re.search(r"retry[\s_-]?after[\"']?\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)", message, re.IGNORECASE)
    if match:
        try:
            return float(match.group(1))
        except ValueError:
            return None
    return None


def classify_provider_error(exc: BaseException) -> ClassifiedError:
    name = type(exc).__name__
    message = str(exc)
    if name == "ProviderConfigurationError":
        return ClassifiedError(ABORT, "config", message)

    http = re.search(r"HTTP\s+(\d{3})", message)
    if http:
        code = int(http.group(1))
        if code == 429:
            return ClassifiedError(RETRY, "rate_limit", message, _parse_retry_after(message))
        if code in _RETRY_CODES:
            return ClassifiedError(RETRY, "server", message)
        if code in _FALLBACK_CODES:
            return ClassifiedError(FALLBACK, "not_found", message)
        if code in _ABORT_CODES:
            return ClassifiedError(ABORT, "client", message)
        return ClassifiedError(ABORT, "http", message)

    lowered = message.lower()
    if any(marker in lowered for marker in _STREAM_MARKERS):
        return ClassifiedError(RETRY, "stream", message)
    if any(marker in lowered for marker in _NETWORK_MARKERS):
        return ClassifiedError(RETRY, "network", message)
    # Unknown errors are treated as fatal so genuine bugs aren't retried blindly.
    return ClassifiedError(ABORT, "unknown", message)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3  # attempts per model (1 initial + 2 retries)
    base_delay: float = 1.0
    factor: float = 2.0
    max_delay: float = 30.0
    jitter: float = 0.25

    def delay_for(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_delay)
        raw = self.base_delay * (self.factor ** max(0, attempt - 1))
        capped = min(raw, self.max_delay)
        return capped + random.uniform(0, self.jitter * capped)
