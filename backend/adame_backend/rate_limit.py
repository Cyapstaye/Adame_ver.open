"""Process-global, per-model API rate limiting.

Rate limits live on the API *key*, not on a session — so a single limiter is
shared across every chat session and subagent in the backend process. It enforces
a *rate* (≤ N starts per rolling window), not a concurrency count: a sliding
window of recent start timestamps, so it provably never exceeds N in any window
(no token-bucket burst at the edges). Image calls block on ``acquire`` until a
slot frees, which gives natural backpressure for large batches.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Callable

# Default starts-per-minute per model. Image generation is the tight one; set a
# margin under a typical Tier-1 limit of 6 RPM. Other models effectively unlimited
# here (their real limits are far higher than anything we batch).
DEFAULT_RATE_PER_MIN: dict[str, int] = {
    "gpt-image-2": 4,
    "gpt-image-1": 4,
}
FALLBACK_RATE_PER_MIN = 0  # 0 == no limiting for unlisted models


class SlidingWindowLimiter:
    """At most ``max_starts`` acquisitions per ``window_seconds`` rolling window."""

    def __init__(self, max_starts: int, window_seconds: float = 60.0) -> None:
        self.max_starts = max(1, int(max_starts))
        self.window_seconds = float(window_seconds)
        self._starts: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self, interrupt_check: Callable[[], bool] | None = None, poll: float = 0.2) -> bool:
        """Block until a start slot is free. Returns False if interrupted."""
        while True:
            if interrupt_check is not None and interrupt_check():
                return False
            with self._lock:
                now = time.monotonic()
                while self._starts and now - self._starts[0] >= self.window_seconds:
                    self._starts.popleft()
                if len(self._starts) < self.max_starts:
                    self._starts.append(now)
                    return True
                wait = self.window_seconds - (now - self._starts[0])
            # Sleep in small increments so an interrupt is honored promptly.
            slept = 0.0
            while slept < wait:
                if interrupt_check is not None and interrupt_check():
                    return False
                step = min(poll, wait - slept)
                time.sleep(step)
                slept += step


class _Unlimited:
    def acquire(self, interrupt_check: Callable[[], bool] | None = None, poll: float = 0.2) -> bool:
        return not (interrupt_check is not None and interrupt_check())


_LIMITERS: dict[str, object] = {}
_REGISTRY_LOCK = threading.Lock()
_OVERRIDES: dict[str, int] = {}


def configure_rate(model: str, rate_per_min: int) -> None:
    """Override a model's limit (e.g. from a stored setting / tier change)."""
    with _REGISTRY_LOCK:
        _OVERRIDES[model] = int(rate_per_min)
        _LIMITERS.pop(model, None)


def _rate_for(model: str) -> int:
    if model in _OVERRIDES:
        return _OVERRIDES[model]
    return DEFAULT_RATE_PER_MIN.get(model, FALLBACK_RATE_PER_MIN)


def get_limiter(model: str):
    """The shared limiter for a model (created once, reused process-wide)."""
    with _REGISTRY_LOCK:
        existing = _LIMITERS.get(model)
        if existing is not None:
            return existing
        rate = _rate_for(model)
        limiter: object = SlidingWindowLimiter(rate) if rate and rate > 0 else _Unlimited()
        _LIMITERS[model] = limiter
        return limiter
