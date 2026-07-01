"""Cooperative interrupt registry.

Adame's backend is one process behind JSON-RPC, so cancellation arrives as an
async ``chat/interrupt`` request while a turn runs on a worker thread. This
registry is the shared flag: the request handler sets it, and the agent loop and
long-running tools poll ``is_interrupted`` and stop cooperatively.

Interrupts are tracked per *key*, where a key is either a session id (legacy /
background tasks) or a turn id. A running turn registers its turn id, and the
agent loop checks ``checker(turn_id)`` — NOT the session. That matters when the
user stops a turn and immediately sends another message: the two turns run
concurrently, and a per-session flag would let the new turn's start clear the
stop out from under the old (still-running) turn, reviving it and its delegates.
Per-turn flags can't be cleared by a different turn, so stop is reliable.

``request(session_id)`` marks every turn currently active under that session (so
the frontend can keep sending just a session id), plus the session id itself for
legacy/background callers that check ``checker(session_id)``.
"""

from __future__ import annotations

import threading


class InterruptRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._interrupted: set[str] = set()
        self._active_turns: dict[str, set[str]] = {}

    def register_turn(self, session_id: str, turn_id: str) -> None:
        """Mark a turn as the (a) running turn for a session. A fresh turn always
        starts un-interrupted, so a stale flag can never carry into a new turn."""
        if not turn_id:
            return
        with self._lock:
            self._active_turns.setdefault(session_id, set()).add(turn_id)
            self._interrupted.discard(turn_id)

    def unregister_turn(self, session_id: str, turn_id: str) -> None:
        """A turn finished — drop it from the active set and clear its flag."""
        with self._lock:
            active = self._active_turns.get(session_id)
            if active is not None:
                active.discard(turn_id)
                if not active:
                    self._active_turns.pop(session_id, None)
            self._interrupted.discard(turn_id)

    def request(self, session_id: str) -> bool:
        """Mark a session's active turn(s) for interruption. Also marks the session
        id itself for legacy/background callers. Returns True if anything was newly
        set."""
        if not session_id:
            return False
        with self._lock:
            newly = False
            for key in (session_id, *self._active_turns.get(session_id, set())):
                if key not in self._interrupted:
                    self._interrupted.add(key)
                    newly = True
            return newly

    def is_interrupted(self, key: str) -> bool:
        if not key:
            return False
        with self._lock:
            return key in self._interrupted

    def clear(self, key: str) -> None:
        """Clear a single key. Clearing a session id does NOT clear any turn id, so a
        new turn's start can't revive a still-running, already-stopped turn."""
        with self._lock:
            self._interrupted.discard(key)

    def checker(self, key: str):
        """Return a zero-arg callable that reports this key's interrupt state."""

        def _check() -> bool:
            return self.is_interrupted(key)

        return _check
