"""Permission policy layer.

Adame already does an async approval round-trip (the backend blocks a worker
thread on a future resolved by the renderer). What was missing is the policy on top: remembered decisions so the user is
not asked repeatedly for the same tool.

Three scopes:
  - "once": approve this call only (no memory).
  - "session": allow this tool for the rest of the session (in-memory).
  - "always": allow this tool permanently (persisted in settings).
Permanent decisions can also be "deny".
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any

POLICY_SETTING_KEY = "permissions.policy"
VALID_DECISIONS = {"allow", "deny", "ask"}


class PermissionPolicy:
    def __init__(self, store: Any = None) -> None:
        self.store = store
        self._session_allow: dict[str, set[str]] = defaultdict(set)
        self._lock = threading.Lock()

    def _permanent(self) -> dict[str, str]:
        if self.store is None:
            return {}
        policy = self.store.get_setting(POLICY_SETTING_KEY, {})
        return {k: v for k, v in policy.items() if v in VALID_DECISIONS} if isinstance(policy, dict) else {}

    def decide(self, session_id: str, tool_name: str) -> str:
        """Return 'allow' | 'deny' | 'ask' for a tool in a session."""
        permanent = self._permanent().get(tool_name)
        if permanent in {"allow", "deny"}:
            return permanent
        with self._lock:
            if tool_name in self._session_allow.get(session_id, set()):
                return "allow"
        return "ask"

    def remember(self, session_id: str, tool_name: str, scope: str | None) -> None:
        if scope == "session":
            with self._lock:
                self._session_allow[session_id].add(tool_name)
        elif scope == "always":
            self.set_permanent(tool_name, "allow")
        elif scope == "always_deny":
            self.set_permanent(tool_name, "deny")

    def set_permanent(self, tool_name: str, decision: str) -> dict[str, str]:
        if self.store is None:
            return {}
        permanent = dict(self._permanent())
        if decision == "ask":
            permanent.pop(tool_name, None)
        elif decision in {"allow", "deny"}:
            permanent[tool_name] = decision
        else:
            raise ValueError(f"Invalid permission decision: {decision}")
        self.store.set_setting(POLICY_SETTING_KEY, permanent)
        return permanent

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._session_allow.pop(session_id, None)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            session = {sid: sorted(tools) for sid, tools in self._session_allow.items() if tools}
        return {"permanent": self._permanent(), "session": session}
