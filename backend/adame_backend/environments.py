"""Execution-environment seam.

Adame always runs locally today; this is
the future-proofing seam (LocalEnvironment is the default) so agent shell work can
later be sandboxed without touching call sites. terminal.py can adopt this
incrementally.
"""

from __future__ import annotations

import os
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class BaseEnvironment(ABC):
    name = "base"

    @abstractmethod
    def execute(self, command: str, *, cwd: str | None = None, timeout: int = 30, env: dict[str, str] | None = None) -> ExecResult:
        ...

    def cleanup(self) -> None:  # pragma: no cover - default no-op
        return None


class LocalEnvironment(BaseEnvironment):
    name = "local"

    def execute(self, command: str, *, cwd: str | None = None, timeout: int = 30, env: dict[str, str] | None = None) -> ExecResult:
        child_env = dict(os.environ)
        if env:
            child_env.update(env)
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=child_env,
                executable=os.environ.get("SHELL") or "/bin/sh",
            )
        except subprocess.TimeoutExpired as error:
            return ExecResult(
                exit_code=-1,
                stdout=error.stdout if isinstance(error.stdout, str) else "",
                stderr=error.stderr if isinstance(error.stderr, str) else "",
                timed_out=True,
            )
        return ExecResult(exit_code=completed.returncode, stdout=completed.stdout, stderr=completed.stderr)


def create_environment(kind: str = "local") -> BaseEnvironment:
    if kind == "local":
        return LocalEnvironment()
    raise ValueError(f"Unsupported execution environment: {kind!r} (only 'local' is available)")
