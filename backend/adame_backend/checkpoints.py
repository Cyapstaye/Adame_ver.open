"""Per-turn workspace checkpoints via a shadow git repository.

A *shadow* repo lets us snapshot and restore a session's persistent workspace (the
managed session-output root, or a user-chosen project folder) without ever touching
the user's own version control: git metadata lives in an app-managed ``GIT_DIR`` and
``GIT_WORK_TREE`` points at the workspace. We ``git add -A && git commit`` at the start
of every turn, so a later "revert turn" can ``git reset --hard <pre-sha> && git clean
-fd`` the workspace back to exactly how it looked before that turn.

Why git rather than the existing per-tool ``file_baselines`` capture: baselines only
record files written through ``write_file``/``patch``. A ``run_shell`` command can
mutate, create, or delete arbitrary files with no baseline. Because a snapshot diffs
the *actual* filesystem, it captures those side effects too — which is the whole point.

Everything here is best-effort: a failure to snapshot or restore must never break a
turn, so callers treat ``None``/``False`` as "no checkpoint available" and carry on.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

# Directories/files we never snapshot. These are regenerable or belong to someone
# else's tooling; capturing them would bloat the shadow repo and (for ``.git``) risk
# entangling the user's own version control. ``/sandbox/`` is our managed per-turn
# scratch dir, which lives inside the session root but must not be checkpointed.
EXCLUDE_PATTERNS = (
    "/sandbox/",
    ".git/",
    "node_modules/",
    "__pycache__/",
    ".venv/",
    "venv/",
    ".mypy_cache/",
    ".pytest_cache/",
    ".ipynb_checkpoints/",
    ".DS_Store",
    "Thumbs.db",
    "desktop.ini",
)
_EXCLUDE_TEXT = "\n".join(EXCLUDE_PATTERNS) + "\n"

# Passed on every invocation so the shadow repo is hermetic: it never reads the user's
# global/system git config (hooks, gpg signing, templates) and commits with a stable
# identity regardless of how git is configured on the machine.
_GIT_FLAGS = (
    "-c", "user.name=Adame",
    "-c", "user.email=checkpoint@adame.local",
    "-c", "commit.gpgsign=false",
    "-c", "core.autocrlf=false",
    "-c", "core.fileMode=false",
    "-c", "init.defaultBranch=main",
)


def _safe_segment(session_id: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in session_id) or "session"


class CheckpointManager:
    """Manages one shadow git repo per session under ``<data_dir>/checkpoints``."""

    def __init__(self, data_dir: Path) -> None:
        self.root = Path(data_dir) / "checkpoints"
        self._git_available: bool | None = None

    def available(self) -> bool:
        if self._git_available is None:
            self._git_available = shutil.which("git") is not None
        return self._git_available

    def _shadow_dir(self, key: str) -> Path:
        return self.root / f"{_safe_segment(key)}.git"

    def _run(
        self,
        args: list[str],
        *,
        git_dir: Path,
        work_tree: Path,
        timeout: float = 60.0,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env["GIT_DIR"] = str(git_dir)
        env["GIT_WORK_TREE"] = str(work_tree)
        env["GIT_CONFIG_GLOBAL"] = os.devnull
        env["GIT_CONFIG_SYSTEM"] = os.devnull
        env["GIT_TERMINAL_PROMPT"] = "0"
        return subprocess.run(
            ["git", *_GIT_FLAGS, *args],
            env=env,
            cwd=str(work_tree),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=check,
        )

    def _ensure_repo(self, git_dir: Path, work_tree: Path) -> None:
        if not (git_dir / "HEAD").exists():
            git_dir.parent.mkdir(parents=True, exist_ok=True)
            self._run(["init"], git_dir=git_dir, work_tree=work_tree, timeout=30)
        info_dir = git_dir / "info"
        info_dir.mkdir(parents=True, exist_ok=True)
        # Rewritten each time so the exclude list stays current with the code.
        (info_dir / "exclude").write_text(_EXCLUDE_TEXT, encoding="utf-8")

    def snapshot(self, key: str, work_tree: str | Path, label: str) -> str | None:
        """Commit the current workspace state; return the commit sha (or None).

        ``key`` selects the shadow repo (one per session for turn-level snapshots, a
        separate key for chapter-level retry snapshots so the two never share an index).
        Taken before work begins, so the returned sha is the *pre-work* state. Commits
        are ``--allow-empty`` so every call yields a distinct restore point even when
        nothing changed.
        """
        if not self.available():
            return None
        root = Path(work_tree)
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError:
            return None
        if not root.is_dir():
            return None
        git_dir = self._shadow_dir(key)
        try:
            self._ensure_repo(git_dir, root)
            self._run(["add", "-A"], git_dir=git_dir, work_tree=root, timeout=120)
            self._run(
                ["commit", "--allow-empty", "--quiet", "-m", label or "snapshot"],
                git_dir=git_dir,
                work_tree=root,
                timeout=60,
                check=False,
            )
            head = self._run(["rev-parse", "HEAD"], git_dir=git_dir, work_tree=root, timeout=30)
            sha = head.stdout.strip()
            return sha or None
        except (OSError, subprocess.SubprocessError):
            return None

    def restore(self, key: str, work_tree: str | Path, sha: str) -> bool:
        """Reset the workspace back to ``sha``; return True on success.

        ``reset --hard`` restores tracked files and ``clean -fd`` removes anything
        created after the snapshot. Excluded paths (``node_modules`` etc.) are left
        untouched by both, so regenerable trees are not wiped.
        """
        if not self.available() or not sha:
            return False
        root = Path(work_tree)
        git_dir = self._shadow_dir(key)
        if not (git_dir / "HEAD").exists() or not root.is_dir():
            return False
        try:
            self._run(["reset", "--hard", sha], git_dir=git_dir, work_tree=root, timeout=120)
            self._run(["clean", "-fd"], git_dir=git_dir, work_tree=root, timeout=60, check=False)
            return True
        except (OSError, subprocess.SubprocessError):
            return False
