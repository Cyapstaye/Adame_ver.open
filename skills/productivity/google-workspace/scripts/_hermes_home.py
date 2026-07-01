"""Resolve Adame_HOME for standalone skill scripts.

Skill scripts may run outside the Adame process (e.g. system Python,
nix env, CI) where ``adame_constants`` is not importable.  This module
provides the same ``get_adame_home()`` and ``display_adame_home()``
contracts as ``adame_constants`` without requiring it on ``sys.path``.

When ``adame_constants`` IS available it is used directly so that any
future enhancements (profile resolution, Docker detection, etc.) are
picked up automatically.  The fallback path replicates the core logic
from ``adame_constants.py`` using only the stdlib.

All scripts under ``google-workspace/scripts/`` should import from here
instead of duplicating the ``Adame_HOME = Path(os.getenv(...))`` pattern.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from adame_constants import display_adame_home as display_adame_home
    from adame_constants import get_adame_home as get_adame_home
except (ModuleNotFoundError, ImportError):

    def get_adame_home() -> Path:
        """Return the Adame home directory (default: ~/.adame).

        Mirrors ``adame_constants.get_adame_home()``."""
        val = os.environ.get("Adame_HOME", "").strip()
        return Path(val) if val else Path.home() / ".adame"

    def display_adame_home() -> str:
        """Return a user-friendly ``~/``-shortened display string.

        Mirrors ``adame_constants.display_adame_home()``."""
        home = get_adame_home()
        try:
            return "~/" + str(home.relative_to(Path.home()))
        except ValueError:
            return str(home)
