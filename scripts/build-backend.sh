#!/usr/bin/env bash
#
# Builds the Adame Python backend into a standalone macOS executable with
# PyInstaller, isolated in a dedicated build venv so it never touches the dev
# Python environment.
#
#   Output: backend/dist/adame-backend/adame-backend
#
# RELEASE TOOLING ONLY. `npm run dev` never invokes this and keeps running the
# backend from Python source. Invoked via `npm run build:backend`, which the
# packaging scripts (package:mac / release:mac) run before electron-builder.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/backend"

VENV=".venv-build"
PYTHON="${ADAME_BUILD_PYTHON:-python3}"

# A dedicated venv keeps PyInstaller and the pinned runtime deps out of the
# developer's interpreter. Reused across builds; delete it to force a clean one.
if [ ! -d "$VENV" ]; then
  echo "→ creating backend build venv ($VENV)"
  "$PYTHON" -m venv "$VENV"
fi

VENV_PYTHON="$VENV/bin/python"
if [ ! -x "$VENV_PYTHON" ]; then
  echo "✗ build venv is missing $VENV_PYTHON; remove $VENV and retry" >&2
  exit 1
fi

echo "→ installing backend + PyInstaller into build venv"
"$VENV_PYTHON" -m pip install --quiet --upgrade pip
# Installs adame-backend's declared runtime deps (certifi, pyyaml, pillow).
# Force a reinstall so release builds cannot accidentally package stale Python
# modules from a reused .venv-build when the project version did not change.
# Use `python -m pip` instead of activating the venv: copied/moved worktrees can
# leave activation scripts and console entry points hardcoded to an old path.
"$VENV_PYTHON" -m pip install --quiet --force-reinstall .
"$VENV_PYTHON" -m pip install --quiet pyinstaller

echo "→ running PyInstaller"
# Build the dist OUTSIDE the iCloud-synced repo. When PyInstaller writes the
# onedir symlinks (_internal/Python, the PIL .dylibs) into an iCloud folder, the
# File Provider daemon collides them with stale phantoms and renames the real
# ones to "Python 2", "libjpeg.62.4.0 2.dylib", etc. The frozen loader then
# can't find _internal/Python and the backend exits 255 at launch (works in dev,
# breaks only when packaged). Keeping dist/work in ~/Library/Caches (not iCloud)
# avoids the rename entirely. See the icloud-codesign-detritus note.
DIST_ROOT="${ADAME_BACKEND_DIST:-$HOME/Library/Caches/adame-build/backend-dist}"
WORK_ROOT="$HOME/Library/Caches/adame-build/backend-work"
rm -rf build dist "$DIST_ROOT" "$WORK_ROOT"
"$VENV_PYTHON" -m PyInstaller --noconfirm --clean \
  --distpath "$DIST_ROOT" --workpath "$WORK_ROOT" adame-backend.spec

BIN="$DIST_ROOT/adame-backend/adame-backend"
if [ ! -x "$BIN" ]; then
  echo "✗ build failed: $BIN not found" >&2
  exit 1
fi

# Guard against the iCloud " 2" collision sneaking back in via the cache dir.
if ls "$DIST_ROOT/adame-backend/_internal/" | grep -q ' 2'; then
  echo "✗ build failed: '<name> 2' collision artifacts in _internal (iCloud?). Aborting." >&2
  ls "$DIST_ROOT/adame-backend/_internal/" | grep ' 2' >&2
  exit 1
fi

echo "✓ backend built → $BIN"
