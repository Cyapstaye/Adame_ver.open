# PyInstaller spec for the Adame Python backend.
#
# Bundles backend/server.py and the adame_backend package into a single
# standalone macOS executable so the packaged app can run the backend WITHOUT a
# system Python interpreter. Built by scripts/build-backend.sh; the output lands
# in backend/dist/adame-backend/ (onedir) and is copied into the app via the
# electron-builder `extraResources` entry as Resources/backend-bin/.
#
# This is RELEASE tooling only. `npm run dev` never touches this file — in dev
# the backend keeps running straight from the Python source (see backend-bridge.ts).
#
# Run from the backend/ directory:  pyinstaller --noconfirm --clean adame-backend.spec

from PyInstaller.utils.hooks import collect_submodules

# soul.md is read at import time via Path(__file__).parent / "soul.md" in
# agent_runner.py. PyInstaller only follows imports, so this data file must be
# declared explicitly or the agent falls back to its built-in default soul.
datas = [("adame_backend/soul.md", "adame_backend")]

# The package has no importlib/dynamic imports today, but collecting every
# adame_backend submodule is cheap insurance against the tool registry or
# providers being wired up indirectly in the future.
hiddenimports = collect_submodules("adame_backend")

a = Analysis(
    ["server.py"],
    pathex=["."],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["pytest"],
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="adame-backend",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    name="adame-backend",
)
