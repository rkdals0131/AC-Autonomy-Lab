"""Install ac_autonomy_bridge CSP Lua app from repo into Assetto Corsa apps/lua/."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "ac_app" / "ac_autonomy_bridge"
AC_LUA_APPS_DIR = Path(r"D:\SteamLibrary\steamapps\common\assettocorsa\apps\lua")
DST_DIR = AC_LUA_APPS_DIR / "ac_autonomy_bridge"


def main() -> int:
    if not SRC_DIR.is_dir():
        raise FileNotFoundError(f"Missing source app dir: {SRC_DIR}")
    DST_DIR.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in sorted(SRC_DIR.iterdir()):
        if f.is_file():
            shutil.copy2(f, DST_DIR / f.name)
            copied.append(f.name)
    print(f"[OK] Installed ac_autonomy_bridge ({', '.join(copied)}) -> {DST_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
