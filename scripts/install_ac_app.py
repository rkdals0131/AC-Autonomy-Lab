"""Install ac_autonomy_bridge CSP Lua app from repo into Assetto Corsa apps/lua/."""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "ac_app" / "ac_autonomy_bridge"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ac_paths import require_ac_root  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ac-root", help="Assetto Corsa folder (default: AC_ROOT env or Steam libraries)")
    args = parser.parse_args()

    if not SRC_DIR.is_dir():
        raise FileNotFoundError(f"Missing source app dir: {SRC_DIR}")
    dst_dir = require_ac_root(args.ac_root) / "apps" / "lua" / "ac_autonomy_bridge"
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in sorted(SRC_DIR.iterdir()):
        if f.is_file():
            shutil.copy2(f, dst_dir / f.name)
            copied.append(f.name)
    print(f"[OK] Installed ac_autonomy_bridge ({', '.join(copied)}) -> {dst_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
