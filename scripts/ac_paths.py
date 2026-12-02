"""Locate the local Assetto Corsa install without hard-coded paths.

Resolution order:
1. an explicit path passed by the caller (e.g. a --ac-root argument)
2. the AC_ROOT environment variable
3. Steam's library folders (registry SteamPath + steamapps/libraryfolders.vdf)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

AC_APP_ID_DIR = Path("steamapps") / "common" / "assettocorsa"


def _is_ac_root(p: Path) -> bool:
    return (p / "content" / "cars").is_dir()


def _steam_roots() -> list[Path]:
    roots: list[Path] = []
    if sys.platform == "win32":
        import winreg

        for hive, key, value in (
            (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Valve\Steam", "InstallPath"),
        ):
            try:
                with winreg.OpenKey(hive, key) as k:
                    roots.append(Path(winreg.QueryValueEx(k, value)[0]))
            except OSError:
                pass
    roots.append(Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Steam")
    return roots


def _steam_libraries() -> list[Path]:
    libs: list[Path] = []
    for root in _steam_roots():
        libs.append(root)
        vdf = root / "steamapps" / "libraryfolders.vdf"
        if vdf.is_file():
            text = vdf.read_text(encoding="utf-8", errors="replace")
            for m in re.finditer(r'"path"\s+"([^"]+)"', text):
                libs.append(Path(m.group(1).replace("\\\\", "\\")))
    seen: set[str] = set()
    unique: list[Path] = []
    for lib in libs:
        key = str(lib).lower()
        if key not in seen:
            seen.add(key)
            unique.append(lib)
    return unique


def find_ac_root(explicit: str | Path | None = None) -> Path | None:
    """Return the Assetto Corsa install folder, or None if it cannot be found."""
    if explicit:
        p = Path(explicit)
        return p if _is_ac_root(p) else None
    env = os.environ.get("AC_ROOT")
    if env:
        p = Path(env)
        return p if _is_ac_root(p) else None
    for lib in _steam_libraries():
        p = lib / AC_APP_ID_DIR
        if _is_ac_root(p):
            return p
    return None


def require_ac_root(explicit: str | Path | None = None) -> Path:
    p = find_ac_root(explicit)
    if p is None:
        raise SystemExit(
            "Assetto Corsa install not found. Pass --ac-root <folder> or set AC_ROOT "
            "to the folder that contains content/cars (e.g. ...\\steamapps\\common\\assettocorsa)."
        )
    return p


if __name__ == "__main__":
    print(find_ac_root(sys.argv[1] if len(sys.argv) > 1 else None))
