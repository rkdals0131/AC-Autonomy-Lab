"""Install FSK 2026 Assetto Corsa tracks from double-zipped archives and copy GT data into repo."""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

DOWNLOADS_DIR = Path(r"C:\Users\kikiw\Downloads\Compressed")
AC_ROOT = Path(r"D:\SteamLibrary\steamapps\common\assettocorsa")
REPO_ROOT = Path(__file__).resolve().parent.parent
TRACKS_DATA_DIR = REPO_ROOT / "tracks"

TRACK_ARCHIVES = [
    ("FSK-2026-Endurance.zip", "FSK-2026-Endurance"),
    ("FSK-2026-Skidpad.zip", "FSK-2026-Skidpad"),
]

SCRIPTING_PHYSICS_BLOCK = """
[_SCRIPTING_PHYSICS]
ALLOW_APPS=1
ALLOW_TOOLS=1
ALLOW_TRACK_SCRIPTS=1
"""


def ensure_scripting_physics(surfaces_path: Path) -> None:
    if not surfaces_path.exists():
        return
    text = surfaces_path.read_text(encoding="utf-8", errors="replace")
    if "[_SCRIPTING_PHYSICS]" in text:
        return
    if not text.endswith("\n"):
        text += "\n"
    surfaces_path.write_text(text + SCRIPTING_PHYSICS_BLOCK.lstrip("\n"), encoding="utf-8")


def install_track(zip_name: str, track_id: str) -> dict:
    outer_path = DOWNLOADS_DIR / zip_name
    if not outer_path.exists():
        raise FileNotFoundError(f"Missing archive: {outer_path}")

    TRACKS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    inner_zip_name = f"{track_id}-track.zip"
    summary: dict = {"track_id": track_id, "extracted_files": 0, "cones": 0, "length_m": None}

    with zipfile.ZipFile(outer_path, "r") as outer:
        # Copy GT JSON and preview PNG into repo tracks/
        for suffix in (".json", ".png"):
            member = f"{track_id}{suffix}"
            if member in outer.namelist():
                data = outer.read(member)
                out_file = TRACKS_DATA_DIR / member
                out_file.write_bytes(data)
                if suffix == ".json":
                    parsed = json.loads(data.decode("utf-8"))
                    summary["cones"] = len(parsed.get("cones", []))
                    cl = parsed.get("centerline", {})
                    if isinstance(cl, dict):
                        summary["length_m"] = cl.get("length_m")
                    summary["projection"] = parsed.get("projection")

        # Extract inner AC track zip into AC_ROOT
        if inner_zip_name not in outer.namelist():
            raise RuntimeError(f"Expected nested archive {inner_zip_name} inside {outer_path}")
        inner_bytes = outer.read(inner_zip_name)
        with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner:
            for info in inner.infolist():
                if info.is_dir():
                    continue
                target = AC_ROOT / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(inner.read(info.filename))
                summary["extracted_files"] += 1

    track_dir = AC_ROOT / "content" / "tracks" / track_id
    kn5_path = track_dir / f"{track_id}.kn5"
    if not kn5_path.exists():
        raise RuntimeError(f"Track installation incomplete, missing {kn5_path}")
    ensure_scripting_physics(track_dir / "data" / "surfaces.ini")
    summary["installed_path"] = str(track_dir)
    return summary


def main() -> int:
    results = []
    for zip_name, track_id in TRACK_ARCHIVES:
        info = install_track(zip_name, track_id)
        results.append(info)
        print(
            f"[OK] {info['track_id']}: {info['extracted_files']} files -> {info['installed_path']} "
            f"(cones={info['cones']}, length_m={info['length_m']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
