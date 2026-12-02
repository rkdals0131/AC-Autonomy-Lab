"""Install FSK 2026 Assetto Corsa tracks from their course export ZIPs.

Each FSK-2026-<name>.zip holds the course JSON (RTK cone survey), a preview PNG and a nested
<id>-track.zip with the AC track. The AC track goes into the game; the JSON and PNG are copied into
this repo's tracks/ folder, which is git-ignored (the track data is not redistributed here).

Usage:
    pixi run python scripts/install_tracks.py [ZIP ...] [--search-dir DIR] [--ac-root DIR]
Without ZIP arguments, FSK-2026-*.zip files are searched under --search-dir (default: ~/Downloads).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACKS_DATA_DIR = REPO_ROOT / "tracks"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ac_paths import require_ac_root  # noqa: E402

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


def install_track(outer_path: Path, ac_root: Path) -> dict:
    track_id = outer_path.stem
    if not outer_path.exists():
        raise FileNotFoundError(f"Missing archive: {outer_path}")

    TRACKS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    inner_zip_name = f"{track_id}-track.zip"
    summary: dict = {"track_id": track_id, "extracted_files": 0, "cones": 0, "length_m": None}

    with zipfile.ZipFile(outer_path, "r") as outer:
        # Copy course JSON and preview PNG into the (git-ignored) repo tracks/ folder
        for suffix in (".json", ".png"):
            member = f"{track_id}{suffix}"
            if member in outer.namelist():
                data = outer.read(member)
                (TRACKS_DATA_DIR / member).write_bytes(data)
                if suffix == ".json":
                    parsed = json.loads(data.decode("utf-8"))
                    summary["cones"] = len(parsed.get("cones", []))
                    cl = parsed.get("centerline", {})
                    if isinstance(cl, dict):
                        summary["length_m"] = cl.get("length_m")
                    summary["projection"] = parsed.get("projection")

        # Extract inner AC track zip into the AC folder
        if inner_zip_name not in outer.namelist():
            raise RuntimeError(f"Expected nested archive {inner_zip_name} inside {outer_path}")
        inner_bytes = outer.read(inner_zip_name)
        with zipfile.ZipFile(io.BytesIO(inner_bytes), "r") as inner:
            for info in inner.infolist():
                if info.is_dir():
                    continue
                target = ac_root / info.filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(inner.read(info.filename))
                summary["extracted_files"] += 1

    track_dir = ac_root / "content" / "tracks" / track_id
    kn5_path = track_dir / f"{track_id}.kn5"
    if not kn5_path.exists():
        raise RuntimeError(f"Track installation incomplete, missing {kn5_path}")
    ensure_scripting_physics(track_dir / "data" / "surfaces.ini")
    summary["installed_path"] = str(track_dir)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Install FSK 2026 tracks into Assetto Corsa and tracks/.")
    parser.add_argument("archives", nargs="*", type=Path, help="FSK-2026-*.zip course exports")
    parser.add_argument("--search-dir", type=Path, default=Path.home() / "Downloads",
                        help="where to look for FSK-2026-*.zip when no archives are given (default: ~/Downloads)")
    parser.add_argument("--ac-root", help="Assetto Corsa folder (default: AC_ROOT env or Steam libraries)")
    args = parser.parse_args()

    archives = list(args.archives)
    if not archives:
        archives = [a for a in sorted(args.search_dir.rglob("FSK-2026-*.zip")) if not a.stem.endswith("-track")]
    if not archives:
        print(f"[ERR] No FSK-2026-*.zip found under {args.search_dir}. Pass the archive paths explicitly.",
              file=sys.stderr)
        return 1

    ac_root = require_ac_root(args.ac_root)
    for archive in archives:
        info = install_track(archive, ac_root)
        print(
            f"[OK] {info['track_id']}: {info['extracted_files']} files -> {info['installed_path']} "
            f"(cones={info['cones']}, length_m={info['length_m']})"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
