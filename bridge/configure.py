"""Generate or update bridge/config/bridge.local.json with preset, tracks path, and runtime defaults."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PRESETS_DIR = REPO_ROOT / "bridge" / "presets"
CONFIG_PATH = REPO_ROOT / "bridge" / "config" / "bridge.local.json"


def main() -> int:
    parser = argparse.ArgumentParser(description="Configure AC-Autonomy-Lab local bridge settings.")
    parser.add_argument(
        "--preset",
        default="fsk_e_m17c",
        choices=["fsk_e_m17c", "fsk_e_ucm2016", "fsk_c_mftc3", "default"],
        help="Default vehicle/sensor preset (relay auto-matches car_id when possible).",
    )
    parser.add_argument("--foxglove-port", type=int, default=8765)
    parser.add_argument("--foxglove-address", default="127.0.0.1")
    parser.add_argument("--gt-localization-tf", action="store_true", default=True)
    parser.add_argument("--no-gt-localization-tf", dest="gt_localization_tf", action="store_false")
    parser.add_argument("--force", action="store_true", help="Overwrite existing bridge.local.json")
    args = parser.parse_args()

    existing: dict = {}
    if CONFIG_PATH.exists() and not args.force:
        existing = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    defaults = {
        "preset": args.preset,
        "auto_match_car_preset": True,
        "presets_dir": str(PRESETS_DIR),
        "tracks_dir": str(REPO_ROOT / "tracks"),
        "recording_root": str(REPO_ROOT / "bridge" / "recordings"),
        "foxglove_address": args.foxglove_address,
        "foxglove_port": args.foxglove_port,
        "gt_localization_tf": args.gt_localization_tf,
        "publish_hz": 100.0,
        "max_command_age_ms": 50.0,
        "lease_timeout_ms": 200,
        "enable_gpu_cameras": True,
        "enable_sensor_noise": True,
    }
    merged = {**defaults, **existing}
    if args.force:
        merged = defaults
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(merged, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Wrote {CONFIG_PATH} (preset={merged['preset']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
