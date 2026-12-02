"""Verify installed Assetto Corsa tracks, CSP Lua bridge app, and sensor rig preset JSONs.

Checks that need the game or the (not redistributed) FSK track data are skipped when those are absent.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from ac_paths import find_ac_root  # noqa: E402

AC_ROOT = find_ac_root()
TRACK_IDS = ("FSK-2026-Endurance", "FSK-2026-Skidpad")
HAVE_TRACK_DATA = all((REPO_ROOT / "tracks" / f"{tid}.json").exists() for tid in TRACK_IDS)


class TestTracksAndPresets(unittest.TestCase):
    @unittest.skipUnless(HAVE_TRACK_DATA, "tracks/FSK-2026-*.json not installed (see tracks/README.md)")
    def test_fsk_track_data(self) -> None:
        for tid in TRACK_IDS:
            data = json.loads((REPO_ROOT / "tracks" / f"{tid}.json").read_text(encoding="utf-8"))
            self.assertGreater(len(data.get("cones", [])), 50)
            self.assertIn("projection", data)

    @unittest.skipIf(AC_ROOT is None, "Assetto Corsa not found (set AC_ROOT)")
    def test_fsk_tracks_installed_in_ac(self) -> None:
        for tid in TRACK_IDS:
            kn5 = AC_ROOT / "content" / "tracks" / tid / f"{tid}.kn5"
            self.assertTrue(kn5.exists(), f"Missing installed AC track: {kn5}")

    @unittest.skipIf(AC_ROOT is None, "Assetto Corsa not found (set AC_ROOT)")
    def test_csp_lua_app_installed_and_synced(self) -> None:
        repo_app = REPO_ROOT / "ac_app" / "ac_autonomy_bridge"
        ac_app = AC_ROOT / "apps" / "lua" / "ac_autonomy_bridge"
        repo_files = sorted(f.name for f in repo_app.iterdir() if f.is_file())
        for required in ("manifest.ini", "ipc_defs.lua", "ac_autonomy_bridge.lua", "sim_commands.lua"):
            self.assertIn(required, repo_files)
        for fname in repo_files:
            self.assertTrue((ac_app / fname).exists(), f"Missing installed Lua file: {ac_app / fname}")
            self.assertEqual(
                (repo_app / fname).read_text(encoding="utf-8"),
                (ac_app / fname).read_text(encoding="utf-8"),
                f"Installed {fname} differs from repo copy",
            )

    def test_presets_schema(self) -> None:
        for name in ("fsk_e_m17c", "fsk_e_ucm2016", "fsk_c_mftc3", "default"):
            p = REPO_ROOT / "bridge" / "presets" / f"{name}.json"
            self.assertTrue(p.exists(), f"Missing preset {p}")
            obj = json.loads(p.read_text(encoding="utf-8"))
            for key in ("preset_id", "car_id", "vehicle", "sensors"):
                self.assertIn(key, obj)
            for skey in ("imu", "gnss", "cameras", "lidars", "cone_detector"):
                self.assertIn(skey, obj["sensors"])


if __name__ == "__main__":
    unittest.main()
