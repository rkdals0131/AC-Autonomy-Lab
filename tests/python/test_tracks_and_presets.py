"""Verify installed Assetto Corsa tracks, CSP Lua bridge app, and sensor rig preset JSONs."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
AC_ROOT = Path(r"D:\SteamLibrary\steamapps\common\assettocorsa")


class TestTracksAndPresets(unittest.TestCase):
    def test_fsk_tracks_installed_in_ac(self) -> None:
        for tid in ("FSK-2026-Endurance", "FSK-2026-Skidpad"):
            kn5 = AC_ROOT / "content" / "tracks" / tid / f"{tid}.kn5"
            self.assertTrue(kn5.exists(), f"Missing installed AC track: {kn5}")
            gt_json = REPO_ROOT / "tracks" / f"{tid}.json"
            self.assertTrue(gt_json.exists(), f"Missing repo track GT: {gt_json}")
            data = json.loads(gt_json.read_text(encoding="utf-8"))
            self.assertGreater(len(data.get("cones", [])), 50)
            self.assertIn("projection", data)

    def test_csp_lua_app_installed_and_synced(self) -> None:
        repo_app = REPO_ROOT / "ac_app" / "ac_autonomy_bridge"
        ac_app = AC_ROOT / "apps" / "lua" / "ac_autonomy_bridge"
        for fname in ("manifest.ini", "ipc_defs.lua", "ac_autonomy_bridge.lua"):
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
