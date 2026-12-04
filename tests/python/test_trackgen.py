"""tools/trackgen: kn5 round trip, layout geometry against the FS dimensions, lab JSONs loadable by laplab.

  pixi run python -m pytest -q tests/python/test_trackgen.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools" / "trackgen"))
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import endurance as endu  # noqa: E402
import generate  # noqa: E402
import images as im  # noqa: E402
import labjson  # noqa: E402
import layouts as L  # noqa: E402
from kn5 import Kn5Writer, MeshData, Texture, dummy, ks_per_pixel, mesh_node  # noqa: E402
from kn5_read import Kn5FormatError, read_kn5, walk  # noqa: E402
from meshes import MeshBuilder, cone, enu_to_ac, grid, heading_matrix  # noqa: E402

SEED = 4   # quick to generate; the default seed is exercised by generate.py itself


def _events(seed: int = SEED) -> dict:
    return generate.build_events(seed, endu.EnduranceConfig(), None)


class Kn5RoundTrip(unittest.TestCase):
    def scene(self):
        tex = [Texture("a.dds", im.dds_bytes(im.solid_texture((0.2, 0.4, 0.6), 8))),
               Texture("b.dds", im.dds_bytes(im.cone_texture((1, 0.5, 0), (1, 1, 1), [(0.4, 0.6)])))]
        mats = [ks_per_pixel("m_a", "a.dds", 0.4, 0.3, 0.2, 12.0), ks_per_pixel("m_b", "b.dds")]
        mats[1].blend_mode, mats[1].alpha_tested, mats[1].depth_mode = 1, True, 1
        b = MeshBuilder()
        grid(b, -10, 10, -5, 5, 5.0, uv_m=4.0)
        cone(b, 3.0, 1.0, "large")
        meshes = b.build(1, cast_shadows=False, renderable=True)
        m = heading_matrix(12.0, -3.0, 0.5, math.radians(30))
        root = dummy("root", children=[
            mesh_node("1ACLPAD", meshes[0]),
            dummy("AC_START_0", m),
            dummy("group", heading_matrix(1, 2, 3, math.pi / 2), [dummy("AC_PIT_0", heading_matrix(0, 0, 0.5, 0.0))]),
        ])
        return tex, mats, root, meshes[0]

    def test_round_trip(self):
        for version in (5, 6):
            tex, mats, root, mesh = self.scene()
            data = Kn5Writer(version).to_bytes(tex, mats, root)
            k = read_kn5(data)
            self.assertEqual(k["version"], version)
            self.assertEqual([t["name"] for t in k["textures"]], ["a.dds", "b.dds"])
            self.assertEqual(k["textures"][1]["data"], tex[1].data)
            self.assertEqual([m["name"] for m in k["materials"]], ["m_a", "m_b"])
            ma, mb = k["materials"]
            self.assertEqual(ma["shader"], "ksPerPixel")
            self.assertAlmostEqual(ma["properties"]["ksSpecularEXP"]["A"], 12.0)
            self.assertEqual(ma["textures"], [{"slot_name": "txDiffuse", "slot": 0, "texture": "a.dds"}])
            self.assertEqual((mb["blend"], mb["alpha_tested"], mb["depth_mode"]), (1, True, 1))
            names = [n["name"] for n, _ in walk(k["root"])]
            self.assertEqual(names, ["root", "1ACLPAD", "AC_START_0", "group", "AC_PIT_0"])
            road = k["root"]["children"][0]
            self.assertEqual(road["class"], 2)
            self.assertTrue(np.array_equal(road["position"], mesh.vertices[:, 0:3].astype(float)))
            self.assertTrue(np.array_equal(road["uv"], mesh.vertices[:, 6:8].astype(float)))
            self.assertTrue(np.array_equal(road["indices"], mesh.indices.astype(np.int64)))
            self.assertEqual((road["material"], road["cast_shadows"], road["visible"], road["renderable"]),
                             (1, False, True, True))
            r = np.linalg.norm(road["position"] - road["sphere_centre"], axis=1).max()
            self.assertLessEqual(r, road["sphere_radius"] + 1e-5)
            start = k["root"]["children"][1]
            self.assertTrue(np.allclose(start["matrix"], heading_matrix(12.0, -3.0, 0.5, math.radians(30)), atol=1e-6))
            # nested dummies compose in the row-vector convention
            pit_world = [w for n, w in walk(k["root"]) if n["name"] == "AC_PIT_0"][0]
            self.assertTrue(np.allclose(pit_world[3, :3], enu_to_ac(np.array([1.0, 2.0, 3.5])), atol=1e-6))

    def test_reader_rejects_damage(self):
        tex, mats, root, _ = self.scene()
        data = Kn5Writer().to_bytes(tex, mats, root)
        with self.assertRaises(Kn5FormatError):
            read_kn5(data[:-3])
        with self.assertRaises(Kn5FormatError):
            read_kn5(data + b"\0")
        with self.assertRaises(Kn5FormatError):
            read_kn5(b"sc6970" + data[6:])

    def test_writer_rejects_bad_meshes(self):
        tex, mats, _, mesh = self.scene()
        bad = MeshData(mesh.vertices, np.array([0, 1, len(mesh.vertices)], np.uint16), 0)
        with self.assertRaises(ValueError):
            Kn5Writer().to_bytes(tex, mats, dummy("r", children=[mesh_node("x", bad)]))
        with self.assertRaises(ValueError):
            Kn5Writer().to_bytes(tex, mats, dummy("r", children=[mesh_node("x", MeshData(mesh.vertices, mesh.indices, 5))]))

    def test_frames_and_winding(self):
        north = heading_matrix(5, 6, 0.5, math.pi / 2)
        self.assertTrue(np.allclose(north[:3, :3], np.diag([-1.0, 1.0, -1.0])))
        self.assertTrue(np.allclose(north[:3, :3], north[:3, :3].T))      # transpose-proof spawn rotation
        h = math.radians(30)
        m = heading_matrix(0, 0, 0, h)
        self.assertTrue(np.allclose(m[2, :3], enu_to_ac(np.array([math.cos(h), math.sin(h), 0.0]))))
        self.assertTrue(np.allclose(np.cross(m[0, :3], m[1, :3]), m[2, :3]))    # X x Y = Z (left, up, forward)
        self.assertAlmostEqual(np.linalg.det(np.array([enu_to_ac(e) for e in np.eye(3)])), 1.0)
        b = MeshBuilder()
        cone(b, 1.0, 2.0)
        grid(b, 0, 10, 0, 10, 5.0, uv_m=4.0)
        for flip, sign in ((False, 1.0), (True, -1.0)):
            md = b.build(0, flip_winding=flip)[0]
            p, n, t = md.vertices[:, 0:3], md.vertices[:, 3:6], md.indices.reshape(-1, 3).astype(int)
            geo = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
            dots = (geo * (n[t[:, 0]] + n[t[:, 1]] + n[t[:, 2]])).sum(axis=1)
            self.assertTrue(np.all(sign * dots > 0))
        md = b.build(0)[0]
        self.assertTrue(np.allclose(md.vertices[-1, 3:6], [0, 1, 0]))      # ground normal is AC +Y

    def test_images(self):
        png = im.png_bytes(np.ones((3, 5, 4)) * 0.5)
        self.assertEqual(im.png_size(png), (5, 3))
        info = im.dds_info(im.dds_bytes(im.noise_texture(64, (0.3, 0.3, 0.3), 0.1, seed=1)))
        self.assertEqual((info["width"], info["height"], info["mips"], info["bits"]), (64, 64, 7, 32))
        self.assertTrue(info["size_ok"])


class LayoutGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = _events()

    def pts(self, ev, colour=None, side=None):
        return np.array([[c.x, c.y] for c in ev.cones if (colour is None or c.colour == colour)
                         and (side is None or c.side == side)]).reshape(-1, 2)

    def test_skidpad_dimensions(self):
        ev = self.ev["skidpad"]
        cR, cL = ev.data["c_right"], ev.data["c_left"]
        self.assertAlmostEqual(np.linalg.norm(cR - cL), 18.25, places=9)
        ring = np.array([[c.x, c.y] for c in ev.cones if c.colour != "orange"])
        dR, dL = np.hypot(*(ring - cR).T), np.hypot(*(ring - cL).T)
        for d in (dR, dL):
            self.assertEqual(int(np.isclose(d, 15.25 / 2).sum()), 16)      # inner circle cones
            self.assertEqual(int(np.isclose(d, 21.25 / 2).sum()), 13 + 1)  # outer + the other circle's timing cone
        self.assertAlmostEqual(21.25 / 2 - 15.25 / 2, 3.0)
        lanes = self.pts(ev, "orange")
        self.assertTrue(np.allclose(np.abs(lanes[:, 0] - ev.data["markers"]["M2"][0]), 1.5))   # 3 m entry/exit lanes
        m = ev.data["markers"]
        self.assertAlmostEqual(float(np.linalg.norm(m["M3"] - cR)), 9.125)
        self.assertAlmostEqual(float(m["M2"][1] - m["M1"][1]), 15.0)
        # lane between the circles: no cone of either ring inside a 3 m lane
        for c, d in ((cR, dR), (cL, dL)):
            self.assertFalse(np.any((d > 15.25 / 2 + 1e-6) & (d < 21.25 / 2 - 1e-6)))

    def test_accel_dimensions(self):
        ev = self.ev["accel"]
        a = ev.data
        self.assertAlmostEqual(float(np.linalg.norm(a["finish_line"] - a["start_line"])), 75.0)
        blue, yellow = self.pts(ev, "blue"), self.pts(ev, "yellow")
        self.assertTrue(np.allclose(yellow[:, 0] - blue[:, 0], 3.0))
        self.assertTrue(np.allclose(np.diff(np.sort(blue[:, 1])), 5.0))
        big = self.pts(ev, "orange_large")
        self.assertEqual(sorted(set(np.round(big[:, 1] - a["start_line"][1], 6))), [0.0, 75.0])
        self.assertGreaterEqual(a["run_off_m"], 100.0)
        end = a["finish_line"] + a["run_off_m"] * a["direction"]
        self.assertTrue(L.inside_pad(*end, margin=10.0))
        front = ev.start[1] + (2.1 - L.CG_AHEAD_OF_REAR_AXLE_M)
        self.assertTrue(-1.5 < front - a["start_line"][1] < -0.3)        # staged behind the line

    def test_endurance_rules(self):
        ev = self.ev["endurance"]
        lay = ev.data["layout"]
        cfg = lay.cfg
        cl = ev.data["centerline"]
        self.assertTrue(200.0 <= cl["length"] <= 500.0)
        self.assertLessEqual(max(endu.straight_runs(lay.segs)), 80.0)
        arcs = [s for s in lay.segs if s.kind == "arc"]
        self.assertTrue(all(9.0 - 1e-9 <= s.radius <= 25.0 + 1e-9 for s in arcs))       # <= 50 m diameter
        hairpins = [s for s in arcs if s.feature == "hairpin"]
        self.assertTrue(hairpins and all(2 * (s.radius + 0.5 * s.width) >= 9.0 for s in hairpins))
        self.assertGreaterEqual(float(cl["width"].min()), 3.0)
        slalom = [s for s in lay.segs if s.slalom_s]
        self.assertEqual(len(slalom), 1)
        gaps = np.diff(slalom[0].slalom_s)
        self.assertTrue(np.all((gaps >= 7.5) & (gaps <= 12.0)))
        sc = self.pts(ev, side="center")
        d = sc[-1] - sc[0]
        off = np.abs((sc - sc[0]) @ np.array([-d[1], d[0]]) / np.linalg.norm(d))
        self.assertLess(off.max(), 1e-6)                                    # slalom cones in a straight line
        self.assertEqual({s.feature for s in lay.segs} >= {"hairpin", "chicane", "decreasing", "slalom", "turn"}, True)
        ok, why = endu.check(lay.segs, cfg)
        self.assertTrue(ok, why)
        # cones: left blue / right yellow, every boundary cone on its cone line
        nl = np.stack([-np.sin(cl["heading"]), np.cos(cl["heading"])], axis=1)
        for side, sgn in (("left", 1.0), ("right", -1.0)):
            line = cl["xy"] + sgn * nl * (0.5 * cl["width"])[:, None]
            p = self.pts(ev, side=side)
            dmin = np.hypot(p[:, None, 0] - line[None, :, 0], p[:, None, 1] - line[None, :, 1]).min(axis=1)
            self.assertLess(dmin.max(), 0.6)
            spacing = np.sort(np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]), axis=1)[:, 1]
            self.assertLessEqual(spacing.max(), 5.01)

    def test_endurance_is_deterministic(self):
        a = endu.generate(SEED)
        b = endu.generate(SEED)
        self.assertEqual([(s.kind, round(s.length, 9)) for s in a.segs], [(s.kind, round(s.length, 9)) for s in b.segs])
        c = endu.generate(SEED + 1)
        self.assertNotEqual([round(s.length, 6) for s in a.segs], [round(s.length, 6) for s in c.segs])

    def test_all_layout_separation(self):
        evs = [self.ev["accel"], self.ev["skidpad"], self.ev["endurance"]]
        self.assertEqual(L.overlap_report(evs, min_gap_m=15.0), [])
        cones = np.array([[c.x, c.y] for ev in evs for c in ev.cones])
        self.assertTrue(all(L.inside_pad(x, y, margin=5.0) for x, y in cones))
        oa = L.OPEN_AREA
        self.assertGreaterEqual(oa["x_max"] - oa["x_min"], 250.0)
        self.assertGreaterEqual(oa["y_max"] - oa["y_min"], 300.0)
        inside = (cones[:, 0] > oa["x_min"] - 15) & (cones[:, 1] >= oa["y_min"])
        self.assertFalse(inside.any())                    # open area (plus 15 m) free of cones
        self.assertGreaterEqual(L.PAD["x_max"] - L.PAD["x_min"], 300.0)
        self.assertGreaterEqual(L.PAD["y_max"] - L.PAD["y_min"], 250.0)
        for layout in L.LAYOUTS:
            sp = generate.spawns(layout, self.ev)
            for x, y, h in sp["pits"] + sp["starts"] + [sp["hotlap"]]:
                self.assertTrue(L.inside_pad(x, y, margin=5.0))
                self.assertAlmostEqual(h, math.pi / 2)

    def test_timing_gate_off_the_driven_area(self):
        """'all'/'open': AC_TIME_0 on the grass where nothing drives (AC can crash when a car first crosses the
        timing line hours into a session); single-event layouts keep their own start lines."""
        P, oa, a = L.PAD, L.OPEN_AREA, L.APRON_M
        driven = []                                    # every course line, spawn and the open area samples
        for name in ("accel", "skidpad", "endurance"):
            d = self.ev[name].data
            driven.append(d["centerline"]["xy"] if "centerline" in d else d["centerline_xy"])
        gx, gy = np.meshgrid(np.arange(oa["x_min"], oa["x_max"] + 0.1, 2.0), np.arange(oa["y_min"], oa["y_max"] + 0.1, 2.0))
        driven.append(np.c_[gx.ravel(), gy.ravel()])
        for layout in ("all", "open"):
            sp = generate.spawns(layout, self.ev)
            driven.append(np.array([[x, y] for x, y, _ in sp["pits"] + sp["starts"]]))
            gl, gr = sp["gate"]
            seg = gl + np.linspace(0.0, 1.0, 21)[:, None] * (gr - gl)
            for x, y in seg:
                self.assertFalse(L.inside_pad(x, y, margin=-8.0), (layout, x, y))     # >= 8 m off the pad
                self.assertTrue(P["x_min"] - a < x < P["x_max"] + a and P["y_min"] - a < y < P["y_max"] + a)
                self.assertTrue(P["x_min"] - 20 < x < P["x_max"] + 20 and P["y_min"] - 20 < y < P["y_max"] + 20)  # minimap
            pts = np.vstack(driven)
            d = np.min(np.hypot(pts[:, None, 0] - seg[None, :, 0], pts[:, None, 1] - seg[None, :, 1]))
            self.assertGreater(d, 10.0, layout)
            self.assertGreater(float(np.linalg.norm(gr - gl)), 3.0)
            self.assertLess(gl[0], gr[0])               # left end west of the right end for a car heading north
        for layout in ("accel", "skidpad", "endurance"):
            gl, gr = generate.spawns(layout, self.ev)["gate"]
            self.assertTrue(np.allclose(gl, self.ev[layout].gate[0]) and np.allclose(gr, self.ev[layout].gate[1]))


class LabJson(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = _events()
        cls.j = {layout: json.loads(json.dumps(labjson.build(layout, cls.ev, SEED))) for layout in L.LAYOUTS}

    def test_ids_and_relay_fields(self):
        from courses import make_course  # noqa: F401  (id -> event mapping documented in make_course)
        self.assertEqual(labjson.track_id("skidpad"), "acl_proving_ground-skidpad")
        for layout, j in self.j.items():
            tid = labjson.track_id(layout).lower()
            auto = "accel" if "accel" in tid else "skidpad" if "skidpad" in tid else "circuit"
            self.assertEqual(auto, {"accel": "accel", "skidpad": "skidpad"}.get(layout, "circuit"))
            P = j["projection"]
            ids = [c["id"] for c in j["cones"]]
            self.assertEqual(len(ids), len(set(ids)))
            for c in j["cones"]:
                self.assertIn(c["side"], {"left", "right", "center", "blue", "yellow", "orange", "orange_large"})
                self.assertAlmostEqual((c["lng"] - P["lng0"]) * P["mlng"], c["x"], places=3)
                self.assertAlmostEqual((c["lat"] - P["lat0"]) * P["mlat"], c["y"], places=3)
        self.assertEqual(self.j["open"]["cones"], [])
        n_all = len(self.j["all"]["cones"])
        self.assertEqual(n_all, sum(len(self.j[k]["cones"]) for k in ("accel", "skidpad", "endurance")))

    def test_skidpad_geometry_from_json(self):
        from driver import VehicleInfo
        from skidpad import SkidpadCourse, SkidpadGeometry
        ev = self.ev["skidpad"]
        for layout in ("skidpad", "all"):
            g = SkidpadGeometry.from_json(self.j[layout], labjson.track_id(layout))
            self.assertLess(np.linalg.norm(g.c_right - ev.data["c_right"]), 0.01)
            self.assertLess(np.linalg.norm(g.c_left - ev.data["c_left"]), 0.01)
            self.assertAlmostEqual(g.r_inner, 7.625, delta=0.01)
            self.assertAlmostEqual(g.r_outer, 10.625, delta=0.01)
            self.assertTrue(np.allclose(g.forward, [0.0, 1.0]))
            course = SkidpadCourse(g, VehicleInfo())
            self.assertEqual(course.warnings, [])
            self.assertGreater(course.length, 250.0)

    def test_circuit_from_json(self):
        from courses import CircuitCourse
        from driver import VehicleInfo
        from track import Track
        n_slalom = sum(1 for c in self.ev["endurance"].cones if c.side == "center")
        for layout in ("endurance", "all"):
            t = Track.from_json_dict(self.j[layout], labjson.track_id(layout))
            self.assertAlmostEqual(t.length, self.ev["endurance"].data["centerline"]["length"], delta=1.0)
            self.assertGreater(t.signed_area(), 0)        # counter-clockwise, meta.run says so too
            self.assertEqual(self.j[layout]["meta"]["run"], "counterclockwise")
            self.assertLess(np.hypot(*t.xy[0] - self.ev["endurance"].data["start_line"]), 0.01)
            course = CircuitCourse(t, VehicleInfo())
            self.assertEqual(course.warnings, [])
            self.assertEqual(sum(len(o.cones) for o in course.lines.obstacles), n_slalom)

    def test_accel_hook_episode(self):
        from driver import default_params
        from envs import KinematicConfig, KinematicEnv
        from episode import EpisodeConfig, run_episode
        env = KinematicEnv(cfg=KinematicConfig(a_drive_max=12.0, traction_mps2=8.0))
        for layout in ("accel", "all"):
            course = labjson.accel_course_from_json(self.j[layout], env.vehicle, labjson.track_id(layout))
            self.assertAlmostEqual(course.length_m, 75.0, places=6)
            self.assertAlmostEqual(course.half_width_m, 1.5)
            params = default_params()
            path = course.path(params)
            res = run_episode(env, course.make_driver(path, env.vehicle, params), course.make_timer(path),
                              course.start_pose(path), EpisodeConfig(traj_hz=0))
            self.assertEqual(res["status"], "ok", res)
            self.assertEqual(res["cones_hit"], [])


class TrackFolder(unittest.TestCase):
    @pytest.mark.slow
    def test_build_and_validate(self):
        import validate
        with tempfile.TemporaryDirectory() as tmp:
            res = generate.build_track(Path(tmp), SEED, endu.EnduranceConfig(), 1.05, 0.70, flip=False)
            rep = validate.validate(res["root"], res["lab_dir"])
            self.assertEqual(rep.errors, [])
            self.assertEqual(rep.warnings, [])
            surfaces = (res["root"] / "skidpad" / "data" / "surfaces.ini").read_text(encoding="utf-8")
            self.assertIn("KEY=ACLPAD\nFRICTION=1.05\n", surfaces)
            self.assertIn("[_SCRIPTING_PHYSICS]", surfaces)
            total = sum(p.stat().st_size for p in res["root"].rglob("*") if p.is_file())
            self.assertLess(total, 8e6)
            for p in res["root"].rglob("*.json"):
                self.assertNotRegex(p.read_text(encoding="utf-8"), r"(?i)fsk|formula student")
            ac = Path(tmp) / "ac"
            dst = generate.install(res["root"], ac, replace=False)
            (dst / "stale.txt").write_text("x", encoding="utf-8")
            self.assertEqual(generate.install(res["root"], ac, replace=True), dst)
            self.assertTrue((dst / generate.MANIFEST).is_file())
            self.assertFalse((dst / "stale.txt").exists())
            self.assertEqual(sorted(p.name for p in dst.parent.iterdir()), [dst.name])


if __name__ == "__main__":
    unittest.main()
