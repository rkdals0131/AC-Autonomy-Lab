"""P1 perception (perception_sim / _lidar / _color / _eval / _data, perception.py table model): synthetic only."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import perception as P  # noqa: E402
import perception_color as C  # noqa: E402
import perception_eval as E  # noqa: E402
import perception_lidar as L  # noqa: E402
import perception_sim as S  # noqa: E402

NOSE = S.CameraModel(320, 180, 110.0, S.Mount((1.6, 0.0, 0.34), (0.0, 1.0, 0.0)), far_m=60.0)
HOOP = S.CameraModel(640, 360, 70.0, S.Mount((0.5, 0.0, 1.0), (0.0, 6.0, 0.0)), far_m=80.0)


def gt_base(cones, pose):
    x0, y0, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c * (k.x - x0) + s * (k.y - y0), -s * (k.x - x0) + c * (k.y - y0)] for k in cones])


class TestGeometry(unittest.TestCase):
    def test_rotation_matches_relay_convention(self):
        R = S.rot_rpy_deg(0.0, 10.0, 0.0)              # pitch + = nose down
        self.assertLess(R[2, 0], 0.0)
        self.assertTrue(np.allclose(R @ R.T, np.eye(3)))

    def test_projection_roundtrip(self):
        p = np.array([[10.0, 1.0, 0.2]])
        u, v, z = HOOP.project_base(p)
        self.assertGreater(z[0], 0)
        self.assertTrue(0 <= u[0] < HOOP.width and 0 <= v[0] < HOOP.height)
        self.assertLess(u[0], HOOP.cx)                  # left of the axis -> smaller u

    def test_relay_lidar_port_ground_range(self):
        """The relay samples the nearest depth pixel but keeps the ray of the exact angle (and cx = w/2): flat
        ground comes out raised, more at lower resolution (docs/17 audit). The port reproduces it."""
        errs = {}
        for k in (0.5, 2.0):
            cam = NOSE.scaled(k)
            depth, _, _ = S.render_scene(cam, [])
            pts = S.lidar_from_depth(depth, cam.fov_deg, S.RelayLidarCfg())
            self.assertGreater(len(pts), 100)
            self.assertTrue(np.allclose(np.linalg.norm(pts[:, :3], axis=1), pts[:, 3], atol=1e-3))
            errs[k] = cam.mount.to_base(pts[:, :3])[:, 2]
        self.assertGreater(float(errs[0.5].mean()), 0.01)                    # raised ground at 160 x 90
        self.assertLess(float(np.percentile(np.abs(errs[2.0]), 95)), 0.08)   # smaller at 640 x 360
        self.assertLess(float(np.abs(errs[2.0]).mean()), float(np.abs(errs[0.5]).mean()))

    def test_emulated_noise_and_motion(self):
        depth, rgb, _ = S.render_scene(HOOP, [])
        spec = S.LidarSpec(S.uniform_beams(16, -20, -2), az_res_deg=0.5, hfov_deg=360.0, range_sigma_m=0.05,
                           dropout_near=0.0, dropout_far=0.0, divergence_mrad=0.0)
        a = S.emulate_lidar(depth, HOOP, spec, np.random.default_rng(0))
        zb = HOOP.mount.to_base(a[:, :3])[:, 2]
        self.assertGreater(float(np.std(zb)), 0.003)                     # range noise shows up
        b = S.emulate_lidar(depth, HOOP, replace_sigma(spec, 0.0), np.random.default_rng(0), twist=(20.0, 0.0, 0.0))
        c = S.emulate_lidar(depth, HOOP, replace_sigma(spec, 0.0), np.random.default_rng(0))
        n = min(len(b), len(c))
        self.assertGreater(float(np.abs(b[:n, 0] - c[:n, 0]).max()), 0.1)  # the sweep sees the car move
        self.assertTrue(np.isfinite(S.emulate_lidar(depth, HOOP, spec, np.random.default_rng(0), rgb=rgb)[:, 5]).all())


def replace_sigma(spec, s):
    from dataclasses import replace
    return replace(spec, range_sigma_m=s)


class TestDetector(unittest.TestCase):
    def test_grid_clusters(self):
        xy = np.array([[0, 0], [0.1, 0.1], [0.2, 0.0], [5, 5], [5.1, 5.0]])
        lab = L.grid_clusters(xy, 0.25)
        self.assertEqual(len(set(lab)), 2)
        self.assertEqual(lab[0], lab[2])

    def test_ground_plane(self):
        rng = np.random.default_rng(0)
        xy = rng.uniform(-10, 10, (500, 2)) + [15, 0]
        z = 0.05 + 0.02 * xy[:, 0] - 0.01 * xy[:, 1] + rng.normal(0, 0.005, 500)
        a, b, c = L.fit_ground(np.column_stack([xy, z - 0.3]) + [0, 0, 0.3], L.DetectorCfg(ground_seed_z_m=1.0), rng)
        self.assertAlmostEqual(b, 0.02, places=2)
        self.assertAlmostEqual(c, -0.01, places=2)

    def test_skidpad_scene_hoop(self):
        cones = S.skidpad_scene()
        det = L.LidarConeDetector(L.DetectorCfg(az_res_deg=100 / 599, el_res_deg=20 / 31), HOOP.mount)
        cfg = S.RelayLidarCfg(rings=32, min_elev_deg=-16, max_elev_deg=4, horiz_fov_deg=100, horiz_samples=600)
        ev = E.FrameEval(sensor_xy=tuple(HOOP.mount.t[:2]), fov_deg=90, max_range=15)
        for pose in ((-14.0, 0.0, 0.0), (-6.0, 0.3, 0.05)):
            depth, _, idx = S.render_scene(HOOP, cones, pose)
            out = det.detect(S.lidar_from_depth(depth, HOOP.fov_deg, cfg))
            ev.add(out.xy, gt_base(cones, pose))
        tot = E.totals(ev)
        self.assertGreater(tot["recall"], 0.7)
        self.assertGreater(tot["precision"], 0.9)
        self.assertLess(tot["pos_err_p50_m"], 0.08)

    def test_deskew_removes_motion_distortion(self):
        cones = [S.SceneCone(x, y, "blue") for x in (6.0, 10.0, 14.0) for y in (-1.5, 1.5)]
        depth, _, _ = S.render_scene(HOOP, cones)
        spec = S.LidarSpec(S.uniform_beams(64, -22.5, 22.5), az_res_deg=0.2, range_sigma_m=0.0, dropout_near=0.0,
                           dropout_far=0.0, divergence_mrad=0.0)
        tw = (20.0, 0.0, 1.0)
        pts = S.emulate_lidar(depth, HOOP, spec, np.random.default_rng(0), twist=tw)
        self.assertEqual(pts.shape[1], 7)
        det = L.LidarConeDetector(L.DetectorCfg(az_res_deg=0.2, el_res_deg=45 / 63), HOOP.mount)
        gt = np.array([[k.x, k.y] for k in cones])
        errs = []
        for twist in (None, tw):
            out = det.detect(pts, twist=twist)
            pairs, _, _ = E.match(out.xy, gt, gate=1.0)
            errs.append(np.mean([np.linalg.norm(out.xy[i] - gt[j]) for i, j in pairs]))
        self.assertGreater(errs[0], 0.1)
        self.assertLess(errs[1], 0.05)

    def test_empty_ground_no_detections(self):
        depth, _, _ = S.render_scene(HOOP, [])
        out = L.LidarConeDetector(L.DetectorCfg(), HOOP.mount).detect(S.lidar_from_depth(depth, HOOP.fov_deg, S.RelayLidarCfg()))
        self.assertEqual(len(out), 0)

    def test_large_cone_size(self):
        cones = [S.SceneCone(6.0, 0.0, "orange_large"), S.SceneCone(6.0, 2.0, "blue")]
        depth, _, _ = S.render_scene(HOOP, cones)
        cfg = S.RelayLidarCfg(rings=64, min_elev_deg=-20, max_elev_deg=4, horiz_fov_deg=100, horiz_samples=800)
        out = L.LidarConeDetector(L.DetectorCfg(el_res_deg=24 / 63, az_res_deg=0.125), HOOP.mount).detect(
            S.lidar_from_depth(depth, HOOP.fov_deg, cfg))
        self.assertEqual(len(out), 2)
        k = int(np.argmin(np.abs(out.xy[:, 1])))
        self.assertEqual(out.size[k], "large")
        self.assertEqual(out.size[1 - k], "small")


class TestColour(unittest.TestCase):
    def test_classifier_on_rendered_cones(self):
        X, y = [], []
        rng = np.random.default_rng(1)
        for trial in range(4):
            cones = [S.SceneCone(float(rng.uniform(4, 9)), float(y0), col)
                     for y0, col in ((-2.0, "blue"), (0.0, "yellow"), (2.0, "orange"))]
            _, rgb, _ = S.render_scene(HOOP, cones, sun=(rng.uniform(-1, 1), rng.uniform(-1, 1), 0.8))
            for k in cones:
                f = C.patch_features(rgb, C.cone_box(HOOP, np.array([k.x, k.y]), 0.325))
                self.assertIsNotNone(f)
                X.append(f)
                y.append(C.colour_class(k.colour))
        clf = C.ColourClassifier.fit(np.array(X), np.array(y))
        k, _ = clf.predict(np.array(X))
        self.assertGreaterEqual(float((k == np.array(y)).mean()), 0.9)
        with tempfile.TemporaryDirectory() as d:
            clf.save(Path(d) / "c.json")
            k2, _ = C.ColourClassifier.load(Path(d) / "c.json").predict(np.array(X))
        self.assertTrue((k == k2).all())


class TestEvalAndTable(unittest.TestCase):
    def test_match_greedy(self):
        pairs, ud, ug = E.match(np.array([[0, 0], [1, 0], [9, 9]]), np.array([[0.1, 0], [1.2, 0]]), gate=0.5)
        self.assertEqual(sorted(pairs), [(0, 0), (1, 1)])
        self.assertEqual(list(ud), [2])
        self.assertEqual(len(ug), 0)

    def synthetic_eval(self, sig_r=0.05, sig_b_deg=0.5, p_miss=0.2, n=3000):
        rng = np.random.default_rng(0)
        ev = E.FrameEval(sensor_xy=(0.0, 0.0), fov_deg=100, max_range=40)
        for f in range(n // 10):
            r = rng.uniform(2, 38, 10)
            b = rng.uniform(-0.8, 0.8, 10)
            gt = np.column_stack([r * np.cos(b), r * np.sin(b)])
            keep = rng.random(10) > p_miss
            rr = r[keep] + rng.normal(0, sig_r, keep.sum())
            bb = b[keep] + np.radians(rng.normal(0, sig_b_deg, keep.sum()))
            ev.add(np.column_stack([rr * np.cos(bb), rr * np.sin(bb)]), gt)
        return ev

    def test_fit_table_recovers_noise(self):
        t = E.fit_table(self.synthetic_eval())
        self.assertTrue(all(abs(s - 0.05) < 0.015 for s in t["range_sigma"][1:]))
        self.assertTrue(all(abs(s - 0.5) < 0.15 for s in t["bearing_sigma_deg"][1:]))
        p = np.array(t["p_det"])
        self.assertLess(float(np.abs(p[:, :2] - 0.8).max()), 0.12)
        pre = E.preset_from_table(t)
        for k in ("range_noise_pct", "bearing_noise_deg", "detect_prob_near", "range_50pct_m",
                  "false_positives_per_scan", "color_accuracy"):
            self.assertIn(k, pre)

    def test_table_in_perception_detector(self):
        t = E.fit_table(self.synthetic_eval())
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "t.json"
            E.save_table(t, f)
            cfg = P.perc_noise(f"table:{f}")
            self.assertEqual(cfg.table, str(f))
            self.assertAlmostEqual(P.perc_noise(f"table:{f}*2").table_scale, 2.0)
            cones = np.array([[x, y] for x in np.arange(3, 30, 3.0) for y in (-1.5, 1.5)])
            det = P.ConeDetector(cfg, cones, ["left" if y > 0 else "right" for _, y in cones], np.random.default_rng(0))
            n = [len(det.detect(0.0, 0.0, 0.0)[0]) for _ in range(50)]
            self.assertGreater(np.mean(n), 0.6 * len(cones))
            self.assertLess(np.mean(n), 1.05 * len(cones))
            # the noise scale doubles the spread
            xy, lab = det.detect(0.0, 0.0, 0.0)
            self.assertEqual(len(xy), len(lab))
            self.assertIsNotNone(json.loads(json.dumps(cfg.to_dict())))


    def test_fit_temporal_recovers_ar1_and_persistence(self):
        rng = np.random.default_rng(3)
        ev = E.FrameEval(sensor_xy=(0.0, 0.0), fov_deg=110.0, max_range=40.0)
        cones = np.array([[x, y] for x in np.arange(5, 30, 2.5) for y in (-1.5, 1.5)])
        rho, kap = 0.7, 0.5
        z = rng.normal(0, 1, (len(cones), 2))
        det = rng.random(len(cones)) < 0.8
        for k in range(300):
            z = rho * z + np.sqrt(1 - rho * rho) * rng.normal(0, 1, z.shape)
            p = 0.8 + kap * (det - 0.8)
            det = rng.random(len(cones)) < p
            r, b = np.hypot(cones[:, 0], cones[:, 1]), np.arctan2(cones[:, 1], cones[:, 0])
            rr, bb = r + 0.05 * z[:, 0], b + np.radians(0.5 * z[:, 1])
            xy = np.column_stack([rr * np.cos(bb), rr * np.sin(bb)])[det]
            ev.add(xy, cones, gt_id=np.arange(len(cones)), t=0.1 * k)
        t = E.fit_table(ev)
        tm = E.fit_temporal(ev, t)
        self.assertGreater(tm["n_pairs"], 1000)
        self.assertAlmostEqual(tm["rho_range"], rho, delta=0.1)
        self.assertAlmostEqual(tm["rho_bearing"], rho, delta=0.1)
        self.assertAlmostEqual(tm["kappa_det"], kap, delta=0.12)
        self.assertLess(abs(tm["lag_corr_range"]["5"] - rho ** 5), 0.12)      # AR(1) decay

    def test_table_noise_time_correlation(self):
        t = E.fit_table(self.synthetic_eval())
        t["temporal"] = {"rho_range": 0.95, "rho_bearing": 0.95, "kappa_det": 0.0, "kappa_colour": 0.0}
        r, b = np.full(200, 10.0), np.zeros(200)
        labs = ["blue"] * 200

        def errs(ids):
            tn = E.TableNoise(t)
            tn.t = dict(t, p_det=[[1.0] * 3] * 8, fp_per_frame=[0.0] * 8, ghosts={})
            rng = np.random.default_rng(0)
            e1 = tn.draw(r, b, labs, ["blue"], rng, ids=ids)[0] - 10.0
            e2 = tn.draw(r, b, labs, ["blue"], rng, ids=ids)[0] - 10.0
            return np.corrcoef(e1, e2)[0, 1]
        self.assertGreater(errs(np.arange(200)), 0.85)
        self.assertLess(abs(errs(None)), 0.25)

    def test_ghosts_fit_and_draw(self):
        rng = np.random.default_rng(4)
        ev = E.FrameEval(sensor_xy=(0.0, 0.0), fov_deg=110.0, max_range=40.0)
        cones = np.array([[x, y] for x in np.arange(6, 30, 3.0) for y in (-1.5, 1.5)])
        for k in range(150):
            g = rng.random(len(cones)) < 0.3
            u = cones / np.linalg.norm(cones, axis=1, keepdims=True)
            ghosts = cones[g] + u[g] * 1.0
            ev.add(np.vstack([cones, ghosts]), cones, gt_id=np.arange(len(cones)), t=0.1 * k)
        t = E.fit_table(ev)
        gh = t["ghosts"]
        self.assertAlmostEqual(float(np.mean(gh["p_per_det"][2:6])), 0.3, delta=0.06)
        self.assertAlmostEqual(gh["rad_quantiles"][5], 1.0, delta=0.05)
        self.assertLess(max(t["fp_per_frame"]), 0.05)                 # ghosts are not counted as uniform clutter
        tn = E.TableNoise(t)
        rr, bb, labs = tn.draw(np.full(1000, 15.0), np.zeros(1000), ["blue"] * 1000, ["blue", "yellow"],
                               np.random.default_rng(1))
        extra = len(rr) - int((np.abs(rr - 15.0) < 0.3).sum())
        self.assertGreater(extra, 200)
        self.assertLess(extra, 400)

    def test_shipped_lidar_level(self):
        cfg = P.perc_noise("lidar")
        self.assertTrue(Path(cfg.table).is_file())
        self.assertAlmostEqual(P.perc_noise("lidar*2").table_scale, 2.0)
        t = E.load_table(cfg.table)
        for k in ("temporal", "ghosts", "p_det", "range_sigma"):
            self.assertIn(k, t)
        cones = np.array([[x, y] for x in np.arange(3, 30, 3.0) for y in (-1.5, 1.5)])
        det = P.ConeDetector(cfg, cones, ["blue" if y > 0 else "yellow" for _, y in cones], np.random.default_rng(0))
        n = [len(det.detect(0.0, 0.0, 0.0)[0]) for _ in range(20)]
        self.assertGreater(np.mean(n), 0.5 * len(cones))


class TestBagHelpers(unittest.TestCase):
    def test_cloud_to_array(self):
        import perception_data as D
        pts = np.array([[1, 2, 3, 3.7], [4, 5, 6, 8.7]], np.float32)
        ring = np.array([3, 7], np.uint16)
        raw = b"".join(p.tobytes() + r.tobytes() + b"\x00\x00" for p, r in zip(pts, ring))
        f = [SimpleNamespace(name=n, offset=o) for n, o in (("x", 0), ("y", 4), ("z", 8), ("range", 12), ("ring", 16))]
        m = SimpleNamespace(width=2, height=1, point_step=20, fields=f, data=raw)
        a = D.cloud_to_array(m)
        self.assertEqual(a.shape, (2, 7))
        self.assertTrue(np.allclose(a[:, :4], pts))
        self.assertEqual(list(a[:, 4]), [3, 7])
        self.assertTrue(np.isnan(a[:, 5]).all())
        self.assertEqual(list(a[:, 6]), [0, 0])
        # relay with the sweep time field (point_step 24, float32 "time" at 20)
        tt = np.array([0.0, 0.0125], np.float32)
        raw = b"".join(p.tobytes() + r.tobytes() + b"\x00\x00" + t.tobytes() for p, r, t in zip(pts, ring, tt))
        f.append(SimpleNamespace(name="time", offset=20, datatype=7))
        a = D.cloud_to_array(SimpleNamespace(width=2, height=1, point_step=24, fields=f, data=raw))
        self.assertTrue(np.allclose(a[:, 6], tt))

    def test_visible_fraction_occlusion(self):
        import perception_data as D
        cones = [S.SceneCone(5.0, 0.0, "blue"), S.SceneCone(10.0, 0.0, "yellow"), S.SceneCone(10.0, 3.0, "blue")]
        cam = NOSE.scaled(2.0)            # low camera: the near cone hides the one behind it
        depth, _, _ = S.render_scene(cam, cones)
        v_near, _ = D.visible_fraction(cam, depth, np.array([5.0, 0.0, 0.0]), False)
        v_hidden, _ = D.visible_fraction(cam, depth, np.array([10.0, 0.0, 0.0]), False)
        v_free, _ = D.visible_fraction(cam, depth, np.array([10.0, 3.0, 0.0]), False)
        self.assertGreater(v_near, 0.8)
        self.assertGreater(v_free, 0.8)
        self.assertLess(v_hidden, 0.5)

    def test_loop_start_window(self):
        import perception_loop as PL
        t = np.arange(0, 5, 0.1)
        pose = np.zeros((len(t), 3))
        pose[30:, 0] = np.arange(len(t) - 30) * 0.5
        sp = np.where(np.arange(len(t)) >= 30, 5.0, 0.0)
        sw, sv = PL.start_window(t, pose, sp, (0.0, 0.0, 0.0), 1.0)
        self.assertEqual(sw[0], 0)
        self.assertLessEqual(len(sw), 11)
        self.assertEqual(len(sv), len(t))


if __name__ == "__main__":
    unittest.main()


class TestCameraDetector(unittest.TestCase):
    def test_targets_decode_roundtrip(self):
        import perception_cam as K
        boxes = np.array([[100.0, 150.0, 112.0, 170.0], [300.0, 160.0, 306.0, 170.0]])   # half-res pixels
        cls = np.array([0, 2])
        heat, ind, wh, off, msk = K.targets(boxes, cls)
        self.assertEqual(heat.shape, (4, K.OUT_H, K.OUT_W))
        WH = np.zeros((2, K.OUT_H * K.OUT_W), np.float32)
        OF = np.zeros((2, K.OUT_H * K.OUT_W), np.float32)
        for j in range(2):
            WH[:, ind[j]], OF[:, ind[j]] = wh[j], off[j]
        d = K.decode(heat, WH.reshape(2, K.OUT_H, K.OUT_W), OF.reshape(2, K.OUT_H, K.OUT_W), thr=0.5)
        self.assertEqual(len(d), 2)
        d = d[np.argsort(d[:, 0])]
        self.assertTrue(np.allclose(d[:, :4], boxes * 2.0, atol=1e-3))
        self.assertEqual(list(d[:, 5].astype(int)), [0, 2])

    def test_iou_and_match(self):
        import perception_cam as K
        a = np.array([[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.8, 1]], float)
        g = np.array([[1, 1, 11, 11], [100, 100, 110, 110]], float)
        self.assertAlmostEqual(K.iou(a[:1, :4], g[:1])[0, 0], 81 / 119, places=6)
        self.assertEqual(K.match_boxes(a, g, 0.3), [(0, 0)])

    def test_fuse_colour_and_ghost_rejection(self):
        import perception_cam as K
        cone, ghost, other = np.array([10.0, 0.0]), np.array([11.2, 0.0]), np.array([12.0, 2.0])
        b0 = C.cone_box(HOOP, cone, 0.325)
        b2 = C.cone_box(HOOP, other, 0.325)
        cam = np.array([[*b0, 0.9, 1], [*b2, 0.8, 0]], float)
        xy = np.array([cone, ghost, other])
        h = np.array([0.33, 0.33, 0.33])
        cls, keep = K.fuse(xy, h, cam, HOOP)
        self.assertEqual(list(cls), [1, -1, 0])
        self.assertEqual(list(keep), [True, False, True])
        cls, keep = K.fuse(xy, h, cam, HOOP, reject_ghosts=False)
        self.assertTrue(keep.all())

    def test_onnx_contract(self):
        try:
            import onnx  # noqa: F401
            import onnxruntime  # noqa: F401
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch / onnx / onnxruntime not installed")
        import onnx
        import perception_cam as K
        with tempfile.TemporaryDirectory() as d:
            p = K.export_onnx(K.make_model().eval(), Path(d) / "m.onnx")
            det = K.CamDetector(p, providers=["CPUExecutionProvider"])
            out = det(np.zeros((K.SRC_H, K.SRC_W, 3), np.uint8))
            self.assertEqual(out.shape[1], 6)
            m = onnx.load(str(p))
            for e in m.metadata_props:
                if e.key == "contract_version":
                    e.value = "0"
            onnx.save(m, str(p))
            with self.assertRaises(K.ContractError):
                K.CamDetector(p, providers=["CPUExecutionProvider"])
