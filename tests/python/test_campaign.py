"""apps/laplab campaign.py / sysid_catalog.py / sysid_ident.py: synthetic areas, the kinematic stand-in and
DynEnv with dynenv.default_params only (no track files, no game data)."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import campaign as cp  # noqa: E402
import maneuvers as mv  # noqa: E402
import sysid_catalog as sc  # noqa: E402
from driver import Obs, VehicleInfo  # noqa: E402
from envs import Interrupted, KinematicConfig, KinematicEnv  # noqa: E402

AREA = mv.Area(-10.0, 240.0, -160.0, 160.0)          # same shape as an open area, no track file needed
KEEPOUT = [((250.0, -170.0), (256.0, -170.0))]
PROBE = sc.Probe(v_top=30.0, ay_lim=14.0, ax_brake=11.0, a_launch=5.0)


def kin_env():
    return KinematicEnv(cfg=KinematicConfig(a_drive_max=12.0, traction_mps2=9.0, grip_mps2=14.0))


class GeometryTests(unittest.TestCase):
    def test_path_errors_and_curvature(self):
        p = sc.PathRef.line(0.0, 0.0, 0.0, 100.0)
        e_y, e_psi, k = p.errors(Obs(t=0, x=10.0, y=1.5, yaw=0.1, vx=5.0))
        self.assertAlmostEqual(e_y, 1.5, places=6)              # + left, like maneuvers.LineRef
        self.assertAlmostEqual(e_psi, 0.1, places=6)
        self.assertAlmostEqual(k, 0.0, places=6)
        self.assertAlmostEqual(p.remaining(Obs(t=0, x=40.0, y=0.0, yaw=0.0, vx=5.0)), 60.0, places=3)
        a = np.linspace(0.0, 1.5 * math.pi, 600)
        c = sc.PathRef(np.c_[20.0 * np.cos(a), 20.0 * np.sin(a)])
        self.assertAlmostEqual(float(np.median(c.kappa)), 1.0 / 20.0, places=3)

    def test_lanes_stay_inside_and_away_from_the_keepout(self):
        lanes = sc.Lanes.of(AREA, margin=12.0, keepout=KEEPOUT)
        for x0, y0, h, ln in (lanes.long, lanes.axis):
            for s in (0.0, ln):
                x, y = x0 + s * math.cos(h), y0 + s * math.sin(h)
                self.assertTrue(AREA.inside(x, y, 11.9))
                self.assertGreater(min(sc.seg_distance((x, y), k) for k in KEEPOUT), 25.0)
        self.assertGreater(lanes.long[3], lanes.axis[3])          # the diagonal is the longest straight

    def test_dlc_profile(self):
        self.assertEqual(sc.dlc_offset(0.0), 0.0)
        self.assertAlmostEqual(sc.dlc_offset(15.0 + 30.0 + 10.0), 3.5)
        self.assertAlmostEqual(sc.dlc_offset(15.0 + 30.0 + 25.0 + 25.0 + 1.0), 0.0)

    def test_prbs_is_maximum_length(self):
        bits = sc.prbs_bits(7, 3)
        self.assertEqual(len(bits), 127)
        self.assertEqual(sum(bits), 64)                           # m-sequence balance

    def test_keepout_matches_trackgen(self):
        try:
            sys.path.insert(0, str(REPO / "tools" / "trackgen"))
            import generate  # noqa: PLC0415
        except Exception:  # noqa: BLE001
            self.skipTest("trackgen not importable")
        g = [tuple(map(float, p)) for p in generate.PARKED_GATE]
        self.assertEqual([tuple(p) for p in cp.ACL_KEEPOUT[0]], g)


class CatalogTests(unittest.TestCase):
    def test_catalog_is_complete_unique_and_scaled(self):
        cat = sc.build_catalog(PROBE, AREA, VehicleInfo())
        runs = sc.expand(cat, passes=2)
        ids = [r["id"] for r in runs]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({e["kind"] for e in cat}, set(sc.KINDS))
        self.assertTrue(all(len(k) <= 16 for k in sc.KINDS))     # bagdata's label dtype
        self.assertTrue(set(sc.EXCITES) >= set(sc.KINDS))
        self.assertLessEqual(max(e["params"]["r"] for e in cat if e["kind"] == "circle"), sc.r_max(AREA))
        fast = sc.build_catalog(sc.Probe(v_top=40.0, ay_lim=14.0, ax_brake=11.0, a_launch=5.0), AREA, VehicleInfo())
        v = lambda c, k: max(e["params"]["v"] for e in c if e["kind"] == k)  # noqa: E731
        self.assertGreater(v(fast, "thr_step"), v(cat, "thr_step"))
        small = sc.build_catalog(PROBE, mv.Area(0.0, 100.0, 0.0, 120.0), VehicleInfo())
        self.assertLessEqual(max(e["params"]["r"] for e in small if e["kind"] == "circle"), 38.0)
        for r in runs:
            self.assertGreater(cp.estimate_s(r, PROBE), 0.0, r["id"])

    def test_gapeval_can_replay_campaign_circles(self):
        e = next(e for e in sc.build_catalog(PROBE, AREA, VehicleInfo()) if e["kind"] == "circle")
        self.assertEqual(sc.make("circle", **e["params"]).name(), mv.make("circle", **e["params"]).name())

    def test_probe_from_runs_and_fallback(self):
        recs = {"launch": {"v_max": 32.0, "marks": {"v_samples": [[1.0, 6.0], [4.0, 26.0], [5.0, 30.0]]}},
                "circle": {"ay_max": 14.5, "marks": {"v_limit": 16.9}},
                "brake": {"marks": {"decel_mean": 12.0}}}
        pr = sc.probe_from_runs(recs)
        self.assertEqual(pr.v_top, 32.0)
        self.assertAlmostEqual(pr.ay_lim, 16.9 ** 2 / 20.0, places=1)
        self.assertAlmostEqual(pr.a_launch, 6.5, places=2)
        self.assertEqual(pr.source, "probe")
        pr = sc.probe_from_runs({})
        self.assertEqual(pr.source, "probe+fallback")
        self.assertEqual(len(pr.notes), 3)


class ManeuverRunTests(unittest.TestCase):
    """One run of every kind in DynEnv (synthetic defaults) inside the area, away from the keep-out."""

    def test_every_kind_runs_inside_the_area(self):
        from dynenv import DynEnv
        env = DynEnv()
        area = mv.Area(-10.0, 170.0, -110.0, 110.0)
        lanes = sc.Lanes.of(area, keepout=KEEPOUT)
        cfg = cp.RunConfig(keepout=KEEPOUT, traj_hz=5.0)
        pr = sc.Probe(v_top=24.0, ay_lim=13.0, ax_brake=10.0, a_launch=5.0)
        cfg.brake_decel = 0.6 * pr.ax_brake
        seen = set()
        for e in sc.build_catalog(pr, area, env.vehicle, lanes, big_radii=(50.0,)):
            if e["kind"] in seen:
                continue
            seen.add(e["kind"])
            p = dict(e["params"])
            if e["kind"] == "circle":
                p.update(r=12.0, v0=7.0, rate=0.6, hold_s=1.0)
            if e["kind"] in ("steer_chirp", "steer_prbs"):
                p["dur_s"] = 6.0
            if e["kind"] == "coast_circle":
                p["off_s"] = 6.0
            rec = cp.run_one(env, sc.make(e["kind"], **p), area, env.vehicle, cfg, lanes)
            self.assertIn(rec["status"], ("ok", "truncated"), (e["kind"], rec["reason"]))
            self.assertNotEqual(rec["reason"], "keepout")
            self.assertGreater(rec["edge_min_m"], 3.0, e["kind"])
            self.assertTrue(all(area.inside(t[1], t[2], 3.0) for t in rec["traj"]), e["kind"])
        self.assertEqual(seen, set(sc.KINDS))


# ----------------------------------------------------------------------------------------------- campaign runner
class FlakyEnv:
    """Kinematic env that raises a given Interrupted on the n-th reset (or on every reset)."""

    def __init__(self, exc: Interrupted | None, on_reset: int = 1, always: bool = False):
        self.env = kin_env()
        self.vehicle = self.env.vehicle
        self.exc, self.on, self.always, self.n = exc, on_reset, always, 0

    def reset(self, x, y, yaw):
        self.n += 1
        if self.exc is not None and (self.always or self.n == self.on):
            raise self.exc
        return self.env.reset(x, y, yaw)

    def step(self, cmd):
        return self.env.step(cmd)

    def release(self):
        self.env.release()

    def close(self):
        pass


def campaign(root: Path, env, only=("launch", "brake"), max_runs=0, sess=None, **kw) -> tuple[int, cp.Campaign]:
    sess = sess or cp.OfflineSession(env, {"track_id": "synthetic", "car_id": "kin"})
    opts = cp.Options(only=only, max_runs=max_runs, probe={"v_top": 25.0, "ay_lim": 13.0, "ax_brake": 10.0,
                                                           "a_launch": 5.0}, env_name="kinematic", **kw)
    camp = cp.Campaign(sess, root, AREA, env.vehicle, KEEPOUT, opts, log=lambda *a: None)
    camp.write_meta(sess.info)
    code, status, detail = cp._drive(camp)
    cp._finish(camp, code, status, detail)
    return code, camp


class CampaignTests(unittest.TestCase):
    def test_resume_skips_done_runs_and_keeps_the_plan(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "s1"
            code, _ = campaign(root, kin_env(), max_runs=3)
            self.assertEqual(code, 0)
            st = json.loads((root / "state.json").read_text())
            self.assertEqual(st["status"], "budget")
            plan0 = (root / "plan.json").read_text()
            code, _ = campaign(root, kin_env())
            self.assertEqual(code, 0)
            runs = cp.read_jsonl(root / "runs.jsonl")
            ids = [r["run"] for r in runs]
            self.assertEqual(len(ids), len(set(ids)))
            plan = json.loads(plan0)
            want = [r["id"] for r in plan["runs"] if r["kind"] in ("launch", "brake")]
            self.assertEqual(sorted(ids), sorted(want))
            self.assertEqual((root / "plan.json").read_text(), plan0)
            st = json.loads((root / "state.json").read_text())
            self.assertEqual(st["status"], "done")
            meta = json.loads((root / "meta.json").read_text())
            self.assertEqual(len(meta["invocations"]), 2)
            self.assertTrue(all("wall_t0" in r and "epoch" in r for r in runs))
            res = cp.design_check(root)
            self.assertEqual(res["violations"], [])
            self.assertTrue((root / "design.md").exists())

    def test_retry_then_success(self):
        with tempfile.TemporaryDirectory() as td:
            env = FlakyEnv(Interrupted("arm_not_confirmed"), on_reset=1)
            code, _ = campaign(Path(td) / "s", env, only=("brake",), max_runs=1)
            self.assertEqual(code, 0)
            r = cp.read_jsonl(Path(td) / "s" / "runs.jsonl")
            self.assertEqual(r[0]["attempts"], 2)

    def test_human_takeover_stops_with_exit_2(self):
        with tempfile.TemporaryDirectory() as td:
            env = FlakyEnv(Interrupted("disarmed:USER_BRAKE", human=True), on_reset=2)
            code, _ = campaign(Path(td) / "s", env)
            self.assertEqual(code, cp.EXIT_HUMAN)
            st = json.loads((Path(td) / "s" / "state.json").read_text())
            self.assertEqual(st["status"], "human_takeover")
            self.assertEqual(len(cp.read_jsonl(Path(td) / "s" / "runs.jsonl")), 1)

    def test_consecutive_failures_stop(self):
        with tempfile.TemporaryDirectory() as td:
            env = FlakyEnv(Interrupted("arm_rejected"), always=True)
            code, _ = campaign(Path(td) / "s", env, retries=0, max_fail=2)
            self.assertEqual(code, cp.EXIT_FAIL)
            self.assertEqual(len(cp.read_jsonl(Path(td) / "s" / "failures.jsonl")), 2)

    def test_game_gone_and_pause_stop_cleanly(self):
        class Gone(cp.OfflineSession):
            def game_alive(self):
                return False

        class Paused(cp.OfflineSession):
            game = True

            def paused(self):
                return True

            def spin(self, s):
                pass

        with tempfile.TemporaryDirectory() as td:
            env = kin_env()
            code, _ = campaign(Path(td) / "g", env, sess=Gone(env, {"track_id": "synthetic", "car_id": "kin"}))
            self.assertEqual(code, cp.EXIT_GAME_GONE)
            env = FlakyEnv(Interrupted("game_paused"), always=True)
            code, _ = campaign(Path(td) / "p", env, pause_wait_s=0.0,
                               sess=Paused(env, {"track_id": "synthetic", "car_id": "kin"}))
            self.assertEqual(code, cp.EXIT_PAUSED)
            st = json.loads((Path(td) / "p" / "state.json").read_text())
            self.assertEqual((st["status"], st["exit_code"]), ("paused", cp.EXIT_PAUSED))

    def test_other_car_refuses_the_session(self):
        with tempfile.TemporaryDirectory() as td:
            campaign(Path(td) / "s", kin_env(), max_runs=1)
            sess = cp.OfflineSession(kin_env(), {"track_id": "synthetic", "car_id": "other_car"})
            with self.assertRaises(cp.Stop):
                cp.Campaign(sess, Path(td) / "s", AREA, sess.env.vehicle, KEEPOUT, cp.Options(),
                            log=lambda *a: None).write_meta(sess.info)

    def test_bag_piece_selection(self):
        with tempfile.TemporaryDirectory() as td:
            bags = Path(td) / "bags"
            b = bags / "sysid_20261201_120000"
            b.mkdir(parents=True)
            t0 = time.mktime(time.strptime("20261201120000", "%Y%m%d%H%M%S"))
            for i in range(3):
                f = b / f"sysid_20261201_120000_{i}.mcap"
                f.write_bytes(b"x")
                os.utime(f, (t0 + 1800 * (i + 1), t0 + 1800 * (i + 1)))
            pieces = cp.bag_pieces(bags)
            self.assertEqual([p["start"] for p in pieces], [t0, t0 + 1800, t0 + 3600])
            self.assertEqual([p["last"] for p in pieces], [False, False, True])
            root = Path(td) / "s"
            root.mkdir()
            runs = [{"run": "a", "wall_t0": t0 + 2000, "wall_t1": t0 + 2100},
                    {"run": "b", "wall_t0": t0 + 2200, "wall_t1": t0 + 2300}]
            (root / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in runs))
            self.assertEqual(cp.campaign_windows(root), [(t0 + 2000, t0 + 2300)])
            sel = [p for p in pieces if any(p["start"] - 120 <= bb and p["end"] + 120 >= a
                                            for a, bb in cp.campaign_windows(root))]
            self.assertEqual([Path(p["path"]).name[-6:] for p in sel], ["1.mcap"])


class IdentTests(unittest.TestCase):
    def test_synthetic_recorder_feeds_dynfit(self):
        import dynfit
        import sysid_ident as si
        from dynenv import DynEnv, default_params
        if si.FORMAT_V2 is None:
            self.skipTest("dynenv.py without format /2")
        truth = si.make_truth(default_params())
        rec = si.SynthRecorder(DynEnv(truth))
        area = mv.Area(-10.0, 170.0, -110.0, 110.0)
        lanes = sc.Lanes.of(area)
        runs = []
        for kind, p in (("launch", dict(thr=1.0, v_end=15.0, hold_s=0.5, pre_s=0.2)),
                        ("circle", dict(r=12.0, dir=1, v0=6.0, rate=0.6, v_end=30.0, hold_s=1.0))):
            r = cp.run_one(rec, sc.make(kind, **p), area, rec.vehicle, cp.RunConfig(traj_hz=0.0), lanes)
            runs.append({"run": kind, **r})
        d = rec.arrays()
        with tempfile.TemporaryDirectory() as td:
            rp = Path(td) / "runs.jsonl"
            rp.write_text("".join(json.dumps(r) + "\n" for r in runs))
            from bagdata import label_runs
            d["man_kind"] = label_runs(d["t"], [str(rp)])
        d = dynfit.prepare(d)
        self.assertEqual(list(d["seg_kind"]), ["launch", "maneuver"])
        d["src"] = "synth.npz"
        dynfit.split([d], 0.0, set())
        st = dynfit.fit_statics([d])
        self.assertAlmostEqual(st["mass"], truth["chassis"]["mass"], delta=0.03 * truth["chassis"]["mass"])
        q = si.rel_errors(truth, truth)
        self.assertTrue(all((v.get("rel_err_pct") in (0.0, None)) for v in q.values()))


if __name__ == "__main__":
    unittest.main()
