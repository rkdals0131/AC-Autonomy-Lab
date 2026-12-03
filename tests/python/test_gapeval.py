"""apps/laplab/gapeval.py: sim-gap metrics on synthetic data only (DynEnv default_params, accel_std, fabricated
trials and maneuver runs; no recordings)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import gapeval as G  # noqa: E402
from dynenv import DynEnv, default_params  # noqa: E402


def row(trial, gs, ms, gc, mc, **kw):
    r = {"trial": trial, "game_status": gs, "model_status": ms, "game_cost": gc, "model_cost": mc,
         "game_laps": [gc] if gs == "ok" else [], "model_laps": [mc] if ms == "ok" else [],
         "game_cones": 0, "model_cones": 0, "lap_err_s": (mc - gc) if gs == ms == "ok" else None,
         "d_corr": None, "d_rmse_m": None, "peak_sa_f_game": None, "peak_sa_f_model": None,
         "game_ay": None, "model_ay": None, "driver": "PathDriver"}
    r.update(kw)
    return r


def traj(xs, ds, sa=None):
    fields = ["t", "x", "y", "d"] + (["sa_f"] if sa is not None else [])
    rows = [[0.1 * i, x, 0.0, d] + ([sa[i]] if sa is not None else []) for i, (x, d) in enumerate(zip(xs, ds))]
    return {"traj_fields": fields, "traj": rows}


class MetricTests(unittest.TestCase):
    def test_dnf_precision_recall_and_lap_error(self):
        rows = [row("t1", "ok", "ok", 10.0, 10.1), row("t2", "dnf", "dnf", 900.0, 800.0),
                row("t3", "dnf", "ok", 950.0, 10.5), row("t4", "ok", "dnf", 11.0, 700.0),
                row("t5", "ok", "ok", 12.0, 11.8)]
        m = G.trial_metrics(rows)
        self.assertEqual((m["game_dnf"], m["model_dnf"], m["dnf_tp"]), (2, 2, 1))
        self.assertAlmostEqual(m["dnf_recall"], 0.5)
        self.assertAlmostEqual(m["dnf_precision"], 0.5)
        self.assertAlmostEqual(m["false_dnf_rate"], 1 / 3, places=3)
        self.assertEqual(m["n_lap"], 2)
        self.assertAlmostEqual(m["lap_err_abs_median_s"], 0.15, places=4)
        self.assertIsNone(m["spearman_cost_finishers"])          # only two trials where both finished

    def test_no_dnf_means_null_recall(self):
        m = G.trial_metrics([row(f"t{i}", "ok", "ok", 10.0 + i, 10.2 + i) for i in range(4)])
        self.assertIsNone(m["dnf_recall"])
        self.assertIsNone(m["dnf_precision"])
        self.assertAlmostEqual(m["spearman_cost"], 1.0)

    def test_offset_trace_correlation(self):
        xs = np.linspace(0.0, 50.0, 200)
        d = 0.3 * np.sin(xs / 5.0)
        same = G.offset_trace_metrics(traj(xs, d), traj(xs, d))
        self.assertAlmostEqual(same["d_corr"], 1.0, places=4)
        self.assertAlmostEqual(same["d_rmse_m"], 0.0, places=4)
        flipped = G.offset_trace_metrics(traj(xs, d), traj(xs, -d))
        self.assertLess(flipped["d_corr"], -0.99)
        # the model trajectory sampled at other points along the same distance still lines up
        xs2 = np.linspace(0.0, 40.0, 77)
        part = G.offset_trace_metrics(traj(xs, d), traj(xs2, 0.3 * np.sin(xs2 / 5.0)))
        self.assertGreater(part["d_corr"], 0.999)
        self.assertEqual(G.offset_trace_metrics(None, traj(xs, d)), {"d_corr": None, "d_rmse_m": None})

    def test_peak_front_slip(self):
        xs = np.linspace(0, 10, 5)
        self.assertEqual(G.peak_front_slip(traj(xs, xs * 0, sa=[1.0, -7.5, 3.0, 2.0, 0.0])), 7.5)
        self.assertIsNone(G.peak_front_slip(traj(xs, xs * 0)))

    def test_transfer_ranking(self):
        pa, pb, pc = {"a": 1.0}, {"a": 2.0}, {"a": 3.0}
        rows, pbt = [], {}
        for k in range(2):
            for lab, p, gc, mc in (("A", pa, 20.0, 20.5), ("B", pb, 19.9, 20.0), ("C", pc, 19.8, 19.9)):
                t = f"{lab}{k}"
                rows.append(row(t, "ok", "ok", gc, mc))
                pbt[t] = p
        out = G.transfer_ranking(rows, pbt, ["a"])
        self.assertTrue(out["ranking_match"])
        self.assertEqual([g["game_rank"] for g in out["groups"]], [3, 2, 1])
        self.assertEqual(out["groups"][0]["n"], 2)
        rows[0]["model_cost"] = rows[3]["model_cost"] = 19.0      # model now thinks the first set is best
        self.assertFalse(G.transfer_ranking(rows, pbt, ["a"])["ranking_match"])

    def test_endurance_verdict(self):
        rows = [row("t1", "dnf", "dnf", 1500, 1500, game_progress_m=240.0, model_progress_m=236.0),
                row("t2", "dnf", "ok", 1500, 40, game_progress_m=238.0, model_progress_m=478.0),
                row("t3", "dnf", "dnf", 1500, 1500, game_progress_m=243.0, model_progress_m=110.0),
                row("t4", "ok", "ok", 35, 35)]
        v = G.endurance_verdict(rows)
        self.assertEqual((v["game_dnf"], v["reproduced"], v["reproduced_located"]), (3, 2, 1))
        self.assertAlmostEqual(v["rate_any"], 2 / 3, places=3)
        self.assertFalse(v["valid"])                                # a DNF in another corner does not count
        self.assertIn("INVALID", v["verdict"])
        self.assertEqual(G.trial_metrics(rows)["dnf_tp_located"], 1)
        rows[1].update(model_status="dnf", model_progress_m=250.0)
        self.assertTrue(G.endurance_verdict(rows)["valid"])        # 2/3 at the same place is enough
        self.assertIsNone(G.endurance_verdict([row("t", "ok", "ok", 1, 1)])["valid"])

    def test_game_limit_table(self):
        runs = [{"kind": "circle", "status": "ok", "params": {"r": 8.0, "dir": d}, "ay_max": ay,
                 "marks": {"v_limit": 11.0}, "sa_f_max": 9.0} for d, ay in ((1, 14.0), (-1, 14.2), (1, 14.1))]
        runs.append({"kind": "circle", "status": "aborted", "params": {"r": 12.0, "dir": 1}, "ay_max": 1.0,
                     "marks": {}, "sa_f_max": 1.0})
        t = G.game_limit_table(runs, radii=(8.0, 12.0))
        self.assertEqual(list(t), [8.0])
        self.assertAlmostEqual(t[8.0]["ay_med"], 14.1)
        lim = G.limit_ay_rows(t, [{"r": 8.0, "dir": 1, "status": "ok", "ay_max": 13.6, "v_limit": 10.8,
                                   "sa_f_max": 8.0}])
        self.assertAlmostEqual(lim["rows"][0]["ay_error"], -0.5, places=3)
        self.assertAlmostEqual(lim["max_abs_ay_error"], 0.5, places=3)

    def test_course_kwargs_follow_make_course(self):
        kw = G.course_kwargs({"track_id": "x", "event": "accel", "timed_length_m": 75.0, "driver": "trim",
                              "session": "s", "not_an_arg": 1})
        self.assertEqual(kw["accel_length_m"], 75.0)
        self.assertEqual(kw["driver"], "trim")
        self.assertNotIn("session", kw)
        self.assertNotIn("not_an_arg", kw)


class EndToEndTests(unittest.TestCase):
    """A fabricated accel session whose 'game' results come from DynEnv itself: the gap must be ~zero."""

    def test_self_gap_is_zero(self):
        from courses import make_course
        params = default_params()
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "laptune" / "synth_accel"
            (sdir / "traj").mkdir(parents=True)
            meta = {"session": "synth_accel", "track_id": "accel_std", "event": "accel", "timed_length_m": 30.0,
                    "params": ["launch_thr"]}
            (sdir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
            env = DynEnv(params)
            course = make_course("accel_std", env.vehicle, **G.course_kwargs(meta))
            lines = []
            for i, thr in enumerate((0.3, 0.6, 1.0)):
                tr = {"trial": f"t{i:05d}", "kind": "candidate", "params": {"launch_thr": thr, "launch_ramp_s": 1.0}}
                r, tj = G.replay_trial(env, course, env.vehicle, {**tr, "status": "ok", "cost": 0.0})
                lines.append(json.dumps({**tr, "status": r["model_status"], "cost": r["model_cost"],
                                         "lap_times": r["model_laps"], "reason": r["model_reason"]}))
                (sdir / "traj" / f"{tr['trial']}.json").write_text(json.dumps(tj), encoding="utf-8")
            (sdir / "trials.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
            mdir = Path(td) / "sysid" / "synth_man"
            mdir.mkdir(parents=True)
            (mdir / "meta.json").write_text(json.dumps({"session": "synth_man", "area": {
                "x_min": -10.0, "x_max": 240.0, "y_min": -160.0, "y_max": 160.0}}), encoding="utf-8")
            (mdir / "runs.jsonl").write_text(json.dumps(
                {"kind": "circle", "status": "ok", "params": {"r": 8.0, "dir": 1, "v0": 6.0, "rate": 1.0, "v_end": 30.0,
                                                              "hold_s": 0.5},
                 "ay_max": 12.0, "marks": {"v_limit": 10.0}, "sa_f_max": 8.0}) + "\n", encoding="utf-8")
            gap = G.evaluate(params, [str(sdir)], maneuver_session=str(mdir), radii=(8.0,), workers=0, transfer={},
                             log=lambda *a: None)
        m = gap["sessions"]["synth_accel"]["metrics"]
        self.assertEqual(m["n"], 3)
        self.assertEqual(m["model_dnf"], 0)
        self.assertAlmostEqual(m["lap_err_abs_median_s"], 0.0, places=6)
        self.assertAlmostEqual(m["spearman_cost"], 1.0)
        self.assertAlmostEqual(m["peak_sa_f_err_median_deg"], 0.0, places=6)
        self.assertIsInstance(gap["sessions"]["synth_accel"]["driver"], str)
        self.assertIn("accel", gap["events"])
        rows = gap["maneuver_limit_ay"]["rows"]
        self.assertEqual(rows[0]["radius_m"], 8.0)
        self.assertGreater(rows[0]["model_ay_max"], 5.0)
        self.assertIsNone(gap["endurance"]["valid"])
        for k in ("sessions", "events", "maneuver_limit_ay", "transfer", "endurance", "summary", "seconds"):
            self.assertIn(k, gap)
        json.dumps(gap)          # JSON-able


if __name__ == "__main__":
    unittest.main()
