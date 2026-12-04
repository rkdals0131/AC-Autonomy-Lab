"""Feature: the drive loop on Foxglove (apps/laplab/drive_viz.py, docs/20): the controller's internals, its MPC plan,
its reference path and the course node's cone map on /ac/viz/..., as the Foxglove layout reads them.

`realcar_bringup.py --mock` runs the whole real-car stack on ROS domain 63 (set in-process, never the game's 43; the
domain is checked from inside a node): dyn_platform.py (DynEnv plant), the AS node, the course node and drive.py (MPC +
st estimator) on the skidpad mission. A listener node in this process, on the same domain, records the viz topics.

1. Publisher on: the mission passes (every process up, the bringup's verdict), and
   - /ac/viz/drive/debug arrives once per controller frame (>= 95 % of the frame log's rows, at the log's rate), and
     every message carries the frame log's values of its frame (same t): grip, slack, solve time, status, TC, the
     estimate, slip angles, the executed command; its event phase walks the skidpad (entry, right_1 ... left_2,
     exit when the drive-out lasts a frame, stopping);
   - /ac/viz/drive/plan: every plan has the MPC's horizon (N + 1 nodes), starts at the car and lies on the reference
     path (/ac/viz/drive/ref, latched); every third frame while the MPC drives;
   - /ac/viz/perception/map: the course node's /ac/perception/map as cylinders (same cones, colours, opacity from the
     confidence), in the track's frame (median distance to a track cone < 0.2 m);
   - the publishing adds < 0.5 ms per frame on average, the debug message alone < 1 ms (p99) (drive_viz.stats in
     the run's results; the plan frames' tail is printed: it follows the machine's load).
2. Publisher off (LAPLAB_DRIVE_VIZ=off): nothing on /ac/viz/drive/*, and the run with the publisher on has no more
   missed solve deadlines (hung solves or solves past mpc_deadline_s) than this one.
Takes about 8 min (two real-time missions). Skipped without DriveDebug in the ROS install or without the track.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
TRACK = "FSK-2026-Skidpad"
DOMAIN = 63
FRAMES = REPO / "bridge" / "recordings" / "frames"
# DriveDebug field -> frame log key (log__<key>)
SAME = {"vx": "vx", "v_ref": "v_ref", "grip": "grip", "mu_hat": "mu_hat", "mu_sd": "mu_sd", "slack": "slack",
        "slack_max": "slack_max", "solve_ms": "solve_ms", "wall_ms": "wall_ms", "tc_slip": "tc_slip",
        "tc_req": "tc_req",
        "tc_cut": "tc", "alpha_f0": "alpha_f0", "alpha_f_pred": "alpha_f_pred", "s": "s", "n": "n",
        "est_vx": "est_vx", "est_vy": "est_vy", "est_yaw_rate": "est_yaw_rate", "status": "status",
        "qp_iter": "qp_iter"}


def _missing() -> str:
    try:
        from ac_msgs.msg import AsState, DriveDebug  # noqa: F401  (contract v2 stack + the viz message)
        from rclpy.type_support import check_for_type_support
        check_for_type_support(DriveDebug)
    except Exception:  # noqa: BLE001  (ImportError / UnsupportedTypeSupport: an install older than the message)
        return "ac_msgs without DriveDebug / AsState (rebuild ros2/install)"
    if not (REPO / "tracks" / f"{TRACK}.json").exists():
        return f"no tracks/{TRACK}.json"
    return ""


def _t(h) -> float:
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class Listener:
    """The viz topics on DOMAIN, on its own context and executor thread: received (wall time, message)."""

    def __init__(self):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from visualization_msgs.msg import Marker, MarkerArray
        from ac_msgs.msg import DriveDebug
        self.ctx = rclpy.Context()
        rclpy.init(context=self.ctx, domain_id=DOMAIN)
        self.node = rclpy.create_node("test_drive_viz", context=self.ctx)
        self.domain = self.node.context.get_domain_id()
        self.got: dict[str, list] = {"debug": [], "plan": [], "ref": [], "map": []}
        be = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)
        tl = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        add = lambda k: (lambda m: self.got[k].append((time.monotonic(), m)))  # noqa: E731
        self.node.create_subscription(DriveDebug, "/ac/viz/drive/debug", add("debug"), be)
        self.node.create_subscription(Marker, "/ac/viz/drive/plan", add("plan"), be)
        self.node.create_subscription(Marker, "/ac/viz/drive/ref", add("ref"), tl)
        self.node.create_subscription(MarkerArray, "/ac/viz/perception/map", add("map"), QoSProfile(depth=10))
        from ac_msgs.msg import ConeArray
        self.got["cones"] = []
        self.node.create_subscription(ConeArray, "/ac/perception/map", add("cones"),
                                      QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE))
        self.ex = SingleThreadedExecutor(context=self.ctx)
        self.ex.add_node(self.node)
        self.stop = False
        self.th = threading.Thread(target=self._spin, daemon=True)
        self.th.start()

    def _spin(self):
        while not self.stop:
            self.ex.spin_once(timeout_sec=0.05)

    def close(self):
        self.stop = True
        self.th.join(timeout=5.0)
        self.ex.shutdown()
        self.node.destroy_node()
        self.ctx.try_shutdown()


def mission(test: unittest.TestCase, viz: str, record: str, timeout_s: float = 420.0) -> tuple[dict, dict, Listener]:
    """One skidpad mission on the mock with the publisher on / off: (bringup report, episode npz, listener)."""
    lis = Listener()
    test.assertEqual(lis.domain, DOMAIN)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            report = Path(tmp) / "report.json"
            env = {k: v for k, v in os.environ.items() if k not in ("AC_AUTONOMY_SHM_NAMESPACE", "ROS_DOMAIN_ID")}
            env["LAPLAB_GRIP_STORE"] = str(Path(tmp) / "grip_store.json")     # a fresh car day
            env["LAPLAB_DRIVE_VIZ"] = viz
            r = subprocess.run([sys.executable, str(REPO / "apps" / "laplab" / "realcar_bringup.py"),
                                "--mock", TRACK, "--domain", str(DOMAIN),
                                "--vehicle", str(REPO / "docs" / "profiles" / "fs_spec_example.json"),
                                "--mission", "skidpad", "--scenario", "mission", "--episodes", "1",
                                "--record", record, "--out", tmp, "--report", str(report),
                                "--timeout-s", str(timeout_s)],
                               cwd=str(REPO), env=env, capture_output=True, text=True, timeout=timeout_s + 300)
            out = r.stdout[-4000:] + r.stderr[-3000:]
            test.assertTrue(report.exists(), out)
            s = json.loads(report.read_text(encoding="utf-8"))
            s["_params"] = json.loads(Path(s["files"]["params"]).read_text(encoding="utf-8"))["params"]
            time.sleep(0.5)
    finally:
        lis.close()
    test.assertEqual((s["ros_domain_id"], s["node_domain_id"]), (str(DOMAIN), DOMAIN))
    failed = [k for k, ok in s["verdict"]["checks"].items() if not ok]
    test.assertEqual(failed, [], out)                  # every process up, the mission done (a crash fails)
    test.assertEqual(r.returncode, 0, out)
    z = dict(np.load(FRAMES / record / "ep0000.npz"))
    meta = json.loads((FRAMES / record / "meta.json").read_text(encoding="utf-8"))
    s["_results"] = meta.get("results", [])
    return s, z, lis


def misses(z: dict, deadline_ms: float) -> int:
    """Missed solve deadlines in a frame log: hung solves (status -4) and solves past the deadline."""
    st, ms = z.get("log__status"), z.get("log__solve_ms")
    if st is None:
        return 0
    return int(np.sum((st == -4) | (np.nan_to_num(ms) > deadline_ms)))


def seg_dist(p: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Distance of points p (k, 2) to the polyline poly (m, 2)."""
    a, b = poly[:-1], poly[1:]
    ab = b - a
    L2 = np.maximum((ab ** 2).sum(1), 1e-12)
    t = np.clip(((p[:, None, :] - a[None]) * ab[None]).sum(2) / L2[None], 0.0, 1.0)
    q = a[None] + t[..., None] * ab[None]
    return np.sqrt(((p[:, None, :] - q) ** 2).sum(2)).min(1)


@pytest.mark.slow
@unittest.skipIf(_missing(), _missing())
class DriveVizOnTheMock(unittest.TestCase):
    def test_viz_topics_match_the_frame_log_and_cost_no_deadlines(self):
        sys.path.insert(0, str(REPO / "apps" / "laplab"))
        s, z, lis = mission(self, "on", "test_drive_viz_on")
        params = s["_params"]
        from mpc.driver import DEFAULTS
        deadline_ms = 1e3 * float(params.get("mpc_deadline_s", DEFAULTS["mpc_deadline_s"]))

        # --- debug: one per controller frame, the frame log's values of that frame
        dbg = [m for _, m in lis.got["debug"]]
        t_log = z["t"]
        self.assertGreater(len(t_log), 600)
        self.assertGreaterEqual(len(dbg), 0.95 * len(t_log), (len(dbg), len(t_log)))
        rows, j = [], 0                                     # in order: each message is the next logged frame
        for m in dbg:                                       # of its t (a lost message skips rows)
            t = _t(m.header)
            while j < len(t_log) and abs(t_log[j] - t) > 1e-6:
                j += 1
            self.assertLess(j, len(t_log), f"debug message at t={t:.4f} is no logged frame after row {rows[-1:]}")
            rows.append(j)
            j += 1
        rows = np.array(rows)
        wall = np.array([w for w, _ in lis.got["debug"]])
        rate, log_rate = (len(wall) - 1) / (wall[-1] - wall[0]), (len(t_log) - 1) / (t_log[-1] - t_log[0])
        self.assertAlmostEqual(rate / log_rate, 1.0, delta=0.1)
        for f, k in SAME.items():
            got = np.array([float(getattr(m, f)) for m in dbg])
            want = z.get(f"log__{k}")
            if want is None:
                want = np.full(len(t_log), math.nan)
            want = want[rows]
            if f in ("status", "qp_iter"):                    # NaN in the log (no solve): -1 / 0 in the message
                want = np.where(np.isnan(want), -1 if f == "status" else 0, want)
            np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=f)
        np.testing.assert_allclose([m.fallback for m in dbg], np.nan_to_num(z["log__fallback"][rows]) > 0, err_msg="fb")
        onset = z.get("log__funnel_onset", np.full(len(t_log), math.nan))[rows]
        np.testing.assert_array_equal([m.funnel_onset for m in dbg], np.nan_to_num(onset) > 0)
        self.assertTrue(all(m.funnel_open == np.isfinite(m.funnel_ell) for m in dbg))
        cmd = np.array([(m.steer, m.throttle, m.brake) for m in dbg], np.float32)
        np.testing.assert_allclose(cmd, z["cmd"][rows], atol=1e-6)
        self.assertTrue(all(m.source == "primary" and m.driver == "MpcDriver" for m in dbg))
        self.assertIn("mpc", {m.mode for m in dbg})
        self.assertTrue(np.isfinite([m.mu_sd for m in dbg if m.mode == "mpc"]).all())
        self.assertTrue(np.isfinite([m.est_vx for m in dbg]).all())   # the st estimator's state
        phases = [m.event_phase for m in dbg]
        walk = [p for i, p in enumerate(phases) if i == 0 or p != phases[i - 1]]
        # the drive-out ("exit") can hand over to the stop phase in the frame of the last crossing
        self.assertIn(walk, (["entry", "right_1", "right_2", "left_1", "left_2", "exit", "stopping"],
                             ["entry", "right_1", "right_2", "left_1", "left_2", "stopping"]))
        self.assertEqual([m.phase for m in dbg][-1], 1)

        # --- the reference path (latched) and the plan on it
        self.assertTrue(lis.got["ref"])
        ref = np.array([(p.x, p.y) for p in lis.got["ref"][-1][1].points])
        self.assertGreater(len(ref), 100)
        self.assertLessEqual(len(ref), 1501)
        from visualization_msgs.msg import Marker
        plans = [m for _, m in lis.got["plan"] if m.action == Marker.ADD]
        n_mpc = sum(m.mode == "mpc" for m in dbg)
        self.assertGreater(n_mpc, 300)
        self.assertGreaterEqual(len(plans), 0.3 * n_mpc, (len(plans), n_mpc))     # every third frame
        n_nodes = {len(m.points) for m in plans}
        from mpc.ocp import MpcConfig
        self.assertEqual(n_nodes, {MpcConfig().N + 1})                           # the horizon's nodes
        t_plan = np.array([_t(m.header) for m in plans])
        j = np.clip(np.searchsorted(t_log, t_plan - 1e-6), 0, len(t_log) - 1)
        car = z["true"][j, :2]
        first = np.array([(m.points[0].x, m.points[0].y) for m in plans])
        self.assertLess(float(np.percentile(np.hypot(*(first - car).T), 99)), 2.5)   # starts at the car
        pts = np.array([(p.x, p.y) for m in plans[::10] for p in m.points])
        self.assertLess(float(np.percentile(seg_dist(pts, ref), 99)), 1.5)        # on the reference

        # --- the course node's map as markers: the same cones as /ac/perception/map, on the track
        from dyn_platform import track_cones
        cones, _ = track_cones(TRACK)
        self.assertTrue(lis.got["map"])
        arrays = {_t(m.header): m for _, m in lis.got["cones"]}
        pairs = [(arrays[_t(mk.markers[0].header)], mk) for _, mk in lis.got["map"]
                 if _t(mk.markers[0].header) in arrays]
        self.assertGreaterEqual(len(pairs), 0.9 * len(lis.got["map"]))
        arr, mk = pairs[-1]
        self.assertEqual(mk.markers[0].action, 3)                        # DELETEALL first
        cyl = mk.markers[1:]
        self.assertEqual([m.id for m in cyl], [c.id for c in arr.cones])
        np.testing.assert_allclose([(m.pose.position.x, m.pose.position.y) for m in cyl],
                                   [(c.position.x, c.position.y) for c in arr.cones], atol=1e-9)
        rgb = {1: (0.10, 0.40, 1.00), 2: (1.00, 0.85, 0.05), 3: (1.00, 0.45, 0.05), 4: (1.00, 0.45, 0.05)}
        for m, c in zip(cyl, arr.cones):
            if int(c.color) in rgb:
                np.testing.assert_allclose((m.color.r, m.color.g, m.color.b), rgb[int(c.color)], atol=1e-6)
            self.assertAlmostEqual(m.color.a, 0.3 + 0.7 * min(1.0, c.confidence), places=5)
        xy = np.array([(c.position.x, c.position.y) for c in arr.cones])
        self.assertGreater(len(xy), 20)
        d = np.hypot(*(xy[:, None, :] - cones[None]).transpose(2, 0, 1)).min(1)
        self.assertLess(float(np.median(d)), 0.2)                       # in the track's frame

        # --- the cost per frame, and the publisher off: no viz, and no fewer missed deadlines than with it
        vs = s["_results"][0]["viz"]
        miss_on = misses(z, deadline_ms)
        s2, z2, lis2 = mission(self, "off", "test_drive_viz_off")
        miss_off = misses(z2, deadline_ms)
        gaps = (s["_results"][0].get("cmd_gaps"), s2["_results"][0].get("cmd_gaps"))
        print(f"drive_viz: {vs}; deadline misses on {miss_on} / off {miss_off}; frames {len(t_log)} / {len(z2['t'])}; "
              f"command gaps on {gaps[0]} / off {gaps[1]}")
        self.assertEqual([len(lis2.got[k]) for k in ("debug", "plan", "ref")], [0, 0, 0])
        self.assertIsNone(s2["_results"][0].get("viz"))
        self.assertTrue(vs["debug_on"])
        self.assertLess(vs["mean_ms"], 0.5, vs)                 # added per frame, on average
        self.assertLess(vs["debug_frames_p99_ms"], 1.0, vs)     # the debug message alone
        self.assertLessEqual(miss_on, miss_off, (miss_on, miss_off))
        # the loop runs without automatic garbage collection (lowprio.LoopGC): the messages are reused, so the
        # publishing leaves next to nothing for the young collection and needs no extra collections
        self.assertLess(vs["young_objs_per_frame"][0], 10.0, vs)
        self.assertLessEqual(gaps[0]["young_gc"], gaps[1]["young_gc"] + 5, gaps)
        # AcRosEnv's sections: the publishing sits in the after_send slot ("send"), never before the command
        self.assertGreater(vs["share_of_send"], 0.3, vs)
        self.assertLess(gaps[0]["sections_ms"]["send"][1], gaps[1]["sections_ms"]["send"][1] + 5.0, gaps)
        # late commands (> 50 ms after the one before): one may come from the machine's load in either run
        self.assertLessEqual(len(gaps[0]["late"]), len(gaps[1]["late"]) + 1, gaps)

if __name__ == "__main__":
    unittest.main()
