"""Shadow comparison of cone sources against the ground truth, live on the game graph (sim only: reads GT).

  pixi run python apps/laplab/lidar_shadow.py live \
      --sources deskew=/ac/perception/lidar_cones,raw=/ac/perception/lidar_cones_raw,virtual=/ac/sensing/cones \
      [--lidar L20] [--viz deskew] [--out data/notes/l2/shadow.jsonl] [--seconds 0]
  pixi run python apps/laplab/lidar_shadow.py summarize data/notes/l2/shadow.jsonl

live: every ConeArray of every source (base_link, its stamp) is matched to the GT cones (/ac/ground_truth/cones)
seen from the GT pose at that stamp (/ac/ground_truth/ego/odom, interpolated): a GT cone is "in view" when it is
within --max-range of the LiDAR and within its sector (--az, deg either side of its x axis; default the common
sector of the LiDAR and the virtual detector), a detection matches the nearest unmatched GT cone within --gate
(0.5 m); its position error is kept up to 1.5 m (an undeskewed sweep can be off by more than the gate). One JSON
row per GT cone in view and per detection (source, stamp, speed, yaw rate, range, azimuth, matched, error) goes to
--out; the summary (recall and false positives by range, position error, latency, split into Accel = straight
and fast, Skidpad ring = |yaw rate| > 0.6 rad/s) is printed and written next to it at exit.
Latency: from the LiDAR's last column (the deskewed stamp; the raw stamp + the sector's last column time from
/ac/sensors/config) to the cones' arrival, on the sim clock (newest GT odom stamp at arrival). For the virtual
detector it is its stamp (capture) to arrival.
Visualisation: /ac/viz/lidar/gt_cones (MarkerArray, base_link, at the stamp of each --viz source message): the GT
cones in view as translucent green cylinders.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from lidar_deskew import PoseBuffer  # noqa: E402

RANGE_BINS = (0, 4, 8, 12, 16, 20, 25, 30, 40)


def segment(v: float, r: float) -> str:
    if abs(r) > 0.6:
        return "skidpad_ring"
    if v > 12.0 and abs(r) < 0.2:
        return "accel_fast"
    return "other"


def summarize(rows: list[dict]) -> dict:
    out: dict = {}
    for src in sorted({r["src"] for r in rows}):
        rs = [r for r in rows if r["src"] == src]
        out[src] = {}
        for seg in ("accel_fast", "skidpad_ring", "other", "all"):
            sel = [r for r in rs if seg == "all" or r["seg"] == seg]
            gt = [r for r in sel if r["kind"] == "gt"]
            det = [r for r in sel if r["kind"] == "det"]
            scans = len({r["t"] for r in sel if r["kind"] == "scan"})
            if not scans:
                continue
            res = {"scans": scans, "gt_in_view": len(gt), "detections": len(det)}
            rec, fp = [], []
            for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:]):
                g = [r for r in gt if lo <= r["range"] < hi]
                d = [r for r in det if lo <= r["range"] < hi]
                rec.append(round(sum(r["matched"] for r in g) / len(g), 3) if g else None)
                fp.append(round(sum(not r["matched"] for r in d) / scans, 3))
            res["recall_by_range"] = dict(zip([f"{lo}-{hi}" for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:])], rec))
            res["fp_per_scan_by_range"] = dict(zip([f"{lo}-{hi}" for lo, hi in zip(RANGE_BINS[:-1], RANGE_BINS[1:])], fp))
            res["recall"] = round(sum(r["matched"] for r in gt) / len(gt), 3) if gt else None
            res["fp_per_scan"] = round(sum(not r["matched"] for r in det) / scans, 3)
            e = np.array([r["err"] for r in det if r["err"] is not None])
            if len(e):
                res["err_cm"] = {"p50": round(100 * float(np.median(e)), 1),
                                 "p95": round(100 * float(np.percentile(e, 95)), 1), "n": int(len(e))}
            em = np.array([r["err"] for r in det if r["matched"]])
            if len(em):
                res["err_matched_cm"] = {"p50": round(100 * float(np.median(em)), 1),
                                         "p95": round(100 * float(np.percentile(em, 95)), 1)}
            lat = np.array([r["latency_ms"] for r in sel if r["kind"] == "scan" and r["latency_ms"] is not None])
            if len(lat):
                res["latency_ms"] = {"p50": round(float(np.median(lat)), 1), "p95": round(float(np.percentile(lat, 95)), 1)}
            out[src][seg] = res
    return out


def match(det: np.ndarray, gt: np.ndarray, gate: float) -> tuple[np.ndarray, np.ndarray]:
    """Greedy nearest matching. Returns (matched flag per detection, nearest GT distance per detection (inf if no
    GT), matched flag per GT)."""
    nd = len(det)
    m_det = np.zeros(nd, bool)
    m_gt = np.zeros(len(gt), bool)
    near = np.full(nd, np.inf)
    if nd and len(gt):
        D = np.linalg.norm(det[:, None, :] - gt[None, :, :], axis=2)
        near = D.min(axis=1)
        for k in np.argsort(D, axis=None):
            i, j = divmod(int(k), len(gt))
            if D[i, j] > gate:
                break
            if not m_det[i] and not m_gt[j]:
                m_det[i] = m_gt[j] = True
    return m_det, near, m_gt


def live(a) -> int:
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from nav_msgs.msg import Odometry
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage
    from visualization_msgs.msg import Marker, MarkerArray
    from ac_msgs.msg import ConeArray

    from perception_sim import quat_to_rot

    sources = dict(kv.split("=", 1) for kv in a.sources.split(","))
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fout = open(out_path, "a", encoding="utf-8")
    rows: list[dict] = []
    rclpy.init()
    node = rclpy.create_node("lidar_shadow")
    tl = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub_gt = node.create_publisher(MarkerArray, "/ac/viz/lidar/gt_cones", QoSProfile(depth=2))
    buf = PoseBuffer(horizon_s=5.0)
    st = {"gt": None, "tf": {}, "last_col_s": 0.0, "twist": deque_twist(), "now": None}

    def sec(s) -> float:
        return s.sec + s.nanosec * 1e-9

    def on_gt(m):
        st["gt"] = np.array([[c.position.x, c.position.y] for c in m.cones])

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        t = sec(m.header.stamp)
        buf.add(t, (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
        st["now"] = t
        st["twist"].append((t, m.twist.twist.linear.x, m.twist.twist.angular.z))

    def on_tf(m):
        for ts in m.transforms:
            tr, q = ts.transform.translation, ts.transform.rotation
            st["tf"][ts.child_frame_id] = (ts.header.frame_id, np.array([tr.x, tr.y, tr.z]), (q.x, q.y, q.z, q.w))

    def on_cfg(m):
        try:
            cfg = json.loads(m.data)
        except ValueError:
            return
        for e in cfg.get("lidars", []):
            if e.get("name") == a.lidar and e.get("columns_per_rev"):
                n, T = int(e["columns_per_rev"]), float(e["scan_period_s"])
                c_last = round((180.0 - float(e["az_min_deg"])) / 360.0 * n)       # clockwise: az_min is last
                st["last_col_s"] = c_last * T / n
                st["frame"] = e.get("frame_id")

    def lidar_mount():
        f = st.get("frame") or "lidar20_link"
        if f not in st["tf"]:
            return None
        parent, t, q = st["tf"][f]
        return quat_to_rot(*q), t

    def on_cones(src: str, topic: str, m):
        t_arr = st["now"]
        t = sec(m.header.stamp)
        if st["gt"] is None or not buf.t or buf.t[0] > t or lm_none():
            return
        R, p, _ = buf.poses(np.array([t]))
        Rw, pw = R[0], p[0]
        gt_w = np.column_stack([st["gt"], np.zeros(len(st["gt"]))])
        gt_b = (gt_w - pw) @ Rw                                 # world -> base_link (planar enough)
        Rm, tm = lidar_mount()
        rel = (gt_b - tm) @ Rm                                  # in the LiDAR frame
        rng = np.hypot(rel[:, 0], rel[:, 1])
        az = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
        view = (np.abs(az) <= a.az) & (rng <= a.max_range)
        det = np.array([[c.position.x, c.position.y] for c in m.cones]).reshape(-1, 2)
        drel = (np.column_stack([det, np.zeros(len(det))]) - tm) @ Rm
        d_rng = np.hypot(drel[:, 0], drel[:, 1])
        d_az = np.degrees(np.arctan2(drel[:, 1], drel[:, 0]))
        d_view = (np.abs(d_az) <= a.az) & (d_rng <= a.max_range)
        gv = gt_b[view, :2]
        m_det, near, m_gt = match(det[d_view], gv, a.gate)
        tw = st["twist"]
        v, r = (tw[-1][1], tw[-1][2]) if tw else (0.0, 0.0)
        seg = segment(v, r)
        if src in ("virtual",):
            lat = (t_arr - t) * 1e3 if t_arr is not None else None
        else:
            t_last = t if "deskew" in src else t + st["last_col_s"]
            lat = (t_arr - t_last) * 1e3 if t_arr is not None else None
        new = [{"src": src, "kind": "scan", "t": t, "seg": seg, "v": round(v, 2), "r": round(r, 3),
                "latency_ms": None if lat is None else round(lat, 2), "n_det": int(d_view.sum())}]
        for j, k in enumerate(np.nonzero(view)[0]):
            new.append({"src": src, "kind": "gt", "t": t, "seg": seg, "range": round(float(rng[k]), 2),
                        "az": round(float(az[k]), 1), "matched": bool(m_gt[j])})
        for j, k in enumerate(np.nonzero(d_view)[0]):
            e = float(near[j])
            new.append({"src": src, "kind": "det", "t": t, "seg": seg, "range": round(float(d_rng[k]), 2),
                        "az": round(float(d_az[k]), 1), "matched": bool(m_det[j]),
                        "err": round(e, 4) if e < 1.5 else None})
        rows.extend(new)
        for r_ in new:
            fout.write(json.dumps(r_) + "\n")
        if src == a.viz:
            arr = MarkerArray()
            mk = Marker()
            mk.header = m.header
            mk.header.frame_id = "base_link"
            mk.action = 3
            arr.markers.append(mk)
            for i, k in enumerate(np.nonzero(view)[0]):
                mk = Marker()
                mk.header = m.header
                mk.header.frame_id = "base_link"
                mk.ns, mk.id, mk.type = "gt", i, 3
                mk.pose.position.x, mk.pose.position.y, mk.pose.position.z = float(gt_b[k, 0]), float(gt_b[k, 1]), 0.17
                mk.pose.orientation.w = 1.0
                mk.scale.x = mk.scale.y = 0.30
                mk.scale.z = 0.34
                mk.color.g, mk.color.a = 1.0, 0.35
                arr.markers.append(mk)
            pub_gt.publish(arr)

    def lm_none():
        return lidar_mount() is None

    node.create_subscription(ConeArray, "/ac/ground_truth/cones", on_gt, tl)
    node.create_subscription(Odometry, "/ac/ground_truth/ego/odom", on_odom,
                             QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(TFMessage, "/tf_static", on_tf, tl)
    node.create_subscription(String, "/ac/sensors/config", on_cfg, QoSProfile(
        depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    for src, topic in sources.items():
        node.create_subscription(ConeArray, topic, lambda m, s=src, tp=topic: on_cones(s, tp, m),
                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT))
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else None
    try:
        while rclpy.ok() and (t_end is None or time.monotonic() < t_end):
            rclpy.spin_once(node, timeout_sec=0.02)
    except KeyboardInterrupt:
        pass
    finally:
        fout.close()
        s = summarize(rows)
        out_path.with_suffix(".summary.json").write_text(json.dumps(s, indent=1))
        print(json.dumps(s), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


def deque_twist():
    from collections import deque
    return deque(maxlen=50)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    lv = sub.add_parser("live")
    lv.add_argument("--sources", required=True, help="name=topic,... (ConeArray, base_link)")
    lv.add_argument("--lidar", default="L20")
    lv.add_argument("--viz", default="deskew", help="the source whose stamps the GT markers follow")
    lv.add_argument("--az", type=float, default=55.0, help="evaluation sector, deg either side of the LiDAR x axis")
    lv.add_argument("--max-range", type=float, default=40.0)
    lv.add_argument("--gate", type=float, default=0.5)
    lv.add_argument("--out", default="data/notes/l2/shadow.jsonl")
    lv.add_argument("--seconds", type=float, default=0.0)
    sm = sub.add_parser("summarize")
    sm.add_argument("jsonl")
    a = ap.parse_args(argv)
    if a.cmd == "live":
        return live(a)
    rows = [json.loads(ln) for ln in Path(a.jsonl).read_text().splitlines() if ln.strip()]
    print(json.dumps(summarize(rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
