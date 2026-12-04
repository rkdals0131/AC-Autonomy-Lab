"""LiDAR deskew from a pose history (real-car transferable): every point of a rotating sweep, measured from the
sensor pose of its own time, into the sensor frame of one reference time.

    buf = PoseBuffer()                                   # stamp-ordered base_link poses (odometry)
    buf.add(t, pos_xyz, quat_xyzw)                       # every odom message (estimated or GT)
    gyro = GyroBuffer()                                  # optional: IMU angular rate (base axes) for the rotation
    out, t_ref, info = deskew_scan(pts, stamp, buf, mount, gyro=gyro)

Points: (N, 7) as perception_data.cloud_to_array (x, y, z, range, ring, intensity, time s after `stamp`), in the
LiDAR frame at their own time. The reference time is the newest point time (the sweep's last column, so a consumer
gets the freshest geometry; the stamp of the deskewed cloud). Per distinct point time (one per column) the base pose
is interpolated from the buffer: position linearly, rotation by slerp (SE(3) when the odometry carries roll /
pitch). With a GyroBuffer the rotation between a column time and the reference time is the integrated gyro instead
(roll / pitch rates on a planar odometry; LIO style); the translation stays the odometry's. Beyond the newest odom
sample the pose is extrapolated with the last velocity and yaw rate (flagged in info); the node waits a bounded
time for odometry that covers the scan before doing that.

The ROS node:

  pixi run python apps/laplab/lidar_deskew.py [--lidar L20] [--odom /ac/estimation/odom] [--imu /ac/imu/data_raw]
      [--out /ac/lidar/L20/deskewed] [--max-wait-ms 60] [--seconds 0]

subscribes /ac/lidar/<name>/points (best effort), the odometry (nav_msgs/Odometry, pose of base_link), /tf_static
(the LiDAR mount) and with --imu the IMU, and publishes the deskewed cloud (same fields; `time` 0, stamp = reference
time, frame = the LiDAR frame) on --out. A scan waits until an odom sample at or after its last point time arrives,
at most --max-wait-ms after it came in (then extrapolated). Stats (/ac/viz/lidar/deskew_stats, std_msgs/String JSON;
--stats-out at exit): wait, deskew time, extrapolated scans, the pose span a scan covers.
"""
from __future__ import annotations

import os

# One BLAS thread: the per-scan arrays are small, and several numpy nodes with a thread pool each (16 threads that
# spin between calls) starve each other: detection 7 ms alone, seconds with three nodes (docs/17 section 11).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


# ----------------------------------------------------------------------------------------------- rotations
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(..., 4) xyzw -> (..., 3, 3)."""
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def slerp(q0: np.ndarray, q1: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Row-wise slerp of (N, 4) quaternions by fractions a (N,)."""
    d = np.sum(q0 * q1, axis=1)
    q1 = np.where(d[:, None] < 0, -q1, q1)
    d = np.abs(d)
    th = np.arccos(np.clip(d, -1.0, 1.0))
    s = np.sin(th)
    small = s < 1e-6
    w0 = np.where(small, 1.0 - a, np.sin((1.0 - a) * th) / np.where(small, 1.0, s))
    w1 = np.where(small, a, np.sin(a * th) / np.where(small, 1.0, s))
    q = w0[:, None] * q0 + w1[:, None] * q1
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def rotvec_to_mat(r: np.ndarray) -> np.ndarray:
    """(N, 3) rotation vectors -> (N, 3, 3) (Rodrigues)."""
    r = np.asarray(r, float).reshape(-1, 3)
    th = np.linalg.norm(r, axis=1)
    k = r / np.where(th > 1e-12, th, 1.0)[:, None]
    K = np.zeros((len(r), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K[:, 1, 0], K[:, 2, 0], K[:, 2, 1] = k[:, 2], -k[:, 1], k[:, 0]
    s, c = np.sin(th)[:, None, None], np.cos(th)[:, None, None]
    return np.eye(3)[None] + s * K + (1 - c) * (K @ K)


# ----------------------------------------------------------------------------------------------- buffers
class PoseBuffer:
    """Stamp-ordered base_link poses in a world / odom frame (seconds, xyz, quaternion xyzw)."""

    def __init__(self, horizon_s: float = 2.0):
        self.horizon_s = horizon_s
        self.t: list[float] = []
        self.p: list[np.ndarray] = []
        self.q: list[np.ndarray] = []

    def add(self, t: float, pos, quat) -> None:
        if self.t and t <= self.t[-1]:
            if t < self.t[-1] - 1.0:            # the clock went back (a reset / teleport): start over
                self.clear()
            else:
                return                           # out of order / duplicate: keep stamp order
        self.t.append(float(t))
        self.p.append(np.asarray(pos, float))
        self.q.append(np.asarray(quat, float))
        while len(self.t) > 2 and self.t[0] < t - self.horizon_s:
            del self.t[0], self.p[0], self.q[0]

    def clear(self) -> None:
        self.t.clear(), self.p.clear(), self.q.clear()

    @property
    def newest(self) -> float | None:
        return self.t[-1] if self.t else None

    def covers(self, t0: float, t1: float) -> bool:
        return bool(self.t) and self.t[0] <= t0 and self.t[-1] >= t1

    def poses(self, ts: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
        """Poses at times ts (M,): rotation (M, 3, 3), position (M, 3), and how many were extrapolated (outside
        the buffer: constant velocity and yaw rate from the newest / oldest two samples)."""
        ts = np.asarray(ts, float)
        T = np.asarray(self.t)
        P = np.asarray(self.p)
        Q = np.asarray(self.q)
        if len(T) == 1:
            return np.repeat(quat_to_mat(Q[:1]), len(ts), 0), np.repeat(P[:1], len(ts), 0), int(len(ts))
        i = np.clip(np.searchsorted(T, ts, side="right") - 1, 0, len(T) - 2)
        a = (ts - T[i]) / np.maximum(T[i + 1] - T[i], 1e-9)
        inside = (a >= -1e-9) & (a <= 1.0 + 1e-9)
        pos = P[i] + a[:, None] * (P[i + 1] - P[i])
        R = quat_to_mat(slerp(Q[i], Q[i + 1], np.clip(a, 0.0, 1.0)))
        out = ~inside
        if out.any():
            # beyond the ends: rotate by the end segment's angular rate (about its own axis), a in (-inf, inf)
            R0, R1 = quat_to_mat(Q[i[out]]), quat_to_mat(Q[i[out] + 1])
            dR = np.einsum("nji,njk->nik", R0, R1)                  # R0^T R1 (body frame increment)
            ang = _mat_to_rotvec(dR) * a[out][:, None]
            R[out] = R0 @ rotvec_to_mat(ang)
        return R, pos, int(out.sum())


def _mat_to_rotvec(R: np.ndarray) -> np.ndarray:
    tr = np.clip((np.trace(R, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    th = np.arccos(tr)
    v = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    s = np.sin(th)
    k = np.where(s[:, None] > 1e-9, v / (2 * np.where(s > 1e-9, s, 1.0))[:, None], 0.5 * v)
    return k * np.where(s > 1e-9, th, 1.0)[:, None]


class GyroBuffer:
    """Stamp-ordered angular rates (base_link axes, rad/s). rel_rot(ts, t_ref): the rotation from base at t_ref to
    base at each ts (trapezoidal integration of the rate between them)."""

    def __init__(self, horizon_s: float = 2.0):
        self.horizon_s = horizon_s
        self.t: deque = deque()
        self.w: deque = deque()

    def add(self, t: float, w) -> None:
        if self.t and t <= self.t[-1]:
            if t < self.t[-1] - 1.0:
                self.t.clear(), self.w.clear()
            else:
                return
        self.t.append(float(t))
        self.w.append(np.asarray(w, float))
        while len(self.t) > 2 and self.t[0] < t - self.horizon_s:
            self.t.popleft(), self.w.popleft()

    @property
    def newest(self) -> float | None:
        return self.t[-1] if self.t else None

    def rel_rot(self, ts: np.ndarray, t_ref: float) -> np.ndarray:
        T = np.asarray(self.t)
        W = np.asarray(self.w)
        ts = np.asarray(ts, float)
        lo, hi = min(float(ts.min()), t_ref), max(float(ts.max()), t_ref)
        # integration grid: the samples inside [lo, hi] plus the query times; rate linear between samples
        grid = np.unique(np.concatenate([T[(T > lo) & (T < hi)], ts, [t_ref]]))
        wg = np.stack([np.interp(grid, T, W[:, k]) for k in range(3)], axis=1) if len(T) > 1 \
            else np.repeat(W[:1], len(grid), 0)
        R = np.empty((len(grid), 3, 3))
        j_ref = int(np.searchsorted(grid, t_ref))
        R[j_ref] = np.eye(3)
        steps = rotvec_to_mat(0.5 * (wg[1:] + wg[:-1]) * np.diff(grid)[:, None])   # base(k) -> base(k+1)
        for j in range(j_ref + 1, len(grid)):
            R[j] = R[j - 1] @ steps[j - 1]
        for j in range(j_ref - 1, -1, -1):
            R[j] = R[j + 1] @ steps[j].T
        return R[np.searchsorted(grid, ts)]


# ----------------------------------------------------------------------------------------------- deskew
def deskew_scan(pts: np.ndarray, stamp: float, buf: PoseBuffer, mount, gyro: GyroBuffer | None = None,
                t_ref: float | None = None, t_col: int = 6) -> tuple[np.ndarray, float, dict]:
    """pts (N, >=7) in the LiDAR frame at their own times (stamp + pts[:, t_col]) -> the same points in the LiDAR
    frame at t_ref (default: the newest point time), `time` column zeroed. mount: perception_sim.Mount-like (R, t:
    LiDAR -> base_link). Returns (points, t_ref, info)."""
    pts = np.asarray(pts, np.float64)
    out = pts.copy()
    if len(pts) == 0 or not buf.t:
        return out.astype(np.float32), float(stamp if t_ref is None else t_ref), {"extrapolated": 0, "columns": 0}
    tt = pts[:, t_col]
    t_ref = float(stamp + tt.max()) if t_ref is None else float(t_ref)
    uniq, inv = np.unique(tt, return_inverse=True)
    ts = stamp + uniq
    R_all, p_all, n_ext = buf.poses(np.append(ts, t_ref))
    Rw, pw = R_all[:-1], p_all[:-1]                 # base at column times, in the world
    Rr, pr = R_all[-1], p_all[-1]                   # base at t_ref
    # base(t_ref) <- base(t_i): rotation and translation
    if gyro is not None and gyro.t:
        Rrel = gyro.rel_rot(ts, t_ref)               # base(t_ref) <- base(t_i) from the gyro
    else:
        Rrel = np.einsum("ji,njk->nik", Rr, Rw)      # Rr^T Rw
    trel = (pw - pr) @ Rr                            # Rr^T (pw - pr)
    Rm, tm = np.asarray(mount.R, float), np.asarray(mount.t, float)
    # sensor(t_ref) <- sensor(t_i) = M^-1 * base(t_ref)<-base(t_i) * M
    A = np.einsum("ji,njk,kl->nil", Rm, Rrel, Rm)                    # Rm^T Rrel Rm
    b = np.einsum("ji,nj->ni", Rm, np.einsum("nij,j->ni", Rrel, tm) + trel - tm)
    q = pts[:, :3]
    out[:, :3] = np.einsum("nij,nj->ni", A[inv], q) + b[inv]
    out[:, 3] = np.linalg.norm(out[:, :3], axis=1)
    out[:, t_col] = 0.0
    info = {"extrapolated": n_ext, "columns": int(len(uniq)), "span_s": float(uniq.max() - uniq.min()),
            "ref_after_odom_s": float(t_ref - buf.t[-1])}
    return out.astype(np.float32), t_ref, info


# ----------------------------------------------------------------------------------------------- ROS node
def array_to_cloud(msg_cls, field_cls, header, pts: np.ndarray):
    """(N, 7) -> PointCloud2 with the relay's layout (x y z range ring time, point_step 24)."""
    m = msg_cls()
    m.header = header
    m.height, m.width = 1, int(len(pts))
    m.is_bigendian, m.is_dense = False, True
    for name, off, dt in (("x", 0, 7), ("y", 4, 7), ("z", 8, 7), ("range", 12, 7), ("ring", 16, 4), ("time", 20, 7)):
        f = field_cls()
        f.name, f.offset, f.datatype, f.count = name, off, dt, 1
        m.fields.append(f)
    m.point_step = 24
    m.row_step = 24 * m.width
    rec = np.zeros(len(pts), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("range", "<f4"), ("ring", "<u2"),
                                     ("pad", "<u2"), ("time", "<f4")])
    if len(pts):
        rec["x"], rec["y"], rec["z"], rec["range"] = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
        rec["ring"] = pts[:, 4].astype(np.uint16)
        rec["time"] = pts[:, 6]
    m.data = rec.tobytes()
    return m


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lidar", default="L20")
    ap.add_argument("--cloud", default="", help="input cloud topic (default /ac/lidar/<lidar>/points)")
    ap.add_argument("--out", default="", help="output topic (default /ac/lidar/<lidar>/deskewed)")
    ap.add_argument("--odom", default="/ac/estimation/odom",
                    help="pose input (/ac/estimation/odom, or /ac/ground_truth/ego/odom for evaluation)")
    ap.add_argument("--imu", default="", help="IMU topic: rotation within the sweep from its gyro (e.g. /ac/imu/data_raw)")
    ap.add_argument("--max-wait-ms", type=float, default=60.0,
                    help="wait at most this long (wall) for odom covering the scan's last column, then extrapolate")
    ap.add_argument("--stats-s", type=float, default=5.0)
    ap.add_argument("--stats-out", default="")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--below-normal", action="store_true")
    a = ap.parse_args(argv)
    if a.below_normal:
        from lowprio import below_normal
        below_normal()
    cloud_topic = a.cloud or f"/ac/lidar/{a.lidar}/points"
    out_topic = a.out or f"/ac/lidar/{a.lidar}/deskewed"

    import rclpy
    from builtin_interfaces.msg import Time
    from nav_msgs.msg import Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage

    from perception_data import _FixedMount, cloud_to_array
    from perception_sim import quat_to_rot

    rclpy.init()
    node = rclpy.create_node("lidar_deskew")
    be = QoSProfile(depth=4, reliability=ReliabilityPolicy.BEST_EFFORT)
    tl = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(PointCloud2, out_topic, QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
    pub_stats = node.create_publisher(String, "/ac/viz/lidar/deskew_stats", QoSProfile(depth=1))
    buf, gyro = PoseBuffer(), (GyroBuffer() if a.imu else None)
    st = {"tf": {}, "pending": deque(), "n": 0, "ext": 0, "dropped": 0, "wait": deque(maxlen=600),
          "proc": deque(maxlen=600), "span": deque(maxlen=600), "age": deque(maxlen=600)}

    def sec(stamp) -> float:
        return stamp.sec + stamp.nanosec * 1e-9

    def on_tf(m):
        for ts in m.transforms:
            tr, q = ts.transform.translation, ts.transform.rotation
            st["tf"][ts.child_frame_id] = (ts.header.frame_id, np.array([tr.x, tr.y, tr.z]), (q.x, q.y, q.z, q.w))

    def mount(frame: str):
        R, t, f = np.eye(3), np.zeros(3), frame
        while f != "base_link":
            if f not in st["tf"]:
                return None
            parent, tt, q = st["tf"][f]
            Rq = quat_to_rot(*q)
            R, t = Rq @ R, Rq @ t + tt
            f = parent
        return _FixedMount(R, t)

    def on_odom(m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        buf.add(sec(m.header.stamp), (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))

    def on_imu(m):
        w = m.angular_velocity          # imu_link; rotated into base_link with its mount
        mt = mount(m.header.frame_id) if m.header.frame_id else None
        v = np.array([w.x, w.y, w.z])
        gyro.add(sec(m.header.stamp), mt.R @ v if mt is not None else v)

    def on_cloud(m):
        st["pending"].append((m, time.monotonic()))
        while len(st["pending"]) > 3:            # never fall behind: the oldest scan goes
            st["pending"].popleft()
            st["dropped"] += 1

    node.create_subscription(TFMessage, "/tf_static", on_tf, tl)
    node.create_subscription(Odometry, a.odom, on_odom, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    if a.imu:
        node.create_subscription(Imu, a.imu, on_imu, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(PointCloud2, cloud_topic, on_cloud, be)

    def process():
        while st["pending"]:
            m, t_in = st["pending"][0]
            mt = mount(m.header.frame_id)
            if mt is None or not buf.t:
                if time.monotonic() - t_in > 1.0:
                    st["pending"].popleft()
                    st["dropped"] += 1
                    continue
                return
            stamp = sec(m.header.stamp)
            pts = cloud_to_array(m)
            t_last = stamp + (float(pts[:, 6].max()) if len(pts) else 0.0)
            waited = time.monotonic() - t_in
            if buf.newest < t_last and waited < a.max_wait_ms * 1e-3:
                return                               # odom of the last column not here yet
            st["pending"].popleft()
            t0 = time.perf_counter()
            out, t_ref, info = deskew_scan(pts, stamp, buf, mt, gyro=gyro)
            ns = int(round(t_ref * 1e9))
            hdr = m.header
            hdr.stamp = Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
            pub.publish(array_to_cloud(PointCloud2, PointField, hdr, out))
            st["n"] += 1
            st["ext"] += int(info["extrapolated"] > 0)
            st["wait"].append(1e3 * waited)
            st["proc"].append(1e3 * (time.perf_counter() - t0))
            st["span"].append(1e3 * info.get("span_s", 0.0))

    def summary() -> dict:
        def pc(v):
            v = np.asarray(v, float)
            return {"p50": round(float(np.median(v)), 2), "p95": round(float(np.percentile(v, 95)), 2)} if len(v) else None
        return {"scans": st["n"], "extrapolated": st["ext"], "dropped": st["dropped"], "wait_ms": pc(st["wait"]),
                "deskew_ms": pc(st["proc"]), "sweep_span_ms": pc(st["span"]), "odom": a.odom,
                "gyro": bool(a.imu)}

    def report():
        s = summary()
        pub_stats.publish(String(data=json.dumps(s)))
        print(json.dumps(s), flush=True)

    node.create_timer(0.002, process)
    node.create_timer(a.stats_s, report)
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else None
    try:
        while rclpy.ok() and (t_end is None or time.monotonic() < t_end):
            rclpy.spin_once(node, timeout_sec=0.01)
    except KeyboardInterrupt:
        pass
    finally:
        s = summary()
        if a.stats_out:
            Path(a.stats_out).write_text(json.dumps(s, indent=1))
        print("final " + json.dumps(s), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
