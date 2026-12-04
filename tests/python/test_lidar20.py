"""The 20 Hz rotating LiDAR path as it runs on the car: raw sweep -> lidar_deskew.py (odometry pose history) ->
perception_node.py --source lidar (ground removal, grid clustering, cone check) -> ConeArray, on an isolated ROS
domain.

The sweeps are an ideal rotating sensor (perception_sim.rotating_sweep: every column ray-cast from the car's pose at
that column's time, 1024 columns / 50 ms, 32 rings, the front 180 deg) on two motions: Acceleration at 20 m/s and the
Skidpad ring at 11 m/s, 1.2 rad/s. The odometry is the same trajectory at 100 Hz. Physics sets the bounds: during
the 25 ms the sector takes the car moves 0.5 m (Accel) and turns 1.7 deg (Skidpad), so a cone's position in the
undeskewed cloud is off by the sensor's motion between the cloud stamp and that cone's column time (d_pred, from
the cone's azimuth). Deskewed: within the detector's own error (p95 8 cm). Not deskewed: the error is that motion
(median err / d_pred > 0.6). Every node must stay up for the whole run and exit cleanly.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

import perception_sim as S  # noqa: E402

HAVE_ROS = all(importlib.util.find_spec(m) is not None for m in ("rclpy", "ac_msgs", "nav_msgs", "sensor_msgs"))
DOMAIN = "59"
MOUNT = S.Mount((0.45, 0.0, 1.12), (0.0, 0.0, 0.0))
SPEC = S.RotatingSpec()
T0 = {"accel": 1000.0, "skidpad": 2000.0}      # stamp clock of each scenario (s)
N_SCANS = 16


def trajectory(kind: str):
    if kind == "accel":
        v, w, x0, y0 = 20.0, 0.0, -10.0, 0.0
    else:
        v, w, x0, y0 = 11.0, 1.2, 0.0, 0.0          # left skidpad circle, centre (0, 9.17)

    def pose_at(t):
        t = np.asarray(t, float)
        if w == 0.0:
            return x0 + v * t, y0 + 0.0 * t, 0.0 * t
        return x0 + v / w * np.sin(w * t), y0 + v / w * (1.0 - np.cos(w * t)), w * t
    return v, w, pose_at, (S.accel_scene() if kind == "accel" else S.skidpad_scene())


def gt_in_base(cones, pose_at, t):
    x, y, yaw = (float(q) for q in pose_at(t))
    c, s = math.cos(yaw), math.sin(yaw)
    w = np.array([[k.x, k.y] for k in cones])
    return np.column_stack([c * (w[:, 0] - x) + s * (w[:, 1] - y), -s * (w[:, 0] - x) + c * (w[:, 1] - y)])


def column_time(xy_base: np.ndarray) -> np.ndarray:
    """Time after the revolution start of the column that sees base_link point xy (the LiDAR is not rotated)."""
    az = np.degrees(np.arctan2(xy_base[:, 1] - MOUNT.t[1], xy_base[:, 0] - MOUNT.t[0]))
    c = np.round((180.0 - az) / 360.0 * SPEC.columns_per_rev) % SPEC.columns_per_rev
    return c * SPEC.period_s / SPEC.columns_per_rev


@pytest.mark.slow
@pytest.mark.skipif(not HAVE_ROS, reason="needs the ROS 2 Python packages (pixi env)")
def test_rotating_lidar_deskew_chain(tmp_path):
    import rclpy
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import TransformStamped
    from nav_msgs.msg import Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2, PointField
    from std_msgs.msg import Header, String
    from tf2_msgs.msg import TFMessage
    from ac_msgs.msg import ConeArray

    from lidar_deskew import array_to_cloud

    # sweeps first (ray casting is the slow part), published in real time below
    scans = []
    for kind in ("accel", "skidpad"):
        _, _, pose_at, cones = trajectory(kind)
        for k in range(N_SCANS):
            t_rev = 0.1 + k * SPEC.period_s
            scans.append((kind, t_rev, S.rotating_sweep(cones, pose_at, t_rev, MOUNT, SPEC)))

    iso = {"ROS_DOMAIN_ID": DOMAIN}      # default transports (shared memory): 0.4 MB clouds, as on the game graph
    assert iso["ROS_DOMAIN_ID"] != "43"
    saved = {k: os.environ.get(k) for k in iso}
    os.environ.update(iso)
    env = {**os.environ, **iso}
    ns = f"/l2test{os.getpid()}"
    py, laplab = sys.executable, REPO / "apps" / "laplab"
    run_s = "40"
    procs = {
        "deskew": [py, str(laplab / "lidar_deskew.py"), "--cloud", f"{ns}/raw", "--out", f"{ns}/deskewed",
                   "--odom", f"{ns}/odom", "--seconds", run_s, "--stats-out", str(tmp_path / "deskew.json")],
        "cones_deskewed": [py, str(laplab / "perception_node.py"), "--source", "lidar", "--lidar", "L20",
                           "--cloud-topic", f"{ns}/deskewed", "--topic", f"{ns}/cones_d", "--no-camera",
                           "--deskew", "none", "--hz", "30", "--seconds", run_s],
        "cones_raw": [py, str(laplab / "perception_node.py"), "--source", "lidar", "--lidar", "L20",
                      "--cloud-topic", f"{ns}/raw", "--topic", f"{ns}/cones_r", "--no-camera", "--deskew", "none",
                      "--hz", "30", "--seconds", run_s],
    }
    running = {k: subprocess.Popen(v, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
               for k, v in procs.items()}
    got: dict[str, list] = {"d": [], "r": []}
    rclpy.init()
    node = rclpy.create_node("l2_lidar_feed")
    try:
        tl = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        p_tf = node.create_publisher(TFMessage, "/tf_static", tl)
        p_cfg = node.create_publisher(String, "/ac/sensors/config", QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        p_odom = node.create_publisher(Odometry, f"{ns}/odom", QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        p_raw = node.create_publisher(PointCloud2, f"{ns}/raw", QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))
        for key, topic in (("d", f"{ns}/cones_d"), ("r", f"{ns}/cones_r")):
            node.create_subscription(ConeArray, topic, lambda m, key=key: got[key].append(m),
                                     QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        ts = TransformStamped()
        ts.header.frame_id, ts.child_frame_id = "base_link", "lidar20_link"
        ts.transform.translation.x, ts.transform.translation.z = float(MOUNT.t[0]), float(MOUNT.t[2])
        ts.transform.rotation.w = 1.0
        p_tf.publish(TFMessage(transforms=[ts]))
        p_cfg.publish(String(data=json.dumps({"camera_stamp": "capture", "lidars": [
            {"name": "L20", "frame_id": "lidar20_link", "columns_per_rev": SPEC.columns_per_rev, "rings": SPEC.rings,
             "min_elev_deg": SPEC.min_elev_deg, "max_elev_deg": SPEC.max_elev_deg, "scan_period_s": SPEC.period_s,
             "stamp": "revolution_start"}]})))

        def stamp(t: float) -> Time:
            ns_ = int(round(t * 1e9))
            return Time(sec=ns_ // 1_000_000_000, nanosec=ns_ % 1_000_000_000)

        def spin(s: float):
            end = time.monotonic() + s
            while time.monotonic() < end:
                rclpy.spin_once(node, timeout_sec=0.005)

        # wait for the nodes' subscriptions (DDS discovery), then each scenario in real time
        t_wait = time.monotonic() + 30.0
        while time.monotonic() < t_wait and (p_raw.get_subscription_count() < 2 or p_odom.get_subscription_count() < 1):
            spin(0.1)
            assert all(p.poll() is None for p in running.values()), "a node exited during start-up"
        assert p_raw.get_subscription_count() >= 2 and p_odom.get_subscription_count() >= 1
        spin(1.0)
        def play(kind: str, t0: float, n: int):
            """The first n scans of `kind` with stamps t0 + t, odometry at 100 Hz, in real time."""
            _, _, pose_at, _ = trajectory(kind)
            todo = [(k, t0 + t, pts) for k, t, pts in scans if k == kind][:n]
            wall0 = time.monotonic()
            next_odom = 0.0
            while todo:
                t_sim = time.monotonic() - wall0
                while next_odom <= t_sim:
                    x, y, yaw = (float(q) for q in pose_at(next_odom))
                    o = Odometry()
                    o.header.stamp, o.header.frame_id, o.child_frame_id = stamp(t0 + next_odom), "world", "base_link"
                    o.pose.pose.position.x, o.pose.pose.position.y = x, y
                    o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
                    p_odom.publish(o)
                    next_odom += 0.01
                # a cloud goes out once its last column is past (+ 5 ms, as a relay would)
                while todo and t0 + t_sim >= todo[0][1] + float(todo[0][2][:, 6].max()) + 0.005:
                    _, t_rev, pts = todo.pop(0)
                    p_raw.publish(array_to_cloud(PointCloud2, PointField, Header(stamp=stamp(t_rev), frame_id="lidar20_link"), pts))
                spin(0.002)
            spin(0.6)

        # warm-up (not evaluated): until both cone nodes have the mount, the config and their imports
        for i in range(8):
            play("accel", 500.0 + 10.0 * i, 6)
            if got["d"] and got["r"]:
                break
        assert got["d"] and got["r"], "the cone nodes never answered"
        got["d"].clear(), got["r"].clear()
        for kind in ("accel", "skidpad"):
            play(kind, T0[kind], N_SCANS)
        for name, p in running.items():
            assert p.poll() is None, f"{name} exited early:\n{p.stdout.read()}"
    finally:
        node.destroy_node()
        rclpy.shutdown()
        logs = {}
        for name, p in running.items():
            try:
                logs[name] = p.communicate(timeout=60)[0]
            except subprocess.TimeoutExpired:
                p.terminate()
                logs[name] = p.communicate(timeout=10)[0]
            (tmp_path / f"{name}.log").write_text(logs[name] or "")
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    for name, p in running.items():
        assert p.returncode == 0, f"{name} failed ({p.returncode}):\n{logs[name][-3000:]}"

    def errors(msgs, deskewed: bool):
        out = {"accel": [], "skidpad": []}
        for m in msgs:
            t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            kind = "accel" if t < 1500.0 else "skidpad"
            _, _, pose_at, cones = trajectory(kind)
            ts = t - T0[kind]
            gt = gt_in_base(cones, pose_at, ts)
            for c in m.cones:
                p = np.array([c.position.x, c.position.y])
                d = np.linalg.norm(gt - p, axis=1)
                j = int(np.argmin(d))
                if d[j] > 1.2:
                    continue
                # predicted distortion: the sensor's motion from the stamp to this cone's column time
                # (the cone in base_link at its column time vs at the stamp)
                t_col = ts + float(column_time(gt[j:j + 1])[0])
                d_pred = float(np.linalg.norm(gt_in_base(cones[j:j + 1], pose_at, t_col)[0] - gt[j]))
                out[kind].append((d[j], d_pred))
        return {k: np.array(v).reshape(-1, 2) for k, v in out.items()}

    ed, er = errors(got["d"], True), errors(got["r"], False)
    for kind in ("accel", "skidpad"):
        e_d, e_r = ed[kind], er[kind]
        assert len(e_d) > 10 * 8 and len(e_r) > 10 * 8, (kind, len(e_d), len(e_r), len(got["d"]), len(got["r"]),
                                                         {k: [ln for ln in v.splitlines() if ln.startswith("final")] for k, v in logs.items()})
        # deskewed: the detector's own error (p95 of the static case is ~5-7 cm at these ranges)
        assert np.percentile(e_d[:, 0], 95) < 0.08, (kind, np.percentile(e_d[:, 0], 95))
        # not deskewed: off by the sensor's motion between the stamp and the cone's column time
        big = e_r[:, 1] > 0.1
        assert big.sum() > 20 and np.median(e_r[big, 0] / e_r[big, 1]) > 0.6, (kind, np.median(e_r[big, 0] / e_r[big, 1]))
    stats = json.loads((tmp_path / "deskew.json").read_text())
    assert stats["scans"] >= 2 * N_SCANS - 2 and stats["extrapolated"] == 0, stats
