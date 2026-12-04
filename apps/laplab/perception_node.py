"""Real-time cone detection node: the hoop LiDAR cone detector (+ camera colour) -> ac_msgs/ConeArray.

  pixi run python apps/laplab/perception_node.py [--source front|lidar] [--topic /ac/perception/cones]
      [--cam-model data/recordings/perception/cam/m2/cone_cam.onnx] [--clf <perception_color JSON>]
      [--hz 10] [--stats-out <json>] [--seconds 0]

Sources:
  front  C_FRONT depth (+ RGB): a 64-beam rotating LiDAR at the main hoop emulated from the depth image
         (perception_sim.emulate_lidar 'os1_64', sweep motion distortion from the car's twist), the
         'hoop_real' detector of docs/17 (deskew with the twist). Works with the default rig: the relay renders
         C_FRONT depth while someone subscribes. No relay change.
  lidar  the relay's /ac/lidar/<name>/points (sensor_mount_variant 'hoop' puts L_NOSE at the hoop with a
         sweep time field); the detector's resolution is taken from the cloud (rings, samples), or for a rotating
         column LiDAR (variant 'lidar20', L20) from its /ac/sensors/config entry (360 deg / columns, ring spacing).
         --cloud-topic reads another cloud of that LiDAR, e.g. lidar_deskew.py's /ac/lidar/L20/deskewed (its
         `time` is 0, so the constant-twist deskew is a no-op); --deskew none skips the twist deskew.
--markers publishes the clusters for Foxglove (/ac/viz/lidar/clusters, MarkerArray in base_link at the scan stamp):
accepted cones as cylinders in their colour (grey = unknown) with "id n=<points>", rejected clusters as small red
cubes with the reason (radius / top / n_pts) and point count.
Colour: the camera net (perception_cam, ONNX, on C_FRONT RGB; LiDAR + camera fusion with its ghost rejection),
else / for the detections no camera box took the HSV patch classifier (--clf), else unknown.

The output stamp is the scan's render time: an older relay (no "camera_stamp": "capture" in /ac/sensors/config)
stamps one game frame late, so the node subtracts 1/60 s then (consumers need not know).
Output (default /ac/perception/cones: the relay's virtual detector owns /ac/sensing/cones while its preset has
cone_detector.enabled; --topic /ac/sensing/cones once that is off): header.stamp = the scan's capture stamp
(the relay stamps sensors at render time), frame_id base_link, Cone.color 1 blue / 2 yellow / 3 orange /
4 orange large / 0 unknown, position in base_link (z 0 = ground), confidence = detector score,
covariance_xy from the range (1.5 cm + 0.2 %).
Processing keeps the newest frame: at most --hz scans per second; frames that arrive while a scan is processed
are dropped (counted). Stats (/ac/perception/stats, std_msgs/String JSON, every --stats-s, and --stats-out at
exit): processed rate, processing time per stage (p50 / p95), the scan's age when published (newest
/ac/vehicle/state stamp - scan stamp: render -> relay -> node -> publish), drops.
The core (`ConePipeline`) is plain numpy (tested on bag frames, docs/17 section 10).
"""
from __future__ import annotations

import os

# One BLAS thread: the per-scan arrays are small, and several numpy nodes with a thread pool each (16 threads that
# spin between calls) starve each other: detection 7 ms alone, seconds with three nodes (docs/17 section 11).
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import json
import math
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import perception_lidar as L  # noqa: E402
import perception_sim as S  # noqa: E402

SELF_BOX = (-0.6, 2.5, 0.8)             # as perception_bench.SELF_BOX
COLOR_OF_CLASS = {0: 1, 1: 2, 2: 3, 3: 4}   # perception_cam / perception_color class -> Cone.color


def front_detector_cfg() -> L.DetectorCfg:
    """perception_bench 'hoop_real' (os1_64 emulated at the hoop)."""
    return L.DetectorCfg(az_res_deg=0.35, el_res_deg=45.0 / 63.0, h_min_m=0.06, self_box=SELF_BOX)


def cloud_detector_cfg(pts: np.ndarray, hfov_deg: float = 100.0, res: tuple | None = None) -> L.DetectorCfg:
    """Resolution from a relay cloud: rings = distinct ring ids, samples per ring over hfov_deg; res = (azimuth,
    elevation) deg per column / ring when the sensor says it (a rotating column LiDAR's config entry)."""
    if res is not None:
        return L.DetectorCfg(az_res_deg=res[0], el_res_deg=res[1], self_box=SELF_BOX)
    rings = np.unique(pts[:, 4]) if len(pts) else np.arange(16)
    n_r = max(2, len(rings))
    per_ring = max(2, int(round(len(pts) / n_r))) if len(pts) else 320
    el = np.degrees(np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1]))) if len(pts) else np.array([-12.0, 8.0])
    span = float(np.percentile(el, 99.5) - np.percentile(el, 0.5)) if len(el) > 10 else 20.0
    return L.DetectorCfg(az_res_deg=hfov_deg / (per_ring - 1), el_res_deg=max(0.3, span / (n_r - 1)),
                         self_box=SELF_BOX)


def sensor_twist(v_base, w_base, mount_t) -> tuple[float, float, float]:
    """Planar twist of a sensor at mount_t (base_link) from the base velocity / angular velocity."""
    v0, v1, wz = float(v_base[0]), float(v_base[1]), float(w_base[2])
    return v0 - wz * float(mount_t[1]), v1 + wz * float(mount_t[0]), wz


HSV_MIN_PROB = 0.8     # docs/17 section 10.9: below it the HSV fallback says unknown (one unknown vote in the map)


class ConePipeline:
    """One scan -> (xy (M,2) base_link, colour class (M,) -1..3, score (M,), timing dict ms)."""

    def __init__(self, source: str = "front", cam_model: str = "", clf_path: str = "", seed: int = 0,
                 reject_ghosts: bool = True, providers=None, hsv_min_prob: float = HSV_MIN_PROB):
        self.source = source
        self.hsv_min_prob = hsv_min_prob         # HSV fallback abstains (colour unknown) below this probability
        self.rng = np.random.default_rng(seed)
        self.spec = S.LidarSpec.model("os1_64", dropout_near=0.02, dropout_far=0.35)
        self.det = None
        self.det_key = None
        self.seed = seed
        self.reject = reject_ghosts
        self.cam_det = None
        if cam_model:
            import perception_cam as K
            self.cam_det = K.CamDetector(cam_model, providers=providers)
        self.clf = None
        if clf_path:
            import perception_color as C
            self.clf = C.ColourClassifier.load(clf_path)

    def _detector(self, cfg: L.DetectorCfg, mount) -> L.LidarConeDetector:
        key = (round(cfg.az_res_deg, 4), round(cfg.el_res_deg, 4), tuple(np.round(mount.t, 3)))
        if self.det is None or key != self.det_key:
            self.det, self.det_key = L.LidarConeDetector(cfg, mount, self.seed), key
        return self.det

    def from_depth(self, depth: np.ndarray, rgb: np.ndarray | None, cam: S.CameraModel, twist):
        t0 = time.perf_counter()
        scan = S.emulate_lidar(depth, cam, self.spec, self.rng, rgb=rgb, twist=twist)
        t1 = time.perf_counter()
        xy, cls, score, tm = self._detect(scan, front_detector_cfg(), cam.mount, twist, rgb, cam)
        return xy, cls, score, {"emulate": 1e3 * (t1 - t0), **tm}

    def from_cloud(self, pts: np.ndarray, mount, twist, rgb: np.ndarray | None = None, cam=None,
                   hfov_deg: float = 100.0, res: tuple | None = None):
        return self._detect(pts, cloud_detector_cfg(pts, hfov_deg, res), mount, twist, rgb, cam)

    def _detect(self, scan, cfg, mount, twist, rgb, cam):
        t0 = time.perf_counter()
        det = self._detector(cfg, mount)
        out = det.detect(scan, twist=twist)
        self.last = out                          # the raw detections (accepted + rejected clusters), for markers
        t1 = time.perf_counter()
        n = len(out)
        xy = np.asarray(out.xy, float).reshape(-1, 2)
        cls = np.full(n, -1)
        keep = np.ones(n, bool)
        tm = {"detect": 1e3 * (t1 - t0)}
        if n and rgb is not None and cam is not None and self.cam_det is not None:
            import perception_cam as K
            boxes = self.cam_det(rgb)
            t2 = time.perf_counter()
            cls, keep = K.fuse(xy, out.height, boxes, cam, reject_ghosts=self.reject)
            tm["camera"] = 1e3 * (t2 - t1)
            tm["fuse"] = 1e3 * (time.perf_counter() - t2)
        if n and rgb is not None and cam is not None and self.clf is not None:
            import perception_color as C
            t3 = time.perf_counter()
            for j in np.nonzero((cls < 0) & keep)[0]:
                f = C.patch_features(rgb, C.cone_box(cam, xy[j], out.height[j]))
                if f is not None:
                    k, _ = self.clf.predict(f[None], min_prob=self.hsv_min_prob)
                    cls[j] = int(k[0])
            tm["colour"] = 1e3 * (time.perf_counter() - t3)
        large = np.asarray(out.size) == "large" if n else np.zeros(0, bool)
        cls = np.where(large & (cls >= 0), 3, cls)
        score = np.asarray(getattr(out, "score", []), float).reshape(-1)
        if len(score) != n:
            score = np.ones(n)
        self.last_keep = keep
        return xy[keep], cls[keep], score[keep], tm


MARKER_RGB = {-1: (0.6, 0.6, 0.6), 0: (0.1, 0.3, 1.0), 1: (1.0, 0.85, 0.05), 2: (1.0, 0.45, 0.0), 3: (1.0, 0.3, 0.0)}


def cluster_markers(marker_cls, header, det, keep, cls, max_rejected: int = 300):
    """MarkerArray of one scan's clusters (base_link): accepted cones (cylinder + "id n=<pts>"), rejected clusters
    (red cube + reason), nearest first; the first marker clears the previous scan's."""
    out = []
    m = marker_cls()
    m.header = header
    m.action = 3                              # DELETEALL
    out.append(m)
    xy = np.asarray(det.xy, float).reshape(-1, 2)
    n_pts = np.asarray(det.n_pts).reshape(-1)
    acc = np.nonzero(keep)[0] if len(xy) else []
    for j, i in enumerate(acc):
        c = int(cls[j]) if j < len(cls) else -1
        r, g, b = MARKER_RGB.get(c, MARKER_RGB[-1])
        for kind in ("cyl", "txt"):
            m = marker_cls()
            m.header, m.ns, m.id = header, f"cone_{kind}", int(i)
            m.type = 3 if kind == "cyl" else 9    # CYLINDER / TEXT_VIEW_FACING
            m.pose.position.x, m.pose.position.y = float(xy[i, 0]), float(xy[i, 1])
            m.pose.orientation.w = 1.0
            if kind == "cyl":
                m.pose.position.z = 0.17
                m.scale.x = m.scale.y = 0.25
                m.scale.z = 0.33
                m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, 0.8
            else:
                m.pose.position.z = 0.6
                m.scale.z = 0.25
                m.text = f"{int(i)} n={int(n_pts[i])}"
                m.color.r = m.color.g = m.color.b = m.color.a = 1.0
            out.append(m)
    rej = sorted(getattr(det, "rejected_clusters", []), key=lambda q: q[0] * q[0] + q[1] * q[1])[:max_rejected]
    for k, (x, y, n, why) in enumerate(rej):
        for kind in ("box", "txt"):
            m = marker_cls()
            m.header, m.ns, m.id = header, f"rejected_{kind}", k
            m.type = 1 if kind == "box" else 9    # CUBE / TEXT_VIEW_FACING
            m.pose.position.x, m.pose.position.y = float(x), float(y)
            m.pose.orientation.w = 1.0
            if kind == "box":
                m.pose.position.z = 0.1
                m.scale.x = m.scale.y = m.scale.z = 0.15
                m.color.r, m.color.g, m.color.b, m.color.a = 0.9, 0.1, 0.1, 0.6
            else:
                m.pose.position.z = 0.4
                m.scale.z = 0.18
                m.text = f"{why} n={int(n)}"
                m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.5, 0.5, 0.8
            out.append(m)
    return out


class Stats:
    def __init__(self, window: int = 600):
        self.proc = deque(maxlen=window)
        self.stage: dict[str, deque] = {}
        self.age = deque(maxlen=window)
        self.t_pub = deque(maxlen=window)
        self.received = 0
        self.processed = 0
        self.dropped = 0
        self.cones = deque(maxlen=window)

    def add(self, proc_ms: float, stages: dict, age_ms: float | None, n: int) -> None:
        self.processed += 1
        self.proc.append(proc_ms)
        for k, v in stages.items():
            self.stage.setdefault(k, deque(maxlen=self.proc.maxlen)).append(v)
        if age_ms is not None:
            self.age.append(age_ms)
        self.t_pub.append(time.monotonic())
        self.cones.append(n)

    def summary(self) -> dict:
        def pc(a):
            a = np.asarray(a, float)
            return {"p50": round(float(np.median(a)), 2), "p95": round(float(np.percentile(a, 95)), 2)} if len(a) else None
        tp = np.asarray(self.t_pub)
        rate = (len(tp) - 1) / (tp[-1] - tp[0]) if len(tp) > 2 and tp[-1] > tp[0] else None
        return {"received": self.received, "processed": self.processed, "dropped": self.dropped,
                "rate_hz": round(rate, 2) if rate else None, "proc_ms": pc(self.proc), "age_ms": pc(self.age),
                "stages_ms": {k: pc(v) for k, v in self.stage.items()},
                "cones_per_scan": round(float(np.mean(self.cones)), 1) if self.cones else None}


def cone_array(msg_cls, cone_cls, header, xy, cls, score):
    arr = msg_cls()
    arr.header = header
    arr.header.frame_id = "base_link"
    for i in range(len(xy)):
        c = cone_cls()
        c.id = i
        c.color = COLOR_OF_CLASS.get(int(cls[i]), 0)
        c.position.x, c.position.y, c.position.z = float(xy[i, 0]), float(xy[i, 1]), 0.0
        c.confidence = float(min(1.0, max(0.0, score[i])))
        r = math.hypot(xy[i, 0], xy[i, 1])
        s2 = (0.015 + 0.002 * r) ** 2
        c.covariance_xy = [s2, 0.0, 0.0, s2]
        arr.cones.append(c)
    return arr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["front", "lidar"], default="front")
    ap.add_argument("--topic", default="/ac/perception/cones")
    ap.add_argument("--camera", default="C_FRONT")
    ap.add_argument("--lidar", default="L_NOSE")
    ap.add_argument("--lidar-hfov", type=float, default=100.0)
    ap.add_argument("--cloud-topic", default="", help="lidar source: cloud topic (default /ac/lidar/<lidar>/points)")
    ap.add_argument("--deskew", choices=["twist", "none"], default="twist",
                    help="lidar source: constant-twist deskew from /ac/vehicle/state (a cloud with a sweep time "
                         "field) or none")
    ap.add_argument("--markers", action="store_true", help="publish /ac/viz/lidar/clusters (MarkerArray)")
    ap.add_argument("--cam-model", default="")
    ap.add_argument("--clf", default="")
    ap.add_argument("--hsv-min-prob", type=float, default=HSV_MIN_PROB,
                    help="HSV fallback: below this class probability the colour is unknown")
    ap.add_argument("--no-camera", action="store_true", help="lidar source: no RGB (colour unknown)")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--stats-s", type=float, default=5.0)
    ap.add_argument("--stats-out", default="")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this many seconds (0 = until Ctrl+C)")
    ap.add_argument("--below-normal", action="store_true", help="lower the process priority (Windows)")
    a = ap.parse_args(argv)
    if a.below_normal:
        from lowprio import below_normal
        below_normal()

    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2
    from std_msgs.msg import String
    from tf2_msgs.msg import TFMessage
    from ac_msgs.msg import Cone, ConeArray, VehicleState

    from perception_data import cloud_to_array, image_to_array
    from perception_sim import quat_to_rot

    pipe = ConePipeline(a.source, a.cam_model, a.clf, hsv_min_prob=a.hsv_min_prob)
    stats = Stats()
    rclpy.init()
    node = rclpy.create_node("perception_cones")
    be = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
    tl = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(ConeArray, a.topic, QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
    pub_stats = node.create_publisher(String, "/ac/perception/stats", QoSProfile(depth=1))
    st = {"tf": {}, "info": None, "vs": None, "vs_t": None, "depth": None, "rgb": {}, "cloud": None, "last": 0.0,
          "stamp_off": None, "res": None}
    pub_markers = None
    if a.markers:
        from visualization_msgs.msg import Marker, MarkerArray
        pub_markers = node.create_publisher(MarkerArray, "/ac/viz/lidar/clusters", QoSProfile(depth=2))

    def stamp(h) -> float:
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    def on_tf(m):
        for ts in m.transforms:
            tr, q = ts.transform.translation, ts.transform.rotation
            st["tf"][ts.child_frame_id] = (ts.header.frame_id, np.array([tr.x, tr.y, tr.z]),
                                           (q.x, q.y, q.z, q.w))

    def mount(frame: str):
        from perception_data import _FixedMount
        R, t, f = np.eye(3), np.zeros(3), frame
        while f != "base_link":
            if f not in st["tf"]:
                return None
            parent, tt, q = st["tf"][f]
            Rq = quat_to_rot(*q)
            R, t = Rq @ R, Rq @ t + tt
            f = parent
        return _FixedMount(R, t)

    def camera():
        info = st["info"]
        m = mount(f"camera_{a.camera}_link")
        if info is None or m is None:
            return None
        K = np.array(info.k).reshape(3, 3)
        cam = S.CameraModel(int(info.width), int(info.height), 2 * math.degrees(math.atan(0.5 * info.height / K[1, 1])), m)
        cam.pix_center = float(K[0, 2] - 0.5 * info.width)
        return cam

    def on_vs(m):
        st["vs"], st["vs_t"] = m, stamp(m.header)

    def on_rgb(m):
        st["rgb"][(m.header.stamp.sec, m.header.stamp.nanosec)] = m
        while len(st["rgb"]) > 4:
            st["rgb"].pop(next(iter(st["rgb"])))

    def on_depth(m):
        stats.received += 1
        if st["depth"] is not None:
            stats.dropped += 1
        st["depth"] = m

    def on_cloud(m):
        stats.received += 1
        if st["cloud"] is not None:
            stats.dropped += 1
        st["cloud"] = m

    def on_config(m):
        try:
            cfg = json.loads(m.data)
        except ValueError:
            return
        # older relays stamp a camera frame one game frame after its render (docs/17 section 9.1)
        st["stamp_off"] = 0.0 if cfg.get("camera_stamp") == "capture" else -1.0 / 60.0
        for e in cfg.get("lidars", []):         # a rotating column LiDAR states its resolution
            if e.get("name") == a.lidar and e.get("columns_per_rev"):
                st["res"] = (360.0 / float(e["columns_per_rev"]),
                             (float(e["max_elev_deg"]) - float(e["min_elev_deg"])) / max(1, int(e["rings"]) - 1))

    node.create_subscription(TFMessage, "/tf_static", on_tf, tl)
    node.create_subscription(String, "/ac/sensors/config", on_config,
                             QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                        durability=DurabilityPolicy.TRANSIENT_LOCAL))
    node.create_subscription(CameraInfo, f"/ac/camera/{a.camera}/camera_info", lambda m: st.__setitem__("info", m), be)
    node.create_subscription(VehicleState, "/ac/vehicle/state", on_vs, QoSProfile(depth=5))
    want_rgb = a.source == "front" or not a.no_camera
    if want_rgb:
        node.create_subscription(Image, f"/ac/camera/{a.camera}/image_raw", on_rgb, be)
    if a.source == "front":
        node.create_subscription(Image, f"/ac/camera/{a.camera}/depth/image_raw", on_depth, be)
    else:
        node.create_subscription(PointCloud2, a.cloud_topic or f"/ac/lidar/{a.lidar}/points", on_cloud, be)

    def twist_at(mt):
        vs = st["vs"]
        if vs is None:
            return None
        return sensor_twist(vs.velocity_base_mps, vs.angular_velocity_base_radps, mt)

    def process():
        now = time.monotonic()
        if now - st["last"] < 1.0 / a.hz - 1e-3:
            return
        m = st["depth"] if a.source == "front" else st["cloud"]
        if m is None:
            return
        cam = camera()
        if a.source == "front" and cam is None:
            return
        key = (m.header.stamp.sec, m.header.stamp.nanosec)
        rgb_m = st["rgb"].get(key)
        if a.source == "front" and rgb_m is None and (now - st["last"]) < 0.5:
            return                              # wait a moment for the RGB frame of the same render
        st["depth" if a.source == "front" else "cloud"] = None
        st["last"] = now
        t0 = time.perf_counter()
        rgb = image_to_array(rgb_m) if rgb_m is not None else None
        if a.source == "front":
            depth = image_to_array(m)
            stages = {"decode": 1e3 * (time.perf_counter() - t0)}
            xy, cls, score, tm = pipe.from_depth(depth, rgb, cam, twist_at(cam.mount.t))
        else:
            lm = mount(m.header.frame_id) or mount("lidar_nose_link")
            if lm is None:
                return
            pts = cloud_to_array(m)
            stages = {"decode": 1e3 * (time.perf_counter() - t0)}
            tw = twist_at(lm.t) if a.deskew == "twist" else None
            xy, cls, score, tm = pipe.from_cloud(pts, lm, tw, rgb, cam, a.lidar_hfov, st["res"])
        stages.update(tm)
        hdr = m.header
        off = st["stamp_off"] or 0.0
        if off:
            from builtin_interfaces.msg import Time
            ns = hdr.stamp.sec * 1_000_000_000 + hdr.stamp.nanosec + int(round(off * 1e9))
            hdr.stamp = Time(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)
        pub.publish(cone_array(ConeArray, Cone, hdr, xy, cls, score))
        if pub_markers is not None and getattr(pipe, "last", None) is not None:
            from copy import deepcopy
            mh = deepcopy(hdr)
            mh.frame_id = "base_link"
            pub_markers.publish(MarkerArray(markers=cluster_markers(Marker, mh, pipe.last, pipe.last_keep, cls)))
        proc = 1e3 * (time.perf_counter() - t0)
        age = 1e3 * (st["vs_t"] - stamp(hdr)) if st["vs_t"] is not None else None
        stats.add(proc, stages, age, len(xy))

    def report():
        s = stats.summary()
        pub_stats.publish(String(data=json.dumps(s)))
        print(json.dumps(s), flush=True)

    node.create_timer(0.005, process)
    node.create_timer(a.stats_s, report)
    t_end = time.monotonic() + a.seconds if a.seconds > 0 else None
    try:
        while rclpy.ok() and (t_end is None or time.monotonic() < t_end):
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        s = stats.summary()
        if a.stats_out:
            Path(a.stats_out).write_text(json.dumps(s, indent=1))
        print("final " + json.dumps(s), flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
