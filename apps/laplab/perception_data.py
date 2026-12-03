"""Perception dataset from a relay bag (MCAP): synced sensor frames, GT poses and auto-labels.

  pixi run python apps/laplab/perception_data.py <bag_dir> [--out labels.npz] [--every 1] [--static-every 10]

The bag holds (data/notes/p1 recording session): /ac/lidar/<L>/points, /ac/camera/<C>/{image_raw,
depth/image_raw, camera_info}, /ac/camera/C_FRONT/preview/image/compressed, /ac/ground_truth/{cones, ego/odom},
/ac/sensing/cones, /ac/debug/cone_detection_truth, /ac/vehicle/state, /tf_static, /ac/sensors/config.

Nothing is copied: `BagFrames` streams frames out of the bag (pass 1 reads the small topics: poses, GT cones,
mounts, the virtual detector; pass 2 the images and point clouds, grouped by their common stamp). `label_frame`
makes the auto-labels of one frame: every GT cone in base_link, its range / bearing from the LiDAR, the pixel box
in the camera, the visible fraction (surface samples on the camera-facing half of the cone compared with the
depth image, so cones hidden by other cones or by the car are marked) and the number of LiDAR points on it.
Needs the ROS environment (message deserialization).
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from perception_color import cone_box
from perception_sim import CONE_SHAPES, CameraModel, Mount, quat_to_rot

COLOR_NAMES = {0: "unknown", 1: "blue", 2: "yellow", 3: "orange", 4: "orange_large"}


def _stamp(h) -> float:
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def read_bag(path: Path, topics: list[str]):
    """(topic, msg, recv_ns) in file order, deserialized; only `topics`."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    from bagdata import bag_files
    for f in bag_files(Path(path)):
        r = rosbag2_py.SequentialReader()
        r.open(rosbag2_py.StorageOptions(uri=str(f), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
        types = {t.name: t.type for t in r.get_all_topics_and_types()}
        want = [t for t in topics if t in types]
        if not want:
            continue
        r.set_filter(rosbag2_py.StorageFilter(topics=want))
        cls = {t: get_message(types[t]) for t in want}
        while r.has_next():
            t, data, ns = r.read_next()
            yield t, deserialize_message(data, cls[t]), ns


def cloud_to_array(m) -> np.ndarray:
    """PointCloud2 -> (N, 7) float32: x, y, z, range, ring, intensity (NaN without the field), time (s after the
    stamp: the relay's / velodyne's float32 `time` or `t`, an Ouster-style uint32 `t` in ns converted; 0 without).
    Same columns as perception_sim.emulate_lidar."""
    n = m.width * m.height
    if n == 0:
        return np.zeros((0, 7), np.float32)
    off = {f.name: f.offset for f in m.fields}
    dtype = {f.name: getattr(f, "datatype", 7) for f in m.fields}
    raw = np.frombuffer(bytes(m.data), np.uint8).reshape(n, m.point_step)

    def f32(k):
        return raw[:, off[k]:off[k] + 4].copy().view(np.float32)[:, 0]

    cols = [f32(k) for k in ("x", "y", "z")]
    cols.append(f32("range") if "range" in off else np.linalg.norm(np.column_stack(cols), axis=1).astype(np.float32))
    ring = raw[:, off["ring"]:off["ring"] + 2].copy().view(np.uint16)[:, 0].astype(np.float32) if "ring" in off \
        else np.zeros(n, np.float32)
    inten = f32("intensity") if "intensity" in off else np.full(n, np.nan, np.float32)
    tk = "time" if "time" in off else ("t" if "t" in off else None)
    if tk is None:
        t = np.zeros(n, np.float32)
    elif dtype[tk] == 6:                 # UINT32 ns (Ouster)
        t = raw[:, off[tk]:off[tk] + 4].copy().view(np.uint32)[:, 0].astype(np.float64) * 1e-9
    else:
        t = f32(tk)
    return np.column_stack(cols + [ring, inten, t]).astype(np.float32)


def image_to_array(m) -> np.ndarray:
    if m.encoding == "32FC1":
        return np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
    if m.encoding in ("rgb8", "bgr8"):
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        return a if m.encoding == "rgb8" else a[..., ::-1]
    raise ValueError(f"unsupported encoding {m.encoding}")


@dataclass
class Pose:
    t: float
    p: np.ndarray          # base_link origin in world (3,)
    R: np.ndarray          # base_link axes in world (3, 3)
    v: np.ndarray          # body-frame velocity (vx, vy, vz)
    w: np.ndarray          # body-frame angular velocity

    def to_base(self, xyz_world: np.ndarray) -> np.ndarray:
        return (np.asarray(xyz_world, float) - self.p) @ self.R

    @property
    def yaw(self) -> float:
        return math.atan2(self.R[1, 0], self.R[0, 0])


@dataclass
class Frame:
    t: float
    pose: Pose
    lidar: np.ndarray | None = None          # (N, 5) lidar frame
    rgb: np.ndarray | None = None
    depth: np.ndarray | None = None


@dataclass
class Static:
    """What pass 1 collects: poses, GT cones, mounts, camera intrinsics, the virtual detector's scans."""
    odom_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    odom: np.ndarray = field(default_factory=lambda: np.zeros((0, 13)))   # x y z qx qy qz qw vx vy vz wx wy wz
    cones_xyz: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    cone_color: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    cone_id: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    tf: dict = field(default_factory=dict)                               # child -> (parent, t, q)
    caminfo: dict = field(default_factory=dict)                          # camera name -> (w, h, K)
    sensing: list = field(default_factory=list)                          # (t, (M,2) xy base, colours)
    truth: list = field(default_factory=list)                            # (t, ids, gt xy base)
    config: str = ""
    speed_t: np.ndarray = field(default_factory=lambda: np.zeros(0))
    speed: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def pose_at(self, t: float) -> Pose:
        """GT pose linearly interpolated (position, velocity; rotation of the nearer sample)."""
        T = self.odom_t
        k = bisect.bisect_left(T, t)
        k0, k1 = max(0, min(k - 1, len(T) - 1)), max(0, min(k, len(T) - 1))
        a = 0.0 if k1 == k0 or T[k1] == T[k0] else (t - T[k0]) / (T[k1] - T[k0])
        a = float(np.clip(a, 0.0, 1.0))
        o = (1 - a) * self.odom[k0] + a * self.odom[k1]
        q = self.odom[k0 if a < 0.5 else k1, 3:7]
        return Pose(t, o[0:3], quat_to_rot(*q), o[7:10], o[10:13])

    def mount(self, frame: str) -> Mount:
        """Mount of a frame on base_link from /tf_static (chains through intermediate links)."""
        R, t = np.eye(3), np.zeros(3)
        f = frame
        while f != "base_link":
            if f not in self.tf:
                raise KeyError(f"no static transform to {frame} (missing {f})")
            parent, tt, q = self.tf[f]
            Rq = quat_to_rot(*q)
            R, t = Rq @ R, Rq @ t + tt
            f = parent
        return _FixedMount(R, t)


class _FixedMount(Mount):
    def __init__(self, R: np.ndarray, t: np.ndarray):
        super().__init__(tuple(t), (0.0, 0.0, 0.0))
        self._R = np.asarray(R, float)

    @property
    def R(self) -> np.ndarray:
        return self._R


SMALL_TOPICS = ["/ac/ground_truth/ego/odom", "/ac/ground_truth/cones", "/tf_static", "/ac/sensing/cones",
                "/ac/debug/cone_detection_truth", "/ac/sensors/config", "/ac/vehicle/state"]


class BagFrames:
    def __init__(self, bag: Path, lidar: str = "L_NOSE", camera: str = "C_NOSE_WIDE", data_bag: Path | None = None):
        """data_bag: a second bag with the camera's images (the decimated C_FRONT recorder writes its own bag
        `<bag>_front`); pass 1 always reads `bag`."""
        self.bag, self.lidar_name, self.cam_name = Path(bag), lidar, camera
        self.data_bag = Path(data_bag) if data_bag else self.bag
        self.lidar_topic = f"/ac/lidar/{lidar}/points"
        self.rgb_topic = f"/ac/camera/{camera}/image_raw"
        self.depth_topic = f"/ac/camera/{camera}/depth/image_raw"
        self.info_topics = [f"/ac/camera/{camera}/camera_info", "/ac/camera/C_FRONT/camera_info"]
        self.st = self._pass1()

    def _pass1(self) -> Static:
        st = Static()
        od, ot, sp, spt = [], [], [], []
        seen_info = set()
        for topic, m, _ in read_bag(self.bag, SMALL_TOPICS + self.info_topics):
            if topic == "/ac/ground_truth/ego/odom":
                p, q, v, w = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear, m.twist.twist.angular
                ot.append(_stamp(m.header))
                od.append([p.x, p.y, p.z, q.x, q.y, q.z, q.w, v.x, v.y, v.z, w.x, w.y, w.z])
            elif topic == "/ac/ground_truth/cones" and len(st.cones_xyz) == 0:
                st.cones_xyz = np.array([[c.position.x, c.position.y, c.position.z] for c in m.cones])
                st.cone_color = np.array([c.color for c in m.cones], int)
                st.cone_id = np.array([c.id for c in m.cones], int)
            elif topic == "/tf_static":
                for ts in m.transforms:
                    tr, q = ts.transform.translation, ts.transform.rotation
                    st.tf[ts.child_frame_id] = (ts.header.frame_id, np.array([tr.x, tr.y, tr.z]),
                                                (q.x, q.y, q.z, q.w))
            elif topic == "/ac/sensing/cones":
                st.sensing.append((_stamp(m.header), np.array([[c.position.x, c.position.y] for c in m.cones]).reshape(-1, 2),
                                   np.array([c.color for c in m.cones], int)))
            elif topic == "/ac/debug/cone_detection_truth":
                st.truth.append((_stamp(m.header), np.array([c.id for c in m.cones], int),
                                 np.array([[c.position.x, c.position.y] for c in m.cones]).reshape(-1, 2)))
            elif topic == "/ac/sensors/config":
                st.config = m.data
            elif topic == "/ac/vehicle/state":
                spt.append(_stamp(m.header))
                sp.append(m.speed_mps)
            elif topic in self.info_topics and topic not in seen_info:
                seen_info.add(topic)
                st.caminfo[topic.split("/")[3]] = (m.width, m.height, np.array(m.k).reshape(3, 3))
        o = np.argsort(ot)
        st.odom_t, st.odom = np.array(ot)[o], np.array(od).reshape(-1, 13)[o]
        o = np.argsort(spt)
        st.speed_t, st.speed = np.array(spt)[o], np.array(sp)[o]
        return st

    def camera(self, name: str | None = None) -> CameraModel:
        """Camera model from camera_info + /tf_static (the published values, as a real pipeline would use)."""
        name = name or self.cam_name
        w, h, K = self.st.caminfo[name]
        fov = 2 * math.degrees(math.atan(0.5 * h / K[1, 1]))
        mount = self.st.mount(f"camera_{name}_link")
        cam = CameraModel(int(w), int(h), fov, mount)
        cam.pix_center = float(K[0, 2] - 0.5 * w)
        return cam

    def lidar_mount(self) -> Mount:
        frame = None
        for child, (parent, _, _) in self.st.tf.items():
            if "lidar" in child and self.lidar_name.lower().split("_")[-1] in child:
                frame = child
        return self.st.mount(frame or "lidar_nose_link")

    def speed_at(self, t: float) -> float:
        if not len(self.st.speed_t):
            return float("nan")
        return float(np.interp(t, self.st.speed_t, self.st.speed))

    @property
    def camera_stamp_offset(self) -> float:
        """Pose-lookup offset for the bag's camera / depth / LiDAR stamps: 0 when the relay stamps the render
        time (/ac/sensors/config camera_stamp == "capture"), else -1/60 s (older relays stamp a frame one game
        frame after it was rendered; measured with perception_bench.py offset)."""
        try:
            cfg = json.loads(self.st.config) if self.st.config else {}
        except ValueError:
            cfg = {}
        return 0.0 if cfg.get("camera_stamp") == "capture" else -1.0 / 60.0

    def frames(self, every: int = 1, static_every: int = 10, need=("lidar", "rgb", "depth"), t_offset: float = 0.0):
        """Synced frames (all of `need` present for one stamp). Every `every`-th moving frame, every
        `static_every`-th standing one (speed < 0.3 m/s). t_offset shifts the pose lookup (stamp + offset)."""
        topics = {"lidar": self.lidar_topic, "rgb": self.rgb_topic, "depth": self.depth_topic}
        want = [topics[k] for k in need]
        pend: dict[float, dict] = {}
        k_mov = k_sta = 0
        for topic, m, _ in read_bag(self.data_bag, want):
            t = round(_stamp(m.header), 6)
            d = pend.setdefault(t, {})
            key = [k for k, v in topics.items() if v == topic][0]
            d[key] = m
            if all(k in d for k in need):
                del pend[t]
                for old in [x for x in pend if x < t - 1.0]:
                    del pend[old]
                moving = self.speed_at(t) >= 0.3
                if moving:
                    k_mov += 1
                    if (k_mov - 1) % every:
                        continue
                else:
                    k_sta += 1
                    if (k_sta - 1) % static_every:
                        continue
                if t + t_offset < self.st.odom_t[0] or t + t_offset > self.st.odom_t[-1]:
                    continue
                yield Frame(t, self.st.pose_at(t + t_offset),
                            cloud_to_array(d["lidar"]) if "lidar" in d else None,
                            image_to_array(d["rgb"]) if "rgb" in d else None,
                            image_to_array(d["depth"]) if "depth" in d else None)


# ----------------------------------------------------------------------------------------------- labels
def cones_base(st: Static, pose: Pose) -> np.ndarray:
    return pose.to_base(st.cones_xyz)


def visible_fraction(cam: CameraModel, depth: np.ndarray, c_base: np.ndarray, large: bool,
                     n_h: int = 5, n_a: int = 7, tol_m: float = 0.08, tol_rel: float = 0.01) -> tuple[float, float]:
    """(visible fraction, in-image fraction) of surface samples on the camera-facing half of a cone standing at
    c_base (x, y, ground z). A sample is visible when the depth image is not nearer than it (tolerance)."""
    H, _, r0, r1 = CONE_SHAPES["large" if large else "small"]
    cam_xy = cam.mount.t[:2]
    a0 = math.atan2(cam_xy[1] - c_base[1], cam_xy[0] - c_base[0])
    hs = np.linspace(0.08, 0.9, n_h) * H
    rs = r0 + (r1 - r0) * (hs - 0.02) / (H - 0.02)
    aa = a0 + np.linspace(-1.2, 1.2, n_a)
    P = np.array([[c_base[0] + r * math.cos(a), c_base[1] + r * math.sin(a), c_base[2] + h]
                  for h, r in zip(hs, rs) for a in aa])
    u, v, z = cam.project_base(P)
    ui, vi = np.floor(u - cam.pix_center).astype(int), np.floor(v - cam.pix_center).astype(int)
    ok = (z > 0.1) & (ui >= 0) & (ui < depth.shape[1]) & (vi >= 0) & (vi < depth.shape[0])
    if not ok.any():
        return 0.0, 0.0
    dz = depth[vi[ok], ui[ok]]
    vis = (dz <= 0) | (dz >= z[ok] - (tol_m + tol_rel * z[ok]))
    return float(vis.sum()) / len(P), float(ok.mean())


def label_frame(st: Static, fr: Frame, cam: CameraModel, lidar_mount: Mount, max_range: float = 40.0) -> dict:
    """Auto-labels of one frame (arrays, one entry per GT cone within max_range of the LiDAR, in front of it)."""
    cb = cones_base(st, fr.pose)
    sx, sy = lidar_mount.t[0], lidar_mount.t[1]
    r = np.hypot(cb[:, 0] - sx, cb[:, 1] - sy)
    b = np.arctan2(cb[:, 1] - sy, cb[:, 0] - sx)
    sel = np.nonzero((r < max_range) & (np.abs(b) < math.radians(85)))[0]
    pts = lidar_mount.to_base(fr.lidar[:, :3]) if fr.lidar is not None and len(fr.lidar) else np.zeros((0, 3))
    out = {k: [] for k in ("idx", "id", "colour", "x", "y", "z", "r", "b", "vis", "in_img", "n_lidar", "box")}
    for i in sel:
        large = st.cone_color[i] == 4
        H = CONE_SHAPES["large" if large else "small"][0]
        vis, inimg = (visible_fraction(cam, fr.depth, cb[i], large) if fr.depth is not None else (np.nan, np.nan))
        if len(pts):
            d = np.hypot(pts[:, 0] - cb[i, 0], pts[:, 1] - cb[i, 1])
            nl = int(((d < 0.3) & (pts[:, 2] > cb[i, 2] + 0.03) & (pts[:, 2] < cb[i, 2] + H + 0.1)).sum())
        else:
            nl = 0
        box = cone_box(cam, cb[i, :2], H, ground_z=cb[i, 2])
        out["idx"].append(i)
        out["id"].append(st.cone_id[i])
        out["colour"].append(st.cone_color[i])
        out["x"].append(cb[i, 0])
        out["y"].append(cb[i, 1])
        out["z"].append(cb[i, 2])
        out["r"].append(r[i])
        out["b"].append(b[i])
        out["vis"].append(vis)
        out["in_img"].append(inimg)
        out["n_lidar"].append(nl)
        out["box"].append(box if box else (-1, -1, -1, -1))
    return {k: np.array(v) for k, v in out.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--static-every", type=int, default=10)
    a = ap.parse_args(argv)
    bf = BagFrames(Path(a.bag))
    st = bf.st
    print(f"odom {len(st.odom_t)} ({st.odom_t[-1] - st.odom_t[0]:.1f} s), cones {len(st.cones_xyz)}, "
          f"sensing scans {len(st.sensing)}, cameras {list(st.caminfo)}, tf {list(st.tf)}")
    cam = bf.camera()
    print(f"camera {cam.width}x{cam.height} vfov {cam.fov_deg:.2f} hfov {cam.hfov_deg:.1f} mount {cam.mount.t} "
          f"pix_center {cam.pix_center}")
    n = 0
    for fr in bf.frames(a.every, a.static_every):
        lab = label_frame(st, fr, cam, bf.lidar_mount())
        n += 1
        if n <= 3:
            print(f"t {fr.t:.3f} pts {len(fr.lidar)} labels {len(lab['id'])} visible {(lab['vis'] > 0.5).sum()}")
    print(f"{n} frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
