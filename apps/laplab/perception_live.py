"""Course from a live cone topic (perception_node.py, or any ac_msgs/ConeArray in base_link at the capture stamp)
instead of GT + noise: the same ConeMapper / CourseEstimator / OnlineRefit as bench.py's perception conditions.

  ConeFeed       scans (stamp, xy base_link, labels) + a pose history -> mapper.add at the pose of each scan's
                 stamp (interpolated; a scan newer than the newest pose waits for it)
  RosConeFeed    ConeFeed on an rclpy node: subscribes the cone topic and the GT odometry (the game's localization;
                 the pose source is the only privileged input)
  FeedEnv        env wrapper: after every reset / step the feed is pumped (so the map grows during the run and
                 OnlineRefit refits on it)
  look()         the static protocol in the game: stand (brake) at the start for look_s of sim time, mapping
  PerceptionSetup.course()  the estimated course and the OnlineRefit wrapper for drive.py --perception

Offline (`replay`): a perception_bench-style run (ConePipeline on the bag's C_FRONT frames, or a saved run_*.npz)
through ConeFeed with the bag's GT poses: static map at the start, then the whole run with refits; course errors
against GT. Same classes as the game path, no ROS.

  pixi run python apps/laplab/perception_live.py replay --bag <bag> [--run <run_*.npz>] [--mapper ghost]
"""
from __future__ import annotations

import argparse
import bisect
import contextlib
import json
import math
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import perception as P  # noqa: E402

LABEL_OF_COLOR = {0: "", 1: "blue", 2: "yellow", 3: "orange", 4: "orange_large"}


def make_mapper(kind: str = "ghost", sensor_x_m: float = 0.5):
    if kind == "ghost":
        from perception_map import GhostAwareMapper
        return GhostAwareMapper(sensor_x_m=sensor_x_m)
    return P.ConeMapper()


class PoseHistory:
    def __init__(self, keep_s: float = 10.0):
        self.t: list[float] = []
        self.p: list[tuple[float, float, float]] = []
        self.keep_s = keep_s

    def add(self, t: float, x: float, y: float, yaw: float) -> None:
        if self.t and t <= self.t[-1]:
            if t == self.t[-1]:
                self.p[-1] = (x, y, yaw)
            return
        self.t.append(t)
        self.p.append((x, y, yaw))
        cut = bisect.bisect_left(self.t, t - self.keep_s)
        if cut > 50:
            del self.t[:cut], self.p[:cut]

    @property
    def newest(self) -> float | None:
        return self.t[-1] if self.t else None

    def at(self, t: float) -> tuple[float, float, float] | None:
        if not self.t or t < self.t[0] - 0.05 or t > self.t[-1]:
            return None
        k = bisect.bisect_left(self.t, t)
        if k == 0:
            return self.p[0]
        t0, t1 = self.t[k - 1], self.t[k]
        a = (t - t0) / (t1 - t0) if t1 > t0 else 0.0
        (x0, y0, h0), (x1, y1, h1) = self.p[k - 1], self.p[k]
        dh = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
        return x0 + a * (x1 - x0), y0 + a * (y1 - y0), h0 + a * dh


class ConeFeed:
    """Scans in, mapper.add at the scan's pose. min_conf drops weak detections."""

    def __init__(self, mapper, min_conf: float = 0.0, max_wait_s: float = 1.0):
        self.mapper, self.min_conf, self.max_wait_s = mapper, min_conf, max_wait_s
        self.poses = PoseHistory()
        self.pending: list[tuple[float, np.ndarray, list[str]]] = []
        self.scans = 0
        self.detections = 0
        self.dropped = 0
        self.lag_s: list[float] = []
        self.last_scan_t: float | None = None

    def push(self, stamp: float, xy: np.ndarray, labels: list[str], conf: np.ndarray | None = None) -> None:
        xy = np.asarray(xy, float).reshape(-1, 2)
        if conf is not None and self.min_conf > 0:
            k = np.asarray(conf) >= self.min_conf
            xy, labels = xy[k], [lab for lab, m in zip(labels, k) if m]
        self.pending.append((stamp, xy, list(labels)))

    def pose(self, t: float, x: float, y: float, yaw: float) -> None:
        self.poses.add(t, x, y, yaw)

    def pump(self) -> int:
        """Add every pending scan whose pose is known; returns how many were added."""
        newest = self.poses.newest
        if newest is None:
            return 0
        keep, n = [], 0
        for stamp, xy, labs in sorted(self.pending, key=lambda e: e[0]):
            p = self.poses.at(stamp)
            if p is None:
                if stamp > newest and stamp - newest < self.max_wait_s:
                    keep.append((stamp, xy, labs))
                else:
                    self.dropped += 1
                continue
            self.mapper.add(xy, labs, p)
            self.scans += 1
            self.detections += len(xy)
            self.lag_s.append(newest - stamp)
            self.last_scan_t = stamp
            n += 1
        self.pending = keep
        return n

    def summary(self) -> dict:
        lag = np.asarray(self.lag_s)
        return {"scans": self.scans, "detections": self.detections, "dropped": self.dropped,
                "map_cones": int(len(self.mapper.cones()[0])),
                "ghosts_left_out": int(len(self.mapper.ghosts())) if hasattr(self.mapper, "ghosts") else None,
                "pose_lag_ms_p50": round(1e3 * float(np.median(lag)), 1) if len(lag) else None}


class RosConeFeed(ConeFeed):
    """ConeFeed on an rclpy node (the env's own node: its callbacks run when the env spins)."""

    def __init__(self, node, topic: str, mapper, odom_topic: str = "/ac/ground_truth/ego/odom", **kw):
        super().__init__(mapper, **kw)
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import ConeArray
        from nav_msgs.msg import Odometry
        self.node = node
        self.subs = [node.create_subscription(ConeArray, topic, self._on_cones,
                                              QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)),
                     node.create_subscription(Odometry, odom_topic, self._on_odom,
                                              QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))]

    @staticmethod
    def _t(h) -> float:
        return h.stamp.sec + h.stamp.nanosec * 1e-9

    def _on_cones(self, m) -> None:
        xy = np.array([[c.position.x, c.position.y] for c in m.cones], float).reshape(-1, 2)
        self.push(self._t(m.header), xy, [LABEL_OF_COLOR.get(int(c.color), "") for c in m.cones],
                  np.array([c.confidence for c in m.cones], float))

    def _on_odom(self, m) -> None:
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose(self._t(m.header), m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def close(self) -> None:
        for s in self.subs:
            try:
                self.node.destroy_subscription(s)
            except Exception:  # noqa: BLE001  (the node may already be gone)
                pass
        self.subs = []


class FeedEnv:
    """Env wrapper that pumps the feed after every reset / step (attribute `env` for drive.after_send)."""

    def __init__(self, env, feed: ConeFeed):
        self.env, self.feed = env, feed
        self.vehicle = env.vehicle
        self.last_cmd = None              # the command last sent (LeaseKeeper repeats it during a refit)

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    def reset(self, x, y, yaw):
        o = self.env.reset(x, y, yaw)
        self.feed.pump()
        return o

    def step(self, cmd):
        self.last_cmd = cmd
        o = self.env.step(cmd)
        self.feed.pump()
        return o

    def release(self):
        self.last_cmd = None
        getattr(self.env, "release", lambda: None)()


class LeaseKeeper:
    """keeper(): a context in which a thread re-sends the FeedEnv's last command every period_s through the
    innermost env's _publish (AcRosEnv): a refit (estimator + path + an MPC's set_path, ~0.3 s) runs between two
    steps and would outlast the bridge's 200 ms command lease. The main thread does not publish meanwhile."""

    def __init__(self, fenv: FeedEnv, period_s: float = 0.05):
        self.fenv, self.period = fenv, period_s
        e = fenv.env
        for _ in range(8):
            if "_publish" in vars(type(e)) or not hasattr(e, "env"):
                break
            e = e.env
        self.target = e if hasattr(e, "_publish") else None
        self.sent = 0

    @contextlib.contextmanager
    def __call__(self):
        cmd = self.fenv.last_cmd
        if self.target is None or cmd is None:
            yield
            return
        stop = threading.Event()

        def loop():
            while not stop.wait(self.period):
                self.target._publish(cmd)
                self.sent += 1
        th = threading.Thread(target=loop, daemon=True)
        th.start()
        try:
            yield
        finally:
            stop.set()
            th.join()


class LiveRefit(P.OnlineRefit):
    """OnlineRefit whose refits run inside keeper() (LeaseKeeper), so a live command lease survives them."""

    def __init__(self, *a, keeper=None, **kw):
        super().__init__(*a, **kw)
        self.keeper = keeper

    def act(self, o):
        due = (self.keeper is not None and self.last_t is not None and o.t - self.last_t >= self.refit_s
               and not self.inner.stop_mode)
        if not due:
            return super().act(o)
        with self.keeper():
            return super().act(o)

    def close(self):
        getattr(self.env, "close", lambda: None)()


def look(env, feed: ConeFeed, start: tuple[float, float, float], look_s: float = 2.0, min_scans: int = 5,
         max_s: float = 6.0):
    """Static protocol: reset at the start, hold the brake and map for look_s of sim time (at least min_scans
    scans, at most max_s). Returns the car's pose there (the estimator's pose0)."""
    from driver import Command
    o = env.reset(*start)
    t0 = o.t
    while True:
        o = env.step(Command(brake=1.0))
        feed.pump()
        dt = o.t - t0
        if (dt >= look_s and feed.scans >= min_scans) or dt >= max_s:
            break
    return (o.x, o.y, o.yaw)


def find_refit(driver, depth: int = 8):
    """The OnlineRefit inside a driver stack (EstimatedDriver / ActuatedDriver / PolicyAdapter wrap it), or None."""
    d = driver
    for _ in range(depth):
        if d is None:
            return None
        if isinstance(d, P.OnlineRefit):
            return d
        v = vars(d) if hasattr(d, "__dict__") else {}
        d = v.get("inner") or v.get("driver") or v.get("drv")
    return None


class PerceptionSetup:
    """drive.py --perception: options and the course from the feed's map."""

    def __init__(self, spec: str):
        kind, _, rest = spec.partition(":")
        if kind != "ros":
            raise ValueError(f"--perception {spec}: only ros:<topic>[,key=value...] (offline: perception_live replay)")
        parts = rest.split(",")
        self.topic = parts[0] or "/ac/perception/cones"
        opts = dict(p.split("=", 1) for p in parts[1:] if "=" in p)
        self.protocol = opts.get("protocol", "online")
        self.look_s = float(opts.get("look_s", 2.0))
        self.refit_s = float(opts.get("refit_s", 1.0))
        self.mapper_kind = opts.get("mapper", "ghost")
        self.min_conf = float(opts.get("min_conf", 0.0))
        if self.protocol not in ("static", "online"):
            raise ValueError(f"--perception protocol {self.protocol}: static or online")

    def describe(self) -> dict:
        return {"topic": self.topic, "protocol": self.protocol, "look_s": self.look_s, "refit_s": self.refit_s,
                "mapper": self.mapper_kind, "min_conf": self.min_conf}

    def feed(self, node):
        return RosConeFeed(node, self.topic, make_mapper(self.mapper_kind), min_conf=self.min_conf)

    def course(self, gt_course, vehicle, params: dict, feed: ConeFeed, pose0, keeper=None):
        """(course, path, wrap or None, map diag, estimator). Raises ValueError when no course can be fitted.
        keeper: LeaseKeeper of the live env (refits keep the command lease alive)."""
        est = P.CourseEstimator(gt_course, vehicle)
        xy, labs, _ = feed.mapper.cones()
        course, diag = est.build(xy, labs, pose0)
        path = course.path(params)
        diag = {**diag, **est.errors(course, params), "map_cones": int(len(xy)), **self.describe()}
        wrap = None
        if self.protocol == "online":
            wrap = lambda d: LiveRefit(d, est, feed.mapper, params, pose0, self.refit_s, keeper=keeper)  # noqa: E731
        return course, path, wrap, diag, est


# ----------------------------------------------------------------------------------------------- offline replay
def replay(bag: Path, run: Path | None = None, mapper: str = "ghost", look_s: float = 1.0, refit_s: float = 1.0,
           cam_model: str = "", clf: str = "", every: int = 1) -> dict:
    """Bag frames -> ConeFeed (GT poses) -> static course, then refits over the run (as OnlineRefit would)."""
    import perception_loop as LP
    from driver import VehicleInfo, default_params
    course, ev = LP.gt_course(bag.name)
    params = default_params()
    start = course.start_pose(course.path(params))
    if run is not None:
        z = np.load(run)
        n = z["n_det"]
        off = np.concatenate([[0], np.cumsum(n)])
        scans = [(float(z["t"][i]), z["det_xy"][off[i]:off[i + 1]],
                  [LP.LABEL.get(int(c), "") for c in z["det_col"][off[i]:off[i + 1]]]) for i in range(len(n))]
        poses = [(float(z["t"][i]), *z["pose"][i]) for i in range(len(n))]
        speed = np.asarray(z["speed"])
    else:
        import perception_bench as PB
        from perception_node import ConePipeline
        bf, cam, mount, _, need = PB.source_setup(bag, "hoop_real")
        pipe = ConePipeline("front", cam_model, clf)
        scans, poses, speed = [], [], []
        for fr in bf.frames(every, 2, need=need, t_offset=bf.camera_stamp_offset):
            tw = PB.sensor_twist(fr, cam)
            xy, cls, _, _ = pipe.from_depth(fr.depth, fr.rgb, cam, tw)
            scans.append((fr.t, xy, [LP.LABEL.get(int(c), "") for c in cls]))
            poses.append((fr.t, fr.pose.p[0], fr.pose.p[1], fr.pose.yaw))
            speed.append(float(np.hypot(fr.pose.v[0], fr.pose.v[1])))
        speed = np.asarray(speed)
    t = np.array([p[0] for p in poses])
    pose_arr = np.array([p[1:] for p in poses])
    sw, sv = LP.start_window(t, pose_arr, speed, start, look_s)
    if not len(sw):
        return {"bag": bag.name, "ok": False, "reason": "never stands at the start"}
    feed = ConeFeed(make_mapper(mapper))
    for i in sw:
        feed.pose(*poses[i])
        feed.push(*scans[i])
        feed.pump()
    pose0 = tuple(pose_arr[sw[0]])
    est = P.CourseEstimator(course, VehicleInfo())
    xy, labs, _ = feed.mapper.cones()
    out = {"bag": bag.name, "event": ev, "mapper": mapper, "source": "run" if run is not None else "pipeline"}
    try:
        c, diag = est.build(xy, labs, pose0)
        out["static"] = {"map_cones": int(len(xy)), **est.errors(c, params)}
    except (ValueError, np.linalg.LinAlgError) as e:
        out["static"] = {"ok": False, "reason": str(e)}
        return out
    last, refits, fails = t[sw[0]], 0, 0
    in_static = set(int(i) for i in sw)
    for i in sv:
        if int(i) in in_static:
            continue
        feed.pose(*poses[i])
        feed.push(*scans[i])
        feed.pump()
        if t[i] - last >= refit_s:
            last = t[i]
            xy, labs, _ = feed.mapper.cones()
            try:
                c, _ = est.build(xy, labs, pose0, refine=True)
                refits += 1
            except (ValueError, np.linalg.LinAlgError):
                fails += 1
    out["online_final"] = {"map_cones": int(len(feed.mapper.cones()[0])), "refits": refits, "refit_failures": fails,
                           **est.errors(c, params)}
    out["feed"] = feed.summary()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["replay"])
    ap.add_argument("--bag", nargs="+", required=True)
    ap.add_argument("--run", nargs="*", default=[], help="run_*.npz per bag (else: ConePipeline on the bag)")
    ap.add_argument("--mapper", choices=["ghost", "plain"], default="ghost")
    ap.add_argument("--cam-model", default="")
    ap.add_argument("--clf", default="")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args(argv)
    for k, b in enumerate(a.bag):
        run = Path(a.run[k]) if k < len(a.run) else None
        print(json.dumps(replay(Path(b), run, a.mapper, cam_model=a.cam_model, clf=a.clf, every=a.every)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
