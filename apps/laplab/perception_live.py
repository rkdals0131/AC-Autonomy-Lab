"""Course from a live cone topic (perception_node.py, or any ac_msgs/ConeArray in base_link at the capture stamp)
instead of GT + noise: the same ConeMapper / CourseEstimator / OnlineRefit as bench.py's perception conditions.

  ConeFeed       scans (stamp, xy base_link, labels) + a pose history -> mapper.add at the pose of each scan's
                 stamp (interpolated; a scan newer than the newest pose waits for it)
  RosConeFeed    ConeFeed on an rclpy node: subscribes the cone topic and an odometry topic (default the GT one;
                 drive.py --odom /ac/estimation/odom: the localization.py estimate, no privileged input)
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
import time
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

    def close(self):
        getattr(self.env, "close", lambda: None)()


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


def limit_course_change(est: P.CourseEstimator, prev, new, max_step_m: float):
    """The new course with each skidpad geometry parameter (circle centres, start / finish points, ring radii)
    moved at most max_step_m from prev (a refit cannot jump the path near the cones; repeated refits converge).
    Other course kinds, no prev, or max_step_m <= 0: new unchanged. Returns (course, limited?)."""
    if prev is None or max_step_m <= 0 or est.kind != "skidpad":
        return new, False
    a, b = prev.geo, new.geo
    hit = False

    def step(x0, x1):
        nonlocal hit
        x0, x1 = np.asarray(x0, float), np.asarray(x1, float)
        d = x1 - x0
        n = float(np.linalg.norm(d))
        if n <= max_step_m:
            return x1
        hit = True
        return x0 + d * (max_step_m / n)
    geo = P.replace(b, c_right=step(a.c_right, b.c_right), c_left=step(a.c_left, b.c_left),
                    start=step(a.start, b.start), finish=step(a.finish, b.finish),
                    r_inner=float(step([a.r_inner], [b.r_inner])[0]), r_outer=float(step([a.r_outer], [b.r_outer])[0]))
    if not hit:
        return new, False
    g = est.gt
    return P.SkidpadCourse(geo, est.vehicle, driver=g.driver, scoring=g.scoring, transitions=g.transitions,
                           run_out_m=g.run_out_m), True


def _sub_drivers(d) -> list[str]:
    """Attributes of d holding a path-following sub-driver (a track + speed profile, e.g. the MPC's trim)."""
    return [k for k, v in vars(d).items() if hasattr(v, "track") and hasattr(v, "profile") and hasattr(v, "params")]


class PreparedPath:
    """A path swap computed off the control thread.
    PreparedPath(d) (control thread, between two act calls): shallow copies of the driver and of its sub-drivers,
    and a snapshot of their attributes. prepare(path, course) (worker): the copy's set_path (for a PathDriver: the
    speed profile). apply() (control thread): only the attributes the copy's set_path replaced go onto the live
    driver; the projection hint (a path index the driver moves every step) is re-mapped then to the same arc
    length on the new path."""

    def __init__(self, d):
        import copy as _copy
        self.d, self.path, self.course, self.profile = d, None, None, None
        self.snap = dict(vars(d))
        self.copy, self.sub_snap, self.sub_copy = None, {}, {}
        if hasattr(d, "set_path"):
            c = _copy.copy(d)
            for k in _sub_drivers(d):
                self.sub_snap[k] = dict(vars(getattr(d, k)))
                self.sub_copy[k] = _copy.copy(getattr(d, k))
                setattr(c, k, self.sub_copy[k])
            self.copy = c

    def prepare(self, path, course) -> None:
        self.path, self.course = path, course
        if self.copy is not None:
            if P._takes_two(self.copy.set_path):
                self.copy.set_path(path, course)
            else:
                self.copy.set_path(path)
        else:
            self.profile = self.d._profile(path, self.d.params)

    def apply(self) -> None:
        d = self.d
        if self.copy is None:
            d.track, d.profile = self.path, self.profile
            return
        hint, old_path = vars(d).get("hint"), vars(d).get("path")
        for k, v in vars(self.copy).items():
            if k in self.sub_copy or k == "hint":
                continue
            if k not in self.snap or v is not self.snap[k]:
                setattr(d, k, v)
        for k, c in self.sub_copy.items():
            sub, snap = getattr(d, k), self.sub_snap[k]
            old_track = getattr(sub, "track", None)
            for kk, v in vars(c).items():
                if kk not in snap or v is not snap[kk]:
                    setattr(sub, kk, v)
            # a sub-driver's projection hint (its state, shared with the copy) by arc length as well: the old path's
            # index put its search window metres off on the new path (the stop phase braked early, then crept on
            # past the skidpad's stop line; G1, docs/10 13.12)
            st = getattr(sub, "state", None)
            new_track = getattr(sub, "track", None)
            if (st is not None and getattr(st, "hint", None) is not None and new_track is not old_track
                    and hasattr(old_track, "s") and hasattr(new_track, "s")):
                s_old = float(old_track.s[min(int(st.hint), len(old_track.s) - 1)])
                st.hint = int(min(np.searchsorted(new_track.s, s_old), new_track.n - 1))
        if hint is not None and old_path is not None and hasattr(old_path, "s"):
            s_old = float(old_path.s[min(int(hint), len(old_path.s) - 1)])
            d.hint = int(min(np.searchsorted(self.path.s, s_old), self.path.n - 1))


class LiveRefit(P.OnlineRefit):
    """OnlineRefit for a live loop. With background=True a refit (map snapshot -> course fit -> change limit ->
    path -> the driver's set_path on a copy) runs on a worker thread and the loop swaps the result in at the start
    of the next act() (PreparedPath.apply), so the commands do not pause. max_step_m: limit_course_change per
    refit. keeper (LeaseKeeper): only for refits that run in the loop (background=False or a driver with neither
    set_path nor _profile)."""

    def __init__(self, *a, keeper=None, background: bool = True, max_step_m: float = 0.0, **kw):
        super().__init__(*a, **kw)
        self.keeper, self.background, self.max_step = keeper, background, max_step_m
        self.job: threading.Thread | None = None
        self.pending: tuple | None = None
        self.limited = 0
        self.sync_refits = 0
        self.apply_ms: list[float] = []
        self.work_ms: list[float] = []

    def _can_bg(self) -> bool:
        d = self.inner
        return self.background and (hasattr(d, "set_path") or hasattr(d, "_profile"))

    def _fit(self, cones, labs, cov=None):
        course, _ = self.est.build(cones, labs, self.pose0, refine=True, **({"cov": cov} if cov is not None else {}))
        return limit_course_change(self.est, self.course, course, self.max_step)

    def _launch(self, cones, labs, cov=None) -> None:
        prep = PreparedPath(self.inner)          # on the control thread, between two act calls
        self.pending = None

        def run():
            t0 = time.perf_counter()
            try:
                course, lim = self._fit(cones, labs, cov)
                prep.prepare(course.path(self.params), course)
                self.pending = (prep, course, lim)
            except (ValueError, np.linalg.LinAlgError):
                self.pending = ("fail",)
            self.work_ms.append((time.perf_counter() - t0) * 1e3)
        self.job = threading.Thread(target=run, name="refit", daemon=True)
        self.job.start()

    def _collect(self) -> None:
        if self.job is None or self.job.is_alive():
            return
        self.job.join()
        self.job = None
        res, self.pending = self.pending, None
        if res is None or res[0] == "fail":
            self.failures += 1
            return
        pp, course, lim = res
        t0 = time.perf_counter()
        pp.apply()
        self.apply_ms.append((time.perf_counter() - t0) * 1e3)
        self.course = course
        self.refits += 1
        self.limited += int(lim)

    def act(self, o):
        if self.background:
            self._collect()
        if self.last_t is None:
            self.last_t = o.t
        elif (o.t - self.last_t >= self.refit_s and not self.inner.stop_mode and self.job is None):
            cones, labs, _ = self.mapper.cones()
            if len(cones) != self.n_cones:
                self.last_t = o.t
                self.n_cones = len(cones)
                cov = P.map_cov_kw(self.mapper, est=self.est).get("cov")
                if self._can_bg():
                    self._launch(cones, labs, cov)
                else:
                    self._refit_sync(cones, labs, cov)
        return self.inner.act(o)

    def _refit_sync(self, cones, labs, cov=None) -> None:
        ctx = self.keeper() if self.keeper is not None else contextlib.nullcontext()
        with ctx:
            try:
                course, lim = self._fit(cones, labs, cov)
                self._swap(course.path(self.params), course)
                self.course = course
                self.refits += 1
                self.limited += int(lim)
                self.sync_refits += 1
            except (ValueError, np.linalg.LinAlgError):
                self.failures += 1

    def finish(self) -> None:
        """Wait for a refit still running (end of the episode) and drop it."""
        if self.job is not None:
            self.job.join()
            self.job = None
            self.pending = None

    def stats(self) -> dict:
        q = lambda v: (round(float(np.percentile(v, 50)), 1), round(float(max(v)), 1)) if v else None  # noqa: E731
        return {"refits": self.refits, "failures": self.failures, "limited": self.limited,
                "sync_refits": self.sync_refits, "work_ms_p50_max": q(self.work_ms),
                "apply_ms_p50_max": q(self.apply_ms)}


def look(env, feed: ConeFeed, start: tuple[float, float, float], look_s: float = 2.0, min_scans: int = 5,
         max_s: float = 6.0, settle_s: float = 0.0, new_mapper=None):
    """Static protocol: reset at the start, hold the brake and map for look_s of sim time (at least min_scans
    scans, at most max_s + settle_s). settle_s > 0 with new_mapper: the map restarts (new_mapper()) once the car
    has stood settle_s after the reset (the scans of the settling chassis are left out). Returns the car's pose
    at the end (the estimator's pose0)."""
    from driver import Command
    o = env.reset(*start)
    t0 = o.t
    settled = settle_s <= 0 or new_mapper is None
    while True:
        o = env.step(Command(brake=1.0))
        feed.pump()
        if not settled and o.t - t0 >= settle_s:
            feed.mapper, feed.scans, settled, t0 = new_mapper(), 0, True, o.t
            continue
        dt = o.t - t0
        if settled and ((dt >= look_s and feed.scans >= min_scans) or dt >= max_s):
            break
    seen = getattr(env, "observe", None)
    o = seen(o) if seen is not None else o       # the driver's own pose (an estimate, with drive.py --odom)
    return (o.x, o.y, o.yaw)


class CourseClient:
    """Driver side of the course node (perception_course.py): sends the reset command, keeps the newest course
    payload of the current episode. Transport-free core; RosCourseClient puts it on an rclpy node."""

    def __init__(self):
        self.episode: str | None = None
        self.latest: dict | None = None
        self.received = 0
        self.failed = 0
        self.lag_s: list[float] = []        # payload stamp -> arrival (pose time of the driver's newest obs)
        self.now = None

    def send(self, cmd: dict) -> None:       # transport hook
        raise NotImplementedError

    def reset(self, episode: str, stamp: float) -> None:
        self.episode, self.latest = str(episode), None
        self.send({"cmd": "reset", "episode": self.episode, "stamp": float(stamp)})

    def on_payload(self, p: dict) -> None:
        if p.get("episode") != self.episode:
            return
        if p.get("phase") == "failed":
            self.failed += 1
            return
        if self.latest is None or p["seq"] > self.latest["seq"]:
            self.latest = p
            self.received += 1
            if self.now is not None:
                self.lag_s.append(self.now - float(p["stamp"]))

    def newer(self, seq: int) -> dict | None:
        return self.latest if self.latest is not None and self.latest["seq"] > seq else None

    def summary(self) -> dict:
        lag = np.asarray(self.lag_s) * 1e3
        return {"received": self.received, "failed": self.failed,
                "lag_ms_p50": round(float(np.median(lag)), 1) if len(lag) else None,
                "lag_ms_max": round(float(lag.max()), 1) if len(lag) else None}

    def close(self) -> None:
        pass


class RosCourseClient(CourseClient):
    """CourseClient on an rclpy node: ac_msgs/CourseCommand out, ac_msgs/CourseEstimate in (perception_course
    payload_to_msg / msg_to_payload); transport json: the old std_msgs/String JSON topics (one release)."""

    def __init__(self, node, course_topic: str = "/ac/perception/course", cmd_topic: str = "/ac/perception/course_cmd",
                 transport: str = "auto"):
        super().__init__()
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from std_msgs.msg import String
        import perception_course as PCo
        self.node, self._String, self._PCo = node, String, PCo
        self.M, self.transport = PCo.course_messages(transport)
        rel = QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        if self.M is not None:
            self.pub = node.create_publisher(self.M.CourseCommand, cmd_topic, rel)
            self.sub = node.create_subscription(self.M.CourseEstimate, course_topic,
                                                lambda m: self.on_payload(PCo.msg_to_payload(m)), latched)
        else:
            self.pub = node.create_publisher(String, cmd_topic, rel)
            self.sub = node.create_subscription(String, course_topic, lambda m: self.on_payload(json.loads(m.data)),
                                                latched)

    def send(self, cmd: dict, match_s: float = 30.0) -> None:
        # EXT(FastDDS): a volatile topic drops a sample published before the reader has matched. The course node
        # starts beside the driver at below-normal priority and can take ~20 s to subscribe under sensor load.
        end = time.monotonic() + match_s
        while self.pub.get_subscription_count() == 0 and time.monotonic() < end:
            time.sleep(0.02)
        if self.M is not None:
            self.pub.publish(self._PCo.command_to_msg(cmd, self.M))
        else:
            self.pub.publish(self._String(data=json.dumps(cmd)))

    def close(self) -> None:
        for f, x in ((self.node.destroy_subscription, self.sub), (self.node.destroy_publisher, self.pub)):
            try:
                f(x)
            except Exception:  # noqa: BLE001
                pass


class ClientEnv:
    """Env wrapper that records the newest obs time on the CourseClient (payload lag) and the last command."""

    def __init__(self, env, client: CourseClient):
        self.env, self.client = env, client
        self.vehicle = env.vehicle
        self.last_cmd = None

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    def reset(self, x, y, yaw):
        o = self.env.reset(x, y, yaw)
        self.client.now = o.t
        return o

    def step(self, cmd):
        self.last_cmd = cmd
        o = self.env.step(cmd)
        self.client.now = o.t
        return o

    def release(self):
        self.last_cmd = None
        getattr(self.env, "release", lambda: None)()

    def close(self):
        getattr(self.env, "close", lambda: None)()


def look_remote(env, client: CourseClient, start, episode: str, max_s: float = 8.0, settle_s: float = 0.0):
    """Static protocol with the course node: reset at the start, tell the node (reset command with the obs time),
    hold the brake until its static course for this episode arrives (or max_s of sim time: ValueError).
    Returns the payload."""
    from driver import Command
    o = env.reset(*start)
    t0 = o.t
    while o.t - t0 < settle_s:
        o = env.step(Command(brake=1.0))
    client.reset(episode, o.t)
    t1 = o.t
    while client.latest is None:
        o = env.step(Command(brake=1.0))
        if o.t - t1 > max_s:
            raise ValueError(f"no course from the course node in {max_s:g} s (failed fits: {client.failed})")
    return client.latest


class RemoteRefit(LiveRefit):
    """LiveRefit fed by the course node instead of an in-process map: a newer payload starts a worker that builds
    the course and path and runs the driver's set_path on a copy (PreparedPath); the loop applies it at its next
    act. est: the driver's CourseEstimator (course options from the GT course; errors() for the diagnostics)."""

    def __init__(self, driver, est: P.CourseEstimator, client: CourseClient, params: dict, pose0, seq0: int = 1,
                 hold_s: float = 1.0):
        super().__init__(driver, est, None, params, pose0, refit_s=0.0, background=True)
        self.client, self.seq, self.hold_s = client, seq0, hold_s
        self.t_first = None

    def act(self, o):
        self._collect()
        if self.t_first is None:
            self.t_first = o.t
        p = self.client.newer(self.seq)
        # hold_s: the payloads that came while the drivers were built wait until the launch is under way (the swap
        # work shares the GIL with the controller; the newest payload is taken). Also in the stop phase: a skidpad's
        # exit-lane end (the stop line) enters the map only as the car drives towards it (G1, docs/10 13.12)
        if p is not None and self.job is None and o.t - self.t_first >= self.hold_s:
            self.seq = p["seq"]
            self._launch_payload(p)
        return self.inner.act(o)

    def _launch_payload(self, p: dict) -> None:
        import perception_course as PCo
        prep = PreparedPath(self.inner)
        self.pending = None

        def run():
            t0 = time.perf_counter()
            try:
                course = PCo.course_from_geo(p["geo"], self.est)
                prep.prepare(course.path(self.params), course)
                self.pending = (prep, course, bool(p.get("limited")))
            except (ValueError, np.linalg.LinAlgError, KeyError):
                self.pending = ("fail",)
            self.work_ms.append((time.perf_counter() - t0) * 1e3)
        self.job = threading.Thread(target=run, name="refit", daemon=True)
        self.job.start()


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
        self.background = opts.get("bg", "1") not in ("0", "false", "no")
        self.max_step = float(opts.get("max_step", 0.03))
        self.settle_s = float(opts.get("settle_s", 0.0))
        self.static_frac = float(opts.get("static_frac", 0.5))
        self.remote = opts.get("remote", "0") not in ("0", "false", "no")
        self.hold_s = float(opts.get("hold_s", 1.0))
        if self.protocol not in ("static", "online"):
            raise ValueError(f"--perception protocol {self.protocol}: static or online")

    def describe(self) -> dict:
        return {"topic": self.topic, "protocol": self.protocol, "look_s": self.look_s, "refit_s": self.refit_s,
                "mapper": self.mapper_kind, "min_conf": self.min_conf, "bg": self.background,
                "max_step": self.max_step, "settle_s": self.settle_s, "static_frac": self.static_frac, "remote": self.remote,
                "hold_s": self.hold_s}

    def remote_course(self, gt_course, vehicle, params: dict, payload: dict, client: CourseClient):
        """remote=1: (course, path, wrap, map diag, estimator) from the course node's static payload."""
        import perception_course as PCo
        est = P.CourseEstimator(gt_course, vehicle)
        course = PCo.course_from_geo(payload["geo"], est)
        path = course.path(params)
        diag = {**payload.get("fit", {}), **est.errors(course, params), "map_cones": payload["quality"]["map_cones"],
                "quality_rms_m": payload["quality"].get("rms_m"), **self.describe()}
        pose0 = tuple(payload["pose0"])
        wrap = None
        if self.protocol == "online":
            def wrap(d):
                rf = RemoteRefit(d, est, client, params, pose0, seq0=int(payload["seq"]), hold_s=self.hold_s)
                rf.course = course
                return rf
        return course, path, wrap, diag, est

    def new_mapper(self):
        return make_mapper(self.mapper_kind)

    def feed(self, node, odom_topic: str = "/ac/ground_truth/ego/odom"):
        return RosConeFeed(node, self.topic, make_mapper(self.mapper_kind), odom_topic=odom_topic,
                           min_conf=self.min_conf)

    def course(self, gt_course, vehicle, params: dict, feed: ConeFeed, pose0, keeper=None):
        """(course, path, wrap or None, map diag, estimator). Raises ValueError when no course can be fitted.
        keeper: LeaseKeeper of the live env (refits keep the command lease alive)."""
        est = P.CourseEstimator(gt_course, vehicle)
        # standing still a real cone is seen in nearly every scan: the static fit takes only the cones seen in at
        # least static_frac of them (the stray low-hit clusters pulled the ring fit by 4-13 cm in the game)
        mh = max(int(getattr(feed.mapper, "min_hits", 3)), math.ceil(self.static_frac * feed.scans))
        xy, labs, _ = feed.mapper.cones(min_hits=mh)
        course, diag = est.build(xy, labs, pose0, **P.map_cov_kw(feed.mapper, mh))
        path = course.path(params)
        diag = {**diag, **est.errors(course, params), "map_cones": int(len(xy)), **self.describe()}
        wrap = None
        if self.protocol == "online":
            def wrap(d):
                rf = LiveRefit(d, est, feed.mapper, params, pose0, self.refit_s, keeper=keeper,
                               background=self.background, max_step_m=self.max_step)
                rf.course = course                 # the change limit starts from the static course
                return rf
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
