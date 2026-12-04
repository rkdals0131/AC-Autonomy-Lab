"""What the drive loop does, on ROS for Foxglove (docs/20): the controller's internals, its plan and its reference.

    viz = DriveViz(env.node)       # drive.py --env ros (AcRosEnv's node); --viz off: none
    viz.episode(sd, timer)         # before the arm: the reference path (latched)
    viz.frame()                    # drive.py's after_send slot: after each command is out, after the shadows and
                                   # before the young collection (lowprio.LoopGC.tick) takes the frame's garbage
    viz.stats(env)                 # per episode, next to AcRosEnv's loop sections
    viz.close()

Topics (frame_id: the pose input's frame, the game's "world"):
- /ac/viz/drive/debug  ac_msgs/DriveDebug, every controller frame, best effort. The fields are the driver's own
  per-frame log (the frame log's log__<key>, same values) of the controller: the executed driver, or the first shadow
  that is an MPC when the executed one is not. An install without the message: the debug topic is off (one warning),
  the rest runs.
- /ac/viz/drive/plan   visualization_msgs/Marker LINE_STRIP: the MPC's predicted path, one point per node (N + 1),
  every plan_every (3: 20 Hz) frames (a plan costs ~0.4 ms, the debug message ~0.2 ms); a DELETE while no plan of
  this frame drives (launch, trim, tail, stop).
- /ac/viz/drive/ref    visualization_msgs/Marker LINE_STRIP: the path the controller follows (at most REF_POINTS
  points), latched; sent again when the driver's path changed (perception refits) by more than REF_MOVE_M.
The publishing runs in the drive loop's thread after the command is out, while the next frame is in flight (no
thread: a second Python thread would contend for the GIL with the solver call); its wall time is the next message's
pub_ms and stats() (per episode, with AcRosEnv's "send" section that contains it). The automatic garbage collector
is off while the loop drives (lowprio.LoopGC): the messages are built once and filled in place, so a frame leaves
next to nothing for the young collection (stats(): young_objs_per_frame).
"""
from __future__ import annotations

import gc
import math
import time

NAN = float("nan")
REF_POINTS = 500
REF_MOVE_M = 0.10          # the reference goes out again when the driver's path moved by more than this
DEBUG_TOPIC, PLAN_TOPIC, REF_TOPIC = "/ac/viz/drive/debug", "/ac/viz/drive/plan", "/ac/viz/drive/ref"
# DriveDebug float fields filled from the driver log key of the same name
LOG_FLOATS = ("vx", "v_ref", "grip", "mu_hat", "mu_sd", "slack", "slack_max", "solve_ms", "wall_ms", "tc_slip",
              "tc_req", "alpha_f0", "alpha_f_pred", "s", "n")
SKID_PHASES = ("entry", "right_1", "right_2", "left_1", "left_2")


def walk(d, depth: int = 8):
    """The driver and the drivers it wraps (EstimatedDriver, ActuatedDriver, OnlineRefit: inner / driver / drv)."""
    seen = set()
    for _ in range(depth):
        if d is None or id(d) in seen:
            return
        seen.add(id(d))
        yield d
        v = vars(d) if hasattr(d, "__dict__") else {}
        d = v.get("inner") or v.get("driver") or v.get("drv")


def is_mpc(d) -> bool:
    """An MpcDriver itself (its own instance attributes: wrappers such as EstimatedDriver pass attribute reads
    through to the driver they wrap, so hasattr would take the wrapper for it)."""
    own = getattr(d, "__dict__", {})
    return all(k in own for k in ("X", "t_nodes", "path", "sol"))


def find_controller(sd) -> tuple[str, object]:
    """(source, driver): the executed driver's innermost controller, or the first MPC shadow when the executed one is
    not an MPC (source "shadow:<name>"), else the executed one."""
    prim = list(walk(sd.primary))
    for d in prim:
        if is_mpc(d):
            return "primary", d
    for name, s in sd.shadows.items():
        for d in walk(s):
            if is_mpc(d):
                return f"shadow:{name}", d
    return "primary", prim[-1] if prim else sd.primary


def driver_path(d):
    """The path a controller follows (MpcDriver.path, PathDriver.track) or None."""
    for k in ("path", "track"):
        p = getattr(d, k, None)
        if p is not None and hasattr(p, "xy"):
            return p
    return None


def path_points(path, s, n):
    """(x, y) arrays of the points at arc lengths s and lateral offsets n (+ left) on a Track (closed: s wraps) or a
    Route (open: past the end straight on), as their pose_at, vectorized."""
    import numpy as np
    s = np.asarray(s, float)
    S, xy = path.s, path.xy
    if getattr(path, "closed", True):
        s = np.mod(s, path.length)
        i = np.clip(np.searchsorted(S, s, side="right") - 1, 0, len(S) - 1)
    else:
        s = np.maximum(s, 0.0)
        i = np.clip(np.searchsorted(S, s, side="right") - 1, 0, len(S) - 2)
    d = path.seg_dir[i]
    h = path.seg_heading[i]
    t = (s - S[i])[:, None]
    p = xy[i] + t * d
    n = np.asarray(n, float)
    return p[:, 0] - n * np.sin(h), p[:, 1] + n * np.cos(h)


def event_phase(timer, stopping: bool) -> str:
    if stopping:
        return "stopping"
    if timer is None:
        return ""
    st = getattr(timer, "status", "")
    if st == "dnf":
        return "dnf"
    cr = getattr(timer, "crossings", None)
    if type(timer).__name__ == "SkidpadTimer" and cr is not None:
        return SKID_PHASES[len(cr)] if len(cr) < len(SKID_PHASES) else "exit"
    if type(timer).__name__ == "AccelTimer":
        return "staging" if timer.t_start is None else "run" if timer.t_finish is None else "braking"
    lt = getattr(getattr(timer, "timer", None), "laps", None)
    if lt is not None:
        return f"lap_{len(lt) + 1}"
    return str(st)


def _stamp(t: float) -> tuple[int, int]:
    """(sec, nanosec) of a time in s; (0, 0) when not finite."""
    if not (math.isfinite(t) and t >= 0.0):
        return 0, 0
    ns = int(round(t * 1e9))
    return ns // 1_000_000_000, ns % 1_000_000_000


def _f(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return NAN


class DriveViz:
    def __init__(self, node, frame_id: str = "world", plan_every: int = 3, logger=None):
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from visualization_msgs.msg import Marker
        self.node, self.frame_id, self.plan_every = node, frame_id, max(1, int(plan_every))
        self.Marker = Marker
        be = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        log = logger or node.get_logger()
        self.M = self.pub_dbg = None
        try:
            from ac_msgs.msg import DriveDebug
            self.pub_dbg = node.create_publisher(DriveDebug, DEBUG_TOPIC, be)
            self.M = DriveDebug
        except Exception as e:  # noqa: BLE001  (ImportError: an older install; UnsupportedTypeSupport: mixed DLLs)
            log.warning(f"ac_msgs/DriveDebug unusable ({type(e).__name__}: ROS build older than this checkout, "
                        f"rebuild ros2/install): {DEBUG_TOPIC} is off, {PLAN_TOPIC} and {REF_TOPIC} still run")
        self.pub_plan = node.create_publisher(Marker, PLAN_TOPIC, be)
        self.pub_ref = node.create_publisher(Marker, REF_TOPIC, latched)
        self.sd = self.timer = self.ctrl = None
        self.source, self.ref_id, self.k = "primary", None, 0
        self.ref_xy = None         # (s, xy) of the published reference
        self.last_o = None         # the observation of the last frame shown
        self.ms: list[float] = []
        self.kinds: list[bool] = []   # per frame: the plan went out too
        self.young: list[int] = []    # per frame: objects the publishing left to the young collection (net)
        self.max_at = None            # the slowest frame
        # built once, filled in place every frame (publish() serializes at once): no per-frame message garbage
        self._dbg = self.M() if self.M is not None else None
        self._plan_mk = self._marker("mpc_plan", (0.1, 0.9, 0.2, 1.0), 0.15)
        self._plan_pts: list = []
        self.last_ms = NAN
        self.plan_live = False
        self.sent = {"debug": 0, "plan": 0, "plan_delete": 0, "ref": 0}

    # ------------------------------------------------------------------ episode
    def episode(self, sd, timer=None, frame_id: str | None = None) -> None:
        """A new episode's driver stack (its reference goes out at once, latched)."""
        self.sd, self.timer = sd, timer
        if frame_id:
            self.frame_id = frame_id
        self.source, self.ctrl = find_controller(sd)
        self.ms, self.kinds, self.young, self.last_ms, self.k, self.max_at = [], [], [], NAN, 0, None
        self.ref_id, self.ref_xy, self.last_o = None, None, None
        self.sent = dict.fromkeys(self.sent, 0)
        self._ref()

    def stats(self, env=None) -> dict | None:
        """Wall time of the publishing per frame this episode (ms): mean, p50 / p99 / max (all frames, the frames
        with a plan, the debug-only frames), the slowest frame (max_at); the objects a frame left to the young
        collection (young_objs_per_frame: mean, max); with env (AcRosEnv): its "send" section, the whole after_send
        slot that contains the publishing (shadows + this + the young collection), p50 / p99 / max ms, and this
        publishing's share of it; sent counts."""
        if not self.ms:
            return None
        send = {}
        lf = getattr(env, "loop_frames", None)
        if lf:
            a = sorted(f[1] * 1e3 for f in lf)
            q = lambda p: round(a[min(len(a) - 1, int(p * (len(a) - 1)))], 3)  # noqa: E731
            send = {"send_section_ms": [q(0.5), q(0.99), round(a[-1], 3)],
                    "share_of_send": round(sum(self.ms) / max(sum(a), 1e-9), 3)}

        def qs(v, pre=""):
            a = sorted(v)
            if not a:
                return {}
            q = lambda p: round(a[min(len(a) - 1, int(p * (len(a) - 1)))], 4)  # noqa: E731
            return {f"{pre}p50_ms": q(0.5), f"{pre}p99_ms": q(0.99), f"{pre}max_ms": round(a[-1], 4)}
        plan = [m for m, k in zip(self.ms, self.kinds) if k]
        only = [m for m, k in zip(self.ms, self.kinds) if not k]
        return {"frames": len(self.ms), "mean_ms": round(sum(self.ms) / len(self.ms), 4), **qs(self.ms),
                "max_at": self.max_at, **qs(plan, "plan_frames_"), **qs(only, "debug_frames_"),
                "young_objs_per_frame": [round(sum(self.young) / len(self.young), 1), max(self.young)], **send,
                "debug_on": self.pub_dbg is not None, **self.sent}

    def close(self) -> None:
        for p in (self.pub_dbg, self.pub_plan, self.pub_ref):
            if p is not None:
                try:
                    self.node.destroy_publisher(p)
                except Exception:  # noqa: BLE001
                    pass
        self.pub_dbg = self.pub_plan = self.pub_ref = None

    # ------------------------------------------------------------------ per frame
    def frame(self) -> None:
        """One controller frame (after the command is out): debug every frame, the plan every plan_every frames, the
        reference again when the path changed. Never raises into the drive loop."""
        sd = self.sd
        if sd is None or self.pub_plan is None:
            return
        o = getattr(sd, "last_obs", None)
        if o is not None and o is self.last_o:
            return            # a step without a new act (the episode's final brake hold): nothing new to show
        self.last_o = o
        w0, n0 = time.perf_counter(), gc.get_count()[0]
        plan_frame = False
        try:
            log = sd.log
            t = _f(log.get("t", getattr(o, "t", NAN)))
            stamp = _stamp(t)
            if self.pub_dbg is not None:
                self.pub_dbg.publish(self._debug(log, sd, stamp))
                self.sent["debug"] += 1
            plan_frame = self.k % self.plan_every == 0
            if plan_frame:
                self._plan(log, stamp)
                path = driver_path(self.ctrl) if self.k % 60 == 0 else None
                if path is not None and id(path) != self.ref_id:
                    self._ref(only_if_moved=True)
            self.k += 1
        except Exception as e:  # noqa: BLE001  (visualization only: never stop the drive)
            if not getattr(self, "_warned", False):
                self._warned = True
                self.node.get_logger().warning(f"drive_viz: {type(e).__name__}: {e} (further errors not shown)")
        self.last_ms = (time.perf_counter() - w0) * 1e3
        self.young.append(gc.get_count()[0] - n0)
        if self.max_at is None or self.last_ms > self.max_at["ms"]:
            self.max_at = {"ms": round(self.last_ms, 3), "t": round(_f(getattr(o, "t", NAN)), 3), "frame": len(self.ms)}
        self.ms.append(self.last_ms)
        self.kinds.append(plan_frame)

    def _debug(self, log: dict, sd, stamp):
        pre = "" if self.source == "primary" else f"sh_{self.source.split(':', 1)[1]}_"
        g = lambda k: _f(log.get(pre + k, NAN))  # noqa: E731
        m = self._dbg
        m.header.stamp.sec, m.header.stamp.nanosec = stamp
        m.header.frame_id = self.frame_id
        m.source, m.driver = self.source, type(self.ctrl).__name__
        m.mode, m.why = str(log.get(pre + "mode", "")), str(log.get(pre + "why", ""))
        stop = bool(getattr(sd, "stop_mode", False))
        m.phase = 1 if stop else 0
        m.event_phase = event_phase(self.timer, stop)
        c = getattr(sd, "last_cmd", None)
        if c is not None:
            m.steer, m.throttle, m.brake = float(c.steer), float(c.throttle), float(c.brake)
        else:
            m.steer, m.throttle, m.brake = NAN, NAN, NAN
        for k in LOG_FLOATS:
            setattr(m, k, g(k))
        st, qi = g("status"), g("qp_iter")
        m.status = int(st) if math.isfinite(st) else -1
        m.qp_iter = int(qi) if math.isfinite(qi) else 0
        m.fallback = bool(log.get(pre + "fallback", 0))
        m.slack_at = str(log.get(pre + "slack_at", ""))
        fu = log.get(pre + "funnel")             # mpc_recover: [ellipse, alpha_f deg, alpha_r deg] beyond the limits
        m.funnel_open = isinstance(fu, (list, tuple)) and len(fu) == 3
        m.funnel_ell, m.funnel_alpha_f_deg, m.funnel_alpha_r_deg = (_f(v) for v in fu) if m.funnel_open else (NAN,) * 3
        m.funnel_onset = bool(log.get(pre + "funnel_onset", 0))
        m.tc_cut = g("tc")
        m.shadow_ms = _f(log.get("shadow_ms", NAN))
        m.est_vx, m.est_vy, m.est_yaw_rate = (_f(log.get(k, NAN)) for k in ("est_vx", "est_vy", "est_yaw_rate"))
        m.pub_ms = self.last_ms
        return m

    def _marker(self, ns: str, rgba: tuple, width: float, stamp=(0, 0)):
        Mk = self.Marker
        mk = Mk()
        mk.header.stamp.sec, mk.header.stamp.nanosec = stamp
        mk.header.frame_id = self.frame_id
        mk.ns, mk.id, mk.type, mk.action = ns, 0, Mk.LINE_STRIP, Mk.ADD
        mk.pose.orientation.w = 1.0
        mk.scale.x = width
        mk.color.r, mk.color.g, mk.color.b, mk.color.a = rgba
        mk.frame_locked = False
        return mk

    def _plan(self, log: dict, stamp) -> None:
        from geometry_msgs.msg import Point
        d = self.ctrl
        pre = "" if self.source == "primary" else f"sh_{self.source.split(':', 1)[1]}_"
        X, path = getattr(d, "X", None), getattr(d, "path", None)
        if not is_mpc(d) or X is None or path is None or log.get(pre + "mode") not in ("mpc", "recover"):
            if self.plan_live:
                mk = self._marker("mpc_plan", (0.1, 0.9, 0.2, 1.0), 0.15, stamp)
                mk.action = self.Marker.DELETE
                self.pub_plan.publish(mk)
                self.sent["plan_delete"] += 1
                self.plan_live = False
            return
        s0 = _f(log.get(pre + "s", NAN))
        if not math.isfinite(s0):
            return
        mk = self._plan_mk
        mk.header.stamp.sec, mk.header.stamp.nanosec = stamp
        mk.header.frame_id = self.frame_id
        xs, ys = path_points(path, s0 + X[:, 0], X[:, 1])
        pts = self._plan_pts
        if len(pts) != len(xs):
            pts[:] = [Point(z=0.05) for _ in range(len(xs))]
        for p, x, y in zip(pts, xs.tolist(), ys.tolist()):
            p.x, p.y = x, y
        mk.points = pts
        self.pub_plan.publish(mk)
        self.sent["plan"] += 1
        self.plan_live = True

    @staticmethod
    def _moved(old, new) -> bool:
        """Whether the polyline new lies more than REF_MOVE_M from 40 points of old, or old from 40 of new (a refit
        rebuilds the path: the arc length origin and the sampling move, the geometry hardly)."""
        import numpy as np

        def far(pts, poly):
            pts = pts[np.linspace(0, len(pts) - 1, min(40, len(pts))).astype(int)]
            a, b = poly[:-1], poly[1:]
            ab = b - a
            t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(2) / np.maximum((ab ** 2).sum(1), 1e-12)[None],
                        0.0, 1.0)
            d = np.sqrt(((pts[:, None, :] - (a[None] + t[..., None] * ab[None])) ** 2).sum(2)).min(1)
            return float(d.max()) > REF_MOVE_M

        return len(new) < 2 or far(old, new) or far(new, old)

    def _ref(self, only_if_moved: bool = False) -> None:
        """The driver's path, latched (only_if_moved: only when it moved by more than REF_MOVE_M, _moved; a refit that
        moved it less is not worth the frame time)."""
        import numpy as np
        from geometry_msgs.msg import Point
        path = driver_path(self.ctrl)
        if path is None or self.pub_ref is None:
            return
        S, xy = np.asarray(path.s, float), np.asarray(path.xy, float)
        step = max(1, int(math.ceil(len(xy) / REF_POINTS)))
        keep = np.unique(np.r_[np.arange(0, len(xy), step), len(xy) - 1])
        s_k, xy = S[keep], xy[keep]
        self.ref_id = id(path)
        if only_if_moved and self.ref_xy is not None and not self._moved(self.ref_xy[1], xy):
            return
        mk = self._marker("ref_path", (0.2, 0.6, 1.0, 0.9), 0.08)
        mk.points = [Point(x=x, y=y, z=0.02) for x, y in xy.tolist()]
        self.pub_ref.publish(mk)
        self.ref_xy = (s_k, xy)
        self.sent["ref"] += 1
