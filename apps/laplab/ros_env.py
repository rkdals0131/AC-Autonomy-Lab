"""Episode environment on top of ac_relay (the real game, or mock_ac on an isolated namespace).

reset(): teleport (sim command) -> settle at standstill -> arm (DriveControl, new epoch).
step():  publish one DriveCommand, block until the next ground-truth frame (sim clock).
set_velocity(vx, vy): the SET_VELOCITY sim command, not waited for (a velocity kick while driving: the car's body
velocity in its base_link axes where it is; the drive override stays armed); the result lands in sim_results.
A human takeover (USER_BRAKE / USER_STEER / PANIC_F11) and the real car's RES / FAULT raise
Interrupted(human=True); the caller must not re-arm on its own. Everything else (game paused, lease timeout, stale
frames) raises Interrupted(human=False).

platform="realcar" (docs/16 section 2, contract.py): only the contract topics. No sim command: reset() waits until
the car stands still where people put it, then arms. The vehicle comes from `config` (the /ac/sensors/config-shaped
dict of vehicle_spec.platform_config) when the platform does not publish /ac/sensors/config. odom_topic: the pose
input (an INS or an estimated odom instead of the game's GT). Privileged channels the car reports as NaN (wheel
slips, loads) reach the drivers as None.

platform="ac" with odom_topic other than the GT (e.g. /ac/estimation/odom from localization.py, docs/07 section 8):
the GT stays the frame clock and the harness (reset/step return the GT frame: timer, cone hits), and observe(obs)
returns the estimate of that frame (stamp = its header stamp) without the privileged wheel signals (slip angles and
loads are None). With the GT as odom_topic, or on the real car (no GT: odom_topic is the frame clock), observe(obs)
is obs.

as_gate=True (contract v2, as_state.py, docs/16 section 2.3): the stack's AS node decides when the driver may drive.
The env sends a heartbeat "laplab" (0.2 s, with ready / mission / armed) on /diagnostics. reset() before
mark_ready() only waits for the standstill (the look at the start: step() then sends nothing, the car's brakes hold
it); after mark_ready() reset() waits until /ac/as/state is DRIVING (the start button), then arms. While armed, a
state other than DRIVING (or no AsState for 0.5 s) makes step() send zero throttle + full brake (the driver's steer)
until the car stands, then disarm and raise Interrupted('as:<state>', human=True): no re-arm. episode_end(result)
(episode.run_episode, before its release) reports the mission done / failed and holds the brake until the AS node
answers FINISHED (or EMERGENCY). release() clears ready.

slip (slipmeas.py): the slip ratios the driver sees. 'game' = the platform's WheelState.slip_ratio (NaN on the car:
None, no traction control); 'measured' = from the wheel speeds, the odometry's vx (its twist covariance as the vx
sigma) and the effective rolling radius (slip_geom: localization.Geometry of the estimator's model with the
calibrated radius scale; without it WheelState.radius_m x radius_scale), with the IMU's ax from VehicleState.
Default: measured when the driver's state is an estimate (an estimated odom in the game, the real car), else game.
"""
from __future__ import annotations

import json
import math
import threading
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from ac_msgs.msg import DriveCommand, DriveState, SimCommandResult, VehicleState, WheelState
from ac_msgs.srv import DriveControl, SimCommand
from nav_msgs.msg import Odometry
from std_msgs.msg import String

from driver import Command, Obs, VehicleInfo
from envs import Interrupted
from lowprio import process_counters
from slipmeas import MeasuredSlip, resolve_source

AXES_ALL = 0b111
# DriveState.DISARM_*: after these the driver must not re-arm on its own (people / the car's safety took over)
HUMAN_REASONS = {2: "USER_BRAKE", 3: "USER_STEER", 4: "PANIC_F11", 9: "RES", 10: "FAULT"}
DISARM_NAMES = {0: "NONE", 1: "TIMEOUT", 2: "USER_BRAKE", 3: "USER_STEER", 4: "PANIC_F11", 5: "PAUSED",
                6: "HOST", 7: "REPLAY", 8: "SIM_COMMAND", 9: "RES", 10: "FAULT"}
GT_ODOM = "/ac/ground_truth/ego/odom"
SIM_OK, SIM_NOT_VERIFIED, SIM_PENDING = 1, 4, 0


def _vy_sd(m) -> float | None:
    """The odometry's vy sigma from its twist covariance (localization.py fills u / v; a GT odom leaves it 0)."""
    var = float(m.twist.covariance[7])
    return math.sqrt(var) if var > 0.0 and math.isfinite(var) else None


def _pos_sd(m) -> float | None:
    """The odometry's position sigma along its heading, from its pose covariance (None when it gives none)."""
    c = m.pose.covariance
    y = _yaw(m.pose.pose.orientation)
    cy, sy = math.cos(y), math.sin(y)
    var = cy * cy * float(c[0]) + 2.0 * cy * sy * float(c[1]) + sy * sy * float(c[7])
    return math.sqrt(var) if var > 0.0 and math.isfinite(var) else None


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _stamp(h) -> float:
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def _finite(v) -> tuple | None:
    """A wheel channel as a tuple, or None when the platform does not measure it (NaN)."""
    t = tuple(float(x) for x in v)
    return t if all(math.isfinite(x) for x in t) else None


class AcRosEnv:
    def __init__(self, owner: str = "laplab", stale_s: float = 1.0, odom_topic: str = GT_ODOM, platform: str = "ac",
                 config: dict | None = None, still_timeout_s: float = 30.0, radius_scale: float = 1.0,
                 state_wait_s: float = 0.012, as_gate: bool = False, go_timeout_s: float = 900.0,
                 slip: str | None = None, slip_geom=None):
        if platform not in ("ac", "realcar"):
            raise ValueError(f"platform {platform}: ac or realcar")
        self.platform, self.odom_topic, self.still_timeout_s = platform, odom_topic, still_timeout_s
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("laplab")
        self.owner = owner
        self.stale_s = stale_s
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        tl = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        n = self.node
        self.pub = n.create_publisher(DriveCommand, "/ac/drive/command",
                                      QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.cli_drive = n.create_client(DriveControl, "/ac/drive/control")
        self.cli_sim = n.create_client(SimCommand, "/ac/sim/command") if platform == "ac" else None
        self.odom: Odometry | None = None
        self.odom_count = 0
        self.vs: VehicleState | None = None
        self.wheels: WheelState | None = None
        self.ds: DriveState | None = None
        self.config: dict | None = None
        self.sim_results: dict[int, SimCommandResult] = {}
        # the game: the GT is the frame clock, an estimate on odom_topic is only the driver's view (observe)
        self.est_topic = odom_topic if platform == "ac" and odom_topic != GT_ODOM else None
        self.state_wait_s, self.radius_scale = state_wait_s, radius_scale
        self.est: dict[float, Odometry] = {}
        self.est_stats = {"exact": 0, "older": 0, "wait_ms_max": 0.0}
        self.slip_source = resolve_source(slip, estimated_state=platform == "realcar" or self.est_topic is not None)
        self.slip_geom = slip_geom
        self.slip_meas: MeasuredSlip | None = None
        self._ax_prev: tuple[float, float] | None = None
        n.create_subscription(Odometry, GT_ODOM if self.est_topic else odom_topic, self._on_odom, rel)
        if self.est_topic:
            n.create_subscription(Odometry, self.est_topic, self._on_est, rel)
        n.create_subscription(VehicleState, "/ac/vehicle/state", lambda m: self._store("vs", m), rel)
        n.create_subscription(DriveState, "/ac/drive/state", lambda m: self._store("ds", m), rel)
        n.create_subscription(WheelState, "/ac/wheels/state", lambda m: self._store("wheels", m), rel)
        if platform == "ac":
            n.create_subscription(SimCommandResult, "/ac/sim/command_result",
                                  lambda m: self.sim_results.__setitem__(m.command_id, m),
                                  QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE))
        n.create_subscription(String, "/ac/sensors/config", self._on_config, tl)
        self.epoch = 0
        self.seq = 0
        self.armed = False
        self.vehicle = VehicleInfo()
        self.last_odom_wall = 0.0
        self.cb_count = 0
        self.frames_skipped = 0   # frames older than the newest when step() returned (controller slower than the game)
        self.cmd_gaps: list = []  # while armed: the times between two published commands (the lease's margin), s
        self._last_pub: float | None = None
        self.loop_frames: list = []  # while armed, per frame (s): act, send, wait, longest spin, drain, callbacks
        self.late: list = []      # commands later than 50 ms after the previous one (cmd_gap_summary)
        self._t_out: float | None = None
        self._loop_mark = ("", 0.0)
        self._pc, self._pc_class, self.pf_max, self.class_changes = None, None, 0, 0
        self._pub_end = 0.0
        self._gc_seen = 0
        self.gc_ms: list = []     # while armed: the garbage collector's pauses (generation, ms), any thread
        self._gc_t0 = 0.0
        import gc
        gc.callbacks.append(self._on_gc)
        self.static_config = config
        if config is not None:
            self._apply_config(config)
        self.as_gate, self.go_timeout_s = as_gate, go_timeout_s
        self.as_state = None            # the newest ac_msgs/AsState
        self.as_wall = 0.0
        self.ready, self.mission = False, "running"
        self.estop: dict | None = None  # armed and the AS left DRIVING: {"t0", "still", "state"}
        self.as_log: list = []          # what the gate did: [{"t", "what", ...}]
        if as_gate:
            from ac_msgs.msg import AsState
            import contract
            n.create_subscription(AsState, "/ac/as/state", self._on_as, tl)
            self.hb = contract.Heartbeat(n, "laplab", period_s=0.2, values=lambda: {
                "ready": int(self.ready), "mission": self.mission, "armed": int(self.armed)})

    # ------------------------------------------------------------ plumbing
    def _on_as(self, m) -> None:
        self.as_state, self.as_wall = m, time.monotonic()
        self.cb_count += 1

    def _as_name(self) -> str:
        from as_state import STATE_NAMES
        if self.as_state is None or time.monotonic() - self.as_wall > 0.5:
            return "NO_AS_STATE"
        return STATE_NAMES.get(int(self.as_state.state), str(self.as_state.state))

    def mark_ready(self) -> None:
        """The drivers are built: the next reset() waits for the go (AS DRIVING) and arms."""
        self.ready = True
        self.as_log.append({"t": time.monotonic(), "what": "ready"})

    def episode_end(self, result: dict, hold_s: float = 10.0) -> None:
        """AS gate: report the mission (done: the episode finished and the car stopped) and hold the brake until the
        AS node answers FINISHED / EMERGENCY (or hold_s)."""
        if not (self.as_gate and self.armed):
            return
        ok = result.get("status") == "ok" and result.get("stopped", True)
        self.mission = "done" if ok else "failed"
        self.hb.publish()
        self.as_log.append({"t": time.monotonic(), "what": f"mission_{self.mission}"})
        end = time.monotonic() + hold_s
        while time.monotonic() < end and self._as_name() not in ("FINISHED", "EMERGENCY"):
            self._publish(Command(brake=1.0))
            self.spin_for(0.02)
        result["as_state"] = self._as_name()
        self.as_log.append({"t": time.monotonic(), "what": "as_answer", "state": result["as_state"]})

    def _store(self, name: str, m) -> None:
        setattr(self, name, m)
        self.cb_count += 1

    def _on_odom(self, m: Odometry) -> None:
        self.odom = m
        self.odom_count += 1
        self.cb_count += 1
        self.last_odom_wall = time.monotonic()

    def _on_est(self, m: Odometry) -> None:
        self.est[round(_stamp(m.header), 4)] = m
        while len(self.est) > 120:
            self.est.pop(next(iter(self.est)))
        self.cb_count += 1

    def observe(self, o: Obs) -> Obs:
        """The driver's view of the frame o: o itself, or the estimate on odom_topic for o's stamp (waits up to
        state_wait_s for it; else the newest older estimate, its stamp tells the age)."""
        if self.est_topic is None:
            return o
        key = round(o.t, 4)
        w0 = time.monotonic()
        while key not in self.est and time.monotonic() - w0 < self.state_wait_s:
            rclpy.spin_once(self.node, timeout_sec=0.001)
        m = self.est.get(key)
        if m is None:
            old = [k for k in self.est if k <= key]
            if not old:
                raise Interrupted(f"no_state_estimate on {self.est_topic}")
            m = self.est[max(old)]
            self.est_stats["older"] += 1
        else:
            self.est_stats["exact"] += 1
        self.est_stats["wait_ms_max"] = max(self.est_stats["wait_ms_max"], (time.monotonic() - w0) * 1e3)
        tw = m.twist.twist
        slip = self._measured_slip(m) if self.slip_source == "measured" else o.slip_ratio
        return Obs(t=o.t, x=m.pose.pose.position.x, y=m.pose.pose.position.y, yaw=_yaw(m.pose.pose.orientation),
                   vx=tw.linear.x, vy=tw.linear.y, yaw_rate=tw.angular.z, gear=o.gear, rpm=o.rpm, slip_ratio=slip,
                   slip_angle_deg=None, wheel_load_n=None, stamp=_stamp(m.header), steer_meas=o.steer_meas,
                   vy_sd=_vy_sd(m), pos_sd=_pos_sd(m))

    def _measured_slip(self, m: Odometry) -> tuple | None:
        """slipmeas.MeasuredSlip on the newest wheel speeds and odometry m (None without finite wheel speeds)."""
        w = self.wheels
        if w is None:
            return None
        om = [float(v) for v in w.angular_velocity_radps]
        if not all(math.isfinite(v) for v in om):
            return None
        if self.slip_meas is None:
            g = self.slip_geom
            if g is not None:
                self.slip_meas = MeasuredSlip.from_geometry(g)
            else:
                from localization import Geometry
                rr = [float(r) for r in w.radius_m if math.isfinite(r) and r > 0.0]
                g = Geometry(None, self.vehicle)
                self.slip_meas = MeasuredSlip(g.wx, g.wy, (sum(rr) / len(rr) if rr else g.R) * self.radius_scale)
        tw = m.twist.twist
        t = _stamp(m.header)
        p_ref = float(getattr(self.slip_geom, "p_ref", 0.0))
        df = [float(v) for v in w.steering_angle_rad[:2]]
        df = df if all(math.isfinite(v) for v in df) else (0.0, 0.0)
        ax = None
        vs = self.vs
        if vs is not None and math.isfinite(vs.acceleration_base_mps2[0]):
            ax = float(vs.acceleration_base_mps2[0])
        elif self._ax_prev is not None and t > self._ax_prev[0]:      # no IMU on the message: the estimate's change
            ax = (tw.linear.x - self._ax_prev[1]) / (t - self._ax_prev[0])
        self._ax_prev = (t, tw.linear.x)
        var = float(m.twist.covariance[0])
        return self.slip_meas.ratios(om, tw.linear.x, tw.linear.y - tw.angular.z * p_ref, tw.angular.z, df, ax=ax,
                                     sigma_v=math.sqrt(var) if var > 0.0 and math.isfinite(var) else None)

    def _drain(self, max_callbacks: int = 200) -> None:
        """Run every callback that is already waiting, so odom/state/wheels are the newest frame. spin_once runs one
        callback; with queues of depth 10 a slow controller would otherwise read frames up to 10 behind."""
        for _ in range(max_callbacks):
            c = self.cb_count
            rclpy.spin_once(self.node, timeout_sec=0.0)
            if self.cb_count == c:
                return

    def _on_config(self, m: String) -> None:
        if self.static_config is not None:      # --vehicle given: the file is the vehicle
            return
        try:
            self._apply_config(json.loads(m.data))
        except (ValueError, TypeError):
            pass

    def _apply_config(self, cfg: dict) -> None:
        self.config = cfg
        if self.static_config is not None:
            from vehicle_spec import vehicle_from_config
            self.vehicle = vehicle_from_config(cfg.get("vehicle", {}))
        else:
            self.vehicle = VehicleInfo.from_config(cfg.get("vehicle", {}))

    def spin_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=min(0.02, max(0.0, end - time.monotonic())))

    def _wait(self, cond, timeout: float, what: str):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = cond()
            if v:
                return v
            rclpy.spin_once(self.node, timeout_sec=0.02)
        raise TimeoutError(f"timed out waiting for {what}")

    def _call(self, client, req, timeout: float = 5.0):
        if not client.wait_for_service(timeout_sec=timeout):
            raise TimeoutError(f"service {client.srv_name} not available (is the relay running?)")
        fut = client.call_async(req)
        end = time.monotonic() + timeout
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
        if not fut.done():
            raise TimeoutError(f"no response from {client.srv_name}")
        return fut.result()

    def wait_ready(self, timeout: float = 20.0) -> dict:
        """Waits for the relay: config (track/car/vehicle), ground truth and vehicle state."""
        self._wait(lambda: self.config is not None and self.odom is not None and self.vs is not None,
                   timeout, f"/ac/sensors/config (or --vehicle), {self.odom_topic} and /ac/vehicle/state")
        return {"track_id": self.vs.track_id or self.config.get("track_id", ""),
                "car_id": self.vs.car_id or self.config.get("car_id", "")}

    def obs(self) -> Obs:
        m, vs, w = self.odom, self.vs, self.wheels
        tw = m.twist.twist
        return Obs(t=_stamp(m.header), x=m.pose.pose.position.x, y=m.pose.pose.position.y,
                   yaw=_yaw(m.pose.pose.orientation), vx=tw.linear.x, vy=tw.linear.y, yaw_rate=tw.angular.z,
                   gear=int(vs.gear) if vs else 1, rpm=float(vs.rpm) if vs else 0.0,
                   slip_ratio=(self._measured_slip(m) if self.slip_source == "measured" and self.est_topic is None
                               else _finite(w.slip_ratio) if w else None),
                   slip_angle_deg=_finite(w.slip_angle_deg) if w else None,
                   wheel_load_n=_finite(w.load_n) if w else None,
                   steer_meas=self._steer_meas(vs), vy_sd=_vy_sd(m), pos_sd=_pos_sd(m))

    def _steer_meas(self, vs) -> float | None:
        """Applied steering in command units (+ left): AC's steering angle (+ right, degrees) over the steer lock."""
        lock = float((self.config or {}).get("vehicle", {}).get("steer_lock_deg", 0.0) or 0.0)
        if vs is None or lock <= 0.0 or not math.isfinite(vs.steering_deg_applied):
            return None
        return max(-1.0, min(1.0, -float(vs.steering_deg_applied) / lock))

    def _publish(self, c: Command) -> None:
        msg = DriveCommand()
        msg.owner = self.owner
        msg.epoch = self.epoch
        self.seq += 1
        msg.sequence = self.seq
        msg.sent_steady_ns = time.perf_counter_ns()
        msg.axes = AXES_ALL
        msg.steering = float(max(-1.0, min(1.0, c.steer)))
        msg.throttle = float(max(0.0, min(1.0, c.throttle)))
        msg.brake = float(max(0.0, min(1.0, c.brake)))
        msg.clutch = 1.0
        msg.requested_gear = int(max(-2, min(127, c.gear)))
        t_pub = time.monotonic()
        self.pub.publish(msg)
        now = time.monotonic()
        if self.armed and self._last_pub is not None:
            gap = now - self._last_pub
            self.cmd_gaps.append(gap)
            pc = process_counters()
            if gap > 0.05:          # a late command: which part of the loop it came from (sections of the frame)
                what, t0 = self._loop_mark
                last = self.loop_frames[-1] if self.loop_frames else None
                e = {"gap_ms": round(gap * 1e3, 1), "in": what,
                     "act_ms": round((t0 - self._t_out) * 1e3, 1) if what == "act" and self._t_out else None,
                     "pub_ms": round((now - t_pub) * 1e3, 1),
                     # this frame from its start to the publish call; the bookkeeping after the command before
                     "pre_ms": round((t_pub - t0) * 1e3, 1) if what == "act" else None,
                     "after_prev_ms": round((self._pub_end - self._last_pub) * 1e3, 1),
                     "prev_frame_ms": [round(x * 1e3, 1) for x in last[:5]] + [last[5]] if last else None,
                     "threads": sorted(t.name for t in threading.enumerate() if t is not threading.main_thread()),
                     "gc_ms": round(sum(m for _, m in self.gc_ms[self._gc_seen:]), 1)}
                if pc is not None and self._pc is not None:
                    # page faults since the command before (a trimmed working set faulting back in), the working
                    # set, and the priority class if something changed it since the arm (a process tamer)
                    e["page_faults"] = pc[0] - self._pc[0]
                    e["ws_mb"] = round(pc[1] / 2 ** 20)
                    if pc[2] != self._pc_class:
                        e["priority_class"] = hex(pc[2])
                self.late.append(e)
            if pc is not None:
                if self._pc is not None:
                    self.pf_max = max(self.pf_max, pc[0] - self._pc[0])
                self._pc = pc
                if pc[2] != self._pc_class:
                    self.class_changes += 1
            self._gc_seen = len(self.gc_ms)
        self._last_pub = now if self.armed else None
        self._pub_end = time.monotonic()

    def _on_gc(self, phase: str, info: dict) -> None:
        if phase == "start":
            self._gc_t0 = time.monotonic()
        elif self.armed and self._gc_t0:
            self.gc_ms.append((int(info.get("generation", -1)), (time.monotonic() - self._gc_t0) * 1e3))

    def cmd_gap_summary(self) -> dict:
        """The command gaps while armed (since the last arm): max / p99 (ms), how many exceeded half the lease, the
        loop's sections per frame (p50 / p99 / max ms: act = the caller's work between two frames (driver, timer,
        recorder), send = after_send (shadows), wait = for the next frame, spin = the longest single spin_once in
        that wait, drain = the callbacks waiting behind the frame), the garbage collector's longest pause per
        generation, and the late commands (> 50 ms): the section they fell in ('act': the frame's command, act_ms
        the caller's work before it / 'wait': a re-send while waiting), the previous frame's sections [act, send,
        wait, spin, drain, callbacks], the other threads alive and the GC time since the command before."""
        from contract import COMMAND_LEASE_S
        g = sorted(self.cmd_gaps)
        if not g:
            return {"n": 0}
        out = {"n": len(g), "max_ms": round(g[-1] * 1e3, 1), "p99_ms": round(g[int(0.99 * (len(g) - 1))] * 1e3, 1),
               "over_half_lease": sum(1 for x in g if x > 0.5 * COMMAND_LEASE_S)}
        if self.loop_frames:
            import numpy as np
            a = np.asarray(self.loop_frames, float)
            out["sections_ms"] = {k: [round(float(np.percentile(a[:, i], q)) * 1e3, 1) for q in (50, 99, 100)]
                                  for i, k in enumerate(("act", "send", "wait", "spin", "drain"))}
            out["drain_callbacks_max"] = int(a[:, 5].max())
        out["late"] = sorted(self.late, key=lambda e: -e["gap_ms"])[:8]
        out["page_faults_max"] = self.pf_max     # the most page faults between two commands
        if self.class_changes:                   # commands sent while the priority class was not the arm's
            out["class_changed_frames"] = self.class_changes
        if self.gc_ms:
            out["gc_ms_max"] = {str(g): round(max(m for gg, m in self.gc_ms if gg == g), 1)
                                for g in sorted({g for g, _ in self.gc_ms})}
            out["gc_n"] = len(self.gc_ms)
        return out

    def _check(self) -> None:
        if self.as_gate and self.estop is None and self.armed and self._as_name() != "DRIVING":
            self.estop = {"t0": time.monotonic(), "still": None, "state": self._as_name()}
            self.as_log.append({"t": self.estop["t0"], "what": "estop", "state": self.estop["state"]})
        if self.vs is not None and self.vs.paused:
            raise Interrupted("game_paused")
        ds = self.ds
        if self.armed and ds is not None and ds.epoch == self.epoch and not ds.armed and ds.disarm_reason:
            self.armed = False
            name = DISARM_NAMES.get(ds.disarm_reason, str(ds.disarm_reason))
            raise Interrupted(f"disarmed:{name}", human=ds.disarm_reason in HUMAN_REASONS)

    # ------------------------------------------------------------ episode interface
    def reset(self, x: float, y: float, yaw: float) -> Obs:
        if self.armed:
            self.release()
        self._wait(lambda: self.vs is not None and not self.vs.paused, 3600.0, "the game to be unpaused")
        if self.as_gate:
            self.mission, self.estop = "running", None
            if not self._settle(self.still_timeout_s):
                raise Interrupted("not_standing_still")
            if not self.ready:          # the look at the start: no arm, the car's brakes hold it
                return self.obs()
            end = time.monotonic() + self.go_timeout_s
            while self._as_name() != "DRIVING":
                if self._as_name() in ("EMERGENCY", "OFF", "FINISHED") or time.monotonic() > end:
                    self.ready = False
                    raise Interrupted(f"as:{self._as_name()} before the go", human=True)
                rclpy.spin_once(self.node, timeout_sec=0.02)
            self.as_log.append({"t": time.monotonic(), "what": "go_seen"})
            self._arm()
            self.as_log.append({"t": time.monotonic(), "what": "armed", "epoch": self.epoch})
            return self.obs()
        if self.platform == "realcar":
            # people put the car at the start; the stack only waits for it to stand still
            if not self._settle(self.still_timeout_s):
                raise Interrupted("not_standing_still")
        else:
            self._teleport(x, y, yaw)
            self._settle()
        self._arm()
        return self.obs()

    def _teleport(self, x: float, y: float, yaw: float, attempts: int = 2, vx: float = 0.0, vy: float = 0.0) -> None:
        """TELEPORT to the base_link pose; vx, vy: the body velocity it is given (base_link axes, 0 = standing)."""
        last = ""
        for _ in range(attempts):
            req = SimCommand.Request()
            req.command = SimCommand.Request.TELEPORT
            req.x, req.y, req.yaw = float(x), float(y), float(yaw)
            req.vx, req.vy = float(vx), float(vy)
            res = self._call(self.cli_sim, req)
            if not res.accepted:
                last = f"teleport rejected: {res.message}"
                continue
            r = self._wait(lambda: (self.sim_results.get(res.command_id)
                                    if self.sim_results.get(res.command_id) is not None
                                    and self.sim_results[res.command_id].result != SIM_PENDING else None),
                           10.0, "the teleport result")
            if r.result == SIM_OK:
                return
            o = self.obs()
            if r.result == SIM_NOT_VERIFIED and math.hypot(o.x - x, o.y - y) < 1.5:
                return
            last = f"teleport {r.result_name}: {r.message}"
        raise Interrupted(f"reset_failed: {last}")

    def set_velocity(self, vx: float, vy: float):
        """SET_VELOCITY (not waited for): the future of the call; its command_id keys sim_results."""
        if self.cli_sim is None:
            raise RuntimeError("no sim command on this platform")
        req = SimCommand.Request()
        req.command = SimCommand.Request.SET_VELOCITY
        req.vx, req.vy = float(vx), float(vy)
        return self.cli_sim.call_async(req)

    def _settle(self, timeout: float = 4.0) -> bool:
        end = time.monotonic() + timeout
        still_since = None
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if self.odom is None:
                continue
            if self.obs().speed < 0.15:
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since > 0.4:
                    return True
            else:
                still_since = None
        return False

    def _arm(self) -> None:
        # The relay must have matched our command publisher first, or the lease runs out before command 1.
        self._wait(lambda: self.pub.get_subscription_count() > 0, 5.0, "a subscriber on /ac/drive/command")
        req = DriveControl.Request()
        req.owner, req.arm, req.axes = self.owner, True, AXES_ALL
        res = self._call(self.cli_drive, req)
        if not res.accepted:
            raise Interrupted(f"arm_rejected: {res.message}")
        self.epoch, self.seq = int(res.epoch), 0
        self.cmd_gaps, self._last_pub = [], None
        self.loop_frames, self.late, self._t_out, self._loop_mark = [], [], None, ("arm", time.monotonic())
        self.gc_ms, self._gc_seen = [], 0
        self._pc = process_counters()
        self._pc_class = self._pc[2] if self._pc else None
        self.pf_max, self.class_changes = 0, 0
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            self._publish(Command(brake=1.0))
            self.spin_for(0.02)
            ds = self.ds
            if ds is not None and ds.armed and ds.epoch == self.epoch:
                self.armed = True
                return
        raise Interrupted("arm_not_confirmed")

    # called right after each step() publishes its command, before waiting for the next frame (drive.py: the
    # shadow drivers run there, so they do not delay the executed command); None = nothing
    after_send = None

    def _estop_cmd(self, cmd: Command) -> Command:
        """AS gate: armed while the AS is not DRIVING: zero throttle + full brake until the car stands, then
        disarm and stop (no re-arm)."""
        e, now = self.estop, time.monotonic()
        if self.odom is not None and self.obs().speed < 0.15:
            e["still"] = e["still"] or now
        else:
            e["still"] = None
        if (e["still"] is not None and now - e["still"] > 0.3) or now - e["t0"] > 8.0:
            self.as_log.append({"t": now, "what": "estop_release", "standstill": e["still"] is not None})
            self.release()
            raise Interrupted(f"as:{e['state']}", human=True)
        return Command(steer=cmd.steer, throttle=0.0, brake=1.0)

    def step(self, cmd: Command) -> Obs:
        t_in = time.monotonic()
        self._check()
        passive = self.as_gate and not self.armed     # the look before the go: send nothing
        if self.estop is not None:
            cmd = self._estop_cmd(cmd)
        if not passive:
            self._loop_mark = ("act", t_in)            # what ran since the previous frame (a long gap is blamed on it)
            self._publish(cmd)
        n0 = self.odom_count
        t_pub = time.monotonic()
        if self.after_send is not None:
            self.after_send()
        start = last_pub = t_sent = time.monotonic()
        spin_max = 0.0
        while self.odom_count == n0:
            w = time.monotonic()
            rclpy.spin_once(self.node, timeout_sec=0.005)
            now = time.monotonic()
            spin_max = max(spin_max, now - w)
            if now - start > self.stale_s:
                raise Interrupted("stale_ground_truth")
            if now - last_pub > 0.08 and not passive:  # slow frame: keep the bridge's 200 ms lease alive
                self._loop_mark = ("wait", now)
                self._publish(cmd)
                last_pub = now
        n1, t_frame, cb0 = self.odom_count, time.monotonic(), self.cb_count
        self._drain()
        self.frames_skipped += self.odom_count - n1
        self._check()
        t_out = time.monotonic()
        if self.armed:
            self.loop_frames.append((t_in - self._t_out if self._t_out else 0.0, t_sent - t_pub, t_frame - t_sent,
                                     spin_max, t_out - t_frame, self.cb_count - cb0))
        self._t_out = t_out
        return self.obs()

    def release(self) -> None:
        if self.epoch:
            try:
                req = DriveControl.Request()
                req.owner, req.arm, req.axes = self.owner, False, AXES_ALL
                self._call(self.cli_drive, req, timeout=3.0)
            except TimeoutError:
                pass
        self.armed = False
        self.ready = False

    def close(self) -> None:
        import gc
        if self._on_gc in gc.callbacks:
            gc.callbacks.remove(self._on_gc)
        try:
            self.release()
        finally:
            self.node.destroy_node()
