"""DynEnv behind the platform side of the ROS contract (contract.py, docs/16 section 2.2): an AC-free stand-in for the
car's car_bridge whose plant is a DynEnv model (the spec's, in realcar_bringup --mock), so the bringup verdict tests
the stack on the car's dynamics, not on a kinematic toy (mock_ac: no tyre slip, its own steering and a fixed 7.5 m/s^2).

    # realcar_bringup --mock <track> starts it; alone, on a private domain (never the game's 43):
    python apps/laplab/dyn_platform.py --track FSK-2026-Skidpad --model <DynEnv model JSON> \
        --vehicle docs/profiles/fs_spec_example.json --domain 56 --stats <file.json>

Publishes, with the relay's QoS (state topics reliable depth 10, the cone detector best effort depth 2, the config
latched), stamped with the platform clock (seconds since start, as the game's sim clock):
- /ac/ground_truth/ego/odom: base_link (rear axle) pose and body twist, every plant frame (the car's INS)
- /ac/vehicle/state: speed, gear, applied steering (hand-wheel deg, + right) / pedals, body rates and accelerations;
  rpm NaN, no lap fields (as the car)
- /ac/wheels/state: wheel speeds, road-wheel angles, rolling radius; loads, slips, forces NaN (as the car)
- /ac/drive/state: armed, epoch, last sequence, disarm reason, applied commands (every frame)
- /ac/sensing/cones: the relay's virtual cone detector (sensor_synthesizer.cpp simulate_cone_scan: range, FOV,
  occlusion, detection probability, range / bearing noise, colour errors) with the preset's cone_detector block, on
  the track's surveyed cones, seeded
- /ac/sensors/config: vehicle_spec.platform_config of --vehicle (latched JSON)
Serves:
- /ac/drive/control: arm = a new epoch for that owner; the car is armed by the first command of the epoch (as the
  relay + game). Disarm request -> DISARM_HOST.
- /ac/sim/command: TELEPORT (with the request's body velocity vx, vy: 0 = standing; refused while armed, people
  put the car at the start) and SET_VELOCITY (the body velocity where the car is, armed or not, yaw rate and wheel
  speeds kept: the game's velocity kick); /ac/sim/command_result. vx, vy as the game's: base_link axes, at the
  point VehicleState.velocity_base_mps reports.
Drive-by-wire as the car_bridge: a command lease of contract.COMMAND_LEASE_S from the arrival of the newest command
of the epoch; a lost lease disarms (TIMEOUT) and stays disarmed for that epoch (the car never re-arms on its own).
Disarmed, the plant gets no throttle, full brake and the wheel straight (the car's brakes hold it).
Real time: one plant frame per model dt on absolute deadlines (a frame later than one dt skips ahead, no burst); the
ROS callbacks run on their own executor thread. --stats writes the frame timing, the late frames and the lease
events on exit (Ctrl+C, --seconds or --stop-file).
ROS_DOMAIN_ID: --domain (or the environment's), set in-process before rclpy starts and checked from inside the node;
the game's 43 is refused.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

GAME_DOMAIN = 43
COLORS = {"left": 1, "blue": 1, "right": 2, "yellow": 2, "orange": 3, "orange_small": 3, "center": 4,
          "orange_large": 4, "big_orange": 4}        # track_loader.cpp parse_side_color -> ac_msgs/Cone COLOR_*
SWAP = {1: 2, 2: 1, 3: 4, 4: 3}                      # sensor_synthesizer.cpp swapped_color


# ----------------------------------------------------------------------------------------------- cones
def track_cones(track: str, tracks_dir: Path = REPO / "tracks") -> tuple[np.ndarray, np.ndarray]:
    """(xy (n, 2), colour (n,)) of the surveyed cones in the track frame (the projection track.py uses)."""
    j = json.loads((Path(tracks_dir) / f"{track}.json").read_text(encoding="utf-8"))
    proj = j.get("projection", {})
    lat0, lng0 = proj.get("lat0", 0.0), proj.get("lng0", 0.0)
    mlat, mlng = proj.get("mlat", 110540.0), proj.get("mlng", 1.0)
    cs = j.get("cones", [])
    xy = np.array([[(c["lng"] - lng0) * mlng, (c["lat"] - lat0) * mlat] for c in cs], float).reshape(-1, 2)
    col = np.array([COLORS.get(str(c.get("side", "")).lower(), 0) for c in cs], int)
    return xy, col


def detector_config(preset: Path = REPO / "bridge" / "presets" / "default.json") -> dict:
    d = json.loads(Path(preset).read_text(encoding="utf-8"))
    return dict(d.get("sensors", d).get("cone_detector") or d.get("cone_detector") or {})


class ConeDetector:
    """A port of the relay's virtual detector (simulate_cone_scan) for a flat ground: the scan of the cones seen from
    base_link pose (x, y, yaw), detections in base_link through the nominal mount."""

    def __init__(self, cfg: dict, xy: np.ndarray, color: np.ndarray, seed: int = 0):
        g = lambda k, d: float(cfg.get(k, d))  # noqa: E731
        self.mount = np.array(cfg.get("mount_pos_base_m", [0.48, 0.0, 1.02]), float)
        self.rate_hz, self.max_r, self.min_r = g("rate_hz", 20.0), g("max_range_m", 25.0), g("min_range_m", 0.8)
        self.half_fov = 0.5 * math.radians(g("hfov_deg", 110.0))
        self.pct, self.quad, self.sig_min = g("range_noise_pct", 0.015), g("range_noise_quad_per_m", 0.0), \
            g("min_range_sigma_m", 0.02)
        self.sig_b = math.radians(g("bearing_noise_deg", 0.3))
        self.p_near, self.r50, self.fall = g("detect_prob_near", 1.0), g("range_50pct_m", 0.0), g("falloff_width_m", 2.0)
        self.dropout = g("dropout_prob", 0.02)
        self.acc0, self.acc1, self.swap = g("color_accuracy", 0.96), g("color_accuracy_at_max_range", -1.0), \
            g("color_swap_share", 0.0)
        self.occlusion, self.base_r = bool(cfg.get("occlusion", False)), g("cone_base_radius_m", 0.114)
        self.cone_h, self.min_vis = g("cone_height_m", 0.325), g("min_visible_fraction", 0.4)
        self.xy, self.color = xy, color
        self.rng = np.random.default_rng(seed)

    def _sigma_r(self, r: float) -> float:
        return max(self.sig_min, self.pct * r + self.quad * r * r)

    def scan(self, x: float, y: float, yaw: float) -> list[tuple]:
        """[(x, y, z, colour, confidence, cov_xy (4,))] in base_link."""
        c, s = math.cos(yaw), math.sin(yaw)
        sx, sy = x + c * self.mount[0] - s * self.mount[1], y + s * self.mount[0] + c * self.mount[1]
        d = self.xy - (sx, sy)
        lx, ly = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
        rng_, brg = np.hypot(lx, ly), np.arctan2(ly, lx)
        hw = np.arctan2(self.base_r, np.maximum(rng_, 1e-6))
        keep = np.flatnonzero((rng_ >= 0.05) & (rng_ <= max(self.max_r, self.min_r + 1e-3))
                              & (np.abs(brg) <= self.half_fov + hw))
        keep = keep[np.argsort(rng_[keep])]
        vis = np.ones(len(keep))
        if self.occlusion and self.cone_h > 0.0:
            h = self.mount[2]                          # sensor height above a cone base (flat ground)
            for i in range(len(keep)):
                fi = keep[i]
                for k in range(i):
                    ni = keep[k]
                    lo = max(brg[fi] - hw[fi], brg[ni] - hw[ni])
                    hi = min(brg[fi] + hw[fi], brg[ni] + hw[ni])
                    if hi <= lo:
                        continue
                    ov = min(max((hi - lo) / (2.0 * hw[fi]), 0.0), 1.0)
                    shadow = h - (h - self.cone_h) * (rng_[fi] / rng_[ni])
                    vis[i] *= 1.0 - ov * min(max(shadow / self.cone_h, 0.0), 1.0)
        out = []
        u = self.rng.random
        for i, ci in enumerate(keep):
            r, b = float(rng_[ci]), float(brg[ci])
            if r < self.min_r or abs(b) > self.half_fov or (self.occlusion and vis[i] < self.min_vis):
                continue
            p = self.p_near * (1.0 - self.dropout) * vis[i]
            if self.r50 > 0.0:
                p /= 1.0 + math.exp((r - self.r50) / max(0.05, self.fall))
            if u() >= p:
                continue
            sr = self._sigma_r(r)
            mr = max(0.1, r + self.rng.normal(0.0, sr))
            mb = b + self.rng.normal(0.0, self.sig_b)
            col = int(self.color[ci])
            conf = min(max(1.0 - 0.3 * (r / self.max_r), 0.3), 0.99) * vis[i]
            acc = self.acc0
            if self.acc1 >= 0.0:
                acc += (self.acc1 - self.acc0) * min(max(r / self.max_r, 0.0), 1.0)
            if u() > acc:
                if self.swap > 0.0 and col in SWAP and u() < self.swap:
                    col = SWAP[col]
                else:
                    col, conf = 0, conf * 0.5
            cb, sb = math.cos(mb), math.sin(mb)
            vr, vt = sr * sr, (mr * self.sig_b) ** 2
            cov = (vr * cb * cb + vt * sb * sb, (vr - vt) * cb * sb, (vr - vt) * cb * sb, vr * sb * sb + vt * cb * cb)
            out.append((self.mount[0] + mr * cb, self.mount[1] + mr * sb, 0.0, col, conf, cov))   # on the ground
        self.rng.shuffle(out)
        return out


# ----------------------------------------------------------------------------------------------- platform
class DynPlatform:
    """The car_bridge side on DynEnv: the plant, the drive-by-wire lease, the contract topics."""

    def __init__(self, track: str, model: str, vehicle: str, seed: int = 0, tracks_dir: Path = REPO / "tracks",
                 preset: Path = REPO / "bridge" / "presets" / "default.json"):
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import DriveCommand
        from ac_msgs.srv import DriveControl, SimCommand
        from std_msgs.msg import String
        import contract
        from dynenv import DynEnv, load_params
        import vehicle_spec as VS
        self.lease_s = contract.COMMAND_LEASE_S
        self.cfg = VS.platform_config(vehicle)
        self.lock_deg = float(self.cfg.get("vehicle", {}).get("steer_lock_deg", 0.0) or 0.0)
        self.env = DynEnv(load_params(model), vehicle=VS.vehicle_info_file(vehicle))
        self.dt = float(self.env.model.dt)
        self.track = track
        self.det = ConeDetector(detector_config(preset), *track_cones(track, tracks_dir), seed=seed)
        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("dyn_platform")
        self.domain = int(self.node.context.get_domain_id())
        if self.domain == GAME_DOMAIN:
            self.node.destroy_node()
            raise SystemExit("dyn_platform: joined ROS domain 43 (the game's): refusing")
        n = self.node
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        tl = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        be = QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT)
        from ac_msgs.msg import ConeArray, DriveState, SimCommandResult, VehicleState, WheelState
        from nav_msgs.msg import Odometry
        self.M = {"odom": Odometry, "vs": VehicleState, "wheels": WheelState, "ds": DriveState, "cones": ConeArray,
                  "res": SimCommandResult}
        self.pub = {"odom": n.create_publisher(Odometry, "/ac/ground_truth/ego/odom", rel),
                    "vs": n.create_publisher(VehicleState, "/ac/vehicle/state", rel),
                    "wheels": n.create_publisher(WheelState, "/ac/wheels/state", rel),
                    "ds": n.create_publisher(DriveState, "/ac/drive/state", rel),
                    "cones": n.create_publisher(ConeArray, "/ac/sensing/cones", be),
                    "res": n.create_publisher(SimCommandResult, "/ac/sim/command_result",
                                              QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE))}
        cfg_pub = n.create_publisher(String, "/ac/sensors/config", tl)
        cfg_pub.publish(String(data=json.dumps(self.cfg)))
        n.create_subscription(DriveCommand, "/ac/drive/command", self._on_cmd,
                              QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        n.create_service(DriveControl, "/ac/drive/control", self._on_control)
        n.create_service(SimCommand, "/ac/sim/command", self._on_sim)
        self.mu = threading.Lock()
        # drive-by-wire (under mu)
        self.epoch, self.owner, self.requested = 0, "", False
        self.armed, self.disarm_reason, self.last_seq = False, 0, 0
        self.lost_epoch = 0                          # the epoch whose lease ran out: never re-armed
        self.t_cmd = 0.0
        self.cmd = None                              # driver.Command of the newest command of the epoch
        self.teleport = None                         # (command, x, y, yaw, vx, vy, command_id) for the plant thread
        self.cmd_id = 0
        self.stats = {"frames": 0, "late_frames": 0, "late_max_ms": 0.0, "step_ms_max": 0.0, "commands": 0,
                      "dropped_commands": 0, "arms": 0, "lease_timeouts": 0, "teleports": 0, "domain": self.domain,
                      "late_at_s": [], "slow": [], "delivery_ms_max": 0.0, "lease_events": [],
                      "page_faults_max": 0, "class_changes": []}
        self._sent_ns = 0                            # sent_steady_ns of the newest command of the armed epoch
        self._late_now = 0.0                         # how late the current plant frame started (s)
        self.t_sim = 0.0
        self.obs = self.env.reset(0.0, 0.0, 0.0)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(n)
        self.spin_thread = threading.Thread(target=self._spin, name="dyn-platform-ros", daemon=True)

    # ------------------------------------------------------------ ROS callbacks (executor thread)
    def _spin(self) -> None:
        try:
            self.ex.spin()
        except Exception:  # noqa: BLE001  (shutdown)
            pass

    def _on_control(self, req, res):
        with self.mu:
            if req.arm:
                self.epoch += 1
                self.last_seq = 0                            # sequences count per epoch (as the game's app)
                self.owner, self.requested = req.owner or "default", True
                self.stats["arms"] += 1
                res.accepted, res.epoch, res.message = True, self.epoch, f"Armed for owner {self.owner}"
            else:
                self.requested = False
                if self.armed:
                    self.armed, self.disarm_reason = False, 6          # DISARM_HOST
                res.accepted, res.epoch, res.message = True, self.epoch, "Disarmed"
        return res

    def _on_cmd(self, m) -> None:
        from driver import Command
        now = time.monotonic()
        arr = time.perf_counter_ns()                 # the sender's sent_steady_ns is perf_counter_ns too (same PC)
        with self.mu:
            if m.epoch == self.epoch and m.sent_steady_ns:
                d = (arr - int(m.sent_steady_ns)) * 1e-6
                self.stats["delivery_ms_max"] = max(self.stats["delivery_ms_max"], round(d, 1))
                ev = self.stats["lease_events"][-1] if self.stats["lease_events"] else None
                if ev is not None and ev["epoch"] == m.epoch and "next_sent_gap_ms" not in ev and self._sent_ns:
                    # the first command after a lost lease: sent within the lease of the one before (the platform or
                    # the delivery was late) or not (the sender was)
                    ev["next_sent_gap_ms"] = round((int(m.sent_steady_ns) - self._sent_ns) * 1e-6, 1)
                    ev["next_delivery_ms"] = round(d, 1)
                if m.epoch != self.lost_epoch:
                    self._sent_ns = int(m.sent_steady_ns)
            if not self.requested or m.epoch != self.epoch or m.epoch == self.lost_epoch or m.sequence <= self.last_seq:
                self.stats["dropped_commands"] += 1
                return
            self.last_seq, self.t_cmd = int(m.sequence), now
            self.stats["commands"] += 1
            self.cmd = Command(steer=float(m.steering), throttle=float(m.throttle), brake=float(m.brake),
                               gear=int(m.requested_gear))
            if not self.armed:
                self.armed, self.disarm_reason = True, 0

    def _on_sim(self, req, res):
        from ac_msgs.srv import SimCommand
        with self.mu:
            self.cmd_id += 1
            res.command_id = self.cmd_id
            vx, vy = float(req.vx), float(req.vy)
            if req.command not in (SimCommand.Request.TELEPORT, SimCommand.Request.SET_VELOCITY):
                res.accepted, res.message = False, "dyn_platform: TELEPORT / SET_VELOCITY only"
            elif not (math.isfinite(vx) and math.isfinite(vy)) or math.hypot(vx, vy) > 80.0:
                res.accepted, res.message = False, "velocity non-finite or above 80 m/s"
            elif self.armed and req.command == SimCommand.Request.TELEPORT:
                res.accepted, res.message = False, "dyn_platform: armed (people put the car at the start)"
            elif self.teleport is not None:
                res.accepted, res.message = False, "dyn_platform: busy"
            else:
                self.teleport = (int(req.command), float(req.x), float(req.y), float(req.yaw), vx, vy, self.cmd_id)
                res.accepted, res.message = True, "queued"
        return res

    # ------------------------------------------------------------ plant (main thread)
    def _input(self, now: float):
        """The command the plant gets this frame: the driver's while the lease holds, else the hold."""
        from driver import Command
        with self.mu:
            if self.armed and now - self.t_cmd > self.lease_s:
                self.armed, self.disarm_reason, self.lost_epoch = False, 1, self.epoch     # DISARM_TIMEOUT
                self.stats["lease_timeouts"] += 1
                if len(self.stats["lease_events"]) < 20:
                    self.stats["lease_events"].append({"t": round(self.t_sim, 2), "epoch": self.epoch,
                                                       "since_cmd_ms": round((now - self.t_cmd) * 1e3, 1),
                                                       "frame_late_ms": round(self._late_now * 1e3, 1)})
            tp, self.teleport = self.teleport, None
            cmd = self.cmd if self.armed and self.cmd is not None else Command(steer=0.0, throttle=0.0, brake=1.0, gear=-2)
        if tp is not None:
            command, x, y, yaw, vx, vy, cid = tp
            env, s, m = self.env, self.env.s, self.env.model
            if command == 1:                         # TELEPORT: standing at the pose, then the velocity
                self.obs = env.reset(x, y, yaw)
                s = env.s
                self.stats["teleports"] += 1
            if command != 1 or vx != 0.0 or vy != 0.0:
                s.vx[:] = vx
                m.set_from_obs_vy(s, np.array([vy]), s.r.copy())   # the reported point's vy, yaw rate kept
                if command == 1:
                    m.settle_omega(s)                # the game's teleport spins the wheels up to roll
                self.obs = env._obs()
            self._sim_result(cid, command)
        return cmd

    def _sim_result(self, cid: int, command: int = 1) -> None:
        m = self.M["res"]()
        m.header.stamp = self._stamp(self.dt)      # the frame that first shows the command (stepped, then published)
        m.header.frame_id = "world"
        m.command_id, m.command, m.command_name = cid, command, "TELEPORT" if command == 1 else "SET_VELOCITY"
        m.result, m.result_name, m.api_used = 1, "OK", "dyn_platform"
        self.pub["res"].publish(m)

    def _stamp(self, ahead: float = 0.0):
        from builtin_interfaces.msg import Time
        # split the rounded nanoseconds, not the float: t_sim just below a whole second (k / 60 in floats) used to
        # give sec = n - 1 with nanosec 1e9 % 1e9 = 0, a stamp 1 s early once a second (laps off by up to 1 s)
        sec, nanosec = divmod(int(round((self.t_sim + ahead) * 1e9)), 1000000000)
        return Time(sec=sec, nanosec=nanosec)

    def _publish(self, cmd) -> None:
        o, s, m = self.obs, self.env.s, self.env.model
        st = self._stamp()
        od = self.M["odom"]()
        od.header.stamp, od.header.frame_id, od.child_frame_id = st, "odom", "base_link"
        od.pose.pose.position.x, od.pose.pose.position.y = o.x, o.y
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = math.sin(0.5 * o.yaw), math.cos(0.5 * o.yaw)
        od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.angular.z = o.vx, o.vy, o.yaw_rate
        self.pub["odom"].publish(od)
        nan = float("nan")
        vs = self.M["vs"]()
        vs.header.stamp, vs.header.frame_id = st, "base_link"
        vs.frame_index, vs.paused = self.stats["frames"], False
        vs.sim_time_us = vs.paused_sim_time_us = int(self.t_sim * 1e6)
        vs.car_id, vs.track_id = str(self.cfg.get("name", "")), self.track
        vs.speed_mps, vs.rpm, vs.gear, vs.engaged_gear = o.speed, nan, int(o.gear), int(o.gear)
        sm = o.steer_meas if o.steer_meas is not None else 0.0
        vs.steering_deg_applied = -sm * self.lock_deg if self.lock_deg > 0 else nan
        vs.throttle_applied, vs.brake_applied, vs.clutch_applied = float(cmd.throttle), float(cmd.brake), 1.0
        vs.user_steering = vs.user_throttle = vs.user_brake = 0.0
        vs.velocity_base_mps = [o.vx, o.vy, 0.0]
        vs.angular_velocity_base_radps = [0.0, 0.0, o.yaw_rate]
        vs.acceleration_base_mps2 = [float(s.ax_f[0]), float(s.ay_f[0]), 0.0]
        vs.drivetrain_torque_nm = vs.drivetrain_power_w = vs.spline_position = nan
        self.pub["vs"].publish(vs)
        w = self.M["wheels"]()
        w.header.stamp, w.header.frame_id = st, "base_link"
        R = np.broadcast_to(np.asarray(m.R, float), (4,))
        w.index = [0, 1, 2, 3]
        w.angular_velocity_radps = [float(v) for v in s.omega[0]]
        w.steering_angle_rad = [float(v) for v in s.delta[0]]
        w.radius_m = w.loaded_radius_m = [float(v) for v in R]
        w.suspension_travel_m = w.load_n = w.slip_angle_deg = w.slip_ratio = [nan] * 4
        w.fx = w.fy = w.mz = w.surface_grip = [nan] * 4
        w.on_ground = [True] * 4
        self.pub["wheels"].publish(w)
        ds = self.M["ds"]()
        ds.header.stamp = st
        with self.mu:
            ds.armed, ds.override_active, ds.owner = self.armed, self.armed, self.owner
            ds.epoch, ds.last_sequence, ds.disarm_reason = self.epoch, self.last_seq, self.disarm_reason
        ds.applied_steering, ds.applied_throttle, ds.applied_brake = float(cmd.steer), float(cmd.throttle), float(cmd.brake)
        self.pub["ds"].publish(ds)

    def _publish_cones(self) -> None:
        from ac_msgs.msg import Cone
        arr = self.M["cones"]()
        arr.header.stamp, arr.header.frame_id = self._stamp(), "base_link"
        for x, y, z, col, conf, cov in self.det.scan(self.obs.x, self.obs.y, self.obs.yaw):
            c = Cone()
            c.color, c.confidence = int(col), float(conf)
            c.position.x, c.position.y, c.position.z = float(x), float(y), float(z)
            c.covariance_xy = [float(v) for v in cov]
            arr.cones.append(c)
        self.pub["cones"].publish(arr)

    def run(self, seconds: float = 0.0, stop_file: str = "") -> None:
        self._publish(self._input(time.monotonic()))     # loads every message type before the clock starts
        self._publish_cones()
        self.spin_thread.start()
        from lowprio import ControlThreads, process_counters
        # the car_bridge's frame clock and drive lease: its plant loop and ROS executor at real-time thread priority,
        # the class kept (lowprio.ControlThreads; the relay stand-in must not stall a frame or a command's arrival)
        self.threads = ControlThreads()
        self.threads.tick()
        pc_prev = process_counters()
        t0 = t_next = time.perf_counter()
        next_cone = 0.0
        cone_dt = 1.0 / max(self.det.rate_hz, 1e-3)
        stop = Path(stop_file) if stop_file else None
        while seconds <= 0.0 or time.perf_counter() - t0 < seconds:
            if stop is not None and self.stats["frames"] % 30 == 0 and stop.exists():
                break
            w0 = time.perf_counter()
            self._late_now = w0 - t_next
            cmd = self._input(time.monotonic())
            w1 = time.perf_counter()
            self.obs = self.env.step(cmd)
            self.t_sim += self.dt
            self.stats["frames"] += 1
            w2 = time.perf_counter()
            self._publish(cmd)
            w3 = time.perf_counter()
            if self.t_sim >= next_cone:
                next_cone = self.t_sim + cone_dt
                self._publish_cones()
            w4 = time.perf_counter()
            self.threads.tick()
            pc = process_counters()
            if pc is not None:              # page faults of this frame (a trimmed working set), a changed class
                if pc_prev is not None:
                    self.stats["page_faults_max"] = max(self.stats["page_faults_max"], pc[0] - pc_prev[0])
                if pc[2] != (pc_prev or pc)[2]:
                    self.stats["class_changes"].append({"t": round(self.t_sim, 2), "class": hex(pc[2])})
                pc_prev = pc
            self.stats["step_ms_max"] = max(self.stats["step_ms_max"], (w4 - w0) * 1e3)
            if w4 - w0 > 0.05 and len(self.stats["slow"]) < 20:    # where a slow frame went (input, plant, out, cones)
                self.stats["slow"].append({"t": round(self.t_sim, 2), "armed": self.armed,
                                           "ms": [round((b - a) * 1e3, 1) for a, b in ((w0, w1), (w1, w2), (w2, w3), (w3, w4))]})
            t_next += self.dt
            now = time.perf_counter()
            late = now - t_next
            if late > 0.0:
                self.stats["late_max_ms"] = max(self.stats["late_max_ms"], late * 1e3)
                if late > self.dt:                   # fell behind: no burst of frames
                    self.stats["late_frames"] += 1
                    self.stats["late_at_s"].append(round(self.t_sim, 2))
                    t_next = now
            while (rem := t_next - time.perf_counter()) > 0.0:
                time.sleep(min(rem, 0.002))

    def close(self) -> None:
        self.ex.shutdown(timeout_sec=2.0)
        self.node.destroy_node()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track", required=True, help="tracks/<id>.json: the cones and the frame")
    ap.add_argument("--model", required=True, help="DynEnv model JSON (the plant)")
    ap.add_argument("--vehicle", required=True, help="vehicle spec or sensor fragment (the /ac/sensors/config)")
    ap.add_argument("--domain", default="", help="ROS_DOMAIN_ID (default: the environment's); 43 is refused")
    ap.add_argument("--seed", type=int, default=0, help="cone detector noise")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this long (0: until Ctrl+C)")
    ap.add_argument("--stats", default="", help="write the timing / lease statistics here on exit")
    ap.add_argument("--stop-file", default="", help="stop (cleanly, as Ctrl+C) once this file exists")
    ap.add_argument("--tracks-dir", default=str(REPO / "tracks"))
    a = ap.parse_args(argv)
    if a.domain:
        os.environ["ROS_DOMAIN_ID"] = a.domain
    if os.environ.get("ROS_DOMAIN_ID", "") == str(GAME_DOMAIN):
        print("dyn_platform: ROS_DOMAIN_ID 43 is the game's: refusing", file=sys.stderr)
        return 2
    from lowprio import above_normal, keep_class
    above_normal()                                   # the platform's process class, kept from here on (also while
    keep_class()                                     # it starts up: lowprio.keep_class)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.winmm.timeBeginPeriod(1)       # 1 ms waits for the executor and the frame pacing
    plat = DynPlatform(a.track, a.model, a.vehicle, seed=a.seed, tracks_dir=Path(a.tracks_dir))
    print(f"dyn_platform: {a.track} on {a.model}, dt {plat.dt:.4f} s, domain {plat.domain}", flush=True)
    code = 0
    try:
        plat.run(a.seconds, a.stop_file)
    except KeyboardInterrupt:
        pass
    finally:
        plat.close()
        if a.stats:
            st = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in plat.stats.items()}
            th = getattr(plat, "threads", None)
            if th is not None:
                st["class_restores"], st["control_threads"] = th.class_restores, dict(th.raised)
            Path(a.stats).write_text(json.dumps(st, indent=1), encoding="utf-8")
        if plat.rclpy.ok():
            plat.rclpy.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
