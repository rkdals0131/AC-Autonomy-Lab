"""Episode environment on top of ac_relay (the real game, or mock_ac on an isolated namespace).

reset(): teleport (sim command) -> settle at standstill -> arm (DriveControl, new epoch).
step():  publish one DriveCommand, block until the next ground-truth frame (sim clock).
A human takeover (USER_BRAKE / USER_STEER / PANIC_F11) raises Interrupted(human=True); the caller must not
re-arm on its own. Everything else (game paused, lease timeout, stale frames) raises Interrupted(human=False).
"""
from __future__ import annotations

import json
import math
import time

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from ac_msgs.msg import DriveCommand, DriveState, SimCommandResult, VehicleState, WheelState
from ac_msgs.srv import DriveControl, SimCommand
from nav_msgs.msg import Odometry
from std_msgs.msg import String

from driver import Command, Obs, VehicleInfo
from envs import Interrupted

AXES_ALL = 0b111
HUMAN_REASONS = {2: "USER_BRAKE", 3: "USER_STEER", 4: "PANIC_F11"}
DISARM_NAMES = {0: "NONE", 1: "TIMEOUT", 2: "USER_BRAKE", 3: "USER_STEER", 4: "PANIC_F11", 5: "PAUSED",
                6: "HOST", 7: "REPLAY", 8: "SIM_COMMAND"}
SIM_OK, SIM_NOT_VERIFIED, SIM_PENDING = 1, 4, 0


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _stamp(h) -> float:
    return h.stamp.sec + h.stamp.nanosec * 1e-9


class AcRosEnv:
    def __init__(self, owner: str = "laplab", stale_s: float = 1.0):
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
        self.cli_sim = n.create_client(SimCommand, "/ac/sim/command")
        self.odom: Odometry | None = None
        self.odom_count = 0
        self.vs: VehicleState | None = None
        self.wheels: WheelState | None = None
        self.ds: DriveState | None = None
        self.config: dict | None = None
        self.sim_results: dict[int, SimCommandResult] = {}
        n.create_subscription(Odometry, "/ac/ground_truth/ego/odom", self._on_odom, rel)
        n.create_subscription(VehicleState, "/ac/vehicle/state", lambda m: self._store("vs", m), rel)
        n.create_subscription(DriveState, "/ac/drive/state", lambda m: self._store("ds", m), rel)
        n.create_subscription(WheelState, "/ac/wheels/state", lambda m: self._store("wheels", m), rel)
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

    # ------------------------------------------------------------ plumbing
    def _store(self, name: str, m) -> None:
        setattr(self, name, m)
        self.cb_count += 1

    def _on_odom(self, m: Odometry) -> None:
        self.odom = m
        self.odom_count += 1
        self.cb_count += 1
        self.last_odom_wall = time.monotonic()

    def _drain(self, max_callbacks: int = 200) -> None:
        """Run every callback that is already waiting, so odom/state/wheels are the newest frame. spin_once runs one
        callback; with queues of depth 10 a slow controller would otherwise read frames up to 10 behind."""
        for _ in range(max_callbacks):
            c = self.cb_count
            rclpy.spin_once(self.node, timeout_sec=0.0)
            if self.cb_count == c:
                return

    def _on_config(self, m: String) -> None:
        try:
            self.config = json.loads(m.data)
            self.vehicle = VehicleInfo.from_config(self.config.get("vehicle", {}))
        except (ValueError, TypeError):
            pass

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
                   timeout, "/ac/sensors/config, /ac/ground_truth/ego/odom and /ac/vehicle/state")
        return {"track_id": self.vs.track_id or self.config.get("track_id", ""),
                "car_id": self.vs.car_id or self.config.get("car_id", "")}

    def obs(self) -> Obs:
        m, vs, w = self.odom, self.vs, self.wheels
        tw = m.twist.twist
        return Obs(t=_stamp(m.header), x=m.pose.pose.position.x, y=m.pose.pose.position.y,
                   yaw=_yaw(m.pose.pose.orientation), vx=tw.linear.x, vy=tw.linear.y, yaw_rate=tw.angular.z,
                   gear=int(vs.gear) if vs else 1, rpm=float(vs.rpm) if vs else 0.0,
                   slip_ratio=tuple(float(v) for v in w.slip_ratio) if w else None,
                   slip_angle_deg=tuple(float(v) for v in w.slip_angle_deg) if w else None,
                   wheel_load_n=tuple(float(v) for v in w.load_n) if w else None,
                   steer_meas=self._steer_meas(vs))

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
        self.pub.publish(msg)

    def _check(self) -> None:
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
        self._teleport(x, y, yaw)
        self._settle()
        self._arm()
        return self.obs()

    def _teleport(self, x: float, y: float, yaw: float, attempts: int = 2) -> None:
        last = ""
        for _ in range(attempts):
            req = SimCommand.Request()
            req.command = SimCommand.Request.TELEPORT
            req.x, req.y, req.yaw = float(x), float(y), float(yaw)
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

    def _settle(self, timeout: float = 4.0) -> None:
        end = time.monotonic() + timeout
        still_since = None
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.02)
            if self.odom is None:
                continue
            if self.obs().speed < 0.15:
                still_since = still_since or time.monotonic()
                if time.monotonic() - still_since > 0.4:
                    return
            else:
                still_since = None

    def _arm(self) -> None:
        # The relay must have matched our command publisher first, or the lease runs out before command 1.
        self._wait(lambda: self.pub.get_subscription_count() > 0, 5.0, "a subscriber on /ac/drive/command")
        req = DriveControl.Request()
        req.owner, req.arm, req.axes = self.owner, True, AXES_ALL
        res = self._call(self.cli_drive, req)
        if not res.accepted:
            raise Interrupted(f"arm_rejected: {res.message}")
        self.epoch, self.seq = int(res.epoch), 0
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

    def step(self, cmd: Command) -> Obs:
        self._check()
        self._publish(cmd)
        n0 = self.odom_count
        if self.after_send is not None:
            self.after_send()
        start = last_pub = time.monotonic()
        while self.odom_count == n0:
            rclpy.spin_once(self.node, timeout_sec=0.005)
            now = time.monotonic()
            if now - start > self.stale_s:
                raise Interrupted("stale_ground_truth")
            if now - last_pub > 0.08:  # slow frame: keep the bridge's 200 ms lease alive
                self._publish(cmd)
                last_pub = now
        n1 = self.odom_count
        self._drain()
        self.frames_skipped += self.odom_count - n1
        self._check()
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

    def close(self) -> None:
        try:
            self.release()
        finally:
            self.node.destroy_node()
