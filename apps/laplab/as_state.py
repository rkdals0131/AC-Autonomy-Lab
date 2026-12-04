"""The autonomous-system (AS) state machine of the stack and its ROS node (contract v2, docs/16 section 2.3).

    python apps/laplab/as_state.py [--critical laplab,perception_course] [--mission skidpad]

States (ac_msgs/AsState, KSAE driverless rules 2026 v6): OFF -> CHECK (DSMS on, art. 6 (4)) -> READY (RTAD: every
condition met for >= 5 s of CHECK, art. 6 (5) / 37 (2)) -> DRIVING (start button = go, art. 26 (2)) -> FINISHED
(the driver reports the mission done and the car stands, art. 6 (6) / 35 (3)). EMERGENCY: the stack's latched stop
(RES / stop button, DSB fired, a critical node's heartbeat lost, the car's signals lost, the driver disarmed or
failed, a READY condition lost). FINISHED and EMERGENCY are left only by the car-side procedure: DSMS off (EMERGENCY
also needs the car standing) -> OFF.

Inputs: the car_bridge's AsCarSignals (/ac/as/car), the mission (SelectMission service /ac/as/select_mission), the
critical stack nodes' heartbeats on /diagnostics (contract.Heartbeat; the driver's carries ready / mission), the
platform's DriveState (/ac/drive/state). Output: AsState on /ac/as/state (20 Hz and on change). The driver
(ros_env, --as-gate) arms only while the state is DRIVING and brakes to a stop and disarms when it leaves it.
AsMachine is the deterministic part (time is an argument); the node only feeds it.
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field

OFF, CHECK, READY, DRIVING, FINISHED, EMERGENCY = range(6)
STATE_NAMES = {OFF: "OFF", CHECK: "CHECK", READY: "READY", DRIVING: "DRIVING", FINISHED: "FINISHED",
               EMERGENCY: "EMERGENCY"}
DSSI_OFF, DSSI_YELLOW_FLASHING, DSSI_YELLOW, DSSI_BLUE = range(4)
DSSI = {OFF: DSSI_OFF, CHECK: DSSI_YELLOW_FLASHING, READY: DSSI_YELLOW, DRIVING: DSSI_BLUE, FINISHED: DSSI_OFF,
        EMERGENCY: DSSI_OFF}                     # KSAE art. 20: every other state off

# KSAE art. 21 missions: id -> (name, the stack's course + driver config; "" = not driven by this stack)
MISSIONS = {1: ("inspection", ""), 2: ("acceleration", "accel:accel_std"), 3: ("skidpad", "skidpad:skidpad_std:ksae"),
            4: ("autocross", ""), 5: ("trackdrive", "")}
MISSION_IDS = {v[0]: k for k, v in MISSIONS.items()} | {"accel": 2}

CHECK_MIN_S = 5.0          # KSAE art. 6 (5), 37 (2): at least 5 s of system check before RTAD
GO_MIN_READY_S = 0.0       # KSAE: no wait after RTAD (FS-Driverless: 5 s in AS Ready before the go)
HEARTBEAT_TIMEOUT_S = 1.0  # a critical node silent this long is lost (its heartbeat comes every 0.2 s)
CAR_TIMEOUT_S = 0.5        # the car's AsCarSignals (>= 20 Hz) older than this: lost
CRITICAL = ("laplab", "perception_course")
DISARM_NAMES = {0: "NONE", 1: "TIMEOUT", 2: "USER_BRAKE", 3: "USER_STEER", 4: "PANIC", 5: "PAUSED", 6: "HOST",
                7: "REPLAY", 8: "SIM_COMMAND", 9: "RES", 10: "FAULT"}


@dataclass
class Car:
    """AsCarSignals as the machine reads them."""
    dsms_on: bool = False
    dsb_armed: bool = False
    dsb_triggered: bool = False
    brake_pressure_ok: bool = False
    emergency_stop: bool = False
    go_count: int = 0
    standstill: bool = False


@dataclass
class Inputs:
    car: Car | None = None             # None: no signals yet
    car_age_s: float = 1e9
    heartbeats: dict = field(default_factory=dict)   # name -> (age_s, {key: value})
    armed: bool = False                # DriveState.armed
    disarm_reason: int = 0


class AsMachine:
    def __init__(self, critical=CRITICAL, check_min_s: float = CHECK_MIN_S, go_min_ready_s: float = GO_MIN_READY_S,
                 heartbeat_timeout_s: float = HEARTBEAT_TIMEOUT_S, car_timeout_s: float = CAR_TIMEOUT_S):
        self.critical, self.check_min_s, self.go_min_ready_s = tuple(critical), check_min_s, go_min_ready_s
        self.hb_timeout_s, self.car_timeout_s = heartbeat_timeout_s, car_timeout_s
        self.state, self.previous, self.since, self.transitions = OFF, OFF, 0.0, 0
        self.reason, self.mission, self.blocking = "start", 0, []
        self.ok_since: float | None = None   # CHECK: all conditions met since
        self.go_base = 0                      # READY: go_count at entry (presses before it do not count)
        self.seen_armed = False               # DRIVING: the driver has armed

    def select(self, mission: int) -> tuple[bool, str]:
        if self.state not in (OFF, CHECK):
            return False, f"mission is locked in {STATE_NAMES[self.state]}"
        if mission not in MISSIONS:
            return False, f"unknown mission {mission}"
        if not MISSIONS[mission][1]:
            return False, f"mission {MISSIONS[mission][0]} is not driven by this stack"
        if mission != self.mission:
            self.mission, self.ok_since = mission, None      # a new mission restarts the 5 s of CHECK
        return True, f"mission {MISSIONS[mission][0]}"

    def event(self) -> str:
        return MISSIONS.get(self.mission, ("", ""))[1]

    def _go(self, state: int, now: float, reason: str) -> None:
        self.previous, self.state, self.since, self.reason = self.state, state, now, reason
        self.transitions += 1
        self.ok_since = None
        self.seen_armed = False

    def _faults(self, x: Inputs) -> list[str]:
        """What makes READY / DRIVING an emergency (and blocks CHECK)."""
        f = []
        car = x.car
        if car is None or x.car_age_s > self.car_timeout_s:
            return ["car_signals_lost"]
        if car.emergency_stop:
            f.append("emergency_stop")
        if car.dsb_triggered:
            f.append("dsb_triggered")
        if not car.dsms_on:
            f.append("dsms_off")
        for n in self.critical:
            hb = x.heartbeats.get(n)
            if hb is None or hb[0] > self.hb_timeout_s:
                f.append(f"heartbeat:{n}")
        return f

    def step(self, now: float, x: Inputs) -> int:
        car, s = x.car, self.state
        faults = self._faults(x)
        stand = car is not None and car.standstill
        if s == OFF:
            self.blocking = []
            if car is not None and car.dsms_on and x.car_age_s <= self.car_timeout_s:
                self._go(CHECK, now, "dsms_on")
        elif s == CHECK:
            if car is None or not car.dsms_on:
                self._go(OFF, now, "dsms_off")
            elif car.emergency_stop or car.dsb_triggered:
                self._go(EMERGENCY, now, faults[0])
            else:
                drv = (x.heartbeats.get("laplab") or (0.0, {}))[1]
                block = list(faults)
                block += [] if self.mission else ["no_mission"]
                block += [] if car.dsb_armed else ["dsb_not_armed"]
                block += [] if car.brake_pressure_ok else ["brake_pressure_low"]
                block += [] if stand else ["not_standstill"]
                block += [] if str(drv.get("ready", "0")) == "1" else ["driver_not_ready"]
                block += ["driver_armed"] if x.armed else []
                self.blocking = block
                if block:
                    self.ok_since = None
                else:
                    self.ok_since = now if self.ok_since is None else self.ok_since
                    if now - self.ok_since >= self.check_min_s:
                        self._go(READY, now, f"checked_{self.check_min_s:g}s")
                        self.go_base = car.go_count
        elif s == READY:
            lost = faults + ([] if car.dsb_armed else ["dsb_not_armed"]) + \
                ([] if car.brake_pressure_ok else ["brake_pressure_low"]) + ([] if stand else ["not_standstill"])
            self.blocking = lost
            if lost:
                self._go(EMERGENCY, now, lost[0])
            elif car.go_count > self.go_base and now - self.since >= self.go_min_ready_s:
                self._go(DRIVING, now, "go")
            elif car.go_count > self.go_base:
                self.go_base = car.go_count                      # FS: a go before the wait is ignored
        elif s == DRIVING:
            self.blocking = []
            drv = (x.heartbeats.get("laplab") or (0.0, {}))[1]
            mission = str(drv.get("mission", ""))
            self.seen_armed = self.seen_armed or x.armed
            if faults:
                self._go(EMERGENCY, now, faults[0])
            elif mission == "failed":
                self._go(EMERGENCY, now, "mission_failed")
            elif mission == "done" and stand:
                self._go(FINISHED, now, "mission_done")
            elif self.seen_armed and not x.armed:
                self._go(EMERGENCY, now, f"disarm:{DISARM_NAMES.get(x.disarm_reason, x.disarm_reason)}")
        elif s == FINISHED:
            if car is None or not car.dsms_on:
                self._go(OFF, now, "dsms_off")
        elif s == EMERGENCY:
            if car is not None and not car.dsms_on and stand:
                self._go(OFF, now, "dsms_off_at_standstill")
        return self.state


# ----------------------------------------------------------------------------------------------- ROS node
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--critical", default=",".join(CRITICAL), help="heartbeat names of the critical stack nodes")
    ap.add_argument("--mission", default="", help="preselect a mission (name), as the dashboard switch would")
    ap.add_argument("--check-min-s", type=float, default=CHECK_MIN_S)
    ap.add_argument("--go-min-ready-s", type=float, default=GO_MIN_READY_S)
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--below-normal", action="store_true")
    a = ap.parse_args(argv)
    if a.below_normal:
        from lowprio import below_normal
        below_normal()
    import rclpy
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from ac_msgs.msg import AsCarSignals, AsState, DriveState
    from ac_msgs.srv import SelectMission
    from diagnostic_msgs.msg import DiagnosticArray
    import contract

    m = AsMachine([c for c in a.critical.split(",") if c], a.check_min_s, a.go_min_ready_s)
    if a.mission:
        ok, msg = m.select(MISSION_IDS[a.mission])
        if not ok:
            print(msg, file=sys.stderr)
            return 2
    rclpy.init()
    node = rclpy.create_node("as_supervisor")
    x = Inputs()
    car_t = [None]
    hb_t: dict = {}
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub = node.create_publisher(AsState, "/ac/as/state", latched)

    def on_car(c):
        x.car = Car(c.dsms_on, c.dsb_armed, c.dsb_triggered, c.brake_pressure_ok, c.emergency_stop, int(c.go_count),
                    c.standstill)
        car_t[0] = time.monotonic()

    def on_diag(arr):
        for st in arr.status:
            if st.name in m.critical:
                hb_t[st.name] = (time.monotonic(), {kv.key: kv.value for kv in st.values})

    def on_ds(d):
        x.armed, x.disarm_reason = bool(d.armed), int(d.disarm_reason)

    def on_select(req, res):
        res.accepted, res.message = m.select(int(req.mission))
        res.event = m.event() if res.accepted else ""
        node.get_logger().info(f"select mission {req.mission}: {res.message}")
        return res

    q = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
    node.create_subscription(AsCarSignals, "/ac/as/car", on_car, q)
    node.create_subscription(DiagnosticArray, "/diagnostics", on_diag, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(DriveState, "/ac/drive/state", on_ds, q)
    node.create_service(SelectMission, "/ac/as/select_mission", on_select)
    last = [None]

    def tick():
        now = time.monotonic()
        x.car_age_s = 1e9 if car_t[0] is None else now - car_t[0]
        x.heartbeats = {n: (now - t, v) for n, (t, v) in hb_t.items()}
        before = m.state
        m.step(now, x)
        if m.state != before:
            node.get_logger().info(f"{STATE_NAMES[before]} -> {STATE_NAMES[m.state]} ({m.reason})")
        s = AsState()
        s.header.stamp = node.get_clock().now().to_msg()
        s.contract_version = contract.CONTRACT_VERSION
        s.state, s.previous_state, s.mission, s.event = m.state, m.previous, m.mission, m.event()
        s.dssi = DSSI[m.state]
        s.drive_allowed = m.state == DRIVING
        s.brake_request = m.state in (READY, FINISHED, EMERGENCY)
        s.reason, s.time_in_state_s, s.transitions = m.reason, float(now - m.since), m.transitions
        s.blocking = list(m.blocking)
        pub.publish(s)
        last[0] = m.state

    node.create_timer(1.0 / a.hz, tick)
    m.since = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
