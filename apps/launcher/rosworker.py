"""The launcher's ROS side: one rclpy node in its own thread (own context), its data to the UI through Qt signals.

Reads: /ac/event/state (the judge, JSON), /ac/as/state (the stack's AS node), /ac/vehicle/state (game liveness,
rate, track, car, speed), /ac/sensors/config (relay preset, sensor variant, L20), /ac/drive/state and
/ac/drive/command (who drives, the stack's last steering). Writes: /ac/event/select (latched JSON for the judge).

Emergency stop (emergency_stop(), like a RES; everything below runs in the ROS thread, woken by a guard condition):
  1. the AS node, when it is in CHECK / READY / DRIVING: AsCarSignals with emergency_stop on /ac/as/car (50 Hz for
     3 s), as the car's RES would; it goes to EMERGENCY (latched) and the stack's driver brakes and disarms.
  2. the drive: DriveControl arm for the owner 'launcher_estop' -> a new epoch, so the relay drops every command of
     the stack's epoch, then zero throttle + full brake (the stack's last steering held) at 50 Hz from the arm
     answer on, until the car stands for 0.3 s (or 8 s), then DriveControl disarm. In the game a plain disarm would
     hand the car back to the idle player inputs (it rolls on): the takeover is what gets a brake command to the car
     within 0.1 s of the click.
  3. the report (click -> first brake command, -> AS EMERGENCY, -> standstill, disarmed) on the estop signal; the
     window then stops its launched processes (Ctrl+C first).
"""
from __future__ import annotations

import collections
import json
import math
import queue
import threading
import time

from PySide6.QtCore import QObject, Signal

ESTOP_OWNER = "launcher_estop"
AS_NAMES = {0: "OFF", 1: "CHECK", 2: "READY", 3: "DRIVING", 4: "FINISHED", 5: "EMERGENCY"}
CHECK_MIN_S = 5.0          # as_state.CHECK_MIN_S: CHECK -> READY after this long with nothing blocking
STILL_MPS = 0.15
STILL_HOLD_S = 0.3
ESTOP_MAX_S = 8.0
AXES_ALL = 0b111


class RosWorker(QObject):
    event_state = Signal(object)     # dict: the judge's JSON (+ "_rx": monotonic receive time)
    as_state = Signal(object)        # dict: AS state
    live = Signal(object)            # dict: 5 Hz snapshot (game / relay liveness)
    estop = Signal(object)           # dict: emergency stop progress and report
    message = Signal(str)

    def __init__(self, domain: str):
        super().__init__()
        self.domain = str(domain)
        self.joined_domain: int | None = None
        self.error = ""
        self._q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._gc = None
        self._thread = threading.Thread(target=self._run, name="launcher-ros", daemon=True)
        # state (ROS thread only)
        self.vs = None
        self.vs_times: collections.deque = collections.deque(maxlen=2000)
        self.sensors: dict | None = None
        self.sensors_t = None
        self.ds = None
        self.ds_t = None
        self.as_msg = None
        self.as_t = None
        self.as_ok_since = None
        self.event_t = None
        self.stack_cmd = None            # (monotonic, steering) of the last non-launcher command
        self.es: dict | None = None
        self.seq = 0
        self.vmax = 0.0                  # top speed since reset_vmax() (accel: the run's start)

    # ------------------------------------------------------------------ UI-thread API
    def start(self, wait_s: float = 10.0) -> bool:
        self._thread.start()
        self._ready.wait(wait_s)
        return not self.error

    def shutdown(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        self._wake()
        self._thread.join(timeout_s)

    def publish_select(self, sel: dict) -> None:
        self._q.put(("select", dict(sel)))
        self._wake()

    def reset_vmax(self) -> None:
        self._q.put(("vmax", None))
        self._wake()

    def emergency_stop(self, t_click: float | None = None) -> None:
        self._q.put(("estop", time.perf_counter() if t_click is None else t_click))
        self._wake()

    def _wake(self) -> None:
        gc = self._gc
        if gc is not None:
            try:
                gc.trigger()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ ROS thread
    def _run(self) -> None:
        try:
            import rclpy
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
            from std_msgs.msg import String
            try:
                from rclpy.signals import SignalHandlerOptions
                sig = {"signal_handler_options": SignalHandlerOptions.NO}
            except ImportError:
                sig = {}
            ctx = rclpy.Context()
            rclpy.init(context=ctx, domain_id=int(self.domain), **sig)
            node = rclpy.create_node("laplab_launcher", context=ctx)
            self.joined_domain = ctx.get_domain_id()
        except Exception as e:  # noqa: BLE001
            self.error = f"ROS 시작 실패: {type(e).__name__}: {e}"
            self._ready.set()
            self.message.emit(self.error)
            return
        self.node, self._rclpy = node, rclpy
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        ev_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        be = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.String = String
        node.create_subscription(String, "/ac/event/state", self._on_event, ev_qos)
        node.create_subscription(String, "/ac/sensors/config", self._on_sensors, latched)
        self.pub_select = node.create_publisher(String, "/ac/event/select", latched)
        self.have_msgs = True
        try:
            from ac_msgs.msg import AsCarSignals, AsState, DriveCommand, DriveState, VehicleState
            from ac_msgs.srv import DriveControl
            self.AsCarSignals, self.DriveCommand, self.DriveControl = AsCarSignals, DriveCommand, DriveControl
            node.create_subscription(AsState, "/ac/as/state", self._on_as, latched)
            node.create_subscription(VehicleState, "/ac/vehicle/state", self._on_vs, be)
            node.create_subscription(DriveState, "/ac/drive/state", self._on_ds, be)
            node.create_subscription(DriveCommand, "/ac/drive/command", self._on_cmd,
                                     QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT))
            self.pub_cmd = node.create_publisher(DriveCommand, "/ac/drive/command",
                                                 QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
            self.pub_car = node.create_publisher(AsCarSignals, "/ac/as/car",
                                                 QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE))
            self.cli_drive = node.create_client(DriveControl, "/ac/drive/control")
        except ImportError as e:
            self.have_msgs = False
            self.message.emit(f"ac_msgs 없음 ({e}): AS·차량 상태·비상 정지를 쓸 수 없습니다 (pixi run build)")
        self._gc = node.create_guard_condition(self._drain)
        node.create_timer(0.2, self._emit_live)
        node.create_timer(0.02, self._estop_tick)
        ex = SingleThreadedExecutor(context=ctx)
        ex.add_node(node)
        self._ready.set()
        try:
            while not self._stop.is_set() and ctx.ok():
                ex.spin_once(timeout_sec=0.1)
        finally:
            try:
                ex.shutdown()
                node.destroy_node()
            finally:
                if ctx.ok():
                    rclpy.shutdown(context=ctx)

    def _drain(self) -> None:
        while True:
            try:
                what, arg = self._q.get_nowait()
            except queue.Empty:
                return
            if what == "select":
                m = self.String()
                m.data = json.dumps(arg)
                self.pub_select.publish(m)
            elif what == "estop":
                self._estop_start(arg)
            elif what == "vmax":
                self.vmax = 0.0

    # ------------------------------------------------------------------ callbacks
    def _on_event(self, msg) -> None:
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        if not isinstance(d, dict):
            return
        self.event_t = time.monotonic()
        d["_rx"] = self.event_t
        self.event_state.emit(d)

    def _on_sensors(self, msg) -> None:
        try:
            self.sensors = json.loads(msg.data)
            self.sensors_t = time.monotonic()
        except ValueError:
            pass

    def _on_vs(self, m) -> None:
        self.vs = m
        self.vs_times.append(time.monotonic())
        v = abs(float(m.speed_mps))
        if math.isfinite(v) and v > self.vmax:
            self.vmax = v

    def _on_ds(self, m) -> None:
        self.ds, self.ds_t = m, time.monotonic()

    def _on_cmd(self, m) -> None:
        if m.owner != ESTOP_OWNER:
            self.stack_cmd = (time.monotonic(), float(m.steering))
            self.seq = max(self.seq, int(m.sequence))     # ours count on from the stack's (a platform that keeps
                                                          # its sequence check across epochs still takes them)

    def _on_as(self, m) -> None:
        now = time.monotonic()
        prev = self.as_msg.state if self.as_msg is not None else None
        self.as_msg, self.as_t = m, now
        if m.state == 1 and not list(m.blocking):
            self.as_ok_since = self.as_ok_since or now
        else:
            self.as_ok_since = None
        es = self.es
        if es is not None and m.state == 5 and es.get("as_emergency") is None:
            es["as_emergency"] = time.perf_counter()
        if prev != m.state or not hasattr(self, "_as_emit_t") or now - self._as_emit_t > 0.1:
            self._as_emit_t = now
            rem = None
            if m.state == 1 and self.as_ok_since is not None:
                rem = max(0.0, CHECK_MIN_S - (now - self.as_ok_since))
            self.as_state.emit({"state": int(m.state), "name": AS_NAMES.get(int(m.state), str(m.state)),
                                "mission": int(m.mission), "event": m.event, "reason": m.reason,
                                "time_in_state_s": float(m.time_in_state_s), "blocking": list(m.blocking),
                                "check_remaining_s": rem, "_rx": now})

    def _emit_live(self) -> None:
        now = time.monotonic()
        while self.vs_times and now - self.vs_times[0] > 1.0:
            self.vs_times.popleft()
        vs = self.vs
        vs_age = (now - self.vs_times[-1]) if self.vs_times else None
        d = {"domain": self.joined_domain, "vs_rate": float(len(self.vs_times)), "vs_age": vs_age,
             "paused": bool(vs.paused) if vs is not None else None,
             "speed": float(vs.speed_mps) if vs is not None else None, "vmax": self.vmax,
             "car_id": (vs.car_id if vs is not None else "") or (self.sensors or {}).get("car_id", ""),
             "track_id": (vs.track_id if vs is not None else "") or (self.sensors or {}).get("track_id", ""),
             "sensors": self.sensors, "event_age": None if self.event_t is None else now - self.event_t,
             "as_age": None if self.as_t is None else now - self.as_t,
             "drive": None if self.ds is None else {"armed": bool(self.ds.armed), "owner": self.ds.owner,
                                                   "epoch": int(self.ds.epoch),
                                                   "disarm_reason": int(self.ds.disarm_reason),
                                                   "age": now - self.ds_t},
             "relay_service": bool(self.have_msgs and self.cli_drive.service_is_ready()) if self.have_msgs else False}
        self.live.emit(d)

    # ------------------------------------------------------------------ emergency stop
    def _speed(self) -> float | None:
        if self.vs is None or not self.vs_times or time.monotonic() - self.vs_times[-1] > 0.5:
            return None
        return abs(float(self.vs.speed_mps))

    def _hold_steer(self) -> float:
        now = time.monotonic()
        if self.stack_cmd is not None and now - self.stack_cmd[0] < 0.5:
            return max(-1.0, min(1.0, self.stack_cmd[1]))
        lock = float(((self.sensors or {}).get("vehicle") or {}).get("steer_lock_deg") or 0.0)
        if self.ds is not None and lock > 0 and math.isfinite(self.ds.applied_steering):
            return max(-1.0, min(1.0, -float(self.ds.applied_steering) / lock))
        return 0.0

    def _estop_start(self, t_click: float) -> None:
        now = time.perf_counter()
        if self.es is not None and self.es.get("phase") not in ("done",):
            return                                           # already stopping
        es = self.es = {"t_click": t_click, "t_start": now, "phase": "arming", "first_brake": None, "epoch": None,
                        "still_since": None, "as_until": None, "as_emergency": None, "as_before": None,
                        "notes": [], "steer": self._hold_steer(), "disarmed": False, "stopped": None}
        if not self.have_msgs:
            es["phase"] = "done"
            es["notes"].append("ac_msgs 없음: 비상 정지 불가")
            self._estop_report()
            return
        m = self.as_msg
        if m is not None and self.as_t is not None and time.monotonic() - self.as_t < 1.0:
            es["as_before"] = AS_NAMES.get(int(m.state))
            if int(m.state) in (1, 2, 3):
                es["as_until"] = now + 3.0
                self._publish_res()
            elif int(m.state) == 5:
                es["as_emergency"] = now
        if not self.cli_drive.service_is_ready():
            es["phase"] = "no_relay"
            es["notes"].append("/ac/drive/control 없음 (relay 끊김): 제동 명령을 보낼 수 없음")
        else:
            req = self.DriveControl.Request()
            req.owner, req.arm, req.axes = ESTOP_OWNER, True, AXES_ALL
            self.cli_drive.call_async(req).add_done_callback(self._estop_armed)
        self.estop.emit({"phase": "started", "as_before": es["as_before"]})

    def _publish_res(self) -> None:
        c = self.AsCarSignals()
        c.header.stamp = self.node.get_clock().now().to_msg()
        c.dsms_on, c.dsb_armed, c.dsb_triggered = True, True, False
        c.brake_pressure_ok, c.brake_pressure_bar = True, float("nan")
        c.emergency_stop, c.go_count = True, 0
        sp = self._speed()
        c.standstill = sp is not None and sp < 0.1
        self.pub_car.publish(c)

    def _estop_armed(self, fut) -> None:
        es = self.es
        if es is None:
            return
        try:
            res = fut.result()
        except Exception as e:  # noqa: BLE001
            res = None
            es["notes"].append(f"arm 실패: {e}")
        if res is None or not res.accepted:
            es["notes"].append(f"arm 거절: {getattr(res, 'message', '?')}")
            es["phase"] = "no_relay"
            return
        es["epoch"], es["phase"], es["t_braking"] = int(res.epoch), "braking", time.perf_counter()
        self._publish_brake()

    def _publish_brake(self) -> None:
        es = self.es
        c = self.DriveCommand()
        self.seq += 1
        c.owner, c.epoch, c.sequence = ESTOP_OWNER, es["epoch"], self.seq
        c.sent_steady_ns = time.perf_counter_ns()
        c.axes = AXES_ALL
        c.steering, c.throttle, c.brake, c.clutch, c.requested_gear = float(es["steer"]), 0.0, 1.0, 1.0, -2
        self.pub_cmd.publish(c)
        if es["first_brake"] is None:
            es["first_brake"] = time.perf_counter()
            self.estop.emit({"phase": "braking", "t_brake_s": es["first_brake"] - es["t_click"]})

    def _estop_tick(self) -> None:
        es = self.es
        if es is None or es["phase"] == "done":
            return
        now = time.perf_counter()
        if es["as_until"] is not None and now < es["as_until"]:
            self._publish_res()
        sp = self._speed()
        if sp is not None and sp < STILL_MPS:
            es["still_since"] = es["still_since"] or now
        else:
            es["still_since"] = None
        if es["phase"] == "arming" and now - es["t_start"] > 1.0:
            es["notes"].append("arm 응답 없음 (1 s)")
            es["phase"] = "no_relay"
        if es["phase"] == "braking":
            self._publish_brake()
            stood = es["still_since"] is not None and now - es["still_since"] >= STILL_HOLD_S
            if stood or now - es["t_braking"] > ESTOP_MAX_S:
                es["stopped"] = es["still_since"] if stood else None
                if not stood:
                    es["notes"].append(f"{ESTOP_MAX_S:g} s 안에 정지 확인 못 함 (속도 {sp})")
                es["phase"] = "disarming"
                req = self.DriveControl.Request()
                req.owner, req.arm, req.axes = ESTOP_OWNER, False, AXES_ALL
                self.cli_drive.call_async(req).add_done_callback(self._estop_disarmed)
                es["t_disarm_req"] = now
        elif es["phase"] == "disarming" and now - es["t_disarm_req"] > 3.0:
            es["notes"].append("disarm 응답 없음")
            self._estop_finish()
        elif es["phase"] == "no_relay":
            if es["as_until"] is None or now >= es["as_until"]:
                self._estop_finish()

    def _estop_disarmed(self, fut) -> None:
        es = self.es
        try:
            r = fut.result()
            es["disarmed"] = bool(r.accepted)
        except Exception as e:  # noqa: BLE001
            es["notes"].append(f"disarm 실패: {e}")
        self._estop_finish()

    def _estop_finish(self) -> None:
        es = self.es
        if es is None or es["phase"] == "done":
            return
        es["phase"] = "done"
        self._estop_report()

    def _estop_report(self) -> None:
        es = self.es
        t0 = es["t_click"]
        rel = lambda t: None if t is None else round(t - t0, 3)      # noqa: E731
        self.estop.emit({"phase": "done", "t_brake_s": rel(es["first_brake"]), "t_as_emergency_s": rel(es["as_emergency"]),
                         "t_stop_s": rel(es["stopped"]), "disarmed": es["disarmed"], "as_before": es["as_before"],
                         "epoch": es["epoch"], "notes": list(es["notes"])})
