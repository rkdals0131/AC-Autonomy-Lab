"""Feature: the launcher window (apps/launcher, PySide6) runs an event, shows its progress and timing, and stops the
car on the emergency stop.

Headless (QT_QPA_PLATFORM=offscreen), on ROS domain 61 (set in this process; the game's 43 is refused), never on
the game's lock file (a lock path in a temporary folder).

- run plan: the run panel's default selection builds exactly the real-car command used in the game
  (realcar_bringup --game <track> --vehicle --model --mission skidpad --episodes 1); the L20 LiDAR / an estimated
  position put their nodes in front and remap the stack's inputs.
- measure only + judge: Start arms the judge (/ac/event/select, driver manual) and holds the game lock; a judge
  (a stand-in publisher of /ac/event/state, laplab-event/1, replaying a Skidpad run from that selection: staging ->
  entry -> four circles -> exit -> stopping -> finished, one cone, the stop check) drives the timing panel: phase,
  lap times, the official record (timed sum + cone penalty), the session best, the stop check; the status bar shows
  no game and no relay on this domain; "계측 해제" releases the lock. A held game lock: Start shows its holder and
  launches nothing.
- emergency stop: a DynEnv platform (dyn_platform.py, the relay's drive-by-wire contract) and the stack's AS node
  (as_state.py) with a stand-in car_bridge + driver that drives the car to the AS DRIVING state and on at full
  throttle; the button gets a full-brake command to the platform within 0.1 s, the AS to EMERGENCY, the car to a
  standstill while the stand-in driver keeps commanding throttle, and the drive disarmed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "launcher"))
sys.path.insert(0, str(REPO / "apps" / "laplab"))
DOMAIN = "61"

os.environ["QT_QPA_PLATFORM"] = "offscreen"

FAKE_JUDGE = r'''
import json, sys, time
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
rclpy.init()
n = rclpy.create_node("fake_judge")
assert n.context.get_domain_id() == int(sys.argv[1]) != 43
q = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
pub = n.create_publisher(String, "/ac/event/state", q)
sel = {}
n.create_subscription(String, "/ac/event/select", lambda m: sel.update(json.loads(m.data)),
                      QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL))
end = time.monotonic() + 60
while not sel.get("event") and time.monotonic() < end:
    rclpy.spin_once(n, timeout_sec=0.05)
print("select", json.dumps(sel), flush=True)
# a Skidpad run, time compressed: (phase, seconds in it); the laps close at the end of their phase
PH = [("staging", 0.3), ("entry", 0.3), ("right_1", 0.4), ("right_2", 0.4), ("left_1", 0.4), ("left_2", 0.4),
      ("exit", 0.3), ("stopping", 0.3), ("finished", 0.0)]
LAPS = {"right_1": 4.951, "right_2": 4.786, "left_1": 4.968, "left_2": 4.762}   # the stack's game Skidpad
base = {"schema": "laplab-event/1", "event": sel["event"], "track": sel["track"], "scoring": "ksae",
        "driver": sel["driver"], "run_id": "r-test-1", "laps": [], "current_s": 0.0, "timed_sum_s": None,
        "cones": 0, "penalty_s": 0.0, "official_s": None, "stop": {}, "dnf": False, "reason": ""}
t_run = 0.0
for ph, dur in PH:
    s = dict(base, phase=ph)
    t0 = time.monotonic()
    while True:
        k = time.monotonic() - t0
        s["stamp"] = time.time()
        if ph not in ("staging",):
            s["current_s"] = round(t_run + (LAPS.get(ph, 1.0) * min(k / max(dur, 1e-3), 1.0)), 3)
        if ph == "left_1" and k > 0.2:
            s["cones"], s["penalty_s"] = 1, 0.125
        if ph in ("stopping", "finished"):
            s["stop"] = {"standstill": ph == "finished", "nose_to_last_cone_m": 2.3, "in_lane": True}
        msg = String(); msg.data = json.dumps(s); pub.publish(msg)
        rclpy.spin_once(n, timeout_sec=0.1)
        if k >= dur:
            break
    if ph in LAPS:
        t_run += LAPS[ph]
        base["laps"] = base["laps"] + [{"name": ph, "t_s": LAPS[ph], "timed": ph.endswith("_2")}]
        base["timed_sum_s"] = round(sum(l["t_s"] for l in base["laps"] if l["timed"]), 3) if any(
            l["timed"] for l in base["laps"]) else None
        base["cones"], base["penalty_s"] = s["cones"], s["penalty_s"]
    base["current_s"] = s["current_s"]
s["official_s"] = round(base["timed_sum_s"] + s["penalty_s"], 3)
end = time.monotonic() + 30
while time.monotonic() < end:
    s["stamp"] = time.time(); msg = String(); msg.data = json.dumps(s); pub.publish(msg)
    rclpy.spin_once(n, timeout_sec=0.1)
'''

LOCK_HOLDER = r'''
import sys, time
sys.path.insert(0, sys.argv[2])
from gamelock import GameLock
GameLock("test-holder (other agent)", sys.argv[1]).acquire()
print("held", flush=True)
time.sleep(120)
'''


@pytest.fixture(scope="module")
def app():
    os.environ["ROS_DOMAIN_ID"] = DOMAIN
    assert os.environ["ROS_DOMAIN_ID"] != "43"
    import launcher
    launcher.offscreen_fonts()
    from PySide6.QtWidgets import QApplication
    a = QApplication.instance() or QApplication([])
    yield a


def pump(app, pred, timeout_s: float) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(pred())


def child_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k != "AC_AUTONOMY_SHM_NAMESPACE"}
    env["ROS_DOMAIN_ID"] = DOMAIN
    return env


def make_window(tmp: Path):
    import launcher
    return launcher.MainWindow(launcher.Config(domain=DOMAIN, lock_path=tmp / ".game.lock", log_root=tmp / "logs",
                                               probe_s=0.5))


def test_run_panel_builds_the_game_commands():
    import core
    sel = core.Selection(track="acl_proving_ground-all")
    plan = core.build_plan(sel, py="python")
    # the command of the game run, as typed (in a git worktree the data files are the main checkout's)
    today = ("python apps/laplab/realcar_bringup.py --game acl_proving_ground-all --vehicle "
             "data/notes/s2/game_sensors.json --model data/recordings/models/ucm_2016_dyn_v3.json --mission skidpad "
             "--episodes 1").split()
    assert [p.argv for p in plan.procs] == [[(core.resolve_file(a) or a) if a.startswith("data/") else a
                                             for a in today]], plan.display()
    assert plan.select == {"event": "skidpad", "track": "acl_proving_ground-all", "driver": "stack"}
    # L20 + an estimate from cone landmarks: the nodes in front, the stack's inputs remapped
    p2 = core.build_plan(core.Selection(track="t", cones="lidar", position="est_cones", event="acceleration"), py="py")
    names = [p.name for p in p2.procs]
    assert names == ["localization", "lidar_deskew", "perception_l20", "realcar_bringup"], names
    main = p2.procs[-1].argv
    assert main[main.index("--odom") + 1] == core.EST_ODOM and main[main.index("--cones") + 1] == core.LIDAR_CONES
    assert main[main.index("--mission") + 1] == "acceleration"
    loc = p2.procs[0].argv
    assert loc[loc.index("--package") + 1] == "cones" and loc[loc.index("--cones") + 1] == core.LIDAR_CONES
    # the L20 is offered only when the relay runs the lidar20 variant
    assert core.lidar_available({"sensor_mount_variant": "", "lidars": [{"name": "L_NOSE"}]})[0] is False
    assert core.lidar_available({"sensor_mount_variant": "lidar20", "lidars": [{"name": "L_NOSE"}, {"name": "L20"}]})[0]
    # the simple driver: drive.py on the event's course from the chosen cones; measure only: nothing to start
    p3 = core.build_plan(core.Selection(track="t", stack="simple"), py="py")
    d = p3.procs[-1].argv
    assert d[1] == "apps/laplab/drive.py" and d[d.index("--event") + 1] == "skidpad:t:ksae"
    assert d[d.index("--perception") + 1].startswith(f"ros:{core.VIRTUAL_CONES},")
    p4 = core.build_plan(core.Selection(track="t", stack="manual"))
    assert (p4.procs, p4.launcher_lock, p4.select["driver"]) == ([], True, "manual")


@pytest.mark.slow
def test_measure_only_run_timing_panel_status_and_held_lock(app):
    import gamelock
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        judge = subprocess.Popen([sys.executable, "-c", FAKE_JUDGE, DOMAIN], env=child_env(), stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True)
        w = make_window(tmp)
        holder = None
        try:
            w.show()
            assert pump(app, lambda: w.ros.joined_domain is not None, 10.0)
            assert w.ros.joined_domain == int(DOMAIN) != 43
            # nothing on this domain: no game frames, no relay (the game's relay runs on 43 and is not ours)
            assert pump(app, lambda: w.statusbar.probe != {} and w.statusbar.live != {}, 10.0)
            assert w.statusbar.game.text.text().startswith("끊김")
            assert w.statusbar.relay.text.text().startswith("꺼짐"), w.statusbar.relay.text.text()
            assert w.timing.as_badge.text() == "AS 없음"
            # measure only: arm the judge and hold the game lock
            rp = w.runp
            rp.set_choice(rp.event, "skidpad")
            rp.set_choice(rp.stack, "manual")
            rp.track.setEditText("acl_proving_ground-all")
            app.processEvents()
            assert rp.start.isEnabled(), rp.preview.toPlainText()
            rp.start.click()
            assert w.run is not None and w.run.procs == [] and w.run.lock is not None
            assert int(gamelock.read_lock(tmp / ".game.lock")["pid"]) == os.getpid()
            assert pump(app, lambda: w.statusbar.lock.text.text().startswith("launcher 계측만"), 5.0)
            # the judge replays the run it was armed for
            assert pump(app, lambda: w.timing.state.get("phase") == "finished"
                        and w.timing.state.get("official_s") is not None, 40.0), w.timing.state
            sel_line = judge.stdout.readline()
            assert json.loads(sel_line.split(" ", 1)[1]) == {"event": "skidpad", "track": "acl_proving_ground-all",
                                                            "driver": "manual"}
            t = w.timing
            assert t.official[1].text() == "9.673"                  # R2 4.786 + L2 4.762 + 1 cone x 0.125 s (ksae)
            assert t.best[1].text() == "9.673"
            laps = [lab.text() for lab in t.lap_labels]
            assert laps[:6] == ["우 1 (비계시)", "4.951", "비계시", "우 2 (계시)", "4.786", "계시"], laps
            assert "4.762" in laps and "4.968" in laps
            assert t.timed_sum.text() == "계시 합 9.548 s" and t.cones.text() == "콘 1"
            assert "2.30 m" in t.stop.text() and t.stop.text().endswith("통과"), t.stop.text()
            assert all("1f4d2e" in s.styleSheet() for s in t.strip)  # every phase done
            assert t.dnf.isHidden()
            w.grab_png(tmp / "timing.png")
            # disarm: the lock is free again
            rp.stop.click()
            assert pump(app, lambda: w.run.state == "ended", 10.0)
            assert gamelock.holder(tmp / ".game.lock") is None
            # another agent holds the game lock: Start shows it and launches nothing
            holder = subprocess.Popen([sys.executable, "-c", LOCK_HOLDER, str(tmp / ".game.lock"),
                                       str(REPO / "apps" / "laplab")], stdout=subprocess.PIPE, text=True)
            assert holder.stdout.readline().strip() == "held"
            spec = tmp / "spec.json"
            spec.write_text("{}", encoding="utf-8")
            rp.set_choice(rp.stack, "realcar")
            rp.vehicle[1].setEditText(str(spec))
            rp.model[1].setEditText(str(spec))
            app.processEvents()
            assert rp.start.isEnabled(), rp.preview.toPlainText()
            ended = w.run
            rp.start.click()
            app.processEvents()
            assert w.run is ended and ended.procs == []                # no new run, nothing launched
            assert rp.lock_note.isVisible()
            assert "test-holder (other agent)" in rp.lock_text.text() and f"PID {holder.pid}" in rp.lock_text.text()
            assert rp.wait_btn.isVisible()
            assert "시작 안 함" in rp.status.text()
        finally:
            w.close()
            for p in (judge, holder):
                if p is not None:
                    p.terminate()
                    p.wait(10)


# ----------------------------------------------------------------------------------------------- emergency stop
def _estop_missing() -> str:
    try:
        from ac_msgs.msg import AsState  # noqa: F401
    except ImportError:
        return "ac_msgs without AsState"
    import core
    if not (core.main_checkout() / "tracks" / "FSK-2026-Skidpad.json").exists():
        return "no tracks/FSK-2026-Skidpad.json"
    return ""


class StandIn:
    """The car_bridge (AS signals, start button) and a driver (heartbeat, arm, full throttle) on their own node."""

    def __init__(self):
        import rclpy
        import rclpy.executors  # noqa: F401
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import AsCarSignals, AsState, DriveCommand, DriveState, VehicleState
        from ac_msgs.srv import DriveControl
        import contract
        self.rclpy = rclpy
        self.ctx = rclpy.Context()
        rclpy.init(context=self.ctx, domain_id=int(DOMAIN))
        n = self.node = rclpy.create_node("standin", context=self.ctx)
        assert self.ctx.get_domain_id() == int(DOMAIN) != 43
        self.M = (AsCarSignals, DriveCommand, DriveControl)
        self.go_count, self.epoch, self.seq, self.armed_req = 0, 0, 0, False
        self.v, self.as_state, self.as_reason, self.ds = 0.0, None, "", None
        self.estop_cmds: list = []          # (perf_counter, brake, throttle) of the launcher's commands
        self.ds_log: list = []              # (perf_counter, armed, epoch, throttle, brake, reason)
        self.as_log: list = []              # (perf_counter, state, reason)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        tl = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        be = QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.pub_car = n.create_publisher(AsCarSignals, "/ac/as/car", 10)
        self.pub_cmd = n.create_publisher(DriveCommand, "/ac/drive/command", QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.cli = n.create_client(DriveControl, "/ac/drive/control")
        n.create_subscription(VehicleState, "/ac/vehicle/state", lambda m: setattr(self, "v", abs(m.speed_mps)), rel)
        n.create_subscription(AsState, "/ac/as/state", self._on_as, tl)
        n.create_subscription(DriveState, "/ac/drive/state", self._on_ds, rel)
        n.create_subscription(DriveCommand, "/ac/drive/command", self._on_cmd, be)
        self.hb = contract.Heartbeat(n, "laplab", period_s=0.2,
                                     values=lambda: {"ready": "1", "mission": "running", "armed": int(self.armed_req)})
        n.create_timer(0.02, self._tick)
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._spin, daemon=True)
        self.th.start()

    def _spin(self):
        ex = self.rclpy.executors.SingleThreadedExecutor(context=self.ctx)
        ex.add_node(self.node)
        while not self.stop.is_set():
            ex.spin_once(timeout_sec=0.05)
        ex.shutdown()

    def _on_as(self, m):
        from rosworker import AS_NAMES
        name = AS_NAMES[int(m.state)]
        if name != self.as_state:
            self.as_log.append((time.perf_counter(), name, m.reason))
        self.as_state, self.as_reason = name, m.reason

    def _on_ds(self, m):
        self.ds = m
        self.ds_log.append((time.perf_counter(), m.armed, m.epoch, m.applied_throttle, m.applied_brake, m.disarm_reason))

    def _on_cmd(self, m):
        if m.owner == "launcher_estop":
            self.estop_cmds.append((time.perf_counter(), m.brake, m.throttle))

    def _tick(self):
        Car, Cmd, _ = self.M
        c = Car()
        c.dsms_on = c.dsb_armed = c.brake_pressure_ok = True
        c.brake_pressure_bar = float("nan")
        c.emergency_stop, c.go_count, c.standstill = False, self.go_count, self.v < 0.1
        self.pub_car.publish(c)
        if self.epoch:                       # the driver: full throttle, straight, all the time (it never brakes)
            d = Cmd()
            self.seq += 1
            d.owner, d.epoch, d.sequence, d.sent_steady_ns, d.axes = "standin", self.epoch, self.seq, time.perf_counter_ns(), 7
            d.steering, d.throttle, d.brake, d.clutch, d.requested_gear = 0.0, 0.8, 0.0, 1.0, 1
            self.pub_cmd.publish(d)

    def arm(self):
        _, _, Ctl = self.M
        assert self.cli.wait_for_service(timeout_sec=10)
        r = Ctl.Request()
        r.owner, r.arm, r.axes = "standin", True, 7
        fut = self.cli.call_async(r)
        end = time.monotonic() + 5
        while not fut.done() and time.monotonic() < end:
            time.sleep(0.01)
        self.epoch, self.armed_req = int(fut.result().epoch), True

    def close(self):
        self.stop.set()
        self.th.join(5)
        self.node.destroy_node()
        self.rclpy.shutdown(context=self.ctx)


@pytest.mark.slow
@pytest.mark.skipif(bool(_estop_missing()), reason=_estop_missing())
def test_emergency_stop_brakes_within_100ms_as_emergency_and_disarms(app):
    import core
    import vehicle_spec as VS
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        spec_path = REPO / "docs" / "profiles" / "fs_spec_example.json"
        model = VS.build_all(json.loads(spec_path.read_text(encoding="utf-8")), tmp / "built")["model"]
        env = child_env()
        py = core.child_python()
        procs = [core.ManagedProc("platform", [py, str(REPO / "apps" / "laplab" / "dyn_platform.py"), "--track",
                                               "FSK-2026-Skidpad", "--model", str(model), "--vehicle", str(spec_path),
                                               "--domain", DOMAIN, "--tracks-dir",
                                               str(core.main_checkout() / "tracks")], tmp / "platform.log", env=env),
                 core.ManagedProc("as", [py, str(REPO / "apps" / "laplab" / "as_state.py"), "--critical", "laplab",
                                         "--mission", "skidpad"], tmp / "as.log", env=env)]
        si = StandIn()
        w = make_window(tmp)
        try:
            w.show()
            logs = lambda: "".join(p.log_path.read_text(errors="replace")[-1500:] for p in procs)   # noqa: E731
            assert pump(app, lambda: si.as_state == "READY", 60.0), (si.as_log, logs())
            assert "CHECK" in [s for _, s, _ in si.as_log]
            assert pump(app, lambda: w.timing.as_badge.text().startswith("AS READY"), 2.0)
            si.go_count = 1
            assert pump(app, lambda: si.as_state == "DRIVING", 5.0), si.as_log
            si.arm()
            assert pump(app, lambda: si.v > 4.0, 20.0), (si.v, si.ds_log[-1:], logs())
            assert pump(app, lambda: w.timing.as_badge.text() == "AS DRIVING", 2.0)
            t_click = time.perf_counter()
            w.runp.estop.click()
            assert pump(app, lambda: getattr(w, "last_estop", None) is not None, 15.0), w.runp.estop_report.text()
            r = w.last_estop
            assert r["t_brake_s"] is not None and r["t_brake_s"] <= 0.1, r
            first = [t for t, b, th in si.estop_cmds if b == 1.0 and th == 0.0]
            assert first and first[0] - t_click <= 0.1, (first[:1], t_click)
            emer = [(t, why) for t, s, why in si.as_log if s == "EMERGENCY"]
            assert emer and emer[0][0] - t_click <= 0.3 and emer[0][1] == "emergency_stop", si.as_log
            # the car's applied pedals under the launcher's epoch: no throttle although the stand-in still sends 0.8
            late = [x for x in si.ds_log if x[0] > t_click + 0.2 and x[1] and x[2] == r["epoch"]]
            assert late and all(x[3] == 0.0 and x[4] > 0.9 for x in late), late[:3]
            assert r["t_stop_s"] is not None and r["t_stop_s"] < 6.0, r
            assert r["disarmed"] is True
            assert pump(app, lambda: si.ds is not None and not si.ds.armed, 3.0)
            assert si.ds.disarm_reason == 6                       # HOST: the launcher let go
            assert si.v < 0.15
            assert pump(app, lambda: w.timing.as_badge.text() == "AS EMERGENCY", 2.0)
            assert "해제됨" in w.runp.estop_report.text()
        finally:
            w.close()
            si.close()
            for p in reversed(procs):
                p.stop()
