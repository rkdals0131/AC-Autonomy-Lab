"""Feature: the launcher window (apps/launcher, PySide6) runs an event, shows its progress and timing, and stops the
car on the emergency stop.

Headless (QT_QPA_PLATFORM=offscreen), on ROS domain 74 with LOCALHOST discovery (set in this process and every
child; the game's 43 is refused), never on the game's lock file (a lock path in a temporary folder).

- run plan: the run panel's default selection builds exactly the real-car command used in the game
  (realcar_bringup --game <track> --vehicle --model --mission skidpad --episodes 1); the L20 LiDAR / an estimated
  position put their nodes in front and remap the stack's inputs.
- measure only + the event judge (apps/laplab/judge.py, docs/19): the window starts the judge itself (none runs on
  the domain) and stops it on close; Start arms it (/ac/event/select: skidpad, ksae, driver manual) and holds the
  game lock; the test plays the game (GT cones latched, GT odometry of a person's Skidpad run on a rule-layout track
  with a cone-lined exit lane, test_judge.py's trajectories): the timing panel shows the judge's phase, at-start,
  lap times, the official record (R2 + L2 + cones), the session best and the stop check; a second run past the
  last cone is a DNF (stop_fail: stop_past_last_cone, the default rule, shown with the rule values) with no record and
  the best kept; the timing panel's "계측 해제" mid-run sends the judge to idle and the run is not logged; Stop
  frees the lock. The status bar shows no game and no relay on this domain. A held game lock: Start shows its
  holder and launches nothing.
- emergency stop: a DynEnv platform (dyn_platform.py, the relay's drive-by-wire contract) and the stack's AS node
  (as_state.py) with a stand-in car_bridge + driver that drives the car to the AS DRIVING state and on at full
  throttle, from the event judge's Skidpad staging pose (the judge started by the window, armed for the track);
  the button gets a full-brake command to the platform within 0.1 s, the judge's run to DNF "emergency" within
  0.5 s (shown in the timing panel with its cause and logged), the AS to EMERGENCY, the car to a standstill while
  the stand-in driver keeps commanding throttle, and the drive disarmed.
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
DOMAIN = "74"

os.environ["QT_QPA_PLATFORM"] = "offscreen"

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
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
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
    env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    return env


def make_window(tmp: Path):
    import launcher
    return launcher.MainWindow(launcher.Config(domain=DOMAIN, lock_path=tmp / ".game.lock", log_root=tmp / "logs",
                                               probe_s=0.5, judge=False))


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
    assert plan.select == {"event": "skidpad", "track": "acl_proving_ground-all", "driver": "stack", "scoring": "ksae"}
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


def _judge_missing() -> str:
    try:
        from ac_msgs.msg import ConeArray  # noqa: F401
        from nav_msgs.msg import Odometry  # noqa: F401
    except ImportError:
        return "needs the ROS environment (pixi) with ac_msgs"
    return ""


class GameFeed:
    """The game's side for the judge: the GT cones (latched, as the relay) and GT odometry frames."""

    def __init__(self, gt_cones):
        import rclpy
        import rclpy.executors  # noqa: F401
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import Cone, ConeArray
        from nav_msgs.msg import Odometry
        from std_msgs.msg import String
        self.rclpy, self.ctx = rclpy, rclpy.Context()
        rclpy.init(context=self.ctx, domain_id=int(DOMAIN))
        n = self.node = rclpy.create_node("launcher_test_game", context=self.ctx)
        assert n.context.get_domain_id() == int(DOMAIN) != 43
        self.ex = rclpy.executors.SingleThreadedExecutor(context=self.ctx)
        self.ex.add_node(n)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.p_odom = n.create_publisher(Odometry, "/ac/ground_truth/ego/odom",
                                         QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        self.p_cones = n.create_publisher(ConeArray, "/ac/ground_truth/cones", latched)
        m = ConeArray()
        for i, (x, y) in enumerate(gt_cones):
            c = Cone()
            c.id, c.position.x, c.position.y = i, float(x), float(y)
            m.cones.append(c)
        self.p_cones.publish(m)
        self.states: list = []
        n.create_subscription(String, "/ac/event/state", lambda m: self.states.append(json.loads(m.data)),
                              QoSProfile(depth=200, reliability=ReliabilityPolicy.RELIABLE,
                                         durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def spin(self):
        self.ex.spin_once(timeout_sec=0.0)

    def close(self):
        self.node.destroy_node()
        self.rclpy.shutdown(context=self.ctx)


@pytest.mark.slow
@pytest.mark.skipif(bool(_judge_missing()), reason=_judge_missing())
def test_measure_only_run_with_the_judge_timing_panel_status_and_held_lock(app):
    import dataclasses
    import gamelock
    from driver import Obs, VehicleInfo
    from skidpad import SkidpadCourse
    from test_judge import drive, odom_msg, synthetic_track
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        tid = "launcher_skid"
        geo_file, gt_cones = synthetic_track(tmp / f"{tid}.json")
        geo = dataclasses.replace(geo_file, cones_xy=gt_cones)
        course = SkidpadCourse(geo, VehicleInfo(), scoring="ksae")
        route = course.path({"line": 0.0})
        game = GameFeed(gt_cones)
        import launcher
        w = launcher.MainWindow(launcher.Config(domain=DOMAIN, lock_path=tmp / ".game.lock", log_root=tmp / "logs",
                                                probe_s=0.5, judge_args=["--tracks-dir", str(tmp), "--log-dir",
                                                                         str(tmp / "events")]))
        holder = None

        def until(pred, timeout_s, what=""):
            end = time.monotonic() + timeout_s
            while time.monotonic() < end:
                game.spin()
                app.processEvents()
                if pred():
                    return True
                j = w.owned.get("judge")
                assert j is None or j.running(), f"the judge exited ({what})"
                time.sleep(0.01)
            return bool(pred())

        def feed(frames):
            for k in range(0, len(frames), 15):
                for o in frames[k:k + 15]:
                    game.p_odom.publish(odom_msg(o))
                last = frames[min(k + 15, len(frames)) - 1].t
                assert until(lambda: game.states and game.states[-1].get("stamp") is not None
                             and game.states[-1]["stamp"] >= round(last, 4) - 1e-4, 15.0, f"frame {last:.2f}")

        try:
            w.show()
            assert until(lambda: w.ros.joined_domain is not None, 10.0)
            assert w.ros.joined_domain == int(DOMAIN) != 43
            # the launcher starts the judge (none runs on this domain) and owns it
            assert until(lambda: "judge" in w.owned and game.states, 60.0, "judge up"), w.runp.status.text()
            judge_proc = w.owned["judge"]
            assert until(lambda: w.statusbar.judge.text.text().startswith("켜짐 (런처가 시작)")
                         and "수신" in w.statusbar.judge.text.text(), 10.0), w.statusbar.judge.text.text()
            # nothing else on this domain: no game frames (no VehicleState), no relay (the game's runs on 43)
            assert w.statusbar.game.text.text().startswith("끊김")
            assert w.statusbar.relay.text.text().startswith("꺼짐"), w.statusbar.relay.text.text()
            assert w.timing.as_badge.text() == "AS 없음"
            assert until(lambda: w.timing.state.get("phase") == "idle", 10.0), w.timing.state
            assert w.timing.title.text().startswith("판정: 선택 없음")
            # measure only: the judge armed for this track, the game lock held by the launcher
            rp = w.runp
            rp.set_choice(rp.event, "skidpad")
            rp.set_choice(rp.stack, "manual")
            rp.track.setEditText(tid)
            app.processEvents()
            assert rp.start.isEnabled(), rp.preview.toPlainText()
            rp.start.click()
            assert w.run is not None and w.run.procs == [] and w.run.lock is not None
            assert int(gamelock.read_lock(tmp / ".game.lock")["pid"]) == os.getpid()
            assert until(lambda: w.statusbar.lock.text.text().startswith("launcher 계측만"), 5.0)
            assert until(lambda: game.states[-1]["phase"] == "staging" and game.states[-1]["track"] == tid
                         and game.states[-1]["cones_source"] == "gt", 15.0), {k: game.states[-1].get(k) for k in ("phase", "reason", "event", "track", "cones_source")}
            assert game.states[-1]["driver"] == "manual" and game.states[-1]["scoring"] == "ksae"
            x0, y0, yaw0 = route.pose_at(0.0)
            feed([Obs(t=5.0 + k / 30.0, x=x0, y=y0, yaw=yaw0, vx=0.0) for k in range(10)])
            assert until(lambda: "출발 위치에 있음" in w.timing.judge.text(), 5.0), w.timing.judge.text()
            # a person drives one clean Skidpad run (8 m/s), stopping 1 m before the last exit-lane cone
            feed(drive(route, route.stop_s - 1.0, 10.0))
            assert until(lambda: w.timing.state.get("phase") == "finished", 10.0), w.timing.state
            js, t = game.states[-1], w.timing
            assert js["phase"] == "finished" and not js["dnf"] and js["official_s"] is not None, js
            laps = {lap["name"]: lap["t_s"] for lap in js["laps"]}
            assert js["official_s"] == pytest.approx(laps["right_2"] + laps["left_2"] + 0.125 * js["cones"], abs=2e-3)
            assert t.official[1].text() == f"{js['official_s']:.3f}" and t.best[1].text() == t.official[1].text()
            assert "R2 + L2" in t.official_cap.text(), t.official_cap.text()
            shown = [lab.text() for lab in t.lap_labels]
            assert shown[:6] == ["우 1 (비계시)", f"{laps['right_1']:.3f}", "비계시",
                                 "우 2 (계시)", f"{laps['right_2']:.3f}", "계시"], shown
            assert f"{laps['left_2']:.3f}" in shown and t.cones.text() == f"콘 {js['cones']}"
            assert t.timed_sum.text() == f"계시 합 {js['timed_sum_s']:.3f} s"
            d = js["stop"]["nose_to_last_cone_m"]
            assert d == pytest.approx(1.0, abs=0.1)
            assert f"{d:.2f} m" in t.stop.text() and t.stop.text().endswith("통과"), t.stop.text()
            assert all("1f4d2e" in s.styleSheet() for s in t.strip)  # every phase done
            assert t.dnf.isHidden()
            best = t.best[1].text()
            w.grab_png(tmp / "timing.png")
            # put back at the start (a new run), then overrun the stop line by 0.5 m: DNF, no record, the best stays
            feed([Obs(t=js["stamp"] + 1.0 + k / 30.0, x=x0, y=y0, yaw=yaw0, vx=0.0) for k in range(10)])
            assert until(lambda: w.timing.state.get("phase") == "staging"
                         and w.timing.state.get("run_id") != js["run_id"], 5.0)
            feed(drive(route, route.stop_s + 0.5, game.states[-1]["stamp"] + 1.0))
            assert until(lambda: w.timing.state.get("phase") == "dnf", 10.0), w.timing.state
            js = game.states[-1]
            assert (js["reason"], js["reason_detail"], js["official_s"]) == ("stop_fail", "stop_past_last_cone", None)
            assert t.official[1].text() == "DNF" and t.dnf.isVisible() and "정지 실패" in t.dnf.text()
            assert "앞코가 마지막 출구 콘 통과" in t.dnf.text() and "stop_past_last_cone" in t.dnf.text(), t.dnf.text()
            assert "실패 (stop_fail/stop_past_last_cone)" in t.stop.text(), t.stop.text()
            assert t.rules.text() == "규칙: 정지 실패 = DNF" and "stop_fail" in t.rules.toolTip(), t.rules.text()
            assert t.best[1].text() == best
            feed([Obs(t=js["stamp"] + 1.0 + k / 30.0, x=x0, y=y0, yaw=yaw0, vx=0.0) for k in range(10)])
            assert until(lambda: w.timing.state.get("phase") == "staging", 5.0)
            feed(drive(route, route.stop_s, game.states[-1]["stamp"] + 1.0, until_s=40.0))
            assert w.timing.state.get("phase") in ("right_1", "right_2"), w.timing.state.get("phase")
            assert t.measure_off.isEnabled()
            t.measure_off.click()
            assert until(lambda: w.timing.state.get("phase") == "idle", 5.0), w.timing.state
            assert game.states[-1]["reason"] == "measure_off" and game.states[-1]["discarded_run_id"]
            assert "계측 해제" in t.title.text() and game.states[-1]["discarded_run_id"] in t.title.text()
            assert not t.measure_off.isEnabled()
            assert w.run.state == "running" and gamelock.holder(tmp / ".game.lock") is not None
            rp.stop.click()
            assert until(lambda: w.run.state == "ended" and w.timing.state.get("phase") == "idle", 10.0)
            assert gamelock.holder(tmp / ".game.lock") is None
            logged = (tmp / "events").glob("*.jsonl")
            assert sum(len(f.read_text(encoding="utf-8").splitlines()) for f in logged) == 2   # the judge's log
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
            w.close()
            assert not judge_proc.running()                        # what it started, it stops on close
        finally:
            w.close()
            game.close()
            if holder is not None:
                holder.terminate()
                holder.wait(10)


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
        from ac_msgs.srv import SimCommand
        self.cli_sim = n.create_client(SimCommand, "/ac/sim/command")
        self.SimCommand = SimCommand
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

    def teleport(self, x: float, y: float, yaw: float):
        """TELEPORT, standing (the platform refuses it while armed)."""
        assert self.cli_sim.wait_for_service(timeout_sec=10)
        r = self.SimCommand.Request()
        r.command, r.x, r.y, r.yaw = 1, float(x), float(y), float(yaw)
        fut = self.cli_sim.call_async(r)
        end = time.monotonic() + 5
        while not fut.done() and time.monotonic() < end:
            time.sleep(0.01)
        assert fut.done() and fut.result().accepted, fut.result() if fut.done() else "no answer"

    def close(self):
        self.stop.set()
        self.th.join(5)
        self.node.destroy_node()
        self.rclpy.shutdown(context=self.ctx)


@pytest.mark.slow
@pytest.mark.skipif(bool(_estop_missing()), reason=_estop_missing())
def test_emergency_stop_brakes_within_100ms_judge_dnf_as_emergency_and_disarms(app):
    import core
    import vehicle_spec as VS
    from skidpad import SkidpadCourse, SkidpadGeometry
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
        import launcher
        tracks = core.main_checkout() / "tracks"
        w = launcher.MainWindow(launcher.Config(domain=DOMAIN, lock_path=tmp / ".game.lock", log_root=tmp / "logs",
                                                probe_s=0.5, judge_args=["--tracks-dir", str(tracks), "--log-dir",
                                                                         str(tmp / "events"), "--vehicle",
                                                                         str(spec_path)]))
        try:
            w.show()
            logs = lambda: "".join(p.log_path.read_text(errors="replace")[-1500:] for p in procs)   # noqa: E731
            assert pump(app, lambda: "judge" in w.owned and w.timing.state.get("phase") == "idle", 60.0), logs()
            w.ros.publish_select({"event": "skidpad", "track": "FSK-2026-Skidpad", "driver": "stack"})
            course = SkidpadCourse(SkidpadGeometry.load("FSK-2026-Skidpad", tracks), VS.vehicle_info_file(str(spec_path)),
                               scoring="ksae")
            si.teleport(*course.start_pose(course.path({"line": 0.0})))
            assert pump(app, lambda: w.timing.state.get("phase") == "staging" and w.timing.state.get("at_start"),
                        15.0), {k: w.timing.state.get(k) for k in ("phase", "at_start", "reason", "event", "track")}
            assert pump(app, lambda: si.as_state == "READY", 60.0), (si.as_log, logs())
            assert "CHECK" in [s for _, s, _ in si.as_log]
            assert pump(app, lambda: w.timing.as_badge.text().startswith("AS READY"), 2.0)
            si.go_count = 1
            assert pump(app, lambda: si.as_state == "DRIVING", 5.0), si.as_log
            si.arm()
            assert pump(app, lambda: si.v > 4.0, 20.0), (si.v, si.ds_log[-1:], logs())
            assert pump(app, lambda: w.timing.as_badge.text() == "AS DRIVING", 2.0)
            assert w.timing.state.get("phase") in ("entry", "right_1"), w.timing.state
            t_click, wall_click = time.perf_counter(), time.time()
            w.runp.estop.click()
            assert pump(app, lambda: w.timing.state.get("phase") == "dnf", 3.0), \
                {k: w.timing.state.get(k) for k in ("phase", "reason", "run_id", "frames", "v_mps")}
            js = w.timing.state
            assert js["reason"] == "emergency" and js["estop"]["wall"] - wall_click <= 0.5, (js, wall_click)
            assert js["estop"]["cause"] in ("res", "as_emergency", "launcher_estop"), js["estop"]
            assert w.timing.dnf.isVisible() and "비상 정지" in w.timing.dnf.text(), w.timing.dnf.text()
            assert js["estop"]["source"] in w.timing.dnf.text() and w.timing.official[1].text() == "DNF"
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
            logged = [json.loads(x) for f in (tmp / "events").glob("*.jsonl")
                      for x in f.read_text(encoding="utf-8").splitlines()]
            assert [(x["phase"], x["reason"], x["estop"]["cause"]) for x in logged] == [
                ("dnf", "emergency", js["estop"]["cause"])], logged
        finally:
            w.close()
            si.close()
            for p in reversed(procs):
                p.stop()
