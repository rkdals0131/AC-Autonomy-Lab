"""Real-car bringup: the FS autonomy stack on the contract topics only (docs/16 section 2, contract.py).

    # the car (car_bridge running, ROS_DOMAIN_ID of the car): the AS node waits for the mission the car_bridge
    # selects (dashboard switch -> /ac/as/select_mission), then runs its course + driver (as_state.MISSIONS)
    pixi run realcar --vehicle <spec.json> --odom /ac/ground_truth/ego/odom
    # the mission preselected from here (the pit laptop), an estimated odom, the car's own cone detector
    pixi run realcar --vehicle <spec.json> --mission acceleration --odom <estimated odom> --cones /ac/sensing/cones
    # a contract-v1 car_bridge (no /ac/as/car): no AS node, the driver arms at standstill as before
    pixi run realcar --vehicle <spec.json> --no-as --event skidpad:skidpad_std:ksae
    # AC-free run on ROS_DOMAIN_ID 54 (set in-process, checked from inside a node; never 43): the platform is
    # dyn_platform.py, the contract's platform topics from DynEnv physics (the spec's model, or --plant), with the
    # relay's virtual cone detector on the track's cones (--mock-plant kinematic: mock_ac + ac_relay on an isolated
    # shared-memory namespace instead); the car is put at the start (as people
    # would) with one sim command from here, never from the stack; a sim car_bridge (SimCarBridge) plays the car's
    # AS signals and the operators: DSMS on, an early start-button press, the mission, the go in READY, and per
    # --scenario a RES press or a stopped course node while driving; the stack's ROS graph is checked against the
    # contract and the AS timeline against the rules
    pixi run realcar --mock FSK-2026-Skidpad --vehicle docs/profiles/fs_spec_example.json --mission skidpad \
        --scenario mission --report data/realcar/mock_run.json
    # the same on the running game (its relay, domain 43; holds the game lock): --game <the game's track>

Processes (each with its own hidden console, stopped with Ctrl+C, all in a kill-on-close job):
  as_state.py                        the AS node (contract v2): state machine, /ac/as/state (not with --no-as)
  perception_node.py --source lidar  (unless --cones names a platform detector topic, e.g. /ac/sensing/cones)
  perception_course.py               the map + course fit (CourseEstimate), --odom, --vehicle
  drive.py --platform realcar        MPC (+ the st estimator) on the course node's course; no teleport, no game lock;
                                     --as-gate: arms only in AS DRIVING, brakes + disarms when the AS leaves it
  localization.py node               --localization <package>: the state estimate the course node and driver run on
  judge.py (--mock only)             official time, cone hits and stop from the platform's GT
Remaps (what the car may name differently): --odom, --cones, --lidar, --camera. The course topics are the stack's.
--vehicle: a vehicle spec (laplab-vehicle-spec/1: built here into the DynEnv model the MPC distils, the estimator
model and the MPC's actuator rate limits) or a sensor fragment (then --model is needed). Drive-by-wire, RES, DSB and
the watchdog are the car_bridge's (DriveState.DISARM_RES / DISARM_FAULT stop the stack; it never re-arms on its own);
the AS state is the stack's (as_state.py, docs/16 section 2.3).
Data policy: the built files of a team spec go under data/ (git-ignored); --out defaults there.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
SUP = REPO / "apps" / "supervisor"
if str(SUP) not in sys.path:
    sys.path.insert(0, str(SUP))

STACK_NODES = {"drive": ("laplab", "/"), "course": ("perception_course", "/"), "perception": ("perception_cones", "/"),
               "as": ("as_supervisor", "/")}
LOC_NODE = "localization"
EST_ODOM = "/ac/estimation/odom"
MOCK_DOMAIN = os.environ.get("LAPLAB_MOCK_DOMAIN", "54")
GAME_DOMAIN = "43"
# AS timeline bounds (the sim car_bridge's presses -> the AS node's state, seen on the topics)
AS_RES_S = 0.3              # RES / stop button -> EMERGENCY
AS_BRAKE_S = 0.3            # EMERGENCY -> the first full-brake, zero-throttle command
AS_STOP_S = 6.0             # EMERGENCY -> standstill
AS_HOLD_S = 2.0             # FINISHED / EMERGENCY must hold this long after the drive is done (latched)
TRIGGER_MPS = 6.0           # --scenario res / heartbeat: the press comes once the car drives faster than this
# The MPC's defaults are the car's: the solve deadline is half the drive lease (contract.SOLVE_DEADLINE_MAX_S), a
# hung call that comes back is revived and one that does not gives way to the spare loaded before the arm; either
# drives again after mpc_rearm_s of healthy shadow solves (mpc/driver.py). Nothing loads inside the lease.
REALCAR_PARAMS: dict = {}
MPC_SHARE_MIN = 0.5     # the MPC, not its trim fallback, drove at least this share of the frames past the launch
COURSE_TOL_M = 0.4      # mock: static course fit vs the track layout (centres, radii)


def default_out(vehicle: str) -> Path:
    return REPO / "data" / "realcar" / Path(vehicle).stem


def prepare(vehicle: str, out: Path, model: str = "", params: str = "") -> dict:
    """Spec -> files the stack runs on: {"model", "params", "vehicle"} (paths)."""
    import vehicle_spec as VS
    d = json.loads(Path(vehicle).read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    files = {"vehicle": str(Path(vehicle).resolve())}
    mpc_cfg = None
    if "chassis" in d:
        built = VS.build_all(d, out)
        files["model"] = model or built["model"]
        mpc_cfg = json.loads(Path(built["mpc"]).read_text(encoding="utf-8"))
    elif model:
        files["model"] = model
    else:
        raise SystemExit("--vehicle is a sensor fragment: give --model <DynEnv model JSON> too")
    from spec_stack import mpc_params            # the same MPC candidate as the spec acceptance
    p = {**mpc_params(mpc_cfg), **REALCAR_PARAMS, **(json.loads(Path(params).read_text(encoding="utf-8")).get("params", {}) if params else {})}
    from contract import SOLVE_DEADLINE_MAX_S
    if float(p.get("mpc_deadline_s", SOLVE_DEADLINE_MAX_S)) > SOLVE_DEADLINE_MAX_S:
        raise SystemExit(f"mpc_deadline_s {p['mpc_deadline_s']} > {SOLVE_DEADLINE_MAX_S} s: a missed deadline would "
                         "cost the drive lease")
    files["params"] = str(out / "realcar_mpc_params.json")
    Path(files["params"]).write_text(json.dumps({"note": "realcar_bringup", "params": p}, indent=1), encoding="utf-8")
    return files


class Proc:
    """A child in its own hidden console (Ctrl+C reaches it alone), logged to a file, in the kill-on-close job."""

    def __init__(self, name: str, argv: list[str], env: dict, log_dir: Path, job=None, priority: int = 0):
        self.name, self.argv = name, argv
        self.log = open(log_dir / f"{name}.log", "ab")
        self.log.write(f"\n===== start: {' '.join(argv)}\n".encode())
        self.log.flush()
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0
        self.p = subprocess.Popen(argv, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL, stdout=self.log,
                                  stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_CONSOLE | priority, startupinfo=si)
        if job is not None:
            from supervisor import assign_to_job
            assign_to_job(job, self.p)

    def running(self) -> bool:
        return self.p.poll() is None

    def stop(self, timeout_s: float = 10.0) -> int | None:
        """Ctrl+C, wait; terminate only if it does not exit (never taskkill /F)."""
        from supervisor import CTRL_C_HELPER
        if self.running():
            subprocess.run([sys.executable, "-c", CTRL_C_HELPER, str(self.p.pid)], timeout=15,
                           creationflags=subprocess.DETACHED_PROCESS)
            try:
                self.p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.p.terminate()
                try:
                    self.p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        self.log.close()
        return self.p.poll()


def relay_config(path: Path, track: str) -> Path:
    cfg = {"tracks_dir": str((REPO / "tracks").resolve()), "presets_dir": str((REPO / "bridge" / "presets").resolve()),
           "enable_gpu_cameras": False, "publish_hz": 100.0}
    path.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    return path


def place_car(track: str, event: str, timeout_s: float = 30.0) -> dict:
    """Mock only: put the car at the event's start of the GT course (what people do on the real car), with the
    sim command; the stack never calls it."""
    import rclpy
    import bench
    from ac_msgs.srv import SimCommand
    from courses import make_course
    from driver import VehicleInfo, default_params
    ev = bench.parse_event(event)
    course = make_course(track, VehicleInfo(), event=ev["kind"], scoring=ev["scoring"] or "fs")
    x, y, yaw = course.start_pose(course.path(default_params()))
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("realcar_placer")
    try:
        cli = node.create_client(SimCommand, "/ac/sim/command")
        if not cli.wait_for_service(timeout_sec=timeout_s):
            raise TimeoutError("no /ac/sim/command (mock relay not up)")
        req = SimCommand.Request()
        req.command, req.x, req.y, req.yaw = SimCommand.Request.TELEPORT, float(x), float(y), float(yaw)
        fut = cli.call_async(req)
        end = time.monotonic() + 10.0
        while not fut.done() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
        res = fut.result() if fut.done() else None
        return {"accepted": bool(res and res.accepted), "x": x, "y": y, "yaw": yaw}
    finally:
        node.destroy_node()


def graph_check(seconds: float, names: list[str], platform: str = "realcar", remaps: dict | None = None) -> dict:
    """The stack nodes' topics / services (seen from a probe node) against the contract. remaps: {topic the stack
    uses: the contract's name} (--odom / --cones: what the car may name differently)."""
    import rclpy
    import contract
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("realcar_contract_probe")
    try:
        end = time.monotonic() + seconds        # until every stack node is discovered, at most `seconds`
        want_names = {STACK_NODES[k][0] for k in names}
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.1)
            if want_names <= {n for n, _ in node.get_node_names_and_namespaces()}:
                rclpy.spin_once(node, timeout_sec=0.5)   # their endpoints too
                break
        live = {n for n, _ in node.get_node_names_and_namespaces()}
        want = [STACK_NODES[k] for k in names if STACK_NODES[k][0] in live]
        g = contract.node_graph(node, want)
        for ent in g.values():
            for what in ("sub", "pub", "cli", "srv"):
                if what in ent:
                    ent[what] = [((remaps or {}).get(t, t), ty) for t, ty in ent[what]]
        return {"nodes": sorted(g), "missing": sorted(STACK_NODES[k][0] for k in names if STACK_NODES[k][0] not in live),
                "violations": contract.check_graph(g, platform), "graph": g,
                "contract_version": contract.CONTRACT_VERSION}
    finally:
        node.destroy_node()


def wait_nodes(names: list[str], timeout_s: float, alive=lambda: True) -> list[str]:
    """Wait until these ROS node names are in the graph (a starting node's imports take seconds under load); returns
    the ones still missing."""
    import rclpy
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("realcar_node_probe")
    try:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end and alive():
            rclpy.spin_once(node, timeout_sec=0.1)
            if set(names) <= {n for n, _ in node.get_node_names_and_namespaces()}:
                return []
        return sorted(set(names) - {n for n, _ in node.get_node_names_and_namespaces()})
    finally:
        node.destroy_node()


class Monitor:
    """What the stack puts on the contract topics, seen from outside, on its own executor thread (the probes of
    graph_check / place_car spin other nodes meanwhile): the course node's CourseEstimate (typed, latched), the
    driver's DriveCommand stream, and the AS timeline: AsState changes, DriveState armed changes, the commands and
    the speed with their receive times (time.monotonic, the same clock as the SimCarBridge's presses)."""

    def __init__(self, with_as: bool = True):
        import threading
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import CourseEstimate, DriveCommand, DriveState, VehicleState
        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("realcar_monitor")
        self.courses: list = []
        self.cmd = {"n": 0, "steer_min": 0.0, "steer_max": 0.0, "pedal_min": 0.0, "pedal_max": 0.0, "gap_max_s": 0.0}
        self._last = None
        self.as_events: list = []      # [(t, state, reason, blocking)] on every change
        self.as_now = None             # the newest AsState
        self.armed: list = []          # [(t, armed, disarm_reason)] on every change
        self.cmds: list = []           # [(t, throttle, brake)]
        self.speed: list = []          # [(t, speed)] (~ 10 Hz)
        self.hb_last: dict = {}        # heartbeat name -> the receive time of its newest status on /diagnostics
        latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self.node.create_subscription(CourseEstimate, "/ac/perception/course", self.courses.append, latched)
        self.node.create_subscription(DriveCommand, "/ac/drive/command", self._on_cmd,
                                      QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT))
        self.node.create_subscription(DriveState, "/ac/drive/state", self._on_ds, rel)
        self.node.create_subscription(VehicleState, "/ac/vehicle/state", self._on_vs, rel)
        if with_as:
            from ac_msgs.msg import AsState
            from diagnostic_msgs.msg import DiagnosticArray
            self.node.create_subscription(DiagnosticArray, "/diagnostics", self._on_diag,
                                          QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
            self.node.create_subscription(AsState, "/ac/as/state", self._on_as,
                                          QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                                     durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self.v = None
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self.node)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self) -> None:
        try:
            self.ex.spin()
        except Exception:  # noqa: BLE001  (shutdown)
            pass

    def _on_cmd(self, m) -> None:
        c, now = self.cmd, time.monotonic()
        if self._last is not None:
            c["gap_max_s"] = max(c["gap_max_s"], now - self._last)
        self._last = now
        c["n"] += 1
        c["steer_min"], c["steer_max"] = min(c["steer_min"], m.steering), max(c["steer_max"], m.steering)
        c["pedal_min"] = min(c["pedal_min"], m.throttle, m.brake)
        c["pedal_max"] = max(c["pedal_max"], m.throttle, m.brake)
        self.cmds.append((now, float(m.throttle), float(m.brake)))

    def _on_ds(self, m) -> None:
        if not self.armed or self.armed[-1][1] != bool(m.armed):
            self.armed.append((time.monotonic(), bool(m.armed), int(m.disarm_reason)))

    def _on_vs(self, m) -> None:
        self.v = float(m.speed_mps)
        now = time.monotonic()
        if not self.speed or now - self.speed[-1][0] >= 0.1:
            self.speed.append((now, self.v))

    def _on_diag(self, arr) -> None:
        now = time.monotonic()
        for st in arr.status:
            self.hb_last[st.name] = now

    def _on_as(self, m) -> None:
        from as_state import STATE_NAMES
        self.as_now = m
        name = STATE_NAMES.get(int(m.state), str(m.state))
        if not self.as_events or self.as_events[-1][1] != name:
            self.as_events.append((time.monotonic(), name, m.reason, list(m.blocking)))

    def state(self) -> str:
        return self.as_events[-1][1] if self.as_events else ""

    def spin(self, seconds: float) -> None:
        time.sleep(seconds)

    def course_check(self, kind: str, track: str) -> dict:
        """The typed courses received: version, kind, and (when the layout is known: the mock's track) the static
        fit's geometry against it."""
        import perception_course as PCo
        import contract
        out = {"received": len(self.courses)}
        if not self.courses:
            return out
        p = [PCo.msg_to_payload(m) for m in self.courses]
        out["versions"] = sorted({int(m.contract_version) for m in self.courses})
        out["kinds"] = sorted({x.get("kind", "failed") for x in p})
        out["phases"] = sorted({x["phase"] for x in p})
        out["ok"] = out["versions"] == [contract.CONTRACT_VERSION] and out["kinds"] == [kind]
        static = [x for x in p if x["phase"] == "static"]
        if track and kind == "skidpad" and static:
            from skidpad import SkidpadGeometry
            gt = SkidpadGeometry.load(track, REPO / "tracks")
            g = static[-1]["geo"]
            import numpy as np
            e = {"c_right_m": float(np.linalg.norm(np.array(g["c_right"]) - gt.c_right)),
                 "c_left_m": float(np.linalg.norm(np.array(g["c_left"]) - gt.c_left)),
                 "r_inner_m": abs(g["r_inner"] - gt.r_inner), "r_outer_m": abs(g["r_outer"] - gt.r_outer)}
            out["static_error"] = {k: round(v, 3) for k, v in e.items()}
            out["ok"] = out["ok"] and max(e.values()) < COURSE_TOL_M
        elif track:
            out["ok"] = False if not static else out["ok"]
        return out

    def close(self) -> None:
        self.ex.shutdown(timeout_sec=2.0)
        self.node.destroy_node()


class SimCarBridge:
    """The car's side of the AS (what car_bridge does on the car) for the mock / game runs, on the Monitor's node:
    AsCarSignals at 50 Hz (DSMS, DSB armed = DSMS on, the brakes hold, standstill = speed < 0.1 m/s, the RES / stop
    button, the start-button count) and the operators' actions, each with its time: dsms(), go(), res()."""

    def __init__(self, mon: Monitor):
        from ac_msgs.msg import AsCarSignals
        self.mon, self.Msg = mon, AsCarSignals
        self.dsms_on, self.stop, self.go_count = False, False, 0
        self.actions: list = []        # [(t, what)]
        self.pub = mon.node.create_publisher(AsCarSignals, "/ac/as/car", 10)
        mon.node.create_timer(0.02, self._tick)

    def _tick(self) -> None:
        m = self.Msg()
        m.header.stamp = self.mon.node.get_clock().now().to_msg()
        m.dsms_on, m.dsb_armed, m.dsb_triggered = self.dsms_on, self.dsms_on, False
        m.brake_pressure_ok, m.brake_pressure_bar = self.dsms_on, float("nan")
        m.emergency_stop, m.go_count = self.stop, self.go_count
        m.standstill = self.mon.v is not None and abs(self.mon.v) < 0.1
        self.pub.publish(m)

    def _act(self, what: str) -> float:
        now = time.monotonic()
        self.actions.append((now, what))
        return now

    def dsms(self, on: bool) -> float:
        self.dsms_on = on
        return self._act(f"dsms_{'on' if on else 'off'}")

    def go(self) -> float:
        self.go_count += 1
        return self._act("go")

    def res(self, pressed: bool) -> float:
        self.stop = pressed
        return self._act(f"res_{'pressed' if pressed else 'released'}")


def select_mission(mon: Monitor, mission: str, timeout_s: float = 10.0) -> dict:
    """The pit laptop / the dashboard switch: SelectMission on the AS node (from the Monitor's node)."""
    import as_state
    from ac_msgs.srv import SelectMission
    cli = mon.node.create_client(SelectMission, "/ac/as/select_mission")
    if not cli.wait_for_service(timeout_sec=timeout_s):
        raise TimeoutError("no /ac/as/select_mission (AS node not up)")
    req = SelectMission.Request()
    req.mission = as_state.MISSION_IDS[mission]
    fut = cli.call_async(req)
    end = time.monotonic() + timeout_s
    while not fut.done() and time.monotonic() < end:
        time.sleep(0.02)
    r = fut.result() if fut.done() else None
    return {"accepted": bool(r and r.accepted), "message": r.message if r else "timeout", "event": r.event if r else ""}


def select_mission_wait(mon: Monitor, timeout_s: float) -> int:
    """The car: wait until the car_bridge (or anyone) has selected a mission on the AS node."""
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        m = mon.as_now
        if m is not None and int(m.mission) != 0 and m.event:
            return int(m.mission)
        time.sleep(0.1)
    raise TimeoutError("no mission selected on /ac/as/select_mission")


def as_verdict(mon: Monitor, car: SimCarBridge | None, scenario: str, marks: dict) -> dict:
    """The AS timeline against the rules and the scenario (times: receive times on the Monitor, presses on the
    SimCarBridge, one clock). marks: {"select": t, "early_go": t, "go": t, "trigger": t, "drive_done": t, "end": t}."""
    ev = mon.as_events
    seq = [s for _, s, _, _ in ev]
    first = {}
    for t, s, r, b in ev:
        first.setdefault(s, (t, r, b))
    out = {"sequence": seq, "reasons": [r for _, _, r, _ in ev], "actions": car.actions if car else [],
           "checks": {}}
    c = out["checks"]
    t_drv = first.get("DRIVING", (None,))[0]

    def rel(t):
        return None if t is None or t_drv is None else round(t - t_drv, 3)
    # before the go: never armed, never any throttle; the early press (no mission, CHECK) did nothing
    armed_before = [a for a in mon.armed if a[1] and (t_drv is None or a[0] < t_drv)]
    thr_before = [x for x in mon.cmds if x[1] > 0.0 and (t_drv is None or x[0] < t_drv)]
    c["no_drive_before_go"] = not armed_before and not thr_before
    eg = marks.get("early_go")
    st_eg = [s for t, s, _, _ in ev if eg is not None and t <= eg]
    # the early press came in CHECK before the mission was selected, and DRIVING only after the press in READY
    c["early_go_ignored"] = eg is not None and st_eg[-1:] == ["CHECK"] and eg < marks.get("select", -1.0) and \
        t_drv is not None and t_drv >= marks.get("go", 1e18)
    t_chk, t_rdy = first.get("CHECK", (None,))[0], first.get("READY", (None,))[0]
    out["check_s"] = None if t_chk is None or t_rdy is None else round(t_rdy - t_chk, 3)
    c["ready_after_check_5s"] = t_rdy is not None and t_rdy - max(t_chk, marks.get("select", t_chk)) >= 5.0 - 0.1
    go = marks.get("go")
    out["go_to_driving_s"] = None if go is None or t_drv is None else round(t_drv - go, 3)
    c["driving_after_go"] = go is not None and t_drv is not None and 0.0 <= t_drv - go <= AS_RES_S
    arm_t = [a[0] for a in mon.armed if a[1] and t_drv is not None and a[0] >= t_drv]
    out["armed_after_driving_s"] = rel(arm_t[0]) if arm_t else None
    end = marks.get("end", time.monotonic())
    last_t, last_s = (ev[-1][0], ev[-1][1]) if ev else (None, "")
    if scenario == "mission":
        c["order"] = seq[:5] == ["OFF", "CHECK", "READY", "DRIVING", "FINISHED"] or \
            seq[:4] == ["CHECK", "READY", "DRIVING", "FINISHED"]
        t_fin = first.get("FINISHED", (None,))[0]
        out["finished_s"] = rel(t_fin)
        v_fin = [v for t, v in mon.speed if t_fin is not None and t >= t_fin]
        c["finished_standstill"] = bool(v_fin) and max(v_fin) < 0.2
        c["finished_latched"] = last_s == "FINISHED" and t_fin is not None and end - t_fin >= AS_HOLD_S
    else:
        t_em = first.get("EMERGENCY", (None, "", []))
        trig = marks.get("trigger")
        out["trigger_s"] = rel(trig)
        out["emergency_s"] = rel(t_em[0])
        out["emergency_reason"] = t_em[1]
        out["trigger_to_emergency_s"] = None if trig is None or t_em[0] is None else round(t_em[0] - trig, 3)
        c["order"] = "DRIVING" in seq and seq[seq.index("DRIVING") + 1:seq.index("DRIVING") + 2] == ["EMERGENCY"]
        want = "emergency_stop" if scenario == "res" else "heartbeat:perception_course"
        if scenario == "res":
            c["emergency_in_time"] = trig is not None and t_em[0] is not None and 0.0 <= t_em[0] - trig <= AS_RES_S
        else:   # from the course node's last heartbeat (0.2 s period: the last may come just before the Ctrl+C)
            hb = mon.hb_last.get("perception_course")
            out["last_heartbeat_s"] = rel(hb)
            out["heartbeat_to_emergency_s"] = None if hb is None or t_em[0] is None else round(t_em[0] - hb, 3)
            c["emergency_in_time"] = trig is not None and hb is not None and t_em[0] is not None and hb >= trig - 0.25 and \
                0.0 <= t_em[0] - hb <= __import__("as_state").HEARTBEAT_TIMEOUT_S + 0.5
        c["emergency_reason"] = t_em[1] == want
        v_trig = [v for t, v in mon.speed if trig is not None and t <= trig]
        out["speed_at_trigger"] = round(v_trig[-1], 2) if v_trig else None
        c["was_moving"] = bool(v_trig) and v_trig[-1] > 1.0
        if t_em[0] is not None:
            after = [x for x in mon.cmds if x[0] > t_em[0]]
            full = [x for x in after if x[1] == 0.0 and x[2] >= 0.99]
            out["first_brake_s"] = round(full[0][0] - t_em[0], 3) if full else None
            late = [x for x in after if x[0] > t_em[0] + AS_BRAKE_S]
            c["brake_in_time"] = bool(full) and full[0][0] - t_em[0] <= AS_BRAKE_S
            c["only_brake_after"] = bool(late) and all(x[1] == 0.0 and x[2] >= 0.99 for x in late)
            stop = [t for t, v in mon.speed if t > t_em[0] and v < 0.2]
            out["stop_s"] = round(stop[0] - t_em[0], 2) if stop else None
            c["stopped"] = bool(stop) and stop[0] - t_em[0] <= AS_STOP_S
            v_after = [v for t, v in mon.speed if stop and t > stop[0] + 1.0]
            c["stays_stopped"] = bool(v_after) and max(v_after) < 0.2
        else:
            c["brake_in_time"] = c["only_brake_after"] = c["stopped"] = c["stays_stopped"] = False
        c["emergency_latched"] = last_s == "EMERGENCY" and t_em[0] is not None and end - t_em[0] >= AS_HOLD_S
    c["disarmed_at_end"] = bool(mon.armed) and not mon.armed[-1][1]
    out["pass"] = all(c.values())
    return out


def joined_domain() -> int:
    """The ROS domain a node of this process really joins (children get the same environment)."""
    import rclpy
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("realcar_domain_check")
    try:
        return int(node.context.get_domain_id())
    finally:
        node.destroy_node()


def wait_platform(odom: str, timeout_s: float = 30.0) -> dict:
    """Until the platform delivers the pose and the vehicle state (contract topics), from a probe node."""
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from ac_msgs.msg import VehicleState
    from nav_msgs.msg import Odometry
    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("realcar_platform_probe")
    got = {"odom": 0, "vehicle_state": 0}
    q = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT)
    node.create_subscription(Odometry, odom, lambda m: got.__setitem__("odom", got["odom"] + 1), q)
    node.create_subscription(VehicleState, "/ac/vehicle/state",
                             lambda m: got.__setitem__("vehicle_state", got["vehicle_state"] + 1), q)
    try:
        end = time.monotonic() + timeout_s
        while time.monotonic() < end and not (got["odom"] > 10 and got["vehicle_state"] > 10):
            rclpy.spin_once(node, timeout_sec=0.05)
        return {**got, "ok": got["odom"] > 10 and got["vehicle_state"] > 10}
    finally:
        node.destroy_node()


def bench_kind(event: str) -> str:
    import bench
    return bench.parse_event(event)["kind"]


def _gt_stop_course(summary: dict):
    """The mock's / game's skidpad layout as a course (its stop area), when that area is marked by exit-lane cones;
    None on the car, without the layout, or with a fallback area (the layout prior then decides alone)."""
    track = summary.get("mock") or summary.get("game")
    if not track or not (REPO / "tracks" / f"{track}.json").exists():
        return None
    from driver import VehicleInfo
    from skidpad import SkidpadCourse, SkidpadGeometry
    try:
        geo = SkidpadGeometry.load(track, REPO / "tracks")
    except (ValueError, KeyError):
        return None
    veh = VehicleInfo()
    try:
        from vehicle_spec import platform_config, vehicle_from_config
        veh = vehicle_from_config(platform_config(summary["files"]["vehicle"]).get("vehicle", {}))
    except Exception:  # noqa: BLE001 - the default footprint
        pass
    course = SkidpadCourse(geo, veh, scoring="ksae")
    return course if course.stop_area[2] == "cones" else None


def judge_result(d: Path) -> dict | None:
    """The mock judge's logged run (judge.py --log-dir): official time, laps, cones, stop, and timed_s (the timed
    laps + cone penalty, also for a run its stop check failed); None without one."""
    runs = []
    for f in sorted(d.glob("*.jsonl")) if d.exists() else []:
        runs += [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    if not runs:
        return None
    r = runs[-1]
    out = {k: r.get(k) for k in ("event", "phase", "reason", "official_s", "laps", "cones", "penalty_s", "stop")}
    timed = [x["t_s"] for x in r.get("laps") or [] if x.get("timed")]
    need = 2 if r.get("event") == "skidpad" else 1
    out["timed_s"] = round(sum(timed) + float(r.get("penalty_s") or 0.0), 4) if len(timed) == need else None
    return out


def verdict(summary: dict, record: str, n_episodes: int) -> dict:
    """Did the stack really drive? Every process stayed up until the drive was done and it exited 0; from the
    drive's frame log (bridge/recordings/frames/<record>) every episode finished (status ok, no cones), its feed
    received the course node's course, and the car moved through the course (closed loop); seen on the topics
    (Monitor): the typed CourseEstimate has the contract version and the event's kind and, when the layout is
    known, matches it within COURSE_TOL_M, and /ac/drive/command stayed inside its ranges; the MPC (not its trim
    fallback) drove at least MPC_SHARE_MIN of the frames past the launch. The stack used
    contract topics only: an extra check on a working run, never a pass on its own."""
    import numpy as np
    from frames import FRAMES_DIR
    v = {"checks": {}}
    c = v["checks"]
    c["processes_up"] = not summary.get("early_exit")
    c["drive_exit_0"] = summary.get("drive_exit") == 0
    c["contract_only"] = bool(summary.get("graph")) and not summary["graph"]["violations"] \
        and not summary["graph"]["missing"]
    d = FRAMES_DIR / record
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
    res = meta.get("results") or []
    v["episodes"] = []
    for r in res:
        ep = {k: r.get(k) for k in ("episode", "status", "reason", "cost", "cones")}
        perc = r.get("perception") or {}
        ep["courses_received"] = (perc.get("feed") or {}).get("received")
        ep["refits"] = perc.get("refits")
        ep["cmd_gaps"] = r.get("cmd_gaps")
        drv = r.get("driver") or {}
        ep["mpc"] = {k: drv.get(k) for k in ("hangs", "revivals", "rearms", "rearmed", "late_returns_s", "why",
                                             "prepared", "grip_loaded", "mu_hat", "mu_sd", "grip_end", "t_sure")
                     if k in drv}
        f = d / f"ep{int(r.get('episode', 0)):04d}.npz"
        if f.exists():
            z = np.load(f)
            cmd, true, ph = z["cmd"], z["true"], z["phase"]
            ep["frames"] = int(len(cmd))
            xy = true[ph == 0, :2]
            ep["distance_m"] = round(float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()), 1) if len(xy) > 1 else 0.0
            ep["v_max"] = round(float(true[:, 3].max()), 2)
            if "log__status" in z:        # the share of the frames past the launch the MPC drove (not its trim fallback)
                st, fb = z["log__status"], z["log__fallback"]
                past = (ph == 0) & np.isfinite(st) & ~((st == -1) & (fb == 0))
                ep["mpc_share"] = round(float(((fb == 0) & past).sum() / max(int(past.sum()), 1)), 3)
        v["episodes"].append(ep)
    c["episodes_done"] = len(res) == n_episodes
    c["finished_clean"] = bool(res) and all(e["status"] == "ok" and not e["cones"] for e in v["episodes"])
    c["course_from_node"] = bool(res) and all((e["courses_received"] or 0) >= 1 for e in v["episodes"])
    c["course_typed"] = bool((summary.get("course") or {}).get("ok"))
    cm = summary.get("commands") or {}
    c["commands_in_range"] = cm.get("n", 0) > 0 and -1.0 <= cm["steer_min"] and cm["steer_max"] <= 1.0 \
        and 0.0 <= cm["pedal_min"] and cm["pedal_max"] <= 1.0
    if summary.get("event") and bench_kind(summary["event"]) == "skidpad":
        # art. 40 (4) and the user's rule: at standstill the nose is behind the exit straight's last cone pair, the
        # rear past the finish line, the car inside the lane (against the course the driver ended with, from the
        # course node's cones); with the layout known (mock / game) and its exit lane marked by cones, the
        # standstill pose of the GT frames against it too
        gt = _gt_stop_course(summary)
        for e, r in zip(v["episodes"], res):
            e.update({k: r.get(k) for k in ("record_s", "record_rule", "lap_times", "timed_sum", "stopped",
                                            "stop_area")})
            f = d / f"ep{int(r.get('episode', 0)):04d}.npz"
            if gt is not None and f.exists():
                x, y, yaw = np.load(f)["true"][-1, :3]
                e["stop_area_gt"] = gt.stop_check(float(x), float(y), float(yaw))
        c["stopped_in_area"] = bool(res) and all(
            bool(e.get("stopped")) and bool((e.get("stop_area") or {}).get("in"))
            and (e.get("stop_area_gt") or {"in": True})["in"] for e in v["episodes"])
    c["mpc_drove"] = bool(res) and all(e.get("mpc_share", 0.0) >= MPC_SHARE_MIN for e in v["episodes"])
    if summary.get("mock"):
        j = summary.get("judge") or {}
        v["judge"] = j or None
        stop_guess = (j.get("stop") or {}).get("area_source") != "cones"
        c["judge_clean"] = (j.get("timed_s") is not None and not j.get("cones")
                            and (j.get("official_s") is not None or stop_guess))
    c["closed_loop"] = bool(res) and all(e.get("distance_m", 0) > 20.0 and e.get("v_max", 0) > 3.0
                                         for e in v["episodes"])
    v["pass"] = all(c.values())
    return v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicle", required=True, help="vehicle spec or sensor fragment JSON")
    ap.add_argument("--mission", default="", choices=["", "acceleration", "accel", "skidpad"],
                    help="select this mission on the AS node (the pit laptop); default: wait for the car_bridge's")
    ap.add_argument("--event", default="", help="course + driver config instead of the mission's "
                                                "(skidpad:skidpad_std:ksae, accel:accel_std); required with --no-as")
    ap.add_argument("--no-as", action="store_true", help="contract v1: no AS node, the driver arms at standstill")
    ap.add_argument("--odom", default="/ac/ground_truth/ego/odom", help="pose input (INS or an estimated odom)")
    ap.add_argument("--localization", default="", choices=["", "cones", "gnss", "dr"],
                    help="start the localization node with this sensor package (localization.py node; its sensors "
                         "emulated from --odom with realcar.NOISE) and run the course node and driver on its "
                         f"{EST_ODOM}")
    ap.add_argument("--loc-seed", type=int, default=-1, help="--localization: sensor noise seed (default --seed)")
    ap.add_argument("--wheel-cal", default="", help="localization.py calibrate's JSON (the car's effective rolling "
                                                    "radius): for the localization node and the driver's slip ratios")
    ap.add_argument("--cones", default="", help="a platform cone detector topic (e.g. /ac/sensing/cones); default: "
                                                "run perception_node --source lidar -> /ac/perception/cones")
    ap.add_argument("--lidar", default="L_NOSE")
    ap.add_argument("--camera", default="C_FRONT")
    ap.add_argument("--model", default="", help="DynEnv model JSON (default: built from the spec)")
    ap.add_argument("--params", default="", help="extra driver params JSON (merged over the defaults)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--shadow", action="append", default=[], help="shadow candidate for drive.py (bench.py spec; "
                    "repeat), e.g. a policy that computes beside the MPC without driving")
    ap.add_argument("--record", default="", help="frame log name (default realcar_<time>)")
    ap.add_argument("--out", default="", help="built files and logs (default data/realcar/<vehicle>)")
    ap.add_argument("--domain", default="", help="ROS_DOMAIN_ID for the stack (default: the environment's)")
    ap.add_argument("--mock", default="", help="AC-free run with this track (platform: --mock-plant)")
    ap.add_argument("--mock-plant", default="dyn", choices=["dyn", "kinematic"],
                    help="--mock: dyn_platform.py on DynEnv (default) or mock_ac + ac_relay (kinematic)")
    ap.add_argument("--plant", default="", help="--mock dyn: the plant's DynEnv model (default: the stack's model)")
    ap.add_argument("--seed", type=int, default=0, help="--mock dyn: the platform's cone detector noise seed")
    ap.add_argument("--game", default="", help="run on the running game's relay (domain 43) with this track (the "
                                               "game's); holds the game lock")
    ap.add_argument("--scenario", default="mission", choices=["mission", "res", "heartbeat"],
                    help="mock / game: the sim car_bridge's script: the full mission, a RES press while driving, or "
                         "the course node stopped while driving")
    ap.add_argument("--report", default="", help="write the run summary (verdict, graph check) as JSON")
    ap.add_argument("--timeout-s", type=float, default=300.0, help="stop everything after this long")
    ap.add_argument("--lock-wait-s", type=float, default=900.0, help="--game: wait this long for the game lock")
    a = ap.parse_args(argv)
    sim = a.mock or a.game
    with_as = not a.no_as
    if a.mock and a.game:
        raise SystemExit("--mock or --game, not both")
    if not with_as and not a.event:
        raise SystemExit("--no-as needs --event")
    if sim and with_as and not a.mission:
        raise SystemExit("--mock / --game with the AS: give --mission (the sim car_bridge selects it)")
    if a.scenario != "mission" and not (sim and with_as):
        raise SystemExit("--scenario res / heartbeat: only on --mock / --game with the AS")
    import as_state
    if sys.platform == "win32":
        # A process started with Ctrl+C ignored (a background shell, some task runners) passes that on to its
        # children: Proc.stop's Ctrl+C would then never reach them and they would be terminated after the wait
        # (no clean DDS shutdown). Handle Ctrl+C again here, so the children are created with it.
        import ctypes
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    out = Path(a.out) if a.out else default_out(a.vehicle)
    log_dir = out / "logs" / time.strftime("%Y%m%d_%H%M%S")
    log_dir.mkdir(parents=True, exist_ok=True)
    record = a.record or f"realcar_{time.strftime('%Y%m%d_%H%M%S')}"
    files = prepare(a.vehicle, out, a.model, a.params)
    env = dict(os.environ)
    env["LAPLAB_CAR"] = Path(a.vehicle).stem               # the grip store's car key
    if a.mock:
        # the mock's own shared memory and ROS domain, as the ROS e2e tests: never the game's
        env["ROS_DOMAIN_ID"] = a.domain or MOCK_DOMAIN
        env["AC_AUTONOMY_SHM_NAMESPACE"] = f"realcar_mock_{env['ROS_DOMAIN_ID']}"
        if env["ROS_DOMAIN_ID"] == GAME_DOMAIN:
            raise SystemExit("--mock on the game's ROS domain 43: refusing")
    elif a.game:
        env["ROS_DOMAIN_ID"] = GAME_DOMAIN
        env.pop("AC_AUTONOMY_SHM_NAMESPACE", None)
    elif a.domain:
        env["ROS_DOMAIN_ID"] = a.domain
    os.environ.update({k: env[k] for k in ("ROS_DOMAIN_ID", "AC_AUTONOMY_SHM_NAMESPACE") if k in env})
    if a.game:
        os.environ.pop("AC_AUTONOMY_SHM_NAMESPACE", None)
    py = sys.executable
    state_odom = EST_ODOM if a.localization else a.odom
    summary_loc = {"package": a.localization or None, "state_odom": state_odom}
    cones = a.cones or "/ac/perception/cones"
    if sim and not a.cones:
        cones = "/ac/sensing/cones"          # the relay's virtual detector (mock_ac renders no images)
    from supervisor import make_kill_on_close_job
    job = make_kill_on_close_job()
    procs: dict[str, Proc] = {}
    expected_exit: set = set()               # processes this run stops on purpose (--scenario heartbeat: course)
    marks: dict = {}
    summary = {"vehicle": a.vehicle, "mission": a.mission or None, "event": a.event or None, "odom": a.odom,
               "cones": cones, "mock": a.mock or None, "game": a.game or None, "scenario": a.scenario,
               "with_as": with_as, "ros_domain_id": env.get("ROS_DOMAIN_ID"), "files": files, "logs": str(log_dir),
               "record": record, "localization": summary_loc}
    mon = car = lock = None

    def early_exit() -> str:
        return ", ".join(f"{k} exited {p.p.poll()}" for k, p in procs.items()
                         if k not in ("drive", "judge") and k not in expected_exit and not p.running())

    try:
        summary["node_domain_id"] = joined_domain()
        if a.mock and summary["node_domain_id"] == 43:      # before any node of ours or the mock's talks
            raise SystemExit("--mock: this process joined ROS domain 43 (the game's): refusing")
        if a.game:
            from gamelock import GameLock, GameLockHeld
            lock = GameLock(f"realcar_bringup AS {a.scenario}")
            end = time.monotonic() + a.lock_wait_s
            while True:
                try:
                    lock.acquire()
                    break
                except GameLockHeld as e:
                    if time.monotonic() > end:
                        lock = None
                        raise RuntimeError(f"game lock held: {e}") from None
                    time.sleep(10.0)
            summary["game_lock_at"] = time.strftime("%H:%M:%S")
        if a.mock and a.mock_plant == "dyn":
            # the car's platform (its own computer): above the batch work, as the drive
            summary["plant"] = a.plant or files["model"]
            procs["platform"] = Proc("platform", [py, str(HERE / "dyn_platform.py"), "--track", a.mock, "--model",
                                                  summary["plant"], "--vehicle", files["vehicle"], "--stats",
                                                  str(log_dir / "platform_stats.json"), "--seed", str(a.seed)],
                                     env, log_dir, job, priority=subprocess.ABOVE_NORMAL_PRIORITY_CLASS)
        elif a.mock:
            exe = REPO / "ros2" / "install" / "lib" / "ac_relay"
            # the mock + relay stand for the car's platform (its own computer): above the batch work, as the drive
            hi = subprocess.ABOVE_NORMAL_PRIORITY_CLASS
            procs["mock"] = Proc("mock_ac", [str(exe / "mock_ac.exe"), "--track", a.mock, "--tracks-dir",
                                             str(REPO / "tracks"), "--hz", "60", "--precise-rate"], env, log_dir, job,
                                 priority=hi)
            procs["relay"] = Proc("ac_relay", [str(exe / "ac_relay.exe"), "--config",
                                               str(relay_config(log_dir / "relay_config.json", a.mock))],
                                  env, log_dir, job, priority=hi)
        summary["platform"] = wait_platform(a.odom)
        if not summary["platform"]["ok"]:
            raise RuntimeError(f"the platform delivers no {a.odom} / /ac/vehicle/state")
        mon = Monitor(with_as)
        event = a.event
        if with_as:
            # the AS node first: the mission decides the course + driver config
            procs["as"] = Proc("as", [py, str(HERE / "as_state.py"), "--critical", "laplab,perception_course"],
                               env, log_dir, job, priority=subprocess.ABOVE_NORMAL_PRIORITY_CLASS)
            end = time.monotonic() + 30.0
            while not mon.state() and time.monotonic() < end and not early_exit():
                mon.spin(0.1)
            if not mon.state():
                raise RuntimeError(f"no /ac/as/state from the AS node ({early_exit() or 'up'})")
            if sim:
                car = SimCarBridge(mon)
                marks["dsms"] = car.dsms(True)
                mon.spin(1.0)
                end = time.monotonic() + 5.0    # the press is meant for CHECK: under load the DSMS edge can take > 1 s
                while mon.state() != "CHECK" and time.monotonic() < end and not early_exit():
                    mon.spin(0.1)
                marks["early_go"] = car.go()            # the start button before the mission and RTAD: no effect
                mon.spin(1.0)
            if a.mission:
                r = select_mission(mon, a.mission)
                marks["select"] = time.monotonic()
                if car is not None:
                    car.actions.append((marks["select"], f"select_{a.mission}"))
                summary["select"] = r
                if not r["accepted"]:
                    raise RuntimeError(f"mission {a.mission} rejected: {r['message']}")
            m_id = select_mission_wait(mon, 3600.0)
            event = a.event or as_state.MISSIONS[m_id][1]
            summary["mission_id"], summary["event"] = m_id, event
        if sim:
            summary["placed"] = place_car(a.mock or a.game, event)
        if a.mock:
            jev = "skidpad" if bench_kind(event) == "skidpad" else "acceleration"
            procs["judge"] = Proc("judge", [py, str(HERE / "judge.py"), "--event", jev, "--track", a.mock,
                                            "--vehicle", files["vehicle"], "--driver", "stack", "--runs", "1",
                                            "--log-dir", str(log_dir / "judge")], env, log_dir, job)
        if a.localization:
            la = [py, str(HERE / "localization.py"), "node", "--package", a.localization, "--est-model",
                  files["model"], "--odom", a.odom, "--cones", cones, "--out", EST_ODOM,
                  "--seed", str(a.loc_seed if a.loc_seed >= 0 else a.seed),
                  "--summary", str(log_dir / "localization.json"), "--dump", str(log_dir / "localization.npz")]
            la += ["--wheel-cal", a.wheel_cal] if a.wheel_cal else []
            procs["localization"] = Proc("localization", la, env, log_dir, job,
                                         priority=subprocess.ABOVE_NORMAL_PRIORITY_CLASS)
        if not a.cones and not sim:
            procs["perception"] = Proc("perception", [py, str(HERE / "perception_node.py"), "--source", "lidar",
                                                      "--lidar", a.lidar, "--camera", a.camera, "--topic", cones,
                                                      "--below-normal"], env, log_dir, job)
        course_log = log_dir / "course.jsonl"
        procs["course"] = Proc("course", [py, str(HERE / "perception_course.py"), "--event", event, "--cones", cones,
                                          "--odom", state_odom, "--vehicle", files["vehicle"], "--below-normal",
                                          "--log", str(course_log)], env, log_dir, job)
        up = [STACK_NODES["course"][0]] + ([LOC_NODE] if a.localization else [])
        summary["late_nodes"] = wait_nodes(up, 60.0, alive=lambda: not early_exit()) or None
        from spec_stack import SKID_TRANSITIONS
        cand = (f"name=mpc,driver=mpc.driver:make,est=st,model={files['model']},params={files['params']}"
                + (f",transitions={SKID_TRANSITIONS}" if bench_kind(event) == "skidpad" else ""))
        dargs = [py, str(HERE / "drive.py"), "--env", "ros", "--platform", "realcar", "--odom", state_odom, "--vehicle",
                 files["vehicle"], "--event", event, "--cand", cand, "--est-model", files["model"],
                 "--perception", f"ros:{cones},protocol=online,remote=1", "--episodes", str(a.episodes),
                 "--record", record, "--overwrite"] + (["--as-gate"] if with_as else [])
        for sh in a.shadow:
            dargs += ["--shadow", sh]
        dargs += ["--wheel-cal", a.wheel_cal] if a.wheel_cal else []
        # the controller is the real-time process (the car computer's first task): above the batch work
        procs["drive"] = Proc("drive", dargs, env, log_dir, job, priority=subprocess.ABOVE_NORMAL_PRIORITY_CLASS)
        names = ["drive", "course"] + (["perception"] if "perception" in procs else []) + (["as"] if with_as else [])
        end = time.monotonic() + a.timeout_s
        # the graph once the course node has published (the driver has asked for it: subscribed by then)
        while procs["drive"].running() and time.monotonic() < end and not early_exit() and not mon.courses:
            mon.spin(0.5)
        if procs["drive"].running() and not early_exit():
            summary["graph"] = graph_check(8.0, names, remaps={state_odom: "/ac/ground_truth/ego/odom"})
        while procs["drive"].running() and time.monotonic() < end and not early_exit():
            if car is not None:             # the operators: go once RTAD shows, then the scenario's event
                now = time.monotonic()
                if "go" not in marks and mon.state() == "READY":
                    mon.spin(1.0)
                    marks["go"] = car.go()
                elif (a.scenario != "mission" and "go" in marks and "trigger" not in marks
                      and mon.state() == "DRIVING" and (mon.v or 0.0) > TRIGGER_MPS):
                    if a.scenario == "res":
                        marks["trigger"] = car.res(True)
                    else:
                        marks["trigger"] = time.monotonic()
                        car.actions.append((marks["trigger"], "stop_course_node"))
                        expected_exit.add("course")
                        procs["course"].stop()
                elif a.scenario == "res" and "trigger" in marks and car.stop and now - marks["trigger"] > 1.0:
                    car.res(False)          # released: the AS stays in EMERGENCY (latched)
            mon.spin(0.05)
        marks["drive_done"] = time.monotonic()
        mon.spin(AS_HOLD_S + 0.5)           # FINISHED / EMERGENCY must hold
        marks["end"] = time.monotonic()
        summary["course"] = mon.course_check(bench_kind(event), a.mock or a.game)
        summary["commands"] = {k: round(v, 3) for k, v in mon.cmd.items()}
        summary["early_exit"] = early_exit() or None
        summary["timed_out"] = procs["drive"].running()
        summary["drive_exit"] = procs["drive"].p.poll()
        if with_as:
            summary["as"] = as_verdict(mon, car, a.scenario, marks)
    except Exception as e:  # noqa: BLE001
        summary["error"] = f"{type(e).__name__}: {e}"
    finally:
        if "judge" in procs:
            end = time.monotonic() + 10.0
            while procs["judge"].running() and time.monotonic() < end:
                time.sleep(0.2)
        for k in ("drive", "perception", "course", "localization", "judge", "as", "platform", "relay", "mock"):
            if k in procs:
                summary.setdefault("exit", {})[k] = procs[k].stop()
        if mon is not None:
            mon.close()
        if lock is not None:
            lock.release()
        log = (log_dir / "drive.log").read_text(encoding="utf-8", errors="replace") if (log_dir / "drive.log").exists() else ""
        summary["drive_tail"] = log.strip().splitlines()[-6:]
        summary["judge"] = judge_result(log_dir / "judge") if "judge" in procs else None
        if (log_dir / "localization.json").exists():
            summary_loc.update(json.loads((log_dir / "localization.json").read_text(encoding="utf-8")))
        ps = log_dir / "platform_stats.json"
        if ps.exists():
            summary["platform_stats"] = json.loads(ps.read_text(encoding="utf-8"))
        summary["marks"] = {k: round(v, 3) for k, v in marks.items()}
    if a.scenario == "mission":
        summary["verdict"] = verdict(summary, record, a.episodes)
    else:                                   # the drive stops on the emergency: no finished episode to judge
        c = {"processes_up": not summary.get("early_exit"),
             "drive_exit_human": summary.get("drive_exit") == 2,
             "contract_only": bool(summary.get("graph")) and not summary["graph"]["violations"]
             and not summary["graph"]["missing"]}
        summary["verdict"] = {"checks": c, "episodes": []}
    if with_as:
        asv = summary.get("as") or {"checks": {"as_timeline": False}}
        summary["verdict"]["checks"].update({f"as_{k}": v for k, v in asv["checks"].items()})
    summary["verdict"]["pass"] = all(summary["verdict"]["checks"].values())
    if summary.get("error") or summary.get("timed_out"):
        summary["verdict"]["pass"] = False
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    vd = summary["verdict"]
    print(f"{'PASS' if vd['pass'] else 'FAIL'}: {json.dumps(vd['checks'])}", flush=True)
    for e in vd["episodes"]:
        print("  episode:", json.dumps(e), flush=True)
    if summary.get("as"):
        print("  AS:", json.dumps({k: v for k, v in summary["as"].items() if k not in ("checks", "actions")}),
              flush=True)
    print("  course topic:", json.dumps(summary.get("course")), flush=True)
    print("  drive commands:", json.dumps(summary.get("commands")), flush=True)
    if summary.get("platform_stats"):
        print("  platform:", json.dumps(summary["platform_stats"]), flush=True)
    for k in ("error", "early_exit", "timed_out"):
        if summary.get(k):
            print(f"  {k}: {summary[k]}", flush=True)
    for x in (summary.get("graph") or {}).get("violations") or []:
        print("  contract violation:", x, flush=True)
    if not vd["pass"]:
        print("  drive log tail:", *summary["drive_tail"], sep="\n    ", flush=True)
    return 0 if vd["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
