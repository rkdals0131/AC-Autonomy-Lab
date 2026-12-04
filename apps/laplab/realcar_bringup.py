"""Real-car bringup: the FS autonomy stack on the contract topics only (docs/16 section 2, contract.py).

    # the car (car_bridge running, ROS_DOMAIN_ID of the car): skidpad, MPC with the grip store, odom from the INS
    pixi run realcar --vehicle <spec.json> --event skidpad:skidpad_std:ksae --odom /ac/ground_truth/ego/odom
    # an estimated odom instead (L1's localization), the car's own cone detector instead of the LiDAR node
    pixi run realcar --vehicle <spec.json> --event accel:accel_std --odom <estimated odom> --cones /ac/sensing/cones
    # AC-free run: mock_ac + ac_relay on ROS_DOMAIN_ID 52 (set in-process; never 43) and an isolated shared-memory namespace; the relay's
    # virtual cone detector stands in for the car's; the car is put at the start (as people would) with one sim
    # command from here, never from the stack; the stack's ROS graph is checked against the contract
    pixi run realcar --mock FSK-2026-Skidpad --vehicle docs/profiles/fs_spec_example.json \
        --event skidpad:skidpad_std:ksae --episodes 1 --report data/realcar/mock_run.json

Processes (each with its own hidden console, stopped with Ctrl+C, all in a kill-on-close job):
  perception_node.py --source lidar  (unless --cones names a platform detector topic, e.g. /ac/sensing/cones)
  perception_course.py               the map + course fit (CourseEstimate), --odom, --vehicle
  drive.py --platform realcar        MPC (+ the st estimator) on the course node's course; no teleport, no game lock
Remaps (what the car may name differently): --odom, --cones, --lidar, --camera. The course topics are the stack's.
--vehicle: a vehicle spec (laplab-vehicle-spec/1: built here into the DynEnv model the MPC distils, the estimator
model and the MPC's actuator rate limits) or a sensor fragment (then --model is needed). Drive-by-wire, RES and the
watchdog are the car_bridge's (DriveState.DISARM_RES / DISARM_FAULT stop the stack; it never re-arms on its own).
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

STACK_NODES = {"drive": ("laplab", "/"), "course": ("perception_course", "/"), "perception": ("perception_cones", "/")}
MOCK_DOMAIN = "52"          # never the game's 43 (pixi.toml activation sets 43: this is set in-process)
MOCK_NAMESPACE = "realcar_mock"
# the drive lease is 200 ms: a solve that hangs must hand over to the trim driver well before it runs out (the
# default watchdog, 0.25 s, would cost the lease and disarm the car)
# A re-arm loads a spare solver on a worker thread, which starved the control thread for 0.86 s on a loaded
# machine (lease lost): on the car a hang goes to the trim driver until the next reset instead (mpc_rearm_max 0).
REALCAR_PARAMS = {"mpc_deadline_s": 0.15, "mpc_rearm_max": 0.0}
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


def graph_check(seconds: float, names: list[str], platform: str = "realcar") -> dict:
    """The stack nodes' topics / services (seen from a probe node) against the contract."""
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
        return {"nodes": sorted(g), "missing": sorted(STACK_NODES[k][0] for k in names if STACK_NODES[k][0] not in live),
                "violations": contract.check_graph(g, platform), "graph": g,
                "contract_version": contract.CONTRACT_VERSION}
    finally:
        node.destroy_node()


class Monitor:
    """What the stack puts on the contract topics, seen from outside: the course node's CourseEstimate (typed,
    latched) and the driver's DriveCommand stream."""

    def __init__(self):
        import rclpy
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        from ac_msgs.msg import CourseEstimate, DriveCommand
        if not rclpy.ok():
            rclpy.init()
        self.rclpy = rclpy
        self.node = rclpy.create_node("realcar_monitor")
        self.courses: list = []
        self.cmd = {"n": 0, "steer_min": 0.0, "steer_max": 0.0, "pedal_min": 0.0, "pedal_max": 0.0, "gap_max_s": 0.0}
        self._last = None
        latched = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.node.create_subscription(CourseEstimate, "/ac/perception/course", self.courses.append, latched)
        self.node.create_subscription(DriveCommand, "/ac/drive/command", self._on_cmd,
                                      QoSProfile(depth=50, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _on_cmd(self, m) -> None:
        c, now = self.cmd, time.monotonic()
        if self._last is not None:
            c["gap_max_s"] = max(c["gap_max_s"], now - self._last)
        self._last = now
        c["n"] += 1
        c["steer_min"], c["steer_max"] = min(c["steer_min"], m.steering), max(c["steer_max"], m.steering)
        c["pedal_min"] = min(c["pedal_min"], m.throttle, m.brake)
        c["pedal_max"] = max(c["pedal_max"], m.throttle, m.brake)

    def spin(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.05)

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
        self.node.destroy_node()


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
    c["mpc_drove"] = bool(res) and all(e.get("mpc_share", 0.0) >= MPC_SHARE_MIN for e in v["episodes"])
    c["closed_loop"] = bool(res) and all(e.get("distance_m", 0) > 20.0 and e.get("v_max", 0) > 3.0
                                         for e in v["episodes"])
    v["pass"] = all(c.values())
    return v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vehicle", required=True, help="vehicle spec or sensor fragment JSON")
    ap.add_argument("--event", required=True, help="layout prior: skidpad:skidpad_std:ksae or accel:accel_std")
    ap.add_argument("--odom", default="/ac/ground_truth/ego/odom", help="pose input (INS or an estimated odom)")
    ap.add_argument("--cones", default="", help="a platform cone detector topic (e.g. /ac/sensing/cones); default: "
                                                "run perception_node --source lidar -> /ac/perception/cones")
    ap.add_argument("--lidar", default="L_NOSE")
    ap.add_argument("--camera", default="C_FRONT")
    ap.add_argument("--model", default="", help="DynEnv model JSON (default: built from the spec)")
    ap.add_argument("--params", default="", help="extra driver params JSON (merged over the defaults)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--record", default="", help="frame log name (default realcar_<time>)")
    ap.add_argument("--out", default="", help="built files and logs (default data/realcar/<vehicle>)")
    ap.add_argument("--domain", default="", help="ROS_DOMAIN_ID for the stack (default: the environment's)")
    ap.add_argument("--mock", default="", help="AC-free run on mock_ac + ac_relay with this track")
    ap.add_argument("--report", default="", help="write the run summary (verdict, graph check) as JSON")
    ap.add_argument("--timeout-s", type=float, default=300.0, help="stop everything after this long")
    a = ap.parse_args(argv)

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
        env["AC_AUTONOMY_SHM_NAMESPACE"] = MOCK_NAMESPACE
        if env["ROS_DOMAIN_ID"] == "43":
            raise SystemExit("--mock on the game's ROS domain 43: refusing")
    elif a.domain:
        env["ROS_DOMAIN_ID"] = a.domain
    os.environ.update({k: env[k] for k in ("ROS_DOMAIN_ID", "AC_AUTONOMY_SHM_NAMESPACE") if k in env})
    py = sys.executable
    cones = a.cones or "/ac/perception/cones"
    if a.mock and not a.cones:
        cones = "/ac/sensing/cones"          # the relay's virtual detector (mock_ac renders no images)
    from supervisor import make_kill_on_close_job
    job = make_kill_on_close_job()
    procs: dict[str, Proc] = {}
    summary = {"vehicle": a.vehicle, "event": a.event, "odom": a.odom, "cones": cones, "mock": a.mock or None,
               "ros_domain_id": env.get("ROS_DOMAIN_ID"), "files": files, "logs": str(log_dir), "record": record}

    def early_exit() -> str:
        return ", ".join(f"{k} exited {p.p.poll()}" for k, p in procs.items() if k != "drive" and not p.running())

    try:
        summary["node_domain_id"] = joined_domain()
        if a.mock and summary["node_domain_id"] == 43:      # before any node of ours or the mock's talks
            raise SystemExit("--mock: this process joined ROS domain 43 (the game's): refusing")
        if a.mock:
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
        if a.mock:
            summary["placed"] = place_car(a.mock, a.event)
        mon = Monitor()
        if not a.cones and not a.mock:
            procs["perception"] = Proc("perception", [py, str(HERE / "perception_node.py"), "--source", "lidar",
                                                      "--lidar", a.lidar, "--camera", a.camera, "--topic", cones,
                                                      "--below-normal"], env, log_dir, job)
        course_log = log_dir / "course.jsonl"
        procs["course"] = Proc("course", [py, str(HERE / "perception_course.py"), "--event", a.event, "--cones", cones,
                                          "--odom", a.odom, "--vehicle", files["vehicle"], "--below-normal",
                                          "--log", str(course_log)], env, log_dir, job)
        cand = (f"name=mpc,driver=mpc.driver:make,est=st,model={files['model']},params={files['params']}")
        dargs = [py, str(HERE / "drive.py"), "--env", "ros", "--platform", "realcar", "--odom", a.odom, "--vehicle",
                 files["vehicle"], "--event", a.event, "--cand", cand, "--est-model", files["model"],
                 "--perception", f"ros:{cones},protocol=online,remote=1", "--episodes", str(a.episodes),
                 "--record", record, "--overwrite"]
        # the controller is the real-time process (the car computer's first task): above the batch work
        procs["drive"] = Proc("drive", dargs, env, log_dir, job, priority=subprocess.ABOVE_NORMAL_PRIORITY_CLASS)
        names = ["drive", "course"] + (["perception"] if "perception" in procs else [])
        end = time.monotonic() + a.timeout_s
        # the graph once the course node has published (the driver has asked for it: subscribed by then)
        while procs["drive"].running() and time.monotonic() < end and not early_exit() and not mon.courses:
            mon.spin(0.5)
        if procs["drive"].running() and not early_exit():
            summary["graph"] = graph_check(8.0, names)
        while procs["drive"].running() and time.monotonic() < end and not early_exit():
            mon.spin(0.5)
        mon.spin(0.5)
        summary["course"] = mon.course_check(bench_kind(a.event), a.mock)
        summary["commands"] = {k: round(v, 3) for k, v in mon.cmd.items()}
        summary["early_exit"] = early_exit() or None
        summary["timed_out"] = procs["drive"].running()
        summary["drive_exit"] = procs["drive"].p.poll()
    except Exception as e:  # noqa: BLE001
        summary["error"] = f"{type(e).__name__}: {e}"
    finally:
        for k in ("drive", "perception", "course", "relay", "mock"):
            if k in procs:
                summary.setdefault("exit", {})[k] = procs[k].stop()
        log = (log_dir / "drive.log").read_text(encoding="utf-8", errors="replace") if (log_dir / "drive.log").exists() else ""
        summary["drive_tail"] = log.strip().splitlines()[-6:]
    summary["verdict"] = verdict(summary, record, a.episodes)
    if summary.get("error") or summary.get("timed_out"):
        summary["verdict"]["pass"] = False
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    vd = summary["verdict"]
    print(f"{'PASS' if vd['pass'] else 'FAIL'}: {json.dumps(vd['checks'])}", flush=True)
    for e in vd["episodes"]:
        print("  episode:", json.dumps(e), flush=True)
    print("  course topic:", json.dumps(summary.get("course")), flush=True)
    print("  drive commands:", json.dumps(summary.get("commands")), flush=True)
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
