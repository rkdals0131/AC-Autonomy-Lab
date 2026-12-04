"""The launcher's non-Qt part: what a run starts (the commands), the processes it owns, the services it sees.

Run plan (build_plan): the run panel's selection -> the processes to start, in order, plus whether the launcher
itself must hold the game lock and what it tells the judge (/ac/event/select).
  real-car stack  apps/laplab/realcar_bringup.py --game <track> --vehicle --model --mission --episodes
                  (AS node + course node + drive.py --platform realcar; it takes the game lock itself)
  simple driver   apps/laplab/drive.py --env ros --event <event> --cand <MPC or trim> --perception ros:<cones>
                  (no AS; it takes the game lock itself)
  measure only    nothing: the judge is armed for a person driving; the launcher holds the game lock
Position source: GT (/ac/ground_truth/ego/odom) or an estimate (localization.py node, package cones / gnss ->
/ac/estimation/odom). Cone input: the relay's virtual detector (/ac/sensing/cones) or the L20 rotating LiDAR
(lidar_deskew.py + perception_node.py -> /ac/perception/cones), for Skidpad and Acceleration, only when the relay
runs the lidar20 sensor variant.

Processes (ManagedProc): each in its own hidden console (Ctrl+C reaches it alone), logged to a file, in a
kill-on-close job. stop(): Ctrl+C, wait, terminate only if it does not exit (never taskkill /F). Ctrl+C, not
Ctrl+Break: Python ends at once on Ctrl+Break, without its finally blocks, and realcar_bringup would then leave its
children to the job's hard kill (no clean DDS shutdown, stale shared memory).

Services (probe_services): ac_relay.exe, a `ros2 bag record` (or data/notes/bag_loop.sh), foxglove_bridge (port
8765), the game lock. A service already running is only shown, never stopped; the launcher may start one that is
down and stops on close only what it started. A relay or recorder on another ROS domain is not this launcher's.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
LAPLAB = REPO / "apps" / "laplab"
SUPERVISOR = REPO / "apps" / "supervisor"
for _p in (LAPLAB, SUPERVISOR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

GT_ODOM = "/ac/ground_truth/ego/odom"
EST_ODOM = "/ac/estimation/odom"
VIRTUAL_CONES = "/ac/sensing/cones"
LIDAR_CONES = "/ac/perception/cones"
COURSE_TOPIC = "/ac/perception/course"
FOXGLOVE_PORT = 8765
FOXGLOVE_URL = f"ws://127.0.0.1:{FOXGLOVE_PORT}"
FOXGLOVE_LAYOUT = REPO / "bridge" / "config" / "foxglove-fsk-dashboard.json"
DEFAULT_VEHICLE = "data/notes/s2/game_sensors.json"
DEFAULT_MODEL = "data/recordings/models/ucm_2016_dyn_v3.json"
RECORD_TOPICS = ["/clock", "/tf", "/tf_static", "/ac/vehicle/state", "/ac/wheels/state", "/ac/wheels/odometry",
                 "/ac/imu/data_raw", "/ac/gnss/fix", "/ac/gnss/vel", "/ac/ground_truth/ego/pose",
                 "/ac/ground_truth/ego/odom", "/ac/ground_truth/cones", "/ac/sensing/cones", "/ac/drive/state",
                 "/ac/drive/command", "/ac/sensors/config", "/ac/event/state", "/ac/event/select", "/ac/as/state",
                 "/ac/as/car", "/diagnostics"]

EVENTS = {"skidpad": "Skidpad", "acceleration": "Acceleration"}
STACKS = {"realcar": "실차 스택 (realcar_bringup)", "simple": "단순 주행기 (drive.py)", "manual": "계측만 (직접 운전)"}
POSITIONS = {"gt": "GT", "est_cones": "추정 (콘 랜드마크)", "est_gnss": "추정 (GNSS)"}
CONES = {"virtual": "가상 /ac/sensing/cones", "lidar": "LiDAR L20"}
DRIVERS = {"mpc": "MPC (모델)", "trim": "trim"}


def main_checkout() -> Path:
    """The checkout with the ROS build (ros2/install) and the local config: this one, or the main checkout of a git
    worktree."""
    if (REPO / "ros2" / "install").is_dir():
        return REPO
    try:        # EXT(git): a worktree's .git is a file "gitdir: <main>/.git/worktrees/<name>" with a commondir
        gitdir = Path((REPO / ".git").read_text(encoding="utf-8").split("gitdir:", 1)[1].strip())
        common = (gitdir / (gitdir / "commondir").read_text(encoding="utf-8").strip()).resolve()
        root = common.parent
        return root if (root / "ros2").is_dir() else REPO
    except (OSError, IndexError):
        return REPO


_NO_WINDOW = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0


def child_python() -> str:
    """python.exe for the children (the launcher itself may run as pythonw.exe, which gets no console)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and exe.with_name("python.exe").exists():
        return str(exe.with_name("python.exe"))
    return str(exe)


def lock_path_default() -> Path:
    import gamelock
    return gamelock.LOCK_PATH


# ----------------------------------------------------------------------------------------------- run plan
@dataclass
class Selection:
    event: str = "skidpad"              # skidpad | acceleration
    stack: str = "realcar"              # realcar | simple | manual
    position: str = "gt"                # gt | est_cones | est_gnss
    cones: str = "virtual"              # virtual | lidar
    track: str = ""                     # the game's track id (relay /ac/sensors/config track_id)
    vehicle: str = DEFAULT_VEHICLE
    model: str = DEFAULT_MODEL
    episodes: int = 1
    driver: str = "mpc"                 # simple driver: mpc | trim
    wheel_cal: str = ""                 # estimated position: localization.py calibrate's JSON (optional)


@dataclass
class ProcSpec:
    name: str
    argv: list
    main: bool = False                  # the run ends when this one exits


@dataclass
class Plan:
    procs: list = field(default_factory=list)
    launcher_lock: bool = False         # the launcher holds the game lock (measure only)
    select: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)

    def display(self) -> str:
        if not self.procs:
            return "(프로세스 없음: 판정 노드만 계측 시작)"
        return "\n".join(" ".join(_quote(a) for a in ["python"] + p.argv[1:]) for p in self.procs)


def _quote(a: str) -> str:
    return f'"{a}"' if any(c in a for c in " ,;") else a


def resolve_file(path: str) -> str | None:
    """A file of the run as typed (relative to the checkout); in a git worktree, whose data/ is the main checkout's,
    the main checkout's file (absolute). None: not found."""
    if not path:
        return None
    p = Path(path)
    if p.is_absolute():
        return path if p.exists() else None
    if (REPO / p).exists():
        return path
    m = main_checkout() / p
    return str(m) if m.exists() else None


def lidar_available(sensors: dict | None) -> tuple[bool, str]:
    """L20 only when the relay runs the lidar20 sensor variant (its /ac/sensors/config lists L20)."""
    if not sensors:
        return False, "relay의 /ac/sensors/config 없음 (relay 끊김)"
    names = [str(x.get("name", "")) for x in sensors.get("lidars") or []]
    variant = sensors.get("sensor_mount_variant") or ""
    if "L20" in names:
        return True, ""
    return False, (f"relay 센서 변형이 '{variant or '기본'}'입니다 (L20 없음). bridge.local.json에 "
                   f"\"sensor_mount_variant\": \"lidar20\"를 넣고 relay를 다시 띄워야 합니다")


def event_spec(event: str, track: str) -> str:
    return f"skidpad:{track}:ksae" if event == "skidpad" else f"accel:{track}"


def build_plan(sel: Selection, py: str | None = None, stamp: str | None = None) -> Plan:
    py = py or child_python()
    stamp = stamp or time.strftime("%Y%m%d_%H%M%S")
    plan = Plan(select={"event": sel.event, "track": sel.track,
                        "driver": "manual" if sel.stack == "manual" else "stack"})
    if sel.event == "skidpad":
        plan.select["scoring"] = "ksae"
    if not sel.track:
        plan.errors.append("트랙이 없습니다 (relay가 게임의 트랙을 알려 주지 않음)")
    if sel.stack == "manual":
        plan.launcher_lock = True
        return plan
    for what, path in (("차량 사양", sel.vehicle), ("모델", sel.model), ("휠 보정", sel.wheel_cal)):
        if not path:
            if what != "휠 보정":
                plan.errors.append(f"{what} 파일을 고르세요")
        elif resolve_file(path) is None:
            plan.errors.append(f"{what} 파일이 없습니다: {path}")
    sel = replace(sel, vehicle=resolve_file(sel.vehicle) or sel.vehicle, model=resolve_file(sel.model) or sel.model,
                  wheel_cal=resolve_file(sel.wheel_cal) or sel.wheel_cal if sel.wheel_cal else "")
    odom = GT_ODOM if sel.position == "gt" else EST_ODOM
    cones = LIDAR_CONES if sel.cones == "lidar" else VIRTUAL_CONES
    ev = event_spec(sel.event, sel.track)
    lp = lambda name: f"apps/laplab/{name}"                     # noqa: E731  (relative: the commands as typed)
    if sel.position != "gt":
        pkg = "cones" if sel.position == "est_cones" else "gnss"
        a = [py, lp("localization.py"), "node", "--package", pkg, "--est-model", sel.model]
        if sel.wheel_cal:
            a += ["--wheel-cal", sel.wheel_cal]
        if pkg == "cones":
            a += ["--cones", cones, "--course", COURSE_TOPIC]
        plan.procs.append(ProcSpec("localization", a))
    if sel.cones == "lidar":
        plan.procs.append(ProcSpec("lidar_deskew", [py, lp("lidar_deskew.py"), "--lidar", "L20", "--odom", odom,
                                                    "--imu", "/ac/imu/data_raw"]))
        plan.procs.append(ProcSpec("perception_l20", [py, lp("perception_node.py"), "--source", "lidar", "--lidar",
                                                      "L20", "--no-camera", "--cloud-topic", "/ac/lidar/L20/deskewed",
                                                      "--deskew", "none", "--markers", "--topic", LIDAR_CONES]))
    if sel.stack == "realcar":
        a = [py, lp("realcar_bringup.py"), "--game", sel.track, "--vehicle", sel.vehicle, "--model", sel.model,
             "--mission", sel.event, "--episodes", str(int(sel.episodes))]
        if odom != GT_ODOM:
            a += ["--odom", odom]
        if cones != VIRTUAL_CONES:
            a += ["--cones", cones]
        plan.procs.append(ProcSpec("realcar_bringup", a, main=True))
        return plan
    # simple driver: drive.py on the event's course, estimated from the chosen cone input
    remote = sel.position == "est_cones"        # the localization node needs the course node's course
    if remote:
        plan.procs.append(ProcSpec("course", [py, lp("perception_course.py"), "--event", ev, "--cones", cones,
                                              "--odom", odom, "--vehicle", sel.vehicle]))
    cand = (f"name=mpc,driver=mpc.driver:make,est=st,model={sel.model}" if sel.driver == "mpc"
            else "name=trim,driver=trim")
    perc = f"ros:{cones},protocol=online,look_s=2" + (",remote=1" if remote else "")
    a = [py, lp("drive.py"), "--env", "ros", "--event", ev, "--cand", cand, "--est-model", sel.model,
         "--episodes", str(int(sel.episodes)), "--perception", perc, "--record", f"launcher_{stamp}",
         "--agent", "launcher drive.py"]
    if odom != GT_ODOM:
        a += ["--odom", odom] + (["--wheel-cal", sel.wheel_cal] if sel.wheel_cal else [])
    plan.procs.append(ProcSpec("drive", a, main=True))
    return plan


# ----------------------------------------------------------------------------------------------- processes
class ManagedProc:
    """A child in its own hidden console, logged to a file, in the kill-on-close job."""

    def __init__(self, name: str, argv: list, log_path: Path, job=None, cwd: Path | None = None,
                 env: dict | None = None):
        self.name, self.argv, self.log_path = name, list(argv), Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "ab")
        self._log.write(f"===== {time.strftime('%H:%M:%S')} start: {' '.join(self.argv)}\n".encode())
        self._log.flush()
        kw: dict = {}
        if sys.platform == "win32":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            si.wShowWindow = 0
            kw = {"creationflags": subprocess.CREATE_NEW_CONSOLE, "startupinfo": si}
        self.p = subprocess.Popen(self.argv, cwd=str(cwd or REPO), env=env, stdin=subprocess.DEVNULL,
                                  stdout=self._log, stderr=subprocess.STDOUT, **kw)
        self.started = time.time()
        if job is not None:
            from supervisor import assign_to_job
            assign_to_job(job, self.p)

    @property
    def pid(self) -> int:
        return self.p.pid

    def running(self) -> bool:
        return self.p.poll() is None

    def ctrl_c(self) -> bool:
        if not self.running():
            return True
        if sys.platform != "win32":
            import signal
            self.p.send_signal(signal.SIGINT)
            return True
        from supervisor import CTRL_C_HELPER
        try:
            r = subprocess.run([child_python(), "-c", CTRL_C_HELPER, str(self.p.pid)], timeout=15,
                               creationflags=subprocess.DETACHED_PROCESS)
            return r.returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    def stop(self, timeout_s: float = 15.0) -> int | None:
        """Ctrl+C, wait; terminate only if it does not exit."""
        if self.running():
            self.ctrl_c()
            try:
                self.p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.p.terminate()
                try:
                    self.p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
        self.close_log()
        return self.p.poll()

    def close_log(self) -> None:
        try:
            self._log.close()
        except OSError:
            pass


def make_job():
    if sys.platform != "win32":
        return None
    from supervisor import make_kill_on_close_job
    return make_kill_on_close_job()


def service_command(name: str, judge_args: list | None = None) -> list | None:
    """How the launcher starts a service that is down (None: not available here). judge: the event judge
    (apps/laplab/judge.py, docs/19) with no selection (idle); the run panel's selection reaches it on
    /ac/event/select. judge_args: its extra arguments (default: the game's tracks)."""
    main = main_checkout()
    if name == "judge":
        if judge_args is None:
            judge_args = ["--tracks-dir", str(main / "tracks")]
            veh = resolve_file(DEFAULT_VEHICLE)        # the car's footprint (else /ac/sensors/config's vehicle)
            if veh:
                judge_args += ["--vehicle", veh]
        extra = judge_args
        return [child_python(), str(LAPLAB / "judge.py"), "--event", "none", *extra]
    if name == "relay":
        exe = main / "ros2" / "install" / "lib" / "ac_relay" / "ac_relay.exe"
        cfg = main / "bridge" / "config" / "bridge.local.json"
        return [str(exe), "--config", str(cfg)] if exe.exists() else None
    if name == "foxglove":
        yaml = REPO / "bridge" / "config" / "foxglove.yaml"
        fg = shutil.which("foxglove_bridge")
        if fg:
            return [fg, "--ros-args", "--params-file", str(yaml)]
        ros2 = shutil.which("ros2")
        return [ros2, "run", "foxglove_bridge", "foxglove_bridge", "--ros-args", "--params-file", str(yaml)] \
            if ros2 else None
    if name == "recorder":
        ros2 = shutil.which("ros2")
        if not ros2:
            return None
        out = REPO / "bridge" / "recordings" / "bags" / f"launcher_{time.strftime('%Y%m%d_%H%M%S')}"
        return [ros2, "bag", "record", "--disable-keyboard-controls", "-s", "mcap", "--storage-preset-profile",
                "zstd_fast", "--max-cache-size", "2097152", "-o", str(out), "--topics", *RECORD_TOPICS]
    return None


# ----------------------------------------------------------------------------------------------- services
def _proc_domain(p) -> str | None:
    try:
        return p.environ().get("ROS_DOMAIN_ID", "0")
    except Exception:  # noqa: BLE001  (access denied / gone: unknown)
        return None


def _bag_dir(cmd: list, cwd: str | None) -> Path | None:
    for i, a in enumerate(cmd):
        if a in ("-o", "--output") and i + 1 < len(cmd):
            d = Path(cmd[i + 1])
            return d if d.is_absolute() or not cwd else Path(cwd) / d
    return None


def _newest_bag(d: Path | None) -> tuple[Path | None, int]:
    if d is None or not d.exists():
        return None, 0
    files = sorted(d.glob("*.mcap"), key=lambda f: f.stat().st_mtime) if d.is_dir() else []
    if not files:
        return None, 0
    f = files[-1]
    try:
        return f, f.stat().st_size
    except OSError:
        return f, 0


def port_open(port: int, host: str = "127.0.0.1", timeout_s: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def probe_services(domain: str, lock_path: Path, owned: dict | None = None) -> dict:
    """One look at the services (blocking ~0.1-0.5 s: run it off the UI thread). owned: name -> ManagedProc the
    launcher started (shown as such)."""
    import gamelock
    owned = owned or {}
    out: dict = {"relay": {"up": False, "pids": [], "other_domain": []}, "judge": {"up": False, "pids": []},
                 "recorder": {"up": False, "pids": [], "bag": None, "bag_bytes": 0, "loop": False},
                 "foxglove": {"up": False}, "lock": None, "disk_free_gb": None}
    try:
        import psutil
        for p in psutil.process_iter(["pid", "name", "cmdline", "cwd"]):
            name = (p.info.get("name") or "").lower()
            cmd = p.info.get("cmdline") or []
            joined = " ".join(cmd).lower()
            if name == "ac_relay.exe":
                d = _proc_domain(p)
                (out["relay"]["pids"] if d in (None, domain) else out["relay"]["other_domain"]).append(p.info["pid"])
            elif name.startswith("python") and any(a.replace("\\", "/").endswith("laplab/judge.py") for a in cmd):
                if _proc_domain(p) in (None, domain):
                    out["judge"]["pids"].append(p.info["pid"])
            elif "bag_loop.sh" in joined and name.startswith("bash"):
                out["recorder"]["loop"] = True
            elif ("bag" in cmd and "record" in cmd) or " bag record" in joined:
                if name in ("ros2.exe", "python.exe", "python", "ros2") and _proc_domain(p) in (None, domain):
                    out["recorder"]["pids"].append(p.info["pid"])
                    f, n = _newest_bag(_bag_dir(cmd, p.info.get("cwd")))
                    if f is not None:
                        out["recorder"]["bag"], out["recorder"]["bag_bytes"] = str(f), n
    except ImportError:
        pass
    out["relay"]["up"] = bool(out["relay"]["pids"])
    out["judge"]["up"] = bool(out["judge"]["pids"])
    out["recorder"]["up"] = bool(out["recorder"]["pids"])
    out["foxglove"]["up"] = port_open(FOXGLOVE_PORT)
    for k, mp in owned.items():
        if k in out and mp is not None and mp.running():
            out[k]["owned_pid"] = mp.pid
    try:
        bag = out["recorder"]["bag"]
        base = Path(bag).parent if bag else REPO / "bridge" / "recordings"
        out["disk_free_gb"] = shutil.disk_usage(base if base.exists() else REPO).free / 1e9
    except OSError:
        pass
    info = gamelock.read_lock(lock_path)
    h = gamelock.holder(lock_path)
    out["lock"] = {"held": h is not None, "info": h or info, "stale": info is not None and h is None,
                   "mine": h is not None and int(h.get("pid", -1)) == os.getpid()}
    return out


def lock_text(lock: dict | None) -> str:
    if not lock or not lock.get("held"):
        return "비어 있음" + (" (지난 잠금은 끝난 프로세스)" if lock and lock.get("stale") else "")
    i = lock.get("info") or {}
    since = str(i.get("started", "?"))
    since = since[11:19] if len(since) >= 19 else since
    return f"{i.get('agent', '?')} (PID {i.get('pid')}, {since}부터)"


def read_json(path: str | Path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
