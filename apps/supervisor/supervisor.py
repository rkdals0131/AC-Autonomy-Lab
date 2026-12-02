"""Overnight supervisor for unattended AC-Autonomy-Lab experiments (Windows, run through pixi).

Starts and watches ac_relay, experiment_runner, an MCAP recorder (ros2 bag record -s mcap, split by
duration), optionally foxglove_bridge and (mock mode) mock_ac. Restarts crashed processes, watches
Assetto Corsa (acs.exe alive + the bridge's state frame_index advancing, read-only), keeps Windows
awake, and writes REPORT.md (runs per maneuver, aborts, resets, disarm reasons, restarts, data files).

    pixi run night                      # real game, default plan (must be validated in-game first)
    pixi run night -- --plan experiments/plans/fsk_endurance_longitudinal.json --max-hours 6
    pixi run night-mock                 # mock_ac instead of the game (isolated ROS domain + shared memory)

See docs/02_unattended_experiments.md.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import datetime as dt
import json
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
INSTALL_LIB = REPO_ROOT / "ros2" / "install" / "lib"
RELAY_CONFIG = REPO_ROOT / "bridge" / "config" / "bridge.local.json"
FOXGLOVE_YAML = REPO_ROOT / "bridge" / "config" / "foxglove.yaml"
DEFAULT_PLAN = REPO_ROOT / "experiments" / "plans" / "fsk_skidpad_lateral.json"
DEFAULT_OUTPUT = REPO_ROOT / "bridge" / "recordings" / "experiments"
LAB_DEFAULT_DOMAIN = "43"  # pixi activation default

# Recorded topics: the launcher's state topics + experiment markers (cameras/LiDAR are not recorded).
RECORD_TOPICS = [
    "/clock", "/tf", "/tf_static",
    "/ac/vehicle/state", "/ac/wheels/state", "/ac/wheels/odometry",
    "/ac/imu/data_raw", "/ac/gnss/fix", "/ac/gnss/vel",
    "/ac/ground_truth/ego/pose", "/ac/ground_truth/ego/odom",
    "/ac/ground_truth/cones", "/ac/ground_truth/track_centerline", "/ac/sensing/cones",
    "/ac/drive/state", "/ac/drive/command", "/ac/sensors/config",
    "/ac/sim/command_result", "/ac/sim/capabilities",
    "/ac/experiment/event", "/ac/experiment/status",
]

# ---------------------------------------------------------------------------------------------
# Win32 helpers (ctypes, no extra packages)
# ---------------------------------------------------------------------------------------------
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
kernel32.OpenFileMappingW.restype = wt.HANDLE
kernel32.OpenFileMappingW.argtypes = [wt.DWORD, wt.BOOL, wt.LPCWSTR]
kernel32.MapViewOfFile.restype = ctypes.c_void_p
kernel32.MapViewOfFile.argtypes = [wt.HANDLE, wt.DWORD, wt.DWORD, wt.DWORD, ctypes.c_size_t]
kernel32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
kernel32.CloseHandle.argtypes = [wt.HANDLE]
kernel32.OpenProcess.restype = wt.HANDLE
kernel32.OpenProcess.argtypes = [wt.DWORD, wt.BOOL, wt.DWORD]
kernel32.WaitForSingleObject.argtypes = [wt.HANDLE, wt.DWORD]
kernel32.SetThreadExecutionState.restype = ctypes.c_uint32
kernel32.SetThreadExecutionState.argtypes = [ctypes.c_uint32]

FILE_MAP_READ = 0x0004
SYNCHRONIZE = 0x00100000
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
WAIT_TIMEOUT = 0x102
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_DISPLAY_REQUIRED = 0x00000002
MAGIC_STATE = 0x41434155
FLAG_PAUSED = 1 << 0

# Sends Ctrl+C to every process attached to the console of <pid> (children are started with their own
# hidden console). ros2 bag record finalizes the MCAP on Ctrl+C, the runner performs a safe stop.
CTRL_C_HELPER = r"""
import ctypes, sys, time
k = ctypes.WinDLL('kernel32', use_last_error=True)
pid = int(sys.argv[1])
k.FreeConsole()
if not k.AttachConsole(pid):
    sys.exit(2)
k.SetConsoleCtrlHandler(None, True)
ok = k.GenerateConsoleCtrlEvent(0, 0)
time.sleep(0.3)
k.FreeConsole()
sys.exit(0 if ok else 3)
"""


def shm_state_name(namespace: str | None) -> str:
    name = "Local\\AC_Autonomy_State"
    if namespace:
        clean = "".join(c for c in namespace if c.isalnum() or c == "_")
        if clean:
            name += "_" + clean
    return name


def read_state_header(name: str) -> dict | None:
    """Reads magic/producer_pid/flags/frame_index from the bridge state mapping (read-only, no seqlock needed
    for a liveness check). Returns None when the mapping does not exist."""
    h = kernel32.OpenFileMappingW(FILE_MAP_READ, False, name)
    if not h:
        return None
    try:
        p = kernel32.MapViewOfFile(h, FILE_MAP_READ, 0, 0, 64)
        if not p:
            return None
        try:
            buf = ctypes.string_at(p, 64)
        finally:
            kernel32.UnmapViewOfFile(p)
    finally:
        kernel32.CloseHandle(h)
    _seq, magic, _abi, pid, flags, session_id, frame_index = struct.unpack_from("<QIIIIQQ", buf, 0)
    return {"magic_ok": magic == MAGIC_STATE, "pid": pid, "flags": flags, "session_id": session_id,
            "frame_index": frame_index}


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    h = kernel32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not h:
        return False
    try:
        return kernel32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT
    finally:
        kernel32.CloseHandle(h)


def image_running(image: str) -> list[int]:
    try:
        out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {image}", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, timeout=10,
                             creationflags=subprocess.CREATE_NO_WINDOW).stdout
    except Exception:
        return []
    pids = []
    for line in out.splitlines():
        parts = [p.strip('"') for p in line.split('","')]
        if len(parts) >= 2 and parts[0].lower() == image.lower():
            try:
                pids.append(int(parts[1]))
            except ValueError:
                pass
    return pids


def keep_awake(on: bool) -> None:
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED if on else 0)
    kernel32.SetThreadExecutionState(flags)


class _JobLimits(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wt.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wt.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", wt.DWORD), ("SchedulingClass", wt.DWORD)]


class _IoCounters(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in ("r_ops", "w_ops", "o_ops", "r_bytes", "w_bytes", "o_bytes")]


class _JobExtLimits(ctypes.Structure):
    _fields_ = [("Basic", _JobLimits), ("Io", _IoCounters), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


def make_kill_on_close_job():
    """Job object that kills the managed children if the supervisor dies (e.g. its console is closed): the runner
    never keeps driving unsupervised; the bridge's lease timeout then disarms the car. Best effort."""
    try:
        kernel32.CreateJobObjectW.restype = wt.HANDLE
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JobExtLimits()
        info.Basic.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(wt.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
            return None
        return job
    except Exception:  # noqa: BLE001
        return None


def assign_to_job(job, popen: subprocess.Popen) -> None:
    if job:
        try:
            kernel32.AssignProcessToJobObject(wt.HANDLE(job), wt.HANDLE(int(popen._handle)))
        except Exception:  # noqa: BLE001
            pass


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


# ---------------------------------------------------------------------------------------------
# Managed child processes
# ---------------------------------------------------------------------------------------------
class ManagedProc:
    def __init__(self, sup: "Supervisor", name: str, argv_fn, *, restart: bool = True, stop_timeout_s: float = 10.0):
        self.sup = sup
        self.name = name
        self.argv_fn = argv_fn  # callable -> argv (lets the recorder pick a new bag dir on restart)
        self.restart = restart
        self.stop_timeout_s = stop_timeout_s
        self.popen: subprocess.Popen | None = None
        self.log_file = None
        self.starts = 0
        self.restarts = 0
        self.restart_times: list[float] = []
        self.last_exit: int | None = None
        self.next_start_at = 0.0
        self.started_at = 0.0
        self.given_up = False

    @property
    def pid(self) -> int:
        return self.popen.pid if self.popen else 0

    def running(self) -> bool:
        return self.popen is not None and self.popen.poll() is None

    def start(self) -> None:
        argv = self.argv_fn()
        log_path = self.sup.log_dir / f"{self.name}.log"
        self.log_file = open(log_path, "ab")
        self.log_file.write(f"\n===== {now_iso()} start: {' '.join(argv)}\n".encode())
        self.log_file.flush()
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0  # SW_HIDE: own (hidden) console so Ctrl+C can be delivered to it alone
        self.popen = subprocess.Popen(argv, cwd=str(REPO_ROOT), env=self.sup.child_env, stdin=subprocess.DEVNULL,
                                      stdout=self.log_file, stderr=subprocess.STDOUT,
                                      creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=si)
        assign_to_job(self.sup.job, self.popen)
        self.started_at = time.time()
        self.starts += 1
        self.sup.log(f"started {self.name} (pid {self.popen.pid})")

    def send_ctrl_c(self) -> bool:
        if not self.running():
            return False
        try:
            r = subprocess.run([sys.executable, "-c", CTRL_C_HELPER, str(self.popen.pid)], timeout=10,
                               creationflags=subprocess.DETACHED_PROCESS)
            return r.returncode == 0
        except Exception:
            return False

    def stop(self, timeout_s: float | None = None) -> None:
        if not self.popen:
            return
        timeout_s = self.stop_timeout_s if timeout_s is None else timeout_s
        if self.running():
            self.sup.log(f"stopping {self.name} (Ctrl+C)")
            self.send_ctrl_c()
            try:
                self.popen.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                self.sup.log(f"{self.name} did not exit after Ctrl+C, terminating")
                self.popen.terminate()
                try:
                    self.popen.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.popen.kill()
        self.last_exit = self.popen.poll()
        if self.log_file:
            self.log_file.close()
            self.log_file = None


# ---------------------------------------------------------------------------------------------
# Supervisor
# ---------------------------------------------------------------------------------------------
class Supervisor:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.mock = args.mock or args.smoke_test
        self.t0 = time.time()
        self.start_iso = now_iso()
        self.plan_path = Path(args.plan).resolve()
        self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.session = args.session or (dt.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + self.plan.get("name", "plan"))
        self.output_root = Path(args.output_root).resolve()
        self.session_dir = self.output_root / self.session
        self.log_dir = self.session_dir / "logs"
        self.bag_root = self.session_dir / "bags"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.sup_log = open(self.session_dir / "supervisor.log", "a", encoding="utf-8")
        self._log_lock = threading.Lock()
        self.events: list[tuple[str, str]] = []  # (time, message) for the report
        self.alerts: list[str] = []
        self.ac_restarts = 0
        self.ac_incidents: list[str] = []
        self.end_reason = "running"
        self.stop_requested = False
        self.bag_index = 0

        env = dict(os.environ)
        if self.mock:
            # Never the game's shared memory, never the lab's default ROS domain.
            env["AC_AUTONOMY_SHM_NAMESPACE"] = env.get("AC_AUTONOMY_SHM_NAMESPACE") or "supervisor_mock"
            if args.ros_domain_id is not None:
                env["ROS_DOMAIN_ID"] = str(args.ros_domain_id)
            elif env.get("ROS_DOMAIN_ID", LAB_DEFAULT_DOMAIN) == LAB_DEFAULT_DOMAIN:
                env["ROS_DOMAIN_ID"] = "44"
        else:
            if env.get("AC_AUTONOMY_SHM_NAMESPACE"):
                raise SystemExit("AC_AUTONOMY_SHM_NAMESPACE is set: the relay would not see the game. Unset it "
                                 "for a real run (it is only for mock/e2e runs).")
            if args.ros_domain_id is not None:
                env["ROS_DOMAIN_ID"] = str(args.ros_domain_id)
        self.child_env = env
        self.namespace = env.get("AC_AUTONOMY_SHM_NAMESPACE") if self.mock else None
        self.state_name = shm_state_name(self.namespace)

        # Game watch state (see watch_ac)
        self.ac_state = "unknown"
        self.ac_seen = False
        self.ac_pid = 0
        self.last_frame = None
        self.last_frame_change = time.time()
        self.absent_since: float | None = None
        self.absent_alerted = False
        self.incident: dict | None = None
        self.restart_proc: subprocess.Popen | None = None

        # Runner service calls are serialized (pause is always delivered before a later resume).
        self.calls: queue.Queue = queue.Queue()
        self.call_log: list[str] = []
        self.call_thread: threading.Thread | None = None
        self.job = None

        self.procs: dict[str, ManagedProc] = {}
        if self.mock:
            # mock_ac plays the game: restarted by watch_ac (like the game), not by the crash supervision.
            self.procs["mock_ac"] = ManagedProc(self, "mock_ac", self.mock_argv, restart=False, stop_timeout_s=5)
        if not args.reuse_relay:
            self.procs["ac_relay"] = ManagedProc(self, "ac_relay", self.relay_argv, stop_timeout_s=5)
        if not args.no_record:
            self.procs["recorder"] = ManagedProc(self, "recorder", self.recorder_argv, stop_timeout_s=20)
        if args.foxglove:
            self.procs["foxglove"] = ManagedProc(self, "foxglove", self.foxglove_argv, stop_timeout_s=5)
        self.procs["runner"] = ManagedProc(self, "runner", self.runner_argv, stop_timeout_s=45)

    # ---- logging ----
    def log(self, msg: str, alert: bool = False) -> None:
        line = f"[{now_iso()}] {'ALERT: ' if alert else ''}{msg}"
        with self._log_lock:  # also called from the service-call thread
            print(line, flush=True)
            self.sup_log.write(line + "\n")
            self.sup_log.flush()
            self.events.append((now_iso(), ("ALERT: " if alert else "") + msg))
            if alert:
                self.alerts.append(f"{now_iso()} {msg}")
                with (self.session_dir / "ALERT.txt").open("a", encoding="utf-8") as f:
                    f.write(f"{now_iso()} {msg}\n")
        if alert:
            if self.args.alert_cmd:
                try:
                    subprocess.Popen(self.args.alert_cmd, shell=True, env=dict(self.child_env, AC_LAB_ALERT=msg),
                                     creationflags=subprocess.CREATE_NO_WINDOW)
                except Exception as e:  # noqa: BLE001
                    print(f"alert command failed: {e}", flush=True)
            if self.args.popup and not self.args.smoke_test:
                threading.Thread(target=lambda: ctypes.windll.user32.MessageBoxW(
                    None, msg, "AC-Autonomy-Lab supervisor", 0x40030), daemon=True).start()

    # ---- argv builders ----
    def mock_argv(self) -> list[str]:
        argv = [str(INSTALL_LIB / "ac_relay" / "mock_ac.exe"), "--track", self.plan.get("track_id", "FSK-2026-Skidpad"),
                "--car", self.plan.get("car_id", "m17c"), "--tracks-dir", str(REPO_ROOT / "tracks"), "--hz", "100"]
        if self.args.mock_args:
            argv += self.args.mock_args.split()
        return argv

    def relay_argv(self) -> list[str]:
        return [str(INSTALL_LIB / "ac_relay" / "ac_relay.exe"), "--config", str(RELAY_CONFIG)]

    def recorder_argv(self) -> list[str]:
        self.bag_root.mkdir(parents=True, exist_ok=True)
        while True:  # ros2 bag refuses an existing output dir (recorder restarts, resumed sessions)
            self.bag_index += 1
            out = self.bag_root / f"bag_{self.bag_index:03d}"
            if not out.exists():
                break
        return ["ros2", "bag", "record", "-s", "mcap", "-o", str(out),
                "--max-bag-duration", str(int(self.args.bag_split_minutes * 60)), *RECORD_TOPICS]

    def foxglove_argv(self) -> list[str]:
        exe = shutil.which("foxglove_bridge")
        base = [exe] if exe else ["ros2", "run", "foxglove_bridge", "foxglove_bridge"]
        return base + (["--ros-args", "--params-file", str(FOXGLOVE_YAML)] if FOXGLOVE_YAML.exists() else [])

    def runner_argv(self) -> list[str]:
        argv = [str(INSTALL_LIB / "ac_experiments" / "experiment_runner.exe"), "--ros-args",
                "-p", f"plan:={self.plan_path}", "-p", f"session:={self.session}",
                "-p", f"output_root:={self.output_root}"]
        if self.args.allow_unvalidated_safe_area:
            argv += ["-p", "allow_unvalidated_safe_area:=true"]
        if self.runner_should_start_paused():
            argv += ["-p", "start_paused:=true"]
        return argv

    def runner_should_start_paused(self) -> bool:
        """A restarted runner resumes from runs.jsonl; keep it paused while the game is down, or when it was
        paused for a reason that needs a human (takeover, foreign arm, track mismatch, operator)."""
        if self.incident is not None:
            return True
        runner = self.procs.get("runner")
        if runner is None or runner.starts == 0:
            return False  # first start of this supervisor: a resumed session starts normally
        st = self.runner_status()
        return bool(st.get("paused")) and st.get("pause_reason", "") not in ("reset_failed", "too_many_failures")

    # ---- runner control through its services (serialized, never blocks the watch loop) ----
    def call_runner(self, service: str) -> None:
        self.calls.put(service)

    def _call_worker(self) -> None:
        # ros2cli in-process (single python process, so a timeout kill leaves nothing behind)
        code = "import sys; from ros2cli.cli import main; sys.exit(main())"
        while True:
            service = self.calls.get()
            if service is None:
                return
            argv = [sys.executable, "-c", code, "service", "call", f"/ac/experiment/{service}", "std_srvs/srv/Trigger"]
            try:
                r = subprocess.run(argv, cwd=str(REPO_ROOT), env=self.child_env, capture_output=True, text=True,
                                   timeout=60, creationflags=subprocess.CREATE_NO_WINDOW)
                ok = "success=True" in (r.stdout or "")
                msg = f"/ac/experiment/{service}: {'ok' if ok else 'not accepted'}"
            except subprocess.TimeoutExpired:
                msg = f"/ac/experiment/{service}: no answer within 60 s (runner down?)"
            except Exception as e:  # noqa: BLE001
                msg = f"/ac/experiment/{service}: {e}"
            self.call_log.append(msg)
            self.log(msg)

    def runner_status(self) -> dict:
        try:
            return json.loads((self.session_dir / "status.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    # ---- preflight ----
    def preflight(self) -> None:
        missing = [p for p in (INSTALL_LIB / "ac_relay" / "ac_relay.exe",
                               INSTALL_LIB / "ac_experiments" / "experiment_runner.exe") if not p.exists()]
        if self.mock:
            missing += [p for p in (INSTALL_LIB / "ac_relay" / "mock_ac.exe",) if not p.exists()]
        if missing:
            raise SystemExit("missing executables (run `pixi run build`): " + ", ".join(map(str, missing)))
        if not RELAY_CONFIG.exists():
            raise SystemExit(f"missing {RELAY_CONFIG} (run `pixi run configure`)")
        if not self.plan.get("safe_area_validated_in_game", False) and not self.args.allow_unvalidated_safe_area:
            raise SystemExit(f"plan {self.plan_path.name}: safe_area_validated_in_game is false. Validate the safe area "
                             "in-game first (docs/02_unattended_experiments.md) or pass --allow-unvalidated-safe-area.")
        if not self.mock and not self.args.reuse_relay and image_running("ac_relay.exe"):
            raise SystemExit("an ac_relay.exe is already running (launcher?). Close it, or pass --reuse-relay.")
        if not self.mock and image_running("baseline_driver_node.exe"):
            raise SystemExit("baseline_driver_node.exe is running: it would fight the experiment runner for the car.")
        if self.mock:
            hdr = read_state_header(self.state_name)
            if hdr and hdr["magic_ok"] and pid_alive(hdr["pid"]):
                raise SystemExit(f"another producer (pid {hdr['pid']}) already publishes on {self.state_name}")

    # ---- AC watch ----
    def read_ac(self) -> str:
        """Game state from the bridge's state mapping (read-only): running | hung | dead | absent."""
        now = time.time()
        hdr = read_state_header(self.state_name)
        alive = bool(hdr and hdr["magic_ok"] and pid_alive(hdr["pid"]))
        if not alive:
            return "dead" if self.ac_seen else "absent"
        if hdr["pid"] != self.ac_pid or hdr["frame_index"] != self.last_frame:
            self.ac_pid = hdr["pid"]
            self.last_frame = hdr["frame_index"]
            self.last_frame_change = now
        self.ac_seen = True
        if now - self.last_frame_change > self.args.ac_hang_timeout_s and not (hdr["flags"] & FLAG_PAUSED):
            return "hung"
        return "running"

    def watch_ac(self) -> None:
        now = time.time()
        state = self.read_ac()
        if state != self.ac_state:
            self.log(f"game state: {self.ac_state} -> {state}" + (f" (bridge pid {self.ac_pid})" if self.ac_pid else ""))
            if state in ("dead", "hung"):
                self.ac_incidents.append(f"{now_iso()} {state}")
            self.ac_state = state

        inc = self.incident
        if inc is None:
            if state == "running":
                self.absent_since = None
            elif state == "absent":
                self.absent_since = self.absent_since or now
                if now - self.absent_since > self.args.wait_for_ac_s and not self.absent_alerted:
                    self.absent_alerted = True
                    self.log(f"no Assetto Corsa bridge state for {self.args.wait_for_ac_s:.0f} s "
                             f"({self.state_name}); the runner waits", alert=True)
            elif state in ("dead", "hung"):
                st = self.runner_status()
                self.incident = {"kind": state, "t0": now, "pid": self.ac_pid, "restarting": False, "deadline": 0.0,
                                 "plan_was_paused": bool(st.get("paused") or st.get("pending_pause"))}
                self.call_runner("pause")
                if self.can_restart_ac():
                    self.restart_ac(state)
                else:
                    self.log(f"game {state}: plan paused. Restart the game, then resume with `pixi run exp-resume` "
                             "(or give the supervisor --ac-restart-cmd).", alert=True)
            return

        # An incident is open: wait for fresh frames.
        if state == "running" and now - self.last_frame_change < 2.0:
            self.incident = None
            self.restart_proc = None
            same_game = self.ac_pid == inc["pid"]
            if inc["plan_was_paused"]:
                self.log("game is back; the plan was already paused before the incident and stays paused")
            elif inc["restarting"] or (inc["kind"] == "hung" and same_game):
                self.log("game is back")
                self.resume_after_incident()
            else:
                self.log("game is back (restarted outside the supervisor): the plan stays paused, resume with "
                         "`pixi run exp-resume`", alert=True)
            return
        if inc["restarting"] and now > inc["deadline"]:
            if self.can_restart_ac():
                self.restart_ac("restart timed out")
            else:
                inc["restarting"] = False
                self.log("game restart failed / restart limit reached: the plan stays paused", alert=True)

    def resume_after_incident(self) -> None:
        st = self.runner_status()
        reason = st.get("pause_reason", "")
        if st.get("paused") and reason not in ("operator", "start_paused", ""):
            # e.g. a human takeover that happened around the incident: never auto-resume that.
            self.log(f"the plan is paused for '{reason}' (not by the supervisor): leaving it paused", alert=True)
            return
        self.log("resuming the plan")
        self.call_runner("resume")

    def can_restart_ac(self) -> bool:
        if self.ac_restarts >= self.args.max_ac_restarts:
            return False
        return self.mock or bool(self.args.ac_restart_cmd)

    def restart_ac(self, why: str) -> None:
        self.ac_restarts += 1
        self.log(f"restarting {'mock_ac' if self.mock else 'Assetto Corsa'} ({why}), attempt {self.ac_restarts}")
        if self.mock:
            mp = self.procs["mock_ac"]
            if mp.running():
                mp.popen.kill()
                mp.popen.wait(timeout=5)
            if mp.log_file:
                mp.log_file.close()
            mp.restarts += 1
            mp.start()
        else:
            for pid in image_running("acs.exe"):
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            time.sleep(3.0)
            # Not in the kill-on-close job: the game must survive a supervisor exit.
            self.restart_proc = subprocess.Popen(self.args.ac_restart_cmd, shell=True, cwd=str(REPO_ROOT),
                                                 creationflags=subprocess.CREATE_NO_WINDOW)
        if self.incident is not None:
            self.incident["restarting"] = True
            self.incident["deadline"] = time.time() + self.args.ac_restart_timeout_s

    # ---- process supervision ----
    def supervise_procs(self) -> None:
        now = time.time()
        for name, p in self.procs.items():
            if not p.restart or p.given_up or p.popen is None or p.running():
                continue
            if p.next_start_at == 0.0:
                code = p.popen.poll()
                p.last_exit = code
                if name == "runner":
                    st = self.runner_status()
                    if code == 0 and st.get("done"):
                        self.log(f"runner finished ({st.get('done_reason', 'done')})")
                        self.end_reason = f"plan {st.get('done_reason', 'done')}"
                        self.stop_requested = True
                        continue
                    if code == 2 and now - p.started_at < 30.0:
                        self.log("runner refused to start (configuration error, see logs/runner.log)", alert=True)
                        self.end_reason = "runner configuration error"
                        self.stop_requested = True
                        continue
                p.restart_times = [t for t in p.restart_times if now - t < 3600.0]
                if len(p.restart_times) >= self.args.max_restarts_per_hour:
                    p.given_up = True
                    self.log(f"{name} crashed {len(p.restart_times)} times within an hour: giving up", alert=True)
                    if name in ("runner", "ac_relay"):
                        self.end_reason = f"{name} keeps crashing"
                        self.stop_requested = True
                    continue
                backoff = min(60.0, 2.0 * (2 ** len(p.restart_times)))
                self.log(f"{name} exited with code {code}; restarting in {backoff:.0f} s", alert=(name != "recorder"))
                p.next_start_at = now + backoff
            elif now >= p.next_start_at:
                p.next_start_at = 0.0
                p.restarts += 1
                p.restart_times.append(now)
                if p.log_file:
                    p.log_file.close()
                    p.log_file = None
                p.start()

    # ---- main loop ----
    def run(self) -> int:
        self.preflight()
        keep_awake(True)
        self.job = make_kill_on_close_job()
        self.call_thread = threading.Thread(target=self._call_worker, daemon=True)
        self.call_thread.start()
        self.log(f"session {self.session} -> {self.session_dir}")
        self.log(f"plan {self.plan_path} | mock={self.mock} | ROS_DOMAIN_ID={self.child_env.get('ROS_DOMAIN_ID')}"
                 f" | state mapping {self.state_name}")
        if not self.plan.get("safe_area_validated_in_game", False):
            self.log("the plan's safe area is NOT validated in-game (--allow-unvalidated-safe-area)", alert=self.mock is False)
        try:
            order = ["mock_ac", "ac_relay", "recorder", "foxglove", "runner"]
            for name in order:
                if name in self.procs:
                    self.procs[name].start()
                    time.sleep(2.0 if name in ("mock_ac", "ac_relay") else 0.5)
            last_report = time.time()
            deadline = self.t0 + self.args.max_hours * 3600.0 if self.args.max_hours > 0 else float("inf")
            stop_sent_at = None
            while True:
                time.sleep(1.0)
                self.watch_ac()
                if not self.stop_requested:
                    self.supervise_procs()
                if time.time() > deadline and stop_sent_at is None:
                    self.log(f"max duration {self.args.max_hours} h reached: stopping the plan")
                    self.end_reason = "max duration reached"
                    self.stop_requested = True
                if self.stop_requested:
                    if stop_sent_at is None:
                        stop_sent_at = time.time()
                    break
                if time.time() - last_report > 600:
                    last_report = time.time()
                    self.write_report()
        except KeyboardInterrupt:
            self.log("Ctrl+C: stopping")
            self.end_reason = "stopped by user (Ctrl+C)"
        finally:
            self.shutdown()
            keep_awake(False)
        report = self.write_report()
        self.log(f"report: {report}")
        if self.args.smoke_test:
            return self.smoke_check()
        return 0 if not self.end_reason.startswith("runner configuration") else 2

    def shutdown(self) -> None:
        # The runner first (safe stop of the current run while the relay and the recorder still run).
        for name in ["runner", "recorder", "foxglove", "ac_relay", "mock_ac"]:
            p = self.procs.get(name)
            if p:
                p.stop()
        self.calls.put(None)
        if self.call_thread:
            self.call_thread.join(timeout=5)

    # ---- report ----
    def write_report(self) -> Path:
        path = self.session_dir / "REPORT.md"
        try:
            path.write_text(build_report(self), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            self.log(f"report failed: {e}")
        return path

    def smoke_check(self) -> int:
        runs = read_jsonl(self.session_dir / "runs.jsonl")
        st = self.runner_status()
        problems = []
        if not runs:
            problems.append("no runs in runs.jsonl")
        # "interrupted" runs (stale state, lease timeout) do not count as attempts and are re-run;
        # anything else that is not ok is a failure.
        if any(r.get("status") not in ("ok", "interrupted") for r in runs) or not any(r.get("status") == "ok" for r in runs):
            problems.append("not all runs ok: " + ", ".join(f"{r.get('maneuver')}={r.get('status')}" for r in runs))
        if not st.get("done"):
            problems.append("status.json does not report done")
        if not (self.session_dir / "REPORT.md").exists():
            problems.append("REPORT.md missing")
        if "recorder" in self.procs and not list(self.bag_root.rglob("*.mcap")):
            problems.append("no MCAP file recorded")
        if problems:
            print("SMOKE TEST FAILED: " + "; ".join(problems), flush=True)
            return 1
        n_int = sum(1 for r in runs if r.get("status") == "interrupted")
        print(f"SMOKE TEST OK: {len(runs) - n_int} runs ok ({n_int} interrupted and re-run), "
              f"report + MCAP written in {self.session_dir}", flush=True)
        return 0


def read_jsonl(path: Path) -> list[dict]:
    out = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    except FileNotFoundError:
        pass
    return out


def fmt_duration(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h {(s % 3600) // 60:02d}m {s % 60:02d}s"


def build_report(sup: Supervisor) -> str:
    runs = read_jsonl(sup.session_dir / "runs.jsonl")
    events = read_jsonl(sup.session_dir / "events.jsonl")
    st = sup.runner_status()
    lines: list[str] = []
    add = lines.append
    add(f"# Unattended experiment report: {sup.session}")
    add("")
    add(f"- Plan: `{sup.plan_path.relative_to(REPO_ROOT) if sup.plan_path.is_relative_to(REPO_ROOT) else sup.plan_path}`"
        f" ({sup.plan.get('track_id', '?')}, {sup.plan.get('car_id', '?')})")
    add(f"- Mode: {'MOCK (mock_ac)' if sup.mock else 'Assetto Corsa'}")
    add(f"- Started: {sup.start_iso}, report written: {now_iso()}, runtime {fmt_duration(time.time() - sup.t0)}")
    add(f"- End: {sup.end_reason}")
    add(f"- Runner: phase {st.get('phase', '?')}, pass {st.get('pass', '?')}"
        + (f", paused ({st.get('pause_reason')})" if st.get("paused") else ""))
    if not sup.plan.get("safe_area_validated_in_game", False):
        add("- **Safe area not validated in-game** (run with --allow-unvalidated-safe-area)")
    add("")

    statuses = ["ok", "aborted", "interrupted", "takeover", "reset_failed", "invalid"]
    per: dict[str, dict[str, int]] = {}
    for r in runs:
        per.setdefault(r.get("maneuver", "?"), {}).setdefault(r.get("status", "?"), 0)
        per[r.get("maneuver", "?")][r.get("status", "?")] += 1
    add("## Runs per maneuver")
    add("")
    add("| maneuver | " + " | ".join(statuses) + " |")
    add("|---|" + "---:|" * len(statuses))
    for m, c in sorted(per.items()):
        add(f"| {m} | " + " | ".join(str(c.get(s, 0)) for s in statuses) + " |")
    tot = {s: sum(c.get(s, 0) for c in per.values()) for s in statuses}
    add("| **total** | " + " | ".join(f"**{tot[s]}**" for s in statuses) + " |")
    add("")

    reasons: dict[str, int] = {}
    for r in runs:
        if r.get("status") not in ("ok",) and r.get("reason"):
            key = f"{r.get('status')}: {r.get('reason')}"
            reasons[key] = reasons.get(key, 0) + 1
    add("## Abort / interruption reasons")
    add("")
    if reasons:
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            add(f"- {k}: {v}")
    else:
        add("- none")
    add("")

    add("## Resets")
    add("")
    worked: dict[str, int] = {}
    for r in runs:
        m = (r.get("reset") or {}).get("method") or "(none)"
        worked[m] = worked.get(m, 0) + 1
    add("Method that produced the run's start state: " + ", ".join(f"{k} x{v}" for k, v in sorted(worked.items())))
    add("")
    methods = st.get("reset_methods", {})
    if methods:
        add("| method | attempts | ok | failed | not available | disabled |")
        add("|---|---:|---:|---:|---:|---|")
        for k, v in methods.items():
            dis = f"yes ({v.get('disabled_reason')})" if v.get("disabled") else "no"
            add(f"| {k} | {v.get('attempts', 0)} | {v.get('ok', 0)} | {v.get('failed', 0)} | {v.get('not_available', 0)} | {dis} |")
        add("")
    caps = st.get("capabilities", {})
    if caps:
        add(f"CSP capability probe: present={caps.get('present')}, mask={caps.get('mask')}, "
            f"physics.allowed={caps.get('physics_allowed')}, isCarResetAllowed={caps.get('reset_allowed')}")
        add("")

    disarms: dict[str, int] = {}
    for r in runs:
        if r.get("disarm_reason"):
            disarms[r["disarm_reason"]] = disarms.get(r["disarm_reason"], 0) + 1
    add("## Unexpected disarms")
    add("")
    add(", ".join(f"{k} x{v}" for k, v in sorted(disarms.items())) if disarms else "none")
    add("")

    add("## Pauses")
    add("")
    pauses = [e for e in events if e.get("event") in ("paused", "resumed", "auto_resume")]
    if pauses:
        for e in pauses:
            add(f"- {e.get('wall_time', '')} {e.get('event')}: {e.get('reason', '')}")
    else:
        add("- none")
    add("")

    add("## Processes")
    add("")
    add("| process | starts | restarts | last exit |")
    add("|---|---:|---:|---|")
    for name, p in sup.procs.items():
        add(f"| {name} | {p.starts} | {p.restarts} | {p.last_exit if p.last_exit is not None else ('running' if p.running() else '-')} |")
    add("")
    add(f"Game incidents: {', '.join(sup.ac_incidents) if sup.ac_incidents else 'none'}; game restarts: {sup.ac_restarts}")
    add("")
    if sup.alerts:
        add("## Alerts")
        add("")
        for a in sup.alerts:
            add(f"- {a}")
        add("")

    add("## Data files")
    add("")
    files = []
    for f in sorted(sup.session_dir.rglob("*")):
        if f.is_file() and f.name != "REPORT.md":
            files.append(f)
    for f in files:
        size = f.stat().st_size
        add(f"- `{f.relative_to(sup.session_dir)}` ({size / 1e6:.1f} MB)" if size > 1e5 else
            f"- `{f.relative_to(sup.session_dir)}` ({size} B)")
    add("")
    add("Slice the MCAP with the `/ac/experiment/event` markers (excite_start / excite_end per run_id); "
        "runs.jsonl holds the parameters, reset details and the excitation window (stamp_*_ns, frame_index_*).")
    add("")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(DEFAULT_PLAN), help="experiment plan JSON")
    ap.add_argument("--session", default="", help="session name (default: <timestamp>_<plan>); reuse to resume")
    ap.add_argument("--output-root", default=str(DEFAULT_OUTPUT))
    ap.add_argument("--mock", action="store_true", help="use mock_ac (isolated ROS domain + shared-memory namespace)")
    ap.add_argument("--mock-args", default="", help="extra mock_ac arguments, e.g. \"--freeze-after-s 60\"")
    ap.add_argument("--smoke-test", action="store_true", help="mock run of a short plan + result checks (exit code)")
    ap.add_argument("--allow-unvalidated-safe-area", action="store_true")
    ap.add_argument("--max-hours", type=float, default=10.0, help="stop the plan after this long (0 = no limit)")
    ap.add_argument("--foxglove", action=argparse.BooleanOptionalAction, default=None,
                    help="start foxglove_bridge (default: on for real runs, off for mock)")
    ap.add_argument("--no-record", action="store_true", help="do not record MCAP")
    ap.add_argument("--bag-split-minutes", type=float, default=15.0)
    ap.add_argument("--reuse-relay", action="store_true", help="use an ac_relay that is already running")
    ap.add_argument("--ros-domain-id", type=int, default=None)
    ap.add_argument("--ac-hang-timeout-s", type=float, default=30.0, help="state frames not advancing -> game hung")
    ap.add_argument("--wait-for-ac-s", type=float, default=600.0, help="alert if the game is not running after this")
    ap.add_argument("--ac-restart-cmd", default="", help="shell command that starts AC into the session "
                    "(e.g. a Content Manager shortcut); without it a dead/hung game only pauses + alerts")
    ap.add_argument("--ac-restart-timeout-s", type=float, default=300.0)
    ap.add_argument("--max-ac-restarts", type=int, default=5)
    ap.add_argument("--max-restarts-per-hour", type=int, default=10)
    ap.add_argument("--alert-cmd", default="", help="shell command run on alerts (message in %%AC_LAB_ALERT%%)")
    ap.add_argument("--popup", action=argparse.BooleanOptionalAction, default=True, help="message box on alerts")
    args = ap.parse_args(argv)
    if args.smoke_test:
        args.mock = True
        if args.max_hours == 10.0:
            args.max_hours = 0.1
    if args.foxglove is None:
        args.foxglove = not args.mock
    return args


SMOKE_SKIP_CODE = 77  # CTest SKIP_RETURN_CODE for supervisor_mock_smoke_test


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    sup = Supervisor(args)
    if args.smoke_test:
        track_id = sup.plan.get("track_id", "FSK-2026-Skidpad")
        if not (REPO_ROOT / "tracks" / f"{track_id}.json").exists():
            print(f"[SKIP] tracks/{track_id}.json not installed (see tracks/README.md)")
            return SMOKE_SKIP_CODE
    return sup.run()


if __name__ == "__main__":
    sys.exit(main())
