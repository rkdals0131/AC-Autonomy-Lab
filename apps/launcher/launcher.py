"""Windows launcher for AC-Autonomy-Lab (ac_relay, foxglove_bridge, optional baseline_driver/mock_ac/MCAP)."""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = REPO_ROOT / "bridge" / "config" / "bridge.local.json"
FOXGLOVE_YAML = REPO_ROOT / "bridge" / "config" / "foxglove.yaml"
PRESETS_DIR = REPO_ROOT / "bridge" / "presets"

STATE_TOPICS = [
    "/clock",
    "/tf",
    "/tf_static",
    "/ac/vehicle/state",
    "/ac/wheels/state",
    "/ac/wheels/odometry",
    "/ac/imu/data_raw",
    "/ac/gnss/fix",
    "/ac/gnss/vel",
    "/ac/ground_truth/ego/pose",
    "/ac/ground_truth/ego/odom",
    "/ac/ground_truth/cones",
    "/ac/sensing/cones",
    "/ac/drive/state",
    "/ac/drive/command",
    "/ac/sensors/config",
]


def clean_stale_fastdds_shm() -> int:
    shm_dir = Path(r"C:\ProgramData\eprosima\fastrtps_interprocess")
    removed = 0
    if not shm_dir.is_dir():
        return 0
    for f in shm_dir.glob("fastrtps_*"):
        try:
            f.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def exe_path(pkg: str, name: str) -> Path:
    return REPO_ROOT / "ros2" / "install" / "lib" / pkg / name


class StackManager:
    def __init__(self) -> None:
        self.procs: list[tuple[str, subprocess.Popen]] = []
        self.log_dir: Path | None = None

    def start(
        self,
        preset: str,
        enable_foxglove: bool = True,
        enable_driver: bool = False,
        pose_source: str = "gnss_imu",
        auto_arm: bool = False,
        enable_mock: bool = False,
        mock_track: str = "FSK-2026-Endurance",
        record_mcap: bool = False,
    ) -> None:
        self.stop()
        clean_stale_fastdds_shm()

        # Update preset in bridge.local.json
        cfg = {}
        if CONFIG_PATH.exists():
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        cfg["preset"] = preset
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_dir = REPO_ROOT / "bridge" / "recordings" / "logs" / ts
        self.log_dir.mkdir(parents=True, exist_ok=True)

        def spawn(label: str, args: list[str]) -> None:
            log_file = open(self.log_dir / f"{label}.log", "w", encoding="utf-8")
            p = subprocess.Popen(
                args,
                cwd=str(REPO_ROOT),
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            self.procs.append((label, p))

        if enable_mock:
            car_id = "m17c"
            preset_file = PRESETS_DIR / f"{preset}.json"
            if preset_file.exists():
                car_id = json.loads(preset_file.read_text(encoding="utf-8")).get("car_id", "m17c")
                if car_id == "*":
                    car_id = "m17c"
            spawn(
                "mock_ac",
                [
                    str(exe_path("ac_relay", "mock_ac.exe")),
                    "--track",
                    mock_track,
                    "--car",
                    car_id,
                    "--tracks-dir",
                    str(REPO_ROOT / "tracks"),
                ],
            )

        spawn(
            "ac_relay",
            [str(exe_path("ac_relay", "ac_relay.exe")), "--config", str(CONFIG_PATH)],
        )

        if enable_foxglove:
            fg_exe = shutil.which("foxglove_bridge")
            if fg_exe:
                spawn(
                    "foxglove_bridge",
                    [fg_exe, "--ros-args", "--params-file", str(FOXGLOVE_YAML)],
                )
            else:
                spawn(
                    "foxglove_bridge",
                    [
                        "ros2",
                        "run",
                        "foxglove_bridge",
                        "foxglove_bridge",
                        "--ros-args",
                        "--params-file",
                        str(FOXGLOVE_YAML),
                    ],
                )

        if enable_driver:
            spawn(
                "baseline_driver",
                [
                    str(exe_path("ac_autonomy", "baseline_driver_node.exe")),
                    "--ros-args",
                    "-p",
                    f"pose_source:={pose_source}",
                    "-p",
                    f"auto_arm:={'true' if auto_arm else 'false'}",
                ],
            )

        if record_mcap:
            bag_dir = REPO_ROOT / "bridge" / "recordings" / f"run_{ts}" / "bag"
            bag_dir.parent.mkdir(parents=True, exist_ok=True)
            spawn(
                "rosbag2",
                ["ros2", "bag", "record", "-s", "mcap", "--storage-preset-profile", "zstd_fast", "-o", str(bag_dir),
                 *STATE_TOPICS],
            )

    def stop(self) -> None:
        for _, p in reversed(self.procs):
            if p.poll() is None:
                p.terminate()
        for _, p in reversed(self.procs):
            try:
                p.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                p.kill()
        self.procs.clear()


def run_gui() -> int:
    import tkinter as tk
    from tkinter import ttk

    mgr = StackManager()
    root = tk.Tk()
    root.title("AC-Autonomy-Lab Launcher")
    root.geometry("420x360")
    root.resizable(False, False)

    presets = sorted(p.stem for p in PRESETS_DIR.glob("*.json"))
    preset_var = tk.StringVar(value="fsk_e_m17c" if "fsk_e_m17c" in presets else presets[0])
    foxglove_var = tk.BooleanVar(value=True)
    driver_var = tk.BooleanVar(value=False)
    pose_var = tk.StringVar(value="gnss_imu")
    auto_arm_var = tk.BooleanVar(value=False)
    mock_var = tk.BooleanVar(value=False)
    mock_track_var = tk.StringVar(value="FSK-2026-Endurance")
    mcap_var = tk.BooleanVar(value=False)
    status_var = tk.StringVar(value="Stopped | Foxglove: ws://127.0.0.1:8765")

    frm = ttk.Frame(root, padding=12)
    frm.pack(fill=tk.BOTH, expand=True)

    ttk.Label(frm, text="Vehicle & Sensor Rig Preset:").grid(row=0, column=0, sticky="w", pady=3)
    ttk.Combobox(frm, textvariable=preset_var, values=presets, state="readonly", width=22).grid(row=0, column=1, sticky="ew")

    ttk.Checkbutton(frm, text="Foxglove Bridge (ws://127.0.0.1:8765)", variable=foxglove_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=3)
    ttk.Checkbutton(frm, text="Record MCAP (State/IMU/GNSS/Cones)", variable=mcap_var).grid(row=2, column=0, columnspan=2, sticky="w", pady=3)
    ttk.Separator(frm).grid(row=3, column=0, columnspan=2, sticky="ew", pady=6)

    ttk.Checkbutton(frm, text="Baseline Driver Node", variable=driver_var).grid(row=4, column=0, sticky="w", pady=3)
    ttk.Combobox(frm, textvariable=pose_var, values=["gnss_imu", "gt"], state="readonly", width=12).grid(row=4, column=1, sticky="e")
    ttk.Checkbutton(frm, text="Auto-Arm Drive-by-Wire (F11 Panic)", variable=auto_arm_var).grid(row=5, column=0, columnspan=2, sticky="w", pady=3)
    ttk.Separator(frm).grid(row=6, column=0, columnspan=2, sticky="ew", pady=6)

    ttk.Checkbutton(frm, text="Offline Mock AC Simulator (No Steam)", variable=mock_var).grid(row=7, column=0, columnspan=2, sticky="w", pady=3)
    ttk.Combobox(frm, textvariable=mock_track_var, values=["FSK-2026-Endurance", "FSK-2026-Skidpad"], state="readonly", width=22).grid(row=8, column=1, sticky="ew")
    ttk.Label(frm, text="Mock Track:").grid(row=8, column=0, sticky="w")

    running = {"active": False}

    def toggle() -> None:
        if not running["active"]:
            mgr.start(
                preset=preset_var.get(),
                enable_foxglove=foxglove_var.get(),
                enable_driver=driver_var.get(),
                pose_source=pose_var.get(),
                auto_arm=auto_arm_var.get(),
                enable_mock=mock_var.get(),
                mock_track=mock_track_var.get(),
                record_mcap=mcap_var.get(),
            )
            running["active"] = True
            btn.config(text="Stop Stack")
            status_var.set(f"Running ({preset_var.get()}) | Logs: {mgr.log_dir.name if mgr.log_dir else ''}")
        else:
            mgr.stop()
            running["active"] = False
            btn.config(text="Start Stack")
            status_var.set("Stopped")

    btn = ttk.Button(frm, text="Start Stack", command=toggle)
    btn.grid(row=9, column=0, columnspan=2, sticky="ew", pady=12)
    ttk.Label(frm, textvariable=status_var, foreground="#335").grid(row=10, column=0, columnspan=2, sticky="w")

    def on_close() -> None:
        mgr.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="AC-Autonomy-Lab Launcher")
    parser.add_argument("--headless", action="store_true", help="Run without Tk GUI")
    parser.add_argument("--preset", default="fsk_e_m17c")
    parser.add_argument("--no-foxglove", action="store_true")
    parser.add_argument("--driver", action="store_true")
    parser.add_argument("--pose-source", default="gnss_imu", choices=["gnss_imu", "gt"])
    parser.add_argument("--auto-arm", action="store_true")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--mock-track", default="FSK-2026-Endurance")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()

    if not args.headless:
        return run_gui()

    mgr = StackManager()
    stop_flag = {"stop": False}

    def handle_sig(signum, frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    mgr.start(
        preset=args.preset,
        enable_foxglove=not args.no_foxglove,
        enable_driver=args.driver,
        pose_source=args.pose_source,
        auto_arm=args.auto_arm,
        enable_mock=args.mock,
        mock_track=args.mock_track,
        record_mcap=args.record,
    )
    print(f"[launcher] Running headless (preset={args.preset}, logs={mgr.log_dir}). Ctrl+C to stop.")
    try:
        while not stop_flag["stop"]:
            time.sleep(0.25)
    finally:
        mgr.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
