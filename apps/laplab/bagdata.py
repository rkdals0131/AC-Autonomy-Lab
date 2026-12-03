"""Convert a ros2 bag (MCAP or sqlite3) of the relay's topics into frame-aligned numpy arrays for dynamics identification.

  pixi run python apps/laplab/bagdata.py bridge/recordings/bags/<bag> [-o out.npz] [--runs <runs.jsonl> ...]

One row per ground-truth frame (/ac/ground_truth/ego/odom), joined by header stamp with /ac/vehicle/state and
/ac/wheels/state. The last /ac/drive/command and /ac/drive/state received before the frame are attached (the
command that was being applied). The bag is opened read-only, so a bag that is still being recorded can be read.
Storage: MCAP (any chunk compression, e.g. the zstd_fast preset the recorders use) through rosbag2_py, or the older
sqlite3 .db3 directly; picked from metadata.yaml or, without it (bag still recording / recorder killed), from the
files present. A bag directory is read file by file in split order (_0, _1, ..., _10), so no metadata.yaml is needed.
Needs the ROS environment (message deserialization); the output .npz does not.
--runs (maneuvers.py runs.jsonl files) adds `man_kind`: the maneuver kind of each frame inside a run's sim-time
window ('' elsewhere); dynfit.py uses it to tell maneuvers from tuning laps.
"""
from __future__ import annotations

import argparse
import bisect
import math
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _stamp(h) -> float:
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def _split_index(p: Path) -> tuple[int, str]:
    m = re.search(r"_(\d+)$", p.stem)
    return (int(m.group(1)) if m else -1, p.name)


def bag_files(path: Path) -> list[Path]:
    """The storage files of a bag directory in split order, or [path] for a single .mcap/.db3 file."""
    if not path.is_dir():
        if not path.exists():
            raise FileNotFoundError(path)
        return [path]
    exts = (".mcap", ".db3")
    meta = path / "metadata.yaml"
    if meta.exists():
        m = re.search(r"storage_identifier:\s*(\w+)", meta.read_text(encoding="utf-8", errors="replace"))
        if m and m.group(1) in ("mcap", "sqlite3"):
            exts = (".mcap",) if m.group(1) == "mcap" else (".db3",)
    for ext in exts:
        files = sorted(path.glob("*" + ext), key=_split_index)
        if files:
            return files
    raise FileNotFoundError(f"no .mcap or .db3 in {path}")


def _read_db3(f: Path, topics: list[str]) -> list[tuple[str, int, bytes]]:
    """(topic, receive stamp ns, serialized data) of one sqlite3 file, in timestamp order."""
    con = sqlite3.connect(f"file:{f.as_posix()}?mode=ro", uri=True)
    try:
        ids = {i: n for i, n in con.execute("select id, name from topics") if n in topics}
        return [(ids[tid], ts, data) for tid, ts, data in
                con.execute("select topic_id, timestamp, data from messages order by timestamp") if tid in ids]
    finally:
        con.close()


def _read_mcap(f: Path, topics: list[str]) -> list[tuple[str, int, bytes]]:
    """Same for one MCAP file through rosbag2_py (the storage plugin decompresses the chunks). A file that is still
    being written has no message index yet and is read in file order, so the rows are sorted by receive stamp here."""
    import rosbag2_py
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(f), storage_id="mcap"), rosbag2_py.ConverterOptions("", ""))
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    rows = []
    while reader.has_next():
        n, data, ts = reader.read_next()
        rows.append((n, ts, data))
    del reader
    rows.sort(key=lambda r: r[1])
    return rows


def read_bag(path: Path) -> dict[str, np.ndarray]:
    from rclpy.serialization import deserialize_message
    from ac_msgs.msg import DriveCommand, DriveState, VehicleState, WheelState
    from nav_msgs.msg import Odometry

    names = {"/ac/ground_truth/ego/odom": ("odom", Odometry), "/ac/vehicle/state": ("vs", VehicleState),
             "/ac/wheels/state": ("wheels", WheelState), "/ac/drive/command": ("cmd", DriveCommand),
             "/ac/drive/state": ("ds", DriveState)}
    msgs: dict[str, list] = {"odom": [], "vs": [], "wheels": [], "cmd": [], "ds": []}
    for f in bag_files(Path(path)):
        rows = _read_mcap(f, list(names)) if f.suffix == ".mcap" else _read_db3(f, list(names))
        for n, ts, data in rows:
            key, typ = names[n]
            try:
                msgs[key].append((ts * 1e-9, deserialize_message(data, typ)))
            except Exception:  # noqa: BLE001 - a row being written while we read
                pass

    vs_by = {round(_stamp(m.header), 4): m for _, m in msgs["vs"]}
    wh_by = {round(_stamp(m.header), 4): m for _, m in msgs["wheels"]}
    cmd_t = [t for t, _ in msgs["cmd"]]
    ds_t = [t for t, _ in msgs["ds"]]
    rows = []
    for t_rx, m in msgs["odom"]:
        st = round(_stamp(m.header), 4)
        vs, w = vs_by.get(st), wh_by.get(st)
        if vs is None or w is None:
            continue
        i = bisect.bisect_right(cmd_t, t_rx) - 1
        c = msgs["cmd"][i][1] if i >= 0 else None
        j = bisect.bisect_right(ds_t, t_rx) - 1
        d = msgs["ds"][j][1] if j >= 0 else None
        tw = m.twist.twist
        rows.append((st, t_rx, m.pose.pose.position.x, m.pose.pose.position.y, _yaw(m.pose.pose.orientation),
                     tw.linear.x, tw.linear.y, tw.angular.z, vs, w, c, d, t_rx - (msgs["cmd"][i][0] if i >= 0 else -1e9)))
    if not rows:
        raise RuntimeError("no aligned frames")

    out: dict[str, np.ndarray] = {}
    col = lambda k: np.array([r[k] for r in rows], dtype=float)  # noqa: E731
    out["t"], out["t_rx"], out["x"], out["y"], out["yaw"] = col(0), col(1), col(2), col(3), col(4)
    out["vx"], out["vy"], out["r"] = col(5), col(6), col(7)
    vsl = [r[8] for r in rows]
    out["paused"] = np.array([v.paused for v in vsl], dtype=bool)
    out["steer_deg"] = np.array([v.steering_deg_applied for v in vsl])
    out["throttle"] = np.array([v.throttle_applied for v in vsl])
    out["brake"] = np.array([v.brake_applied for v in vsl])
    out["gear"] = np.array([v.gear for v in vsl])
    out["rpm"] = np.array([v.rpm for v in vsl])
    out["acc"] = np.array([list(v.acceleration_base_mps2) for v in vsl])
    out["vel_base"] = np.array([list(v.velocity_base_mps) for v in vsl])
    out["omega_base"] = np.array([list(v.angular_velocity_base_radps) for v in vsl])
    out["drive_torque"] = np.array([v.drivetrain_torque_nm for v in vsl])
    wl = [r[9] for r in rows]
    for f in ("angular_velocity_radps", "steering_angle_rad", "loaded_radius_m", "suspension_travel_m", "load_n",
              "slip_angle_deg", "slip_ratio", "fx", "fy", "mz", "surface_grip"):
        out["w_" + f] = np.array([list(getattr(w, f)) for w in wl])
    cl = [r[10] for r in rows]
    out["cmd_steer"] = np.array([c.steering if c else np.nan for c in cl])
    out["cmd_throttle"] = np.array([c.throttle if c else np.nan for c in cl])
    out["cmd_brake"] = np.array([c.brake if c else np.nan for c in cl])
    out["cmd_age"] = col(12)
    dl = [r[11] for r in rows]
    out["armed"] = np.array([bool(d.armed) if d else False for d in dl])
    out["epoch"] = np.array([int(d.epoch) if d else 0 for d in dl])
    return out


def label_runs(t: np.ndarray, runs_files: list[str]) -> np.ndarray:
    """Per-frame maneuver kind from maneuvers.py runs.jsonl (sim-time windows t0..t_stopped)."""
    import json
    lab = np.full(len(t), "", dtype="<U16")
    for f in runs_files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            lab[(t >= r["t0"] - 1e-3) & (t <= r.get("t_stopped", r["t_end"]) + 1e-3)] = r["kind"]
    return lab


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", help="bag directory, .mcap or .db3 file")
    ap.add_argument("-o", "--output", default="", help="output .npz (default: <bag>.npz next to the bag)")
    ap.add_argument("--runs", nargs="*", default=[], help="maneuvers.py runs.jsonl files: adds man_kind")
    a = ap.parse_args(argv)
    d = read_bag(Path(a.bag))
    if a.runs:
        d["man_kind"] = label_runs(d["t"], a.runs)
    out = Path(a.output) if a.output else Path(a.bag).with_suffix(".npz")
    np.savez_compressed(out, **d)
    dt = np.diff(d["t"])
    print(f"{out}: {len(d['t'])} frames, {d['t'][-1] - d['t'][0]:.0f} s sim, armed {d['armed'].mean():.0%}, "
          f"frame dt median {np.median(dt) * 1000:.1f} ms (p95 {np.percentile(dt, 95) * 1000:.1f})"
          + (f", maneuver frames {int((d['man_kind'] != '').sum())}" if "man_kind" in d else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
