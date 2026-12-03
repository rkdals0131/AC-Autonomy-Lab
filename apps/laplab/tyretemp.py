"""Tyre temperature / pressure side channel: AC's own physics shared memory (`Local\\acpmf_physics`, the public
SPageFilePhysics layout of the AC shared-memory interface) sampled next to the relay, merged into bagdata npz by
wall clock.

The relay (ac_relay_node, ac_ipc_layout.hpp) does not carry tyre temperatures or pressures; adding them there means
an ABI change of the CSP app and the relay. This sampler only reads the game's standard shared memory, so it needs
neither. Timing: each sample gets the wall clock (time.time()); bagdata's `t_rx` is the bag receive wall clock of
the same machine, so the merge interpolates onto t_rx. The relay is 1 kHz, temperatures change over seconds; the
merge checks the alignment by the wheel angular speeds both sources carry (lag estimate, `merge_info`).

  pixi run python apps/laplab/tyretemp.py check                                   # one read: layout sanity
  pixi run python apps/laplab/tyretemp.py record --out <dir> [--hz 20] [--seconds 0] [--until-file <f>]
  pixi run python apps/laplab/tyretemp.py merge <npz...> --samples <dir> [--inplace]

campaign.py --tyre-temp runs the sampler for the whole campaign (<session>/tyretemp/) and its post-step merges it.
Channels added to an npz (per wheel FL, FR, RL, RR): tyre_core_c, tyre_inner_c, tyre_mid_c, tyre_outer_c (deg C),
tyre_press (the game's pressure unit, psi), tyre_wear; air_temp_c, road_temp_c; NaN where no sample is within
--max-gap-s.
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import threading
import time
from pathlib import Path

import numpy as np

MAP_NAME = "Local\\acpmf_physics"
F4 = ctypes.c_float * 4


class Physics(ctypes.Structure):
    """The leading part of AC's SPageFilePhysics (public shared-memory interface), up to the tread temperatures."""
    _pack_ = 4
    _fields_ = [
        ("packetId", ctypes.c_int32), ("gas", ctypes.c_float), ("brake", ctypes.c_float), ("fuel", ctypes.c_float),
        ("gear", ctypes.c_int32), ("rpms", ctypes.c_int32), ("steerAngle", ctypes.c_float),
        ("speedKmh", ctypes.c_float), ("velocity", ctypes.c_float * 3), ("accG", ctypes.c_float * 3),
        ("wheelSlip", F4), ("wheelLoad", F4), ("wheelsPressure", F4), ("wheelAngularSpeed", F4), ("tyreWear", F4),
        ("tyreDirtyLevel", F4), ("tyreCoreTemperature", F4), ("camberRAD", F4), ("suspensionTravel", F4),
        ("drs", ctypes.c_float), ("tc", ctypes.c_float), ("heading", ctypes.c_float), ("pitch", ctypes.c_float),
        ("roll", ctypes.c_float), ("cgHeight", ctypes.c_float), ("carDamage", ctypes.c_float * 5),
        ("numberOfTyresOut", ctypes.c_int32), ("pitLimiterOn", ctypes.c_int32), ("abs", ctypes.c_float),
        ("kersCharge", ctypes.c_float), ("kersInput", ctypes.c_float), ("autoShifterOn", ctypes.c_int32),
        ("rideHeight", ctypes.c_float * 2), ("turboBoost", ctypes.c_float), ("ballast", ctypes.c_float),
        ("airDensity", ctypes.c_float), ("airTemp", ctypes.c_float), ("roadTemp", ctypes.c_float),
        ("localAngularVel", ctypes.c_float * 3), ("finalFF", ctypes.c_float), ("performanceMeter", ctypes.c_float),
        ("engineBrake", ctypes.c_int32), ("ersRecoveryLevel", ctypes.c_int32), ("ersPowerLevel", ctypes.c_int32),
        ("ersHeatCharging", ctypes.c_int32), ("ersIsCharging", ctypes.c_int32), ("kersCurrentKJ", ctypes.c_float),
        ("drsAvailable", ctypes.c_int32), ("drsEnabled", ctypes.c_int32), ("brakeTemp", F4),
        ("clutch", ctypes.c_float), ("tyreTempI", F4), ("tyreTempM", F4), ("tyreTempO", F4),
    ]


# sample columns: name -> (Physics field, width)
COLUMNS = {"packet": ("packetId", 1), "speed_kmh": ("speedKmh", 1), "load": ("wheelLoad", 4),
           "omega": ("wheelAngularSpeed", 4), "press": ("wheelsPressure", 4), "core": ("tyreCoreTemperature", 4),
           "inner": ("tyreTempI", 4), "mid": ("tyreTempM", 4), "outer": ("tyreTempO", 4), "wear": ("tyreWear", 4),
           "air": ("airTemp", 1), "road": ("roadTemp", 1), "brake_temp": ("brakeTemp", 4)}
MERGED = {"tyre_core_c": "core", "tyre_inner_c": "inner", "tyre_mid_c": "mid", "tyre_outer_c": "outer",
          "tyre_press": "press", "tyre_wear": "wear", "air_temp_c": "air", "road_temp_c": "road"}


class PhysicsMap:
    """Read-only view of the game's physics page. Raises OSError when the game is not running (no mapping)."""

    def __init__(self, name: str = MAP_NAME):
        if sys.platform != "win32":
            raise OSError("AC shared memory needs Windows")
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenFileMappingW.restype = ctypes.c_void_p
        k32.OpenFileMappingW.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_wchar_p]
        k32.MapViewOfFile.restype = ctypes.c_void_p
        k32.MapViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t]
        k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
        k32.CloseHandle.argtypes = [ctypes.c_void_p]
        self.k32 = k32
        self.h = k32.OpenFileMappingW(0x0004, 0, name)          # FILE_MAP_READ; fails if the game has no mapping
        if not self.h:
            raise OSError(f"no shared memory {name!r} (is the game running?)")
        self.view = k32.MapViewOfFile(self.h, 0x0004, 0, 0, ctypes.sizeof(Physics))
        if not self.view:
            k32.CloseHandle(self.h)
            raise OSError("MapViewOfFile failed")

    def read(self) -> Physics:
        p = Physics()
        ctypes.memmove(ctypes.addressof(p), self.view, ctypes.sizeof(Physics))
        return p

    def close(self) -> None:
        if self.view:
            self.k32.UnmapViewOfFile(self.view)
            self.view = None
        if self.h:
            self.k32.CloseHandle(self.h)
            self.h = None


def row(p: Physics) -> list[float]:
    out = []
    for f, w in COLUMNS.values():
        v = getattr(p, f)
        out.extend([float(v)] if w == 1 else [float(x) for x in v])
    return out


def unpack(a: np.ndarray) -> dict[str, np.ndarray]:
    """(n, 1 + sum widths) rows [wall, columns...] -> dict of arrays."""
    out = {"wall": a[:, 0]}
    j = 1
    for k, (_, w) in COLUMNS.items():
        out[k] = a[:, j] if w == 1 else a[:, j:j + w]
        j += w
    return out


def sanity(p: Physics) -> dict:
    """Layout checks on one read (the car must be on track): plausible temperatures / pressures / loads."""
    core = np.array(p.tyreCoreTemperature[:])
    mid = np.array(p.tyreTempM[:])
    press = np.array(p.wheelsPressure[:])
    load = np.array(p.wheelLoad[:])
    checks = {"temps_plausible": bool(np.all((core > -30) & (core < 250)) and np.all((mid > -30) & (mid < 250))),
              "pressure_plausible": bool(np.all((press > 3) & (press < 80))),
              "loads_plausible": bool(np.all((load >= 0) & (load < 20000))),
              "air_plausible": bool(-30 < p.airTemp < 60 and -30 < p.roadTemp < 90)}
    return {"packet": p.packetId, "speed_kmh": round(p.speedKmh, 2), "core": core.round(1).tolist(),
            "mid": mid.round(1).tolist(), "press": press.round(2).tolist(), "load": load.round(0).tolist(),
            "air": round(p.airTemp, 1), "road": round(p.roadTemp, 1), "ok": all(checks.values()), **checks}


class Sampler(threading.Thread):
    """Background sampler: rows [wall, columns...] at `hz` (only new physics packets); every `flush_s` (and at stop)
    the rows since the last flush go to a new chunk file <out>/tyretemp_<start>_<k>.npz, so a flush never grows with
    the session. Run it in its own process next to a driver (campaign.py does): a flush holds the interpreter for a
    moment, and a driver loop that stalls longer than the bridge's command lease gets disarmed. A missing game waits
    and retries."""

    def __init__(self, out: Path, hz: float = 20.0, flush_s: float = 20.0, log=print):
        super().__init__(daemon=True, name="tyretemp")
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.stem = f"tyretemp_{time.strftime('%Y%m%d_%H%M%S')}"
        self.path = self.out / f"{self.stem}_*.npz"
        self.hz, self.flush_s, self.log = hz, flush_s, log
        self.n_total = 0
        self.k = 0
        self.rows: list[list[float]] = []
        self.stop_evt = threading.Event()
        self.error = ""

    def run(self) -> None:
        pm = None
        last_packet, last_flush = None, time.time()
        dt = 1.0 / self.hz
        try:
            while not self.stop_evt.is_set():
                t = time.time()
                if pm is None:
                    try:
                        pm = PhysicsMap()
                    except OSError as e:
                        self.error = str(e)
                        self.stop_evt.wait(2.0)
                        continue
                p = pm.read()
                if p.packetId != last_packet:
                    last_packet = p.packetId
                    self.rows.append([t] + row(p))
                if t - last_flush >= self.flush_s:
                    self.flush()
                    last_flush = t
                self.stop_evt.wait(max(0.0, dt - (time.time() - t)))
        finally:
            self.flush()
            if pm is not None:
                pm.close()

    def flush(self) -> None:
        rows, self.rows = self.rows, []
        if not rows:
            return
        a = np.array(rows, dtype=float)
        dst = self.out / f"{self.stem}_{self.k:05d}.npz"
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez(tmp, rows=a, columns=np.array(list(COLUMNS)), widths=np.array([w for _, w in COLUMNS.values()]))
        tmp.replace(dst)
        self.k += 1
        self.n_total += len(a)

    def stop(self, timeout: float = 5.0) -> None:
        self.stop_evt.set()
        self.join(timeout)


def load_samples(src) -> dict[str, np.ndarray]:
    """All tyretemp_*.npz in a directory (or one file), concatenated in wall-clock order."""
    src = Path(src)
    files = sorted(src.glob("tyretemp_*.npz")) if src.is_dir() else [src]
    files = [f for f in files if not f.name.endswith(".tmp.npz")]
    if not files:
        raise FileNotFoundError(f"no tyretemp_*.npz in {src}")
    a = np.concatenate([np.load(f)["rows"] for f in files])
    a = a[np.argsort(a[:, 0], kind="stable")]
    return unpack(a)


def estimate_lag(s: dict, t_rx: np.ndarray, omega_bag: np.ndarray, max_lag_s: float = 1.0, step: float = 0.01) -> float:
    """Wall-clock offset of the samples against the bag (seconds to add to the sample wall clock) by the mean wheel
    angular speed both carry; 0 when there is too little motion to tell."""
    w_s = np.abs(s["omega"]).mean(1)
    w_b = np.abs(omega_bag).mean(1)
    if np.ptp(w_b) < 5.0 or len(w_s) < 20:
        return 0.0
    lags = np.arange(-max_lag_s, max_lag_s + 1e-9, step)
    err = [np.nanmedian(np.abs(np.interp(t_rx, s["wall"] + L, w_s, left=np.nan, right=np.nan) - w_b)) for L in lags]
    return float(lags[int(np.nanargmin(err))])


def merge(d: dict, s: dict, max_gap_s: float = 0.5) -> tuple[dict, dict]:
    """Adds the MERGED channels to a bagdata dict (needs t_rx), interpolated by wall clock after the lag estimate."""
    t_rx = np.asarray(d["t_rx"], float)
    lag = estimate_lag(s, t_rx, np.asarray(d["w_angular_velocity_radps"], float)) if "w_angular_velocity_radps" in d else 0.0
    wall = s["wall"] + lag
    j = np.clip(np.searchsorted(wall, t_rx), 1, max(len(wall) - 1, 1))
    gap = np.minimum(np.abs(t_rx - wall[j - 1]), np.abs(wall[np.minimum(j, len(wall) - 1)] - t_rx))
    far = gap > max_gap_s
    out = dict(d)
    for k, src in MERGED.items():
        v = s[src]
        if v.ndim == 1:
            y = np.interp(t_rx, wall, v)
            y[far] = np.nan
        else:
            y = np.stack([np.interp(t_rx, wall, v[:, i]) for i in range(v.shape[1])], 1)
            y[far] = np.nan
        out[k] = y
    w_s = np.abs(np.stack([np.interp(t_rx, wall, s["omega"][:, i]) for i in range(4)], 1))
    ok = ~far
    info = {"lag_s": round(lag, 3), "frames": int(len(t_rx)), "covered": round(float(ok.mean()), 4),
            "omega_abs_err_median": (round(float(np.median(np.abs(w_s[ok] - np.abs(d["w_angular_velocity_radps"][ok])))), 3)
                                     if ok.any() and "w_angular_velocity_radps" in d else None)}
    out["tyre_merge_info"] = np.array(str(info))
    return out, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="one read of the game's physics page with layout sanity checks")
    r = sub.add_parser("record", help="sample until --seconds / --until-file / Ctrl+C")
    r.add_argument("--out", required=True)
    r.add_argument("--hz", type=float, default=20.0)
    r.add_argument("--seconds", type=float, default=0.0)
    r.add_argument("--until-file", default="", help="stop when this file exists")
    m = sub.add_parser("merge", help="add tyre channels to bagdata npz files")
    m.add_argument("npz", nargs="+")
    m.add_argument("--samples", required=True, help="directory with tyretemp_*.npz (or one file)")
    m.add_argument("--max-gap-s", type=float, default=0.5)
    m.add_argument("--inplace", action="store_true", help="rewrite the npz (default: <name>_tyre.npz)")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        pm = PhysicsMap()
        try:
            p0 = pm.read()
            time.sleep(0.2)
            p1 = pm.read()
        finally:
            pm.close()
        res = sanity(p1)
        res["advancing"] = p1.packetId != p0.packetId
        print(res)
        return 0 if res["ok"] else 1
    if a.cmd == "record":
        smp = Sampler(Path(a.out), hz=a.hz)
        smp.start()
        t0 = time.time()
        try:
            while smp.is_alive():
                if a.seconds and time.time() - t0 >= a.seconds:
                    break
                if a.until_file and Path(a.until_file).exists():
                    break
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        smp.stop()
        print(f"{smp.out}: {smp.n_total} samples" + (f" (last error: {smp.error})" if smp.error else ""))
        return 0
    s = load_samples(a.samples)
    for f in a.npz:
        d = dict(np.load(f, allow_pickle=False))
        out, info = merge(d, s, a.max_gap_s)
        dst = Path(f) if a.inplace else Path(f).with_name(Path(f).stem + "_tyre.npz")
        tmp = dst.with_name(dst.stem + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        tmp.replace(dst)
        print(f"{dst}: {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
