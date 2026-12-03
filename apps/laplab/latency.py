"""End-to-end command latency in the game: DriveCommand publish -> in-game pickup -> first measurable response.

  # in the game (relay running, Practice on a map with an open area, e.g. ACL Proving Ground `all`)
  pixi run python apps/laplab/latency.py --session lat1 --repeats 20
  pixi run python apps/laplab/latency.py --session lat1 --only steer --repeats 40
  pixi run python apps/laplab/latency.py --session lat1 --analyse       # re-analyse the saved frames and marks

Commands go through the normal path (ROS /ac/drive/command -> ac_relay -> control MMF -> CSP Lua
ac.overrideCarControls), published right after a ground-truth frame arrives, as AcRosEnv.step() does. Besides the
relay's ROS topics the tool reads the in-game state MMF (Local\\AC_Autonomy_State) read-only, every ~0.2 ms, which
gives per frame the Lua-side write time, the last command sequence the game consumed and the physics values
(car.steer/gas/brake, rpm, wheel speeds and angles, accelerations). Nothing is written to the MMF.

Trials (each after a teleport into the open area, standing start, gear 1):
- steer:  standing, brake held; steering steps 0 -> +a -> 0 -> -a ... (each step one sample).
- launch: standing, brake released; throttle step 0 -> thr.
- moving: accelerate to v, hold speed, steering step on and off, throttle-off step, brake step.

Per step and signal: frames from the trigger frame (the frame whose arrival triggered the command) to the first frame
that shows the change, and milliseconds from publish. "delay_frames" in DynEnv/estimator convention = response
frame - trigger frame - 1 (a command computed on obs k with delay d first shows in obs k + 1 + d).

Clock note: the Lua side's QueryPerformanceCounter-based qpc_ns runs at the right rate but with a different origin
than the host QPC (perf_counter_ns); the offset is estimated as the minimum of (read time - qpc_ns) over all frames
(biased late by the reader's poll interval, < 0.3 ms).

The game's frame rate is not locked (sim time advances by the graphics frame time; 60 Hz and ~160 Hz were both seen
in one session), so every step is classed by the frame rate at its trigger frame and summarized per class.

Output: bridge/recordings/latency/<session>/{steps.jsonl, frames.npz, marks.jsonl, summary.json}. Exit code 2 on a human
takeover, 3 when the relay is not ready.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import mmap
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from driver import Command  # noqa: E402
from envs import Interrupted  # noqa: E402
from track import REPO  # noqa: E402

EXIT_HUMAN = 2
EXIT_NOT_READY = 3
FRAME_S = 1.0 / 60.0

# ------------------------------------------------------------------ state MMF (bridge/common/ac_ipc_layout.hpp)
STATE_SHM = "Local\\AC_Autonomy_State"
STATE_SIZE = 1864
WHEEL_OFF, WHEEL_SIZE = 608, 120


def _vec(b: bytes, off: int) -> np.ndarray:
    return np.array(struct.unpack_from("<3d", b, off))


def parse_state(b: bytes) -> dict:
    """The fields the latency measurement uses, from one consistent copy of AcStateShm."""
    fi, qpc, sim, psim, epoch, last_seq = struct.unpack_from("<6Q", b, 32)
    look, up = _vec(b, 352), _vec(b, 376)
    lav, acc = _vec(b, 472), _vec(b, 424)
    speed, rpm, gear, egear, gas, brake, clutch, hb, steer = struct.unpack_from("<2f2i5f", b, 544)
    torque = struct.unpack_from("<f", b, 592)[0]
    omega, wsteer, fx = [], [], []
    for i in range(4):
        o = WHEEL_OFF + i * WHEEL_SIZE
        wl = _vec(b, o + 48)
        omega.append(struct.unpack_from("<f", b, o + 72)[0])
        fx.append(struct.unpack_from("<f", b, o + 100)[0])
        # wheel heading relative to the car about the car's up axis (+ left in AC's left-handed frame -> sign below)
        wsteer.append(math.degrees(math.atan2(float(np.dot(np.cross(look, wl), up)), float(np.dot(look, wl)))))
    return {"frame": fi, "qpc_ns": qpc, "sim_us": sim, "psim_us": psim, "epoch": epoch, "last_seq": last_seq,
            "speed": speed, "rpm": rpm, "gear": gear, "gas": gas, "brake": brake, "steer_deg": steer,
            "torque": torque, "ax": acc[2] * 9.80665, "yaw_rate_dps": math.degrees(lav[1]),
            "omega_f": 0.5 * (omega[0] + omega[1]), "omega_r": 0.5 * (omega[2] + omega[3]),
            "wsteer_fl_deg": wsteer[0], "fx_f": fx[0] + fx[1], "fx_r": fx[2] + fx[3]}


class StateShmReader:
    """Read-only seqlock reader of the in-game state MMF."""

    def __init__(self):
        self.m = mmap.mmap(-1, STATE_SIZE, tagname=STATE_SHM, access=mmap.ACCESS_READ)

    def read(self) -> bytes | None:
        m = self.m
        for _ in range(20):
            s1 = struct.unpack_from("<Q", m, 0)[0]
            if s1 == 0 or s1 & 1:
                continue
            b = m[:STATE_SIZE]
            if struct.unpack_from("<Q", m, 1856)[0] == s1 == struct.unpack_from("<Q", m, 0)[0]:
                return b
        return None

    def close(self):
        self.m.close()


# ------------------------------------------------------------------ response detection (pure, tested)
SIGNALS = {
    # signal: (absolute threshold, which step kinds it applies to)
    "steer_deg": (0.05, ("steer",)),
    "wsteer_fl_deg": (0.02, ("steer",)),
    "yaw_rate_dps": (0.3, ("steer_v",)),
    "gas": (0.005, ("throttle", "throttle_off")),
    "rpm": (8.0, ("throttle", "throttle_off")),
    "torque": (2.0, ("throttle", "throttle_off")),
    "omega_r": (0.05, ("throttle", "throttle_off", "brake")),
    "ax": (0.08, ("throttle", "throttle_off", "brake")),
    "brake": (0.005, ("brake",)),
    "omega_f": (0.05, ("brake",)),
    "fx_f": (40.0, ("brake",)),
}
NOISE_K = 4.0
# Direct signals whose final value after a step is known (held >= 20 frames): the step response is reported as the
# fraction of the final change reached m frames after the trigger frame, and "frames_50" (first m with >= 50 %).
FRACTION_SIGNALS = {"steer": ("steer_deg", "wsteer_fl_deg"), "steer_v": ("steer_deg", "wsteer_fl_deg"),
                    "throttle": ("gas",), "throttle_off": ("gas",), "brake": ("brake", "ax")}
FRACTION_MAX_M = 6


def first_change(values: np.ndarray, i0: int, abs_thr: float, n_base: int = 8, k: float = NOISE_K) -> int | None:
    """Index of the first sample after i0 that differs from values[i0] by more than max(abs_thr, k * std of the
    n_base frame-to-frame steps before i0) times the number of frames elapsed (a slow drift is not a response)."""
    lo = max(0, i0 - n_base)
    steps = np.diff(values[lo:i0 + 1])
    noise = float(np.std(steps)) if len(steps) >= 2 else 0.0
    slope = float(np.mean(steps)) if len(steps) >= 2 else 0.0
    thr = max(abs_thr, k * noise)
    for i in range(i0 + 1, len(values)):
        if abs(values[i] - values[i0] - slope * (i - i0)) > thr:
            return i
    return None


def step_fractions(values: np.ndarray, i0: int, max_m: int = FRACTION_MAX_M, final_from: int = 10,
                   final_to: int = 15) -> list[float] | None:
    """Fraction of the final change (median of values[i0+final_from : i0+final_to]) reached at i0 + m, m = 0..max_m.
    None when there is no change to speak of or not enough samples."""
    if len(values) < i0 + final_to:
        return None
    final = float(np.median(values[i0 + final_from:i0 + final_to])) - float(values[i0])
    if abs(final) < 1e-3:
        return None
    return [round(float(values[i0 + m] - values[i0]) / final, 3) for m in range(max_m + 1)]


def frames_to(fracs: list[float], level: float = 0.5) -> int | None:
    return next((m for m, f in enumerate(fracs) if f >= level), None)


def percentiles(x) -> dict:
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if not len(x):
        return {"n": 0}
    return {"n": int(len(x)), "min": round(float(x.min()), 2), "median": round(float(np.median(x)), 2),
            "p90": round(float(np.percentile(x, 90)), 2), "max": round(float(x.max()), 2),
            "mean": round(float(x.mean()), 2)}


# ------------------------------------------------------------------ recorder
@dataclass
class StepMark:
    kind: str
    seq: int
    t_pub_ns: int
    trig_stamp: float          # header stamp (s) of the ground-truth frame that triggered the command
    trig_rx_ns: int
    value: float


@dataclass
class Recorder:
    env: object
    shm: StateShmReader
    frames: dict = field(default_factory=dict)        # frame index -> parsed state + t_read_ns
    psim_to_frame: dict = field(default_factory=dict)
    vs_rx: dict = field(default_factory=dict)         # frame index -> VehicleState receive ns
    vs_n: dict = field(default_factory=dict)          # frame index -> VehicleState messages received (> 1: duplicate)
    odom_rx: dict = field(default_factory=dict)       # stamp (us) -> odom receive ns
    marks: list = field(default_factory=list)
    last_frame: int = -1

    def __post_init__(self):
        from ac_msgs.msg import VehicleState
        from nav_msgs.msg import Odometry
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        rel = QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE)
        n = self.env.node
        n.create_subscription(VehicleState, "/ac/vehicle/state", self._on_vs, rel)
        n.create_subscription(Odometry, "/ac/ground_truth/ego/odom",
                              lambda m: self.odom_rx.setdefault(_us(m.header), time.perf_counter_ns()), rel)

    def _on_vs(self, m) -> None:
        f = int(m.frame_index)
        self.vs_rx.setdefault(f, time.perf_counter_ns())
        self.vs_n[f] = self.vs_n.get(f, 0) + 1

    def poll(self) -> None:
        b = self.shm.read()
        if b is None:
            return
        t = time.perf_counter_ns()
        fi = struct.unpack_from("<Q", b, 32)[0]
        if fi != self.last_frame:
            s = parse_state(b)
            s["t_read_ns"] = t
            self.frames[fi] = s
            self.psim_to_frame[s["psim_us"]] = fi
            self.last_frame = fi

    def pump(self, seconds: float, until=None) -> None:
        """Spin ROS callbacks and poll the MMF (every ~0.2 ms) for `seconds`, or less once until() is true."""
        import rclpy
        end = time.perf_counter() + seconds
        while True:
            for _ in range(50):
                c = self.env.cb_count
                rclpy.spin_once(self.env.node, timeout_sec=0.0)
                if self.env.cb_count == c:
                    break
            self.poll()
            if (until is not None and until()) or time.perf_counter() >= end:
                return
            time.sleep(0.0002)


def _us(h) -> int:
    return int(round(h.stamp.sec * 1e6 + h.stamp.nanosec * 1e-3))


# ------------------------------------------------------------------ trials
@dataclass
class Plan:
    steer_amp: float = 0.3
    steer_hold_frames: int = 30
    steer_steps: int = 8               # steps per steer trial
    launch_thr: float = 0.4
    v_moving: float = 5.0
    steer_v_amp: float = 0.08
    moving_thr: float = 0.1            # fixed throttle during the steering steps at speed
    push_thr: float = 0.35             # throttle level before the throttle-off step
    brake_level: float = 0.5


class Runner:
    def __init__(self, env, rec: Recorder, start_xy_yaw: tuple[float, float, float]):
        self.env, self.rec, self.start = env, rec, start_xy_yaw

    def frame_loop(self, policy, max_frames: int) -> None:
        """policy(n, obs) -> (Command, mark kind or None); called on each new ground-truth frame (like step())."""
        env, rec = self.env, self.rec
        for n in range(max_frames):
            env._check()
            n0 = env.odom_count
            rec.pump(env.stale_s, until=lambda: env.odom_count != n0)
            if env.odom_count == n0:
                raise Interrupted("stale_ground_truth")
            obs = env.obs()
            out = policy(n, obs)
            if out is None:
                return
            cmd, kind, value = out
            t_pub = time.perf_counter_ns()
            env._publish(cmd)
            if kind:
                stamp = obs.t
                rec.marks.append(StepMark(kind, env.seq, t_pub, stamp,
                                          rec.odom_rx.get(int(round(stamp * 1e6)), 0), value))

    def reset(self):
        x, y, yaw = self.start
        self.env.reset(x, y, yaw)
        # hold the brake in gear 1 for a moment, so the gear engages and the car is still
        self.frame_loop(lambda n, o: (Command(brake=1.0, gear=1), None, 0.0) if n < 40 else None, 41)

    def steer_trial(self, p: Plan):
        self.reset()
        levels = [0.0] + [(p.steer_amp if (k // 2) % 2 == 0 else -p.steer_amp) if k % 2 == 0 else 0.0
                          for k in range(p.steer_steps)]
        H = p.steer_hold_frames

        def pol(n, o):
            i = n // H
            if i >= len(levels):
                return None
            mark = "steer" if (n % H == 0 and i > 0) else None
            return Command(steer=levels[i], brake=1.0, gear=1), mark, levels[i]
        self.frame_loop(pol, H * len(levels) + 1)

    def launch_trial(self, p: Plan):
        self.reset()
        st = {"phase": 0, "n": 0}

        def pol(n, o):
            ph = st["phase"]
            st["n"] += 1
            if ph == 0:                       # brake released, throttle 0
                if st["n"] >= 20:
                    st.update(phase=1, n=0)
                    return Command(throttle=p.launch_thr, gear=1), "throttle", p.launch_thr
                return Command(gear=1), None, 0.0
            if ph == 1:
                if st["n"] >= 30 or o.vx > 4.0:
                    st.update(phase=2, n=0)
                    return Command(brake=1.0, gear=1), None, 0.0
                return Command(throttle=p.launch_thr, gear=1), None, p.launch_thr
            if o.speed < 0.1 and st["n"] > 10:
                return None
            return Command(brake=1.0, gear=1), None, 0.0
        self.frame_loop(pol, 600)

    def moving_trial(self, p: Plan):
        """Accelerate to v, then fixed-throttle phases (no feedback, so every step is clean): steering on, over to
        the other side, back to 0, a throttle push, throttle off, brake to a standstill."""
        self.reset()
        th = p.moving_thr
        seq = [("steer_on", 20, p.steer_v_amp, th, 0.0, "steer_v"), ("steer_back", 20, -p.steer_v_amp, th, 0.0, "steer_v"),
               ("steer_off", 20, 0.0, th, 0.0, "steer_v"), ("push", 20, 0.0, p.push_thr, 0.0, None),
               ("coast", 25, 0.0, 0.0, 0.0, "throttle_off"), ("brake", 400, 0.0, 0.0, p.brake_level, "brake")]
        st = {"i": -1, "n": 0}

        def pol(n, o):
            st["n"] += 1
            if st["i"] < 0:
                if o.vx >= p.v_moving or st["n"] > 300:
                    st.update(i=0, n=1)
                    _, _, steer, thr, brk, mark = seq[0]
                    return Command(steer=steer, throttle=thr, brake=brk, gear=1), mark, steer
                return Command(throttle=0.5, gear=1), None, 0.5
            name, frames, steer, thr, brk, _ = seq[st["i"]]
            if st["n"] > frames or (name == "brake" and o.speed < 0.3):
                if st["i"] + 1 >= len(seq):
                    return None
                st.update(i=st["i"] + 1, n=1)
                name, frames, steer, thr, brk, mark = seq[st["i"]]
                value = {"steer_v": steer, "throttle_off": thr, "brake": brk}.get(mark, 0.0)
                return Command(steer=steer, throttle=thr, brake=brk, gear=1), mark, value
            return Command(steer=steer, throttle=thr, brake=brk, gear=1), None, 0.0
        self.frame_loop(pol, 1200)
        # stand still before the next teleport
        self.frame_loop(lambda n, o: (Command(brake=1.0, gear=1), None, 0.0) if n < 30 else None, 31)


# ------------------------------------------------------------------ analysis
def analyse(rec: Recorder) -> tuple[list[dict], dict]:
    fr = sorted(rec.frames)
    F = {k: np.array([rec.frames[f][k] for f in fr], dtype=float) for k in rec.frames[fr[0]] if k != "t_read_ns"}
    t_read = np.array([rec.frames[f]["t_read_ns"] for f in fr], dtype=np.int64)
    qpc = F["qpc_ns"].astype(np.int64)
    offset = int(np.min(t_read - qpc))                # Lua qpc origin -> host perf_counter_ns
    t_write = qpc + offset
    idx = {f: i for i, f in enumerate(fr)}
    fidx = np.array(fr, dtype=np.int64)
    steps = []
    for mk in rec.marks:
        k_trig = rec.psim_to_frame.get(int(round(mk.trig_stamp * 1e6)))
        if k_trig is None or k_trig not in idx:
            continue
        i0 = idx[k_trig]
        if i0 < 8 or i0 + 16 > len(fr) or fidx[i0 + 15] - fidx[i0 - 8] != 23:
            continue                                  # a frame around the step was not seen by the reader
        later = np.nonzero((F["last_seq"] >= mk.seq) & (np.arange(len(fr)) > i0))[0]
        if not len(later):
            continue
        ip = int(later[0])
        row = {"kind": mk.kind, "seq": mk.seq, "value": mk.value, "trig_frame": int(k_trig),
               "rx_after_write_ms": round((mk.trig_rx_ns - t_write[i0]) * 1e-6, 3) if mk.trig_rx_ns else None,
               "pub_after_write_ms": round((mk.t_pub_ns - t_write[i0]) * 1e-6, 3),
               "pickup_frames": int(fidx[ip] - k_trig), "pickup_ms": round((t_write[ip] - mk.t_pub_ns) * 1e-6, 3),
               "newer_frames_at_pub": int(np.sum((t_write > t_write[i0]) & (t_write <= mk.t_pub_ns))),
               "speed": round(float(F["speed"][i0]), 2), "hz": hz_class(F["psim_us"][i0] - F["psim_us"][i0 - 1]),
               "resp": {}, "frac": {}}
        for sig in FRACTION_SIGNALS.get(mk.kind, ()):
            fr_ = step_fractions(F[sig], i0)
            if fr_ is not None:
                m50 = frames_to(fr_)
                row["frac"][sig] = {"fractions": fr_, "frames_50": m50,
                                    "after_pickup": None if m50 is None else m50 - row["pickup_frames"]}
        for sig, (thr, kinds) in SIGNALS.items():
            if mk.kind not in kinds:
                continue
            j = first_change(F[sig][: min(len(fr), i0 + 40)], i0, thr)
            if j is None:
                row["resp"][sig] = None
                continue
            k = int(fidx[j])
            rx = rec.vs_rx.get(k)
            row["resp"][sig] = {"frames": k - int(k_trig), "delay_frames": k - int(k_trig) - 1,
                                "ms_write": round((t_write[j] - mk.t_pub_ns) * 1e-6, 2),
                                "ms_rx": round((rx - mk.t_pub_ns) * 1e-6, 2) if rx else None}
        steps.append(row)
    # timing over every frame seen
    # timing over every frame seen, per frame-rate class (the game's frame rate is not locked: sim time advances
    # by the graphics frame time, and the frame rate has been seen to jump between 60 and ~160 Hz)
    dw = np.diff(t_write) * 1e-6
    dsim = np.diff(F["psim_us"]) * 1e-3
    contiguous = np.diff(fidx) == 1
    cls = np.array([hz_class(v * 1e3) for v in dsim])
    vs_rx = np.array([rec.vs_rx.get(f, 0) for f in fr], dtype=np.int64)
    vs_n = np.array([rec.vs_n.get(f, -1) for f in fr], dtype=np.int64)    # -1: not counted (older recordings)
    summary = {"frames": len(fr), "missed_by_reader": int(fidx[-1] - fidx[0] + 1 - len(fr)),
               "qpc_offset_s": offset * 1e-9, "frame_rates": {}, "steps": {}}
    for hz in sorted(set(cls[contiguous].tolist())):
        sel = contiguous & (cls == hz)
        rx = (vs_rx[1:] - t_write[1:])[sel & (vs_rx[1:] > 0)] * 1e-6
        r = {"frames": int(sel.sum()), "frame_wall_ms": percentiles(dw[sel]),
             "frame_wall_ms_p10": round(float(np.percentile(dw[sel], 10)), 2),
             "frame_sim_ms": percentiles(dsim[sel]), "write_to_ros_rx_ms": percentiles(rx),
             # frames the game wrote (and the MMF reader saw) that never arrived as /ac/vehicle/state
             "ros_missed": int(np.sum(sel & (vs_rx[1:] == 0)))}
        if (vs_n >= 0).any():
            r["ros_duplicated"] = int(np.sum(sel & (vs_n[1:] > 1)))
        summary["frame_rates"][str(hz)] = r
    for kind in sorted({f"{s['kind']}@{s['hz']}Hz" for s in steps}):
        ss = [s for s in steps if f"{s['kind']}@{s['hz']}Hz" == kind]
        d = {"n": len(ss), "pickup_frames": percentiles([s["pickup_frames"] for s in ss]),
             "pickup_ms": percentiles([s["pickup_ms"] for s in ss]),
             "trigger_rx_after_write_ms": percentiles([s["rx_after_write_ms"] for s in ss]),
             "pickup_hist": _hist([s["pickup_frames"] for s in ss]),
             "newer_frames_at_pub_hist": _hist([s["newer_frames_at_pub"] for s in ss]), "signals": {}, "step": {}}
        for sig in {k for s in ss for k in s["frac"]}:
            fs = [s["frac"][sig] for s in ss if sig in s["frac"]]
            d["step"][sig] = {"n": len(fs),
                              "median_fraction_by_frame": np.round(np.median([f["fractions"] for f in fs], axis=0), 3).tolist(),
                              "frames_50_hist": _hist([f["frames_50"] for f in fs]),
                              "after_pickup_hist": _hist([f["after_pickup"] for f in fs])}
        for sig in {k for s in ss for k in s["resp"]}:
            rs = [s["resp"].get(sig) for s in ss]
            ok = [r for r in rs if r]
            d["signals"][sig] = {"detected": f"{len(ok)}/{len(rs)}",
                                 "frames": percentiles([r["frames"] for r in ok]),
                                 "ms_write": percentiles([r["ms_write"] for r in ok]),
                                 "ms_rx": percentiles([r["ms_rx"] for r in ok if r["ms_rx"] is not None]),
                                 "frames_hist": _hist([r["frames"] for r in ok])}
        summary["steps"][kind] = d
    return steps, summary


def hz_class(dsim_us: float) -> int:
    """Frame-rate class of a frame from its sim-time step: 60 for ~16.7 ms, else rounded to 10 Hz."""
    if dsim_us <= 0:
        return 0
    hz = 1e6 / dsim_us
    return 60 if 55.0 <= hz <= 65.0 else int(round(hz / 10.0) * 10)


def _hist(v) -> dict:
    v = [x for x in v if x is not None]
    return {str(int(a)): int(c) for a, c in zip(*np.unique(v, return_counts=True))} if v else {}


def print_summary(s: dict) -> None:
    print(f"frames {s['frames']} (reader missed {s['missed_by_reader']}, mostly during teleports)")
    for hz, r in s["frame_rates"].items():
        fw = r["frame_wall_ms"]
        print(f"  {hz} Hz: {r['frames']} frames; interval wall median {fw.get('median')} p10 {r['frame_wall_ms_p10']} "
              f"p90 {fw.get('p90')} max {fw.get('max')} ms, sim median {r['frame_sim_ms'].get('median')} ms; Lua write -> "
              f"ROS receive median {r['write_to_ros_rx_ms'].get('median')} p90 {r['write_to_ros_rx_ms'].get('p90')} ms; "
              f"not received over ROS {r.get('ros_missed')}, duplicated {r.get('ros_duplicated', '-')}")
    for kind, d in s["steps"].items():
        print(f"[{kind}] n={d['n']}  pickup frames median {d['pickup_frames'].get('median')} (max {d['pickup_frames'].get('max')}), "
              f"publish -> pickup median {d['pickup_ms'].get('median')} p90 {d['pickup_ms'].get('p90')} ms; pickup frames "
              f"{d['pickup_hist']}; newer frames already written at publish {d['newer_frames_at_pub_hist']}")
        for sig, r in sorted(d["step"].items()):
            print(f"    step {sig:14s} n={r['n']}  fraction at trigger+m {r['median_fraction_by_frame']}  "
                  f"frames to 50 % {r['frames_50_hist']}  after pickup {r['after_pickup_hist']}")
        for sig, r in sorted(d["signals"].items()):
            print(f"    {sig:14s} {r['detected']:>6s}  frames median {r['frames'].get('median')} p90 {r['frames'].get('p90')} "
                  f"{r['frames_hist']}  ms(write) median {r['ms_write'].get('median')} p90 {r['ms_write'].get('p90')}  "
                  f"ms(ROS rx) median {r['ms_rx'].get('median')} p90 {r['ms_rx'].get('p90')}")


def save_analysis(root: Path, steps: list[dict], summary: dict) -> None:
    with (root / "steps.jsonl").open("w", encoding="utf-8") as f:
        for s in steps:
            f.write(json.dumps(s) + "\n")
    (root / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def load_recording(root: Path):
    """frames.npz + marks.jsonl of a session, as the attributes analyse() reads from a Recorder."""
    from types import SimpleNamespace
    with np.load(root / "frames.npz") as npz:
        z = {k: npz[k] for k in npz.files}          # decompress each array once
    keys = [k for k in z if k not in ("vs_rx", "vs_n")]
    fr = z["frame"].astype(np.int64)
    cols = {k: z[k].tolist() for k in keys}
    frames = {int(f): {k: cols[k][i] for k in keys} for i, f in enumerate(fr)}
    marks = [StepMark(**json.loads(line)) for line in (root / "marks.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    return SimpleNamespace(frames=frames, marks=marks, psim_to_frame={int(s["psim_us"]): f for f, s in frames.items()},
                           vs_rx={int(f): int(v) for f, v in zip(fr, z["vs_rx"]) if v > 0},
                           vs_n={int(f): int(v) for f, v in zip(fr, z["vs_n"]) if v > 0} if "vs_n" in z else {})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--repeats", type=int, default=10, help="trials per kind (a steer trial has --steer-steps steps)")
    ap.add_argument("--only", default="steer,launch,moving")
    ap.add_argument("--start", default="115,-140,90", help="x,y,yaw_deg of the trial start (default: open area of "
                    "acl_proving_ground-all, heading north)")
    ap.add_argument("--steer-steps", type=int, default=8)
    ap.add_argument("--output-root", default=str(REPO / "bridge" / "recordings" / "latency"))
    ap.add_argument("--analyse", action="store_true", help="only re-analyse the session's saved frames and marks")
    ap.add_argument("--agent", default="", help="name written into the game lock file (gamelock.py)")
    args = ap.parse_args(argv)
    root = Path(args.output_root) / args.session
    if args.analyse:
        rec = load_recording(root)
        steps, summary = analyse(rec)
        save_analysis(root, steps, {**json.loads((root / "summary.json").read_text(encoding="utf-8")), **summary})
        print_summary(summary)
        return 0

    from gamelock import GameLock, GameLockHeld
    lock = GameLock(args.agent or f"latency.py {args.session}")
    try:
        lock.acquire()
    except GameLockHeld as e:
        print(f"{e}; not starting", file=sys.stderr)
        return EXIT_NOT_READY
    try:
        return _measure(args, root)
    finally:
        lock.release()


def _measure(args, root: Path) -> int:
    """Drive the step trials in the game (the caller holds the game lock)."""
    from ros_env import AcRosEnv
    env = AcRosEnv(owner="latency")
    try:
        info = env.wait_ready()
    except TimeoutError as e:
        print(f"relay not ready: {e}", file=sys.stderr)
        return EXIT_NOT_READY
    x, y, yd = (float(v) for v in args.start.split(","))
    shm = StateShmReader()
    rec = Recorder(env, shm)
    runner = Runner(env, rec, (x, y, math.radians(yd)))
    plan = Plan(steer_steps=args.steer_steps)
    root.mkdir(parents=True, exist_ok=True)
    kinds = [k.strip() for k in args.only.split(",") if k.strip()]
    print(f"latency session {root} | {info} | {kinds} x {args.repeats}", flush=True)
    code = 0
    try:
        for rep in range(args.repeats):
            for kind in kinds:
                for attempt in range(2):
                    try:
                        getattr(runner, f"{kind}_trial")(plan)
                        break
                    except Interrupted as e:
                        if e.human:
                            raise
                        print(f"  {kind} {rep}: interrupted ({e.reason}), retrying", flush=True)
                        env.release()
                        env.spin_for(1.0)
            print(f"  pass {rep + 1}/{args.repeats} done ({len(rec.marks)} steps)", flush=True)
    except Interrupted as e:
        print(f"human takeover ({e.reason}): stopping", flush=True)
        code = EXIT_HUMAN
    except KeyboardInterrupt:
        code = 130
    finally:
        try:
            env.close()
        finally:
            shm_frames = rec.frames
            shm.close()
    if not rec.marks or not shm_frames:
        return code or 1
    steps, summary = analyse(rec)
    summary.update({"session": args.session, "time": dt.datetime.now().isoformat(timespec="seconds"), **info,
                    "plan": plan.__dict__, "repeats": args.repeats})
    save_analysis(root, steps, summary)
    with (root / "marks.jsonl").open("w", encoding="utf-8") as f:
        for mk in rec.marks:
            f.write(json.dumps(mk.__dict__) + "\n")
    fr = sorted(rec.frames)
    np.savez_compressed(root / "frames.npz",
                        **{k: np.array([rec.frames[f][k] for f in fr]) for k in rec.frames[fr[0]]},
                        vs_rx=np.array([rec.vs_rx.get(f, 0) for f in fr], dtype=np.int64),
                        vs_n=np.array([rec.vs_n.get(f, 0) for f in fr], dtype=np.int64))
    print_summary(summary)
    print(f"-> {root}", flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
