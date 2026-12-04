"""Drive any driver candidate for N episodes in DynEnv or the game, with shadow drivers and a per-frame log.

  # DynEnv: trim drives, the path follower rides along in shadow (its commands are logged, not executed)
  pixi run python apps/laplab/drive.py --env dyn:bridge/recordings/models/ucm_2016_dyn_v1.json \
      --event circuit:acl_proving_ground-all --episodes 3 \
      --cand "name=trim,driver=trim,params=<best.json>,fc=on" \
      --shadow "name=path,driver=path,params=<best.json>" --record endu_trim_vs_path
  # the game (relay running, Practice on the track); takes the game lock (gamelock.py)
  pixi run python apps/laplab/drive.py --env ros --event skidpad:acl_proving_ground-all:ksae --episodes 3 \
      --cand "name=C,driver=trim,params=<C.json>,transitions=clothoid" \
      --shadow "name=mpc,driver=mpc.driver:make,est=st,params=<mpc.json>" --est-model <model.json> --agent g1

Candidates: bench.py specs (name=..,driver=path|trim|launch|course|module:attr,params=<json>,est=<estimator>,
transitions=..,fc=auto|on|off,act_profile=<profile.json>). The primary's commands are executed; every shadow gets
the same observation each frame (and the same stopping phase) but its command is only logged.
act_profile (actuator.py, docs/14): the real car's actuator between the primary and the plant, the same in DynEnv
and the game; the frame log's cmd is the post-actuator command, log__act_cmd_* the commanded one; meta.json
act_profile and per episode "act" (lag / rate saturation). A DynEnv model's own actuator block is bypassed.

Estimators: a shadow with the SAME estimator spec as the primary shares the primary's estimator (one state estimate,
committed with the executed command). A shadow with another spec has its own estimator, which is also committed
with the EXECUTED command (estimator.EstimatedDriver external_commit), not with the shadow's own, so its latency
compensation predicts what the car will really do. A shadow that raises is logged as missing (NaN) for that frame
and never stops the run.

Environments: dyn:<model.json> (DynEnv; --cond: a bench.py condition without perception: model perturbation,
localization noise, privileged on/off, ...), kinematic, ros (the game; conditions do not apply).
The game path: the relay is waited for and, if it delivers nothing (the 02:47 subscriber stall: the relay stops
sending to new subscribers), the ROS node is recreated and the wait retried (--retries). During an episode a sim
clock that stops advancing while frames keep arriving (or no frame for --stale-s) aborts the episode
(Interrupted 'stale...'), the env is recreated and the episode retried. A human takeover stops everything (exit 2).

The real car (--platform realcar, docs/16 section 2, realcar_bringup.py): only the contract topics (contract.py).
No game lock, no teleport (each episode waits until the car stands still where people put it, then arms), no
automatic re-arm after an unexpected disarm (--retries 0), the vehicle from --vehicle (spec or sensor fragment)
unless the platform publishes /ac/sensors/config, the course from the course node (--perception ...,remote=1
required; the event's track is only the layout prior, e.g. skidpad:skidpad_std:ksae / accel:accel_std) and the
timer / cone count on that estimated course. --odom: the pose input on either platform (default the game's GT); in
the game an estimate (localization.py node, docs/07 section 8) is the driver's state while the timer and cone hits
stay on the GT (--wheel-cal: the calibrated rolling radius for the slip ratios from the wheel speeds).
--slip game|measured (slipmeas.py): the slip ratios the driver's traction control sees: the platform's channel
(game; NaN on the car) or wheel speeds + odometry vx + calibrated radius (measured; with --est-model the estimator
model's wheel geometry and radius). Default: measured when --odom is not the GT or on the real car, else game.

Recording (--record NAME, frames.py): bridge/recordings/frames/NAME/ (meta.json + ep*.npz, 60 Hz).
Results: one line per episode on stdout and in meta.json (with the shadow agreement: steer/pedal RMSE).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from driver import Command, default_params  # noqa: E402
from envs import Interrupted  # noqa: E402
from episode import EpisodeConfig, result_line, run_episode  # noqa: E402

EXIT_HUMAN = 2
EXIT_NOT_READY = 3
EST_LOG_FIELDS = ("x", "y", "yaw", "vx", "vy", "yaw_rate")


# ----------------------------------------------------------------------------------------------- shadows
class ShadowedDriver:
    """The primary drives; shadows see the same observation and their commands land in shadow_cmds.

    primary: a driver (often estimator.EstimatedDriver); shadows: {name: driver}. shared: names of shadows that
    take the primary's estimate (primary.last_seen) instead of the raw observation. A shadow that is an
    EstimatedDriver with external_commit gets commit_executed(cmd) with the primary's command every frame.

    act() returns the primary's command at once; the shadows of that frame run in flush_shadows(), which drive.py
    hooks to the env's after_send (AcRosEnv: right after the command is published, while the next frame is in
    flight), so a slow shadow (an MPC: ~5 ms) adds nothing to the executed command's latency. Without the hook
    the shadows run when shadow_cmds / log are read (the recorder, after env.step) or at the next act().
    log: shadow_ms (all shadows of the frame) and sh_<name>_wall_ms, wall time; shadow_ms_stats() per episode."""

    def __init__(self, primary, shadows: dict | None = None, shared: set | None = None):
        self.primary = primary
        self.shadows = dict(shadows or {})
        self.shared = set(shared or ())
        self._shadow_cmds: dict[str, Command | None] = {}
        self.shadow_errors: dict[str, int] = {k: 0 for k in self.shadows}
        self.shadow_last_error: dict[str, str] = {}
        self._stop = False
        self._pending = None                  # (obs, primary estimate, executed command) of the last act()
        self._ms: dict[str, float] = {}       # wall ms of the last flushed frame: "" = all, else per shadow
        self._ms_all: list[float] = []
        self.last_obs = self.last_cmd = None   # the last act()'s observation and executed command (drive_viz)

    @property
    def shadow_cmds(self) -> dict:
        self.flush_shadows()
        return self._shadow_cmds

    @shadow_cmds.setter
    def shadow_cmds(self, v: dict) -> None:
        self._shadow_cmds = dict(v)

    def shadow_ms_stats(self) -> dict | None:
        """Wall time of the shadows per frame since reset(): mean / p95 / max (ms), frames."""
        if not self._ms_all:
            return None
        a = sorted(self._ms_all)
        return {"mean": round(sum(a) / len(a), 3), "p95": round(a[min(len(a) - 1, int(0.95 * len(a)))], 3),
                "max": round(a[-1], 3), "frames": len(a)}

    @property
    def stop_mode(self):
        return self._stop

    @stop_mode.setter
    def stop_mode(self, v):
        self.flush_shadows()                  # the last frame's shadows run in the mode it was driven in
        self._stop = bool(v)
        self.primary.stop_mode = self._stop
        for name, d in self.shadows.items():
            try:
                d.stop_mode = self._stop
            except Exception as e:  # noqa: BLE001
                self._fail(name, e)

    def reset(self) -> None:
        self._stop = False
        self._pending = None
        self._ms, self._ms_all = {}, []
        self.primary.reset()
        for name, d in self.shadows.items():
            try:
                d.reset()
            except Exception as e:  # noqa: BLE001
                self._fail(name, e)
        self.shadow_cmds = {}

    def predicted_time(self) -> float:
        return self.primary.predicted_time()

    @property
    def log(self) -> dict:
        self.flush_shadows()
        out = dict(getattr(self.primary, "log", None) or {})
        seen = getattr(self.primary, "last_seen", None)
        if seen is not None:
            for k in EST_LOG_FIELDS:
                out[f"est_{k}"] = getattr(seen, k)
        for name, d in self.shadows.items():
            for k, v in (getattr(d, "log", None) or {}).items():
                out[f"sh_{name}_{k}"] = v
        for name, ms in self._ms.items():
            out[f"sh_{name}_wall_ms" if name else "shadow_ms"] = ms
        return out

    def _fail(self, name: str, e: Exception) -> None:
        self.shadow_errors[name] = self.shadow_errors.get(name, 0) + 1
        self.shadow_last_error[name] = f"{type(e).__name__}: {e}"

    def act(self, o):
        self.flush_shadows()                  # the previous frame's, if nothing asked for them yet
        cmd = self.primary.act(o)
        self.last_obs, self.last_cmd = o, cmd
        self._pending = (o, getattr(self.primary, "last_seen", None), cmd)
        return cmd

    def flush_shadows(self) -> None:
        """Runs the shadows on the last act()'s frame (once)."""
        if self._pending is None:
            return
        o, seen_p, cmd = self._pending
        self._pending = None
        if not self.shadows:
            self._shadow_cmds = {}
            return
        w0 = time.perf_counter()
        cmds, ms = {}, {}
        for name, d in self.shadows.items():
            w = time.perf_counter()
            try:
                cmds[name] = d.act(seen_p if (name in self.shared and seen_p is not None) else o)
            except Exception as e:  # noqa: BLE001
                cmds[name] = None
                self._fail(name, e)
            if getattr(d, "external_commit", False):
                d.commit_executed(cmd)
            ms[name] = round((time.perf_counter() - w) * 1e3, 3)
        ms[""] = round((time.perf_counter() - w0) * 1e3, 3)
        self._shadow_cmds, self._ms = cmds, ms
        self._ms_all.append(ms[""])


def build_drivers(primary, shadows: list, kind: str, track: str, scoring: str, vehicle, est_model: dict | None,
                  est_course=None, wrap=None):
    """(ShadowedDriver, gt course, gt path) for the primary candidate and the shadow candidates on one event.
    est_course (--perception): the primary drives the course estimated from the cone map (wrap: OnlineRefit);
    the returned course / path stay GT (timer, cone hits) and the shadows keep the GT course."""
    import bench
    from courses import make_course
    c0 = bench.as_candidate(primary)
    p0 = {**default_params(), **c0.params}
    course = make_course(track, vehicle, event=kind, scoring=scoring, **bench.course_options(c0))
    path = course.path(p0)
    dc = est_course if est_course is not None else course
    prim, ecfg0 = bench.driver_stack(c0, dc.path(p0) if est_course is not None else path, vehicle, p0, dc, est_model,
                                     wrap=wrap)
    sh, shared = {}, set()
    for s in shadows:
        cs = bench.as_candidate(s)
        if cs.name in sh or cs.name == c0.name:
            raise ValueError(f"duplicate driver name '{cs.name}' (give shadows a name=...)")
        ps = {**default_params(), **cs.params}
        opts = bench.course_options(cs)
        crs = course if opts == bench.course_options(c0) else make_course(track, vehicle, event=kind,
                                                                          scoring=scoring, **opts)
        pth = crs.path(ps)
        ecfg = bench.candidate_estimator(cs)
        if ecfg is not None and ecfg0 is not None and ecfg == ecfg0:
            sh[cs.name], _ = bench.driver_stack(cs, pth, vehicle, ps, crs, est_model, own_estimator=False)
            shared.add(cs.name)
        else:
            sh[cs.name], _ = bench.driver_stack(cs, pth, vehicle, ps, crs, est_model, external_commit=True)
    return ShadowedDriver(prim, sh, shared), course, path


def prepare_drivers(sd, depth: int = 8) -> dict:
    """prepare() of every driver in the stack that has one (mpc.driver.MpcDriver: solver revived / loaded, warm,
    spare loaded and warm), the primary and the shadows, looking through the wrappers (EstimatedDriver,
    ActuatedDriver, OnlineRefit, ...). Called while the car is disarmed, before the episode's arm. {name: result}."""
    out = {}
    for name, d in [("primary", sd.primary), *sd.shadows.items()]:
        seen = set()
        for _ in range(depth):
            if d is None or id(d) in seen:
                break
            seen.add(id(d))
            if callable(getattr(type(d), "prepare", None)):
                out[name] = d.prepare()
                break
            v = vars(d) if hasattr(d, "__dict__") else {}
            d = v.get("inner") or v.get("driver") or v.get("drv")
    return out


class after_send:  # noqa: N801  (a context manager used like a function)
    """with after_send(env, fn): fn() runs right after each command is sent, where the env supports it (the
    innermost env with an after_send attribute: AcRosEnv; wrappers like StaleGuard are looked through).
    Offline envs have none: fn is then not called (ShadowedDriver flushes on its own)."""

    def __init__(self, env, fn):
        self.target, self.fn = None, fn
        e = env
        for _ in range(8):
            if e is None:
                break
            if "after_send" in vars(type(e)):
                self.target = e
                break
            e = getattr(e, "__dict__", {}).get("env")

    def __enter__(self):
        if self.target is not None:
            self.target.after_send = self.fn
        return self.target

    def __exit__(self, *exc):
        if self.target is not None:
            self.target.after_send = None
        return False


# ----------------------------------------------------------------------------------------------- game guard
class StaleGuard:
    """Env wrapper: Interrupted('stale_sim_clock') when the frames keep coming but the sim clock does not advance
    for more than max_frames while not paused (a stalled relay or a frozen game). The env's own timeout covers
    'no frames at all' (AcRosEnv stale_s)."""

    def __init__(self, env, max_frames: int = 30):
        self.env, self.max_frames = env, max_frames
        self.vehicle = env.vehicle
        self.last_t: float | None = None
        self.same = 0

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)

    def _seen(self, o):
        if self.last_t is not None and o.t <= self.last_t:
            self.same += 1
            if self.same > self.max_frames:
                raise Interrupted(f"stale_sim_clock: t stuck at {o.t:.3f} for {self.same} frames")
        else:
            self.same = 0
            self.last_t = o.t
        return o

    def reset(self, x, y, yaw):
        self.last_t, self.same = None, 0
        return self._seen(self.env.reset(x, y, yaw))

    def step(self, cmd):
        return self._seen(self.env.step(cmd))

    def release(self):
        self.env.release()

    def close(self):
        getattr(self.env, "close", lambda: None)()


def is_stale(reason: str) -> bool:
    return reason.startswith("stale") or "relay_stall" in reason


class RosSession:
    """The game env, recreated when the relay stops delivering. make_env: () -> AcRosEnv-like."""

    def __init__(self, make_env, retries: int = 3, ready_timeout: float = 20.0, stale_frames: int = 30,
                 backoff_s: float = 3.0):
        self.make_env, self.retries, self.ready_timeout = make_env, retries, ready_timeout
        self.stale_frames, self.backoff_s = stale_frames, backoff_s
        self.env = None
        self.info: dict = {}
        self.restarts = 0

    def open(self):
        last = ""
        for k in range(self.retries + 1):
            env = self.make_env()
            try:
                self.info = env.wait_ready(self.ready_timeout)
                self.env = StaleGuard(env, self.stale_frames)
                return self.env
            except TimeoutError as e:
                last = str(e)
                print(f"relay not delivering ({e}); recreating the ROS node ({k + 1}/{self.retries + 1})",
                      flush=True)
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
                time.sleep(self.backoff_s)
        raise TimeoutError(f"relay_stall: {last} (restart the relay)")

    def reopen(self):
        self.restarts += 1
        self.close()
        return self.open()

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            except Exception:  # noqa: BLE001
                pass
            self.env = None


def run_with_retries(session_or_env, run, retries: int = 3) -> dict:
    """run(env) -> result; retries non-human interruptions (stale data: the env is recreated first)."""
    last = ""
    for attempt in range(retries + 1):
        env = session_or_env.env if isinstance(session_or_env, RosSession) else session_or_env
        try:
            res = run(env)
            res["attempts"] = attempt + 1
            return res
        except Interrupted as e:
            if e.human:
                raise
            last = e.reason
            print(f"    interrupted ({e.reason}), retrying", flush=True)
            if isinstance(session_or_env, RosSession) and is_stale(e.reason):
                session_or_env.reopen()
                continue
            try:
                env.release()
            except Exception:  # noqa: BLE001
                pass
            if hasattr(env, "spin_for"):
                env.spin_for(2.0)
    raise Interrupted(f"gave_up: {last}")


# ----------------------------------------------------------------------------------------------- envs
def make_offline_env(envd: dict, kind: str, cond: dict, seed: int):
    """(env, start offset) for DynEnv / kinematic with a bench.py condition (no perception)."""
    import bench
    from noise import NoisyEnv, loc_noise
    import numpy as np
    if cond.get("perc"):
        raise ValueError("drive.py: perception conditions are bench.py only")
    env, off = bench.make_env(envd, kind, cond.get("model", "nominal"))
    if env is None:
        raise ValueError(f"condition model '{cond.get('model')}' does not apply to env {envd['name']}")
    lcfg = loc_noise(cond.get("loc"))
    if (not lcfg.is_zero) or (not cond.get("privileged", True)) or not cond.get("vy", True):
        env = NoisyEnv(env, lcfg, privileged=cond.get("privileged", True), slip_est=cond.get("slip_est", False),
                       seed=np.random.default_rng(seed), vy=cond.get("vy", True))
    return env, off


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", default="dyn", help="dyn:<model.json>, kinematic or ros (the game)")
    ap.add_argument("--event", default="", help="skidpad:<track>:<scoring>, accel:<track>, circuit:<track> "
                    "(ros: default the game's track as a circuit/skidpad/accel by its id)")
    ap.add_argument("--cand", required=True, help="the driving candidate (bench.py spec)")
    ap.add_argument("--shadow", action="append", default=[], help="shadow candidate (bench.py spec; repeat)")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--cond", default="nominal", help="offline: bench.py condition (no perception)")
    ap.add_argument("--seed", type=int, default=0, help="offline: seed of the first episode (+1 per episode)")
    ap.add_argument("--est-model", default="", help="estimator model JSON (default: the dyn env's model; ros: "
                    "synthetic defaults)")
    ap.add_argument("--record", default="", help="frame log name (bridge/recordings/frames/<name>/)")
    ap.add_argument("--overwrite", action="store_true", help="--record: replace an existing log of that name")
    ap.add_argument("--contract", default="", help="policy contract version written into the frame log meta")
    ap.add_argument("--retries", type=int, default=3, help="ros: relay waits / episode retries")
    ap.add_argument("--stale-s", type=float, default=1.0, help="ros: no frame for this long -> stale")
    ap.add_argument("--stale-frames", type=int, default=30, help="ros: sim clock stuck this many frames -> stale")
    ap.add_argument("--agent", default="", help="ros: name in the game lock file")
    ap.add_argument("--perception", default="", help="ros: drive the course estimated from a live cone topic "
                    "(perception_live.py): ros:<topic>[,protocol=online|static,look_s=2,refit_s=1,mapper=ghost|plain,"
                    "min_conf=0]; timer and cone hits stay on the GT course")
    ap.add_argument("--wheel-cal", default="", help="with --odom: localization.py calibrate's JSON (the effective "
                    "rolling radius for the slip ratios from the wheel speeds)")
    ap.add_argument("--slip", default="auto", choices=["auto", "game", "measured"],
                    help="ros: traction control's slip ratios (slipmeas.py): the platform's channel (game) or from wheel "
                    "speeds + odometry vx + calibrated radius (measured); auto: measured with an estimated odom or on "
                    "the real car")
    ap.add_argument("--traj-hz", type=float, default=0.0, help="trajectory samples kept in the results (0 = none)")
    ap.add_argument("--platform", default="ac", choices=["ac", "realcar"],
                    help="ros: the game / mock relay (ac) or the real car's car_bridge (realcar: contract topics only)")
    ap.add_argument("--odom", default="/ac/ground_truth/ego/odom", help="ros: odometry topic (pose input). In the "
                    "game an estimate (e.g. /ac/estimation/odom, localization.py node) is the driver's state and the "
                    "in-process perception map's poses, while the timer and cone hits stay on the GT")
    ap.add_argument("--vehicle", default="", help="ros: vehicle spec or sensor fragment JSON instead of "
                                                  "/ac/sensors/config")
    ap.add_argument("--viz", default=os.environ.get("LAPLAB_DRIVE_VIZ", "on"), choices=["on", "off"],
                    help="ros: the controller's internals, MPC plan and reference path for Foxglove (drive_viz.py: "
                    "/ac/viz/drive/debug, /plan, /ref; default LAPLAB_DRIVE_VIZ or on)")
    ap.add_argument("--as-gate", action="store_true", help="ros: arm only while the stack's AS node (as_state.py, "
                    "contract v2) says DRIVING; brake + disarm when it leaves it; report the mission to it")
    args = ap.parse_args(argv)
    if args.env == "ros":
        from lowprio import above_normal, keep_class
        above_normal()     # before the heavy imports, and kept: a busy normal-class start gets tamed (lowprio.keep_class)
        keep_class()

    import bench
    cands = [bench.Candidate.from_spec(args.cand)] + [bench.Candidate.from_spec(s) for s in args.shadow]
    ros = args.env == "ros"
    lock = None
    if args.platform == "realcar":
        if not ros or not args.perception or "remote=1" not in args.perception or not args.event:
            print("--platform realcar needs --env ros, --event and --perception ros:...,remote=1", file=sys.stderr)
            return 2
    if ros:
        # the drive lease (contract.COMMAND_LEASE_S) must outlast a missed solve deadline with the rest of the frame
        from contract import SOLVE_DEADLINE_MAX_S
        late = [c.name for c in cands if float(c.params.get("mpc_deadline_s", 0.0)) > SOLVE_DEADLINE_MAX_S]
        if late:
            print(f"mpc_deadline_s above {SOLVE_DEADLINE_MAX_S} s (half the drive lease) in {late}", file=sys.stderr)
            return 2
    if ros and args.platform == "ac":
        from gamelock import GameLock, GameLockHeld
        lock = GameLock(args.agent or f"drive.py {cands[0].name}")
        try:
            lock.acquire()
        except GameLockHeld as e:
            print(f"{e}; not starting", file=sys.stderr)
            return EXIT_NOT_READY
    from lowprio import above_normal, below_normal
    # a live controller holds the lease: above the batch work (the game's own threads are normal); offline: below
    above_normal() if ros else below_normal()
    if ros:
        # the loop's threads at real-time thread priority (lowprio.ControlThreads, ticked every frame) and a short
        # GIL switch interval: a worker holding the GIL (map refit, MPC spare) hands it back to the loop within
        # 1 ms instead of 5 ms (docs/16 section 2.2, K1: the stop-phase lease expiry)
        sys.setswitchinterval(0.001)
    try:
        return _run(args, cands, ros)
    finally:
        if lock is not None:
            lock.release()


def _run(args, cands, ros: bool) -> int:
    import bench
    from dynenv import load_params
    rec = None
    session = None
    threads = None
    if ros:
        from lowprio import ControlThreads, LoopGC
        threads = ControlThreads()
        threads.tick()
        from ros_env import AcRosEnv
        from tune import find_track_file
        from track import TRACKS_DIR
        realcar = args.platform == "realcar"
        pcfg = None
        if args.vehicle:
            from vehicle_spec import platform_config
            pcfg = platform_config(args.vehicle)
        from localization import Geometry, wheel_cal
        rscale = wheel_cal(args.wheel_cal)
        sgeom = Geometry(load_params(args.est_model), radius_scale=rscale) if args.est_model else None
        session = RosSession(lambda: AcRosEnv(owner="drive", stale_s=args.stale_s, odom_topic=args.odom,
                                              platform=args.platform, config=pcfg, radius_scale=rscale,
                                              slip=args.slip, slip_geom=sgeom, as_gate=args.as_gate),
                             retries=args.retries, stale_frames=args.stale_frames)
        try:
            env = session.open()
        except TimeoutError as e:
            print(f"relay not ready: {e}", file=sys.stderr)
            return EXIT_NOT_READY
        game_track = "" if realcar else (find_track_file(session.info.get("track_id", ""), TRACKS_DIR) or "")
        ev = bench.parse_event(args.event) if args.event else None
        if ev is None:
            if not game_track:
                print(f"game track '{session.info.get('track_id')}' has no tracks/<id>.json", file=sys.stderr)
                return EXIT_NOT_READY
            tid = game_track.lower()
            kind = "accel" if "accel" in tid else "skidpad" if "skidpad" in tid else "circuit"
            ev = bench.parse_event(f"{kind}:{game_track}")
        if game_track and ev["track"].lower() != game_track.lower():
            print(f"--event track {ev['track']} but the game is on {session.info.get('track_id')}", file=sys.stderr)
            session.close()
            return EXIT_NOT_READY
        envd = {"name": "ros", "kind": "ros", "model": None}
        est_model = load_params(args.est_model) if args.est_model else None
        cond = {"group": "game"}
    else:
        envd = bench.parse_env(args.env)
        ev = bench.parse_event(args.event or "circuit:oval")
        cond = bench.CONDITIONS.get(args.cond)
        if cond is None:
            print(f"unknown condition '{args.cond}'", file=sys.stderr)
            return 2
        est_model = (load_params(args.est_model) if args.est_model else
                     (bench._model(envd["model"]) if envd["kind"] == "dyn" else None))

    perc = None
    if args.perception:
        if not ros:
            print("--perception needs --env ros (offline: bench.py perception conditions, perception_live.py replay)",
                  file=sys.stderr)
            return 2
        from perception_live import PerceptionSetup
        perc = PerceptionSetup(args.perception)
    meta = {"candidate": asdict(cands[0]), "candidate_spec": cands[0].spec(),
            "shadows": [asdict(c) for c in cands[1:]], "env": envd, "event": ev, "condition": args.cond if not ros
            else "game", "condition_def": cond, "seed0": args.seed, "contract": args.contract or None,
            "car_id": session.info.get("car_id") if session else None,
            "perception": perc.describe() if perc is not None else None,
            "platform": args.platform if ros else None, "odom": args.odom if ros else None,
            "slip": session.env.slip_source if session else None}
    if cands[0].act_profile:
        from actuator import profile_meta
        meta["act_profile"] = profile_meta(cands[0].act_profile)
    if args.record:
        from frames import FrameRecorder
        rec = FrameRecorder(args.record, meta=meta, overwrite=args.overwrite)
        print(f"recording to {rec.dir}", flush=True)
    rows = []
    code = 0
    vizs: dict = {}            # drive_viz.DriveViz per ROS node (a relay stall recreates the node)

    def viz_for(e):
        node = getattr(e, "node", None) if ros and args.viz == "on" else None
        if node is None:
            return None
        if id(node) not in vizs:
            from drive_viz import DriveViz
            vizs[id(node)] = DriveViz(node)
        return vizs[id(node)]

    try:
        for k in range(args.episodes):
            seed = args.seed + k
            if ros:
                env, off = session.env, (0.0, 0.0, 0.0)
            else:
                env, off = make_offline_env(envd, ev["kind"], cond, seed)
                if cands[0].act_profile:
                    from actuator import bypass_plant_block
                    meta["act_plant"] = bypass_plant_block(env)
                    if rec is not None:
                        rec.set_meta(act_plant=meta["act_plant"])
            import robust
            sd, course, path = build_drivers(cands[0], cands[1:], ev["kind"], ev["track"], ev["scoring"],
                                             env.vehicle, est_model)
            start = robust.shifted(course.start_pose(path), off)
            holder = {"sd": sd}

            def run(e, sd=sd, course=course, path=path, start=start):
                feed = None
                viz = viz_for(e)
                odom = getattr(e, "odom", None)
                timer = course.make_timer(path)
                if perc is not None:
                    # --perception: stand at the start and map, fit the course, drive it (refits: OnlineRefit)
                    from perception_live import (ClientEnv, FeedEnv, LeaseKeeper, RosCourseClient, find_refit, look,
                                                 look_remote)
                    params0 = {**default_params(), **cands[0].params}
                    if perc.remote:      # map + course fit in the course node (perception_course.py)
                        feed = RosCourseClient(e.node)
                        e = ClientEnv(e, feed)
                        keeper = None
                    else:
                        feed = perc.feed(e.node, odom_topic=args.odom)
                        e = FeedEnv(e, feed)
                        keeper = LeaseKeeper(e)
                    try:
                        if perc.remote:
                            payload = look_remote(e, feed, start, f"{args.record or 'drive'}-{k}-{time.time():.3f}",
                                                  max_s=max(8.0, 3.0 * perc.look_s), settle_s=perc.settle_s)
                            e.release()  # building the drivers (MPC) can outlast the command lease: disarm first
                            est_course, _, wrap, pdiag, _ = perc.remote_course(course, e.vehicle, params0, payload, feed)
                        else:
                            pose0 = look(e, feed, start, perc.look_s, settle_s=perc.settle_s,
                                         new_mapper=perc.new_mapper)
                            e.release()  # building the drivers (MPC) can outlast the command lease: disarm first
                            est_course, _, wrap, pdiag, _ = perc.course(course, e.vehicle, params0, feed, pose0,
                                                                        keeper=keeper)
                    except ValueError as ex:
                        summ = feed.summary()
                        feed.close()
                        return {"status": "dnf", "reason": f"no_course: {ex}", "cost": 2000.0, "cones_hit": [],
                                "progress_m": 0.0, "perception": {"feed": summ}}
                    sd, _, _ = build_drivers(cands[0], cands[1:], ev["kind"], ev["track"], ev["scoring"],
                                             e.vehicle, est_model, est_course=est_course, wrap=wrap)
                    holder["sd"] = sd
                    if args.platform == "realcar":   # no GT course on the car: time and count on the estimate
                        timer = est_course.make_timer(est_course.path(params0))
                sd.shadow_errors = {n: 0 for n in sd.shadows}
                fs0 = getattr(e, "frames_skipped", 0)
                prep = prepare_drivers(sd)  # solvers loaded and warm before the arm (never inside the lease)
                if threads is not None:
                    threads.tick()          # the solver workers prepare just started
                if getattr(e, "as_gate", False):
                    e.mark_ready()          # the drivers are built: the next reset waits for the go
                if viz is not None:     # the controller's internals + plan on /ac/viz (drive_viz.py, docs/20)
                    viz.episode(sd, timer, frame_id=odom.header.frame_id if odom is not None else None)
                try:
                    # the live loop (docs/16 section 2.2, K1): its threads at real-time priority and no full
                    # garbage collection while it drives; both kept up right after each command is out
                    gcl = LoopGC() if threads is not None else contextlib.nullcontext()

                    def sent(sd=sd, gcl=gcl):
                        sd.flush_shadows()
                        if viz is not None:
                            viz.frame()     # after the shadows, before the young collection takes its garbage
                        if threads is not None:
                            threads.tick()
                            gcl.tick()
                    with after_send(e, sent), gcl:     # shadows run once the primary's command is out
                        res = run_episode(e, sd, timer, start,
                                          EpisodeConfig(traj_hz=args.traj_hz), recorder=rec)
                finally:
                    if feed is not None:
                        rf0 = find_refit(sd.primary)
                        if rf0 is not None and hasattr(rf0, "finish"):
                            rf0.finish()                  # a refit still running on its worker thread
                        feed.close()
                if hasattr(e, "frames_skipped"):
                    res["frames_skipped"] = e.frames_skipped - fs0
                if viz is not None:
                    res["viz"] = viz.stats(e)
                if prep:
                    res["prepare"] = prep
                if getattr(e, "cmd_gaps", None) is not None:
                    res["cmd_gaps"] = e.cmd_gap_summary()
                    if threads is not None:
                        res["cmd_gaps"]["control_threads"] = dict(threads.raised)
                        res["cmd_gaps"]["class_restores"] = threads.class_restores
                        res["cmd_gaps"]["young_gc"] = gcl.young
                if getattr(e, "as_gate", False):
                    res["as_log"] = list(e.as_log)
                if getattr(e, "est_topic", None):
                    res["state_est"] = dict(e.est_stats)
                if getattr(e, "slip_meas", None) is not None:
                    res["slip"] = {"source": e.slip_source, **e.slip_meas.stats}
                if feed is not None:
                    rf = find_refit(sd.primary)
                    res["perception"] = {"map": pdiag, "feed": feed.summary(),
                                         "lease_resends": keeper.sent if keeper is not None else None}
                    if rf is not None:
                        res["perception"].update(refits=rf.refits, refit_failures=rf.failures)
                        if hasattr(rf, "stats"):
                            res["perception"]["refit"] = rf.stats()
                        if rf.course is not None:
                            res["perception"]["map_final"] = rf.est.errors(rf.course, rf.params)
                    sa = res.get("stop_area")
                    if (args.platform == "realcar" and sa and rf is not None and res.get("final_pose")
                            and hasattr(getattr(rf, "course", None), "stop_check")):
                        # the stop area of the course the driver ended with (the refits add the exit-lane cones
                        # the map saw while driving), not the one the timer started from
                        res["stop_area"] = {**rf.course.stop_check(*res["final_pose"], exit_off=sa["exit_off"],
                                                                   drive_out=sa["drive_out"]), "from": "refit"}
                return res

            try:
                res = run_with_retries(session if ros else env, run,
                                       retries=args.retries if ros and args.platform == "ac" else 0)
                sd = holder["sd"]
            except Interrupted as e:
                if e.human:
                    print(f"human takeover ({e.reason}): stopping", flush=True)
                    code = EXIT_HUMAN
                    break
                print(f"episode {k}: {e.reason}", flush=True)
                rows.append({"episode": k, "status": "aborted", "reason": e.reason})
                code = 1
                continue
            res.pop("traj", None)
            res.pop("traj_fields", None)
            row = {"episode": k, "seed": seed, **{x: res.get(x) for x in ("status", "reason", "cost", "record_s",
                                                                          "record_rule", "lap_times", "timed_sum",
                                                                          "stopped", "stop_area", "crossings", "laps4",
                                                                          "progress_m", "attempts", "as_state",
                                                                          "frames_skipped", "state_est",
                                                                          "slip", "prepare", "cmd_gaps", "viz")},
                   "cones": len(res.get("cones_hit", [])), "shadow_errors": dict(sd.shadow_errors),
                   "shadow_last_error": dict(sd.shadow_last_error)}
            if "perception" in res:
                row["perception"] = res["perception"]
            if sd.shadow_ms_stats() is not None:
                row["shadow_ms"] = sd.shadow_ms_stats()
            dsum = bench.driver_summary(sd)
            if dsum is not None:
                row["driver"] = dsum
            sh_sum = {n: s for n, s in ((n, bench.driver_summary(d)) for n, d in sd.shadows.items()) if s is not None}
            if sh_sum:
                row["shadow_driver"] = sh_sum
            if type(sd.primary).__name__ == "EstimatedDriver" or (type(sd.primary).__name__ == "ActuatedDriver"
                                                                  and hasattr(getattr(sd.primary, "est", None), "summary")):
                # (hasattr: under ActuatedDriver the lookup can fall through to OnlineRefit.est, a CourseEstimator)
                row["est"] = sd.primary.est.summary()
            if type(sd.primary).__name__ == "ActuatedDriver":
                row["act"] = sd.primary.act_summary()
            if hasattr(env, "summary") and not ros:
                row["loc"] = env.summary()
            if rec is not None and rec.meta["episodes"]:
                ent = rec.meta["episodes"][-1]
                ent.update({"seed": seed, "condition": meta["condition"], "attempts": res.get("attempts"),
                            "shadow_errors": dict(sd.shadow_errors)})
                for k in ("driver", "shadow_driver", "est", "act"):
                    if k in row:
                        ent[k] = row[k]
                row["shadows"] = ent.get("shadows")
                rec.set_meta()
            rows.append(row)
            agree = " ".join(f"{n}: steer rmse {a.get('steer_rmse')}" for n, a in (row.get("shadows") or {}).items())
            print(f"  ep {k}: {result_line(res)}" + (f" | {agree}" if agree else "")
                  + (f" | shadow errors {row['shadow_errors']}" if any(row["shadow_errors"].values()) else ""),
                  flush=True)
    except KeyboardInterrupt:
        print("interrupted by Ctrl+C", flush=True)
        code = 130
    finally:
        if rec is not None:
            rec.set_meta(results=rows, finished=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                         restarts=session.restarts if session else 0)
            rec.close()
        if session is not None:
            for v in vizs.values():
                v.close()
            session.close()
    ok = [r for r in rows if r.get("status") == "ok"]
    if rows:
        costs = [r["cost"] for r in rows if r.get("cost") is not None]
        print(f"{len(ok)}/{len(rows)} finished" + (f", mean cost {sum(costs) / len(costs):.3f}" if costs else ""),
              flush=True)
    return code


if __name__ == "__main__":
    sys.exit(main())
