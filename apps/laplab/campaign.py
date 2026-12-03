"""Unattended system-identification campaign in an open area: probe, scaled catalog, checkpointed runs, bag post-step.

  # the game (relay running, Practice on a map with an open area, e.g. ACL Proving Ground `open` or `all`; the MCAP
  # recorder runs separately). Takes the game lock for the whole run; rerun the same command to resume.
  pixi run python apps/laplab/campaign.py --session sysid_campaign1 --agent sysid-campaign
  # plan only (probe values from an earlier session or defaults), offline design check in DynEnv
  pixi run python apps/laplab/campaign.py --session c1 --list --probe v_top=38,ay_lim=16.4,ax_brake=13,a_launch=5.5
  pixi run python apps/laplab/campaign.py --env dyn --dyn-model bridge/recordings/models/<model>.json --session d1
  pixi run python apps/laplab/campaign.py --check d1                   # margins / durations of a finished session
  pixi run python apps/laplab/campaign.py --post-only sysid_campaign1  # bag pieces -> npz with maneuver labels

Phases (docs/13_sysid_campaign.md):
1. probe (car-agnostic scaling): a staged full-throttle launch on the long lane (top speed reachable in the area,
   launch acceleration), a circle ramp at 20 m (limit lateral acceleration), a full-brake stop (braking limit).
   -> probe.json. --probe k=v,... or --probe-json skip it.
2. catalog (sysid_catalog.build_catalog, scaled from the probe and the area) -> plan.json, frozen at creation so a
   resume runs exactly the same runs. Each run: teleport to its start pose, the maneuver, stop, release; one line in
   runs.jsonl (maneuvers.py's format + group/role/wall-clock window) and a 10 Hz trajectory in traj/<id>.json.
3. post-step (game, all runs done): the MCAP bag pieces that overlap the campaign's wall-clock windows are converted
   with bagdata.py --runs runs.jsonl into npz/ (maneuver labels per frame) -> post.json.

Actuator-aware options (docs/14; off by default: the default plan and run ids do not change; they only act when a
NEW plan is created): --act-probe puts the actuator probe (steering ramps at rising commanded rates, small fast
chirps; standstill / speed / lateral load) first in the plan; --act-profile <profile.json> (actuator.py ident of a
probe session, or the real car's) or --act-steer-rate <1/s> rate-limits the step / PRBS steering inputs (slew).

Tyre temperature (docs/12 section 10): --catalog thermal makes a NEW plan of the ~20 min tyre-temperature session
(sysid_catalog.build_thermal: cold reference set, warm-up, warm circles / launches / braking, cool-down, reference set
again); --tyre-temp samples the game's own physics shared memory (tyretemp.py: core / tread temperatures, pressures)
into <session>/tyretemp/ for the whole run, and the post-step merges those channels into the npz by wall clock.

Robustness: checkpoint after every run (a rerun skips done runs; failed runs are retried on the next start);
non-human interruptions are retried (--retries; stale data / relay stall: the ROS node is recreated, drive.py's
RosSession); a paused game is waited for (--pause-wait-s); the game process gone (acs.exe) stops cleanly; a human
takeover stops (exit 2); --max-fail consecutive failed runs stop; state.json carries progress, ETA and the resume
command. Exit codes: 0 done (or --hours / --max-runs budget reached), 1 failures / error, 2 human takeover,
3 not ready (relay, lock held, game not running), 4 game process gone, 5 paused too long, 130 Ctrl+C.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import maneuvers as mv  # noqa: E402
import sysid_catalog as sc  # noqa: E402
from driver import Command, VehicleInfo  # noqa: E402
from envs import Interrupted  # noqa: E402
from track import REPO, TRACKS_DIR  # noqa: E402

EXIT_FAIL, EXIT_HUMAN, EXIT_NOT_READY, EXIT_GAME_GONE, EXIT_PAUSED = 1, 2, 3, 4, 5
SYSID_ROOT = REPO / "bridge" / "recordings" / "sysid"
BAGS_ROOT = REPO / "bridge" / "recordings" / "bags"
# AC_TIME_0 of the ACL Proving Ground `all` / `open` layouts, parked on the grass beyond the pad's SE corner
# (tools/trackgen/generate.py PARKED_GATE): no maneuver may come near it (crossing it starts AC lap timing).
ACL_KEEPOUT = [((250.0, -170.0), (256.0, -170.0))]
RESET_OVERHEAD_S = 0.5      # wall time per run beyond its sim time (teleport, settle, arm): sysid_map1 median 0.49 s


def now_iso() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                pass          # a line cut by a hard kill
    return out


# ============================================================================ one run
@dataclass
class RunConfig:
    margin_m: float = 10.0          # the paths keep this far inside the area
    abort_margin_m: float = 2.0     # outside area + this -> aborted (left_area)
    brake_decel: float = 7.0        # assumed braking for the room checks (m/s^2; the probe sets 0.6 x its limit)
    spin_deg: float = 35.0
    max_s: float = 240.0
    stop_brake: float = 0.6
    path_dev_m: float = 6.0         # path-following maneuvers: lateral deviation that ends the run (off_path)
    keepout: list = field(default_factory=list)
    keepout_min_m: float = 15.0     # closer than this to a keep-out segment -> truncated (keepout)
    traj_hz: float = 10.0


def run_one(env, man: sc.CampaignManeuver, area: mv.Area, vehicle: VehicleInfo, cfg: RunConfig,
            lanes: sc.Lanes | None = None) -> dict:
    """One run (maneuvers.run_maneuver extended: path-aware room checks, keep-out, braking along the path, wall-clock
    window). Raises Interrupted for a human takeover or a failed reset."""
    wall0 = time.time()
    man.lanes_obj = lanes
    man.keepout = cfg.keepout
    pose = man.setup(area, vehicle)
    obs = env.reset(*pose)
    t0 = obs.t
    status, reason = "ok", "done"
    traj, next_s = [], -1.0
    st = {"v_max": 0.0, "ax_min": 0.0, "ay_max": 0.0, "beta_max": 0.0, "sa_f_max": 0.0, "sa_r_max": 0.0,
          "sr_max": 0.0, "edge_min_m": math.inf, "keepout_min_m": math.inf}
    last_v, last_t = obs.vx, obs.t
    cmd = Command()
    path_ref = getattr(man, "ref", None) if man.follows_path else None
    dev_max = max(cfg.path_dev_m, float(getattr(man, "path_dev_m", 0.0) or 0.0))
    while True:
        if cfg.traj_hz > 0 and obs.t >= next_s:
            next_s = obs.t + 1.0 / cfg.traj_hz
            traj.append([round(obs.t - t0, 3), round(obs.x, 2), round(obs.y, 2), round(obs.yaw, 4), round(obs.vx, 3),
                         round(obs.vy, 3), round(obs.yaw_rate, 4), round(cmd.steer, 3), round(cmd.throttle, 3),
                         round(cmd.brake, 3), man.phase])
        _stats(st, obs, last_v, last_t, t0, area, cfg)
        last_v, last_t = obs.vx, obs.t
        if obs.vx > 3.0 and abs(mv.body_slip_deg(obs)) > cfg.spin_deg:
            status, reason = "aborted", "spin"
            break
        if not area.inside(obs.x, obs.y, -cfg.abort_margin_m):
            status, reason = "aborted", "left_area"
            break
        if st["keepout_min_m"] < cfg.keepout_min_m:
            status, reason = "truncated", "keepout"
            break
        stop_need = obs.vx ** 2 / (2.0 * cfg.brake_decel) + 0.5 * obs.vx
        if path_ref is not None:
            if abs(path_ref.errors(obs)[0]) > dev_max and obs.t - t0 > 2.0:
                status, reason = "truncated", "off_path"
                break
            if obs.vx > 2.0 and man.remaining_m(obs) - cfg.margin_m < stop_need:
                status, reason = "truncated", "path_end"
                break
        else:
            room = area.room_ahead(obs.x, obs.y, obs.yaw) - cfg.margin_m
            if obs.vx > 2.0 and room < stop_need:
                status, reason = "truncated", "area_edge"
                break
        if obs.t - t0 > cfg.max_s:
            status, reason = "truncated", "timeout"
            break
        cmd, done = man.act(obs)
        if done:
            break
        obs = env.step(cmd)
    t_end = obs.t
    post = ""
    try:
        obs = _stop(env, obs, man, path_ref, status, cfg, vehicle, area, st, t0)
    except Interrupted as e:
        if e.human:
            raise
        post = e.reason
    env.release()
    rec = {"kind": man.kind, "name": man.name(), "params": man.params, "status": status, "reason": reason,
           "t0": round(t0, 3), "t_end": round(t_end, 3), "t_stopped": round(obs.t, 3),
           "duration_s": round(t_end - t0, 2), "epoch": int(getattr(env, "epoch", 0) or 0), "marks": man.mark,
           **{k: (round(v, 3) if math.isfinite(v) else None) for k, v in st.items()},
           "wall_t0": round(wall0, 3), "wall_t1": round(time.time(), 3), "wall_s": round(time.time() - wall0, 2)}
    if post:
        rec["post_issue"] = post
    if traj:
        rec["traj_fields"] = ["t", "x", "y", "yaw", "vx", "vy", "r", "steer", "throttle", "brake", "phase"]
        rec["traj"] = traj
    return rec


def _stats(st: dict, obs, last_v: float, last_t: float, t0: float, area: mv.Area, cfg: RunConfig) -> None:
    dt_ = obs.t - last_t
    if dt_ > 1e-4 and obs.t - t0 > 0.5:
        st["ax_min"] = min(st["ax_min"], (obs.vx - last_v) / dt_)
    st["v_max"] = max(st["v_max"], obs.vx)
    st["ay_max"] = max(st["ay_max"], abs(obs.vx * obs.yaw_rate))
    st["beta_max"] = max(st["beta_max"], abs(mv.body_slip_deg(obs)) if obs.vx > 3.0 else 0.0)
    if obs.slip_angle_deg:
        a = obs.slip_angle_deg
        st["sa_f_max"] = max(st["sa_f_max"], abs(a[0]), abs(a[1]))
        st["sa_r_max"] = max(st["sa_r_max"], abs(a[2]), abs(a[3]))
    if obs.slip_ratio:
        st["sr_max"] = max(st["sr_max"], *(abs(k) for k in obs.slip_ratio))
    st["edge_min_m"] = min(st["edge_min_m"], obs.x - area.x_min, area.x_max - obs.x, obs.y - area.y_min,
                           area.y_max - obs.y)
    if cfg.keepout:
        st["keepout_min_m"] = min(st["keepout_min_m"], min(sc.seg_distance((obs.x, obs.y), k) for k in cfg.keepout))


def _stop(env, obs, man, path_ref, status, cfg, vehicle, area, st, t0):
    """Stop: along the path at ~4 m/s^2 for path-following runs that ended normally, else straight ahead (harder after
    an abort); then hold the brake 0.3 s."""
    t_stop = obs.t
    if path_ref is not None and status != "aborted":
        ctl = mv.Control(vehicle)
        v_t = obs.vx
        while obs.vx > 0.3 and obs.t - t_stop < 20.0:
            ctl.tick(obs)
            v_t = max(0.0, v_t - 4.0 * ctl.dt)
            thr, brk = ctl.speed(obs, v_t)
            obs = env.step(Command(steer=ctl.steer(obs, path_ref), throttle=0.0, brake=max(brk, 0.15)))
            _stats(st, obs, obs.vx, obs.t, t0, area, cfg)
    brake = 1.0 if status == "aborted" else cfg.stop_brake
    while obs.vx > 0.3 and obs.t - t_stop < 25.0:
        obs = env.step(Command(steer=0.0, throttle=0.0, brake=brake))
        _stats(st, obs, obs.vx, obs.t, t0, area, cfg)
    hold = obs.t + 0.3
    while obs.t < hold:
        obs = env.step(Command(steer=0.0, throttle=0.0, brake=1.0))
    return obs


# ============================================================================ sessions (game / offline)
class OfflineSession:
    """DynEnv / kinematic (or any env with the episode interface)."""
    game = False

    def __init__(self, env, info: dict | None = None):
        self.env = env
        self.info = info or {}
        self.restarts = 0

    def reopen(self):
        return self.env

    def game_alive(self) -> bool:
        return True

    def paused(self) -> bool:
        return False

    def close(self):
        try:
            self.env.close()
        except Exception:  # noqa: BLE001
            pass


def process_running(names: tuple[str, ...]) -> bool | None:
    """True / False whether a process with one of these names runs (None: cannot tell)."""
    try:
        import psutil
    except ImportError:
        return None
    low = {n.lower() for n in names}
    try:
        for p in psutil.process_iter(["name"]):
            if (p.info.get("name") or "").lower() in low:
                return True
    except Exception:  # noqa: BLE001
        return None
    return False


class GameSession:
    """The game through drive.RosSession (relay waits, ROS node recreated on stale data) + the game process check."""
    game = True

    def __init__(self, stale_s: float, retries: int, process_names: tuple[str, ...], check_process: bool = True):
        from drive import RosSession
        from ros_env import AcRosEnv
        self.rs = RosSession(lambda: AcRosEnv(owner="sysid", stale_s=stale_s), retries=retries)
        self.names, self.check_process = process_names, check_process
        self.info: dict = {}

    @property
    def env(self):
        return self.rs.env

    @property
    def restarts(self) -> int:
        return self.rs.restarts

    def open(self):
        env = self.rs.open()
        self.info = dict(self.rs.info)
        return env

    def reopen(self):
        return self.rs.reopen()

    def game_alive(self) -> bool:
        if not self.check_process:
            return True
        r = process_running(self.names)
        return r is not False

    def paused(self) -> bool:
        env = getattr(self.rs.env, "env", None)
        vs = getattr(env, "vs", None)
        return bool(getattr(vs, "paused", False))

    def spin(self, s: float) -> None:
        env = getattr(self.rs.env, "env", None)
        if env is not None and hasattr(env, "spin_for"):
            env.spin_for(s)
        else:
            time.sleep(s)

    def close(self):
        self.rs.close()


# ============================================================================ campaign
@dataclass
class Options:
    passes: int = 1
    only: tuple = ()
    max_runs: int = 0
    hours: float = 0.0
    retries: int = 2
    max_fail: int = 3
    pause_wait_s: float = 600.0
    probe: dict | None = None        # fixed probe values (skip the probe phase)
    traj_hz: float = 10.0
    resume_cmd: str = ""
    env_name: str = "ros"
    act: dict | None = None          # actuator-aware catalog (sysid_catalog.build_catalog_act); None: the default
    catalog: str = "default"         # "thermal": sysid_catalog.build_thermal (new plans only)


class Stop(Exception):
    def __init__(self, status: str, code: int, detail: str = ""):
        super().__init__(f"{status}: {detail}")
        self.status, self.code, self.detail = status, code, detail


class Campaign:
    def __init__(self, sess, root: Path, area: mv.Area, vehicle: VehicleInfo, keepout: list, opts: Options,
                 log=print):
        self.sess, self.root, self.area, self.veh, self.opts, self.log = sess, Path(root), area, vehicle, opts, log
        self.keepout = keepout
        self.lanes = sc.Lanes.of(area, keepout=keepout)
        self.cfg = RunConfig(keepout=keepout, traj_hz=opts.traj_hz)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "traj").mkdir(exist_ok=True)
        self.runs_path = self.root / "runs.jsonl"
        self.fail_path = self.root / "failures.jsonl"
        self.state: dict = {}
        self.t_start = time.time()
        self.n_new = 0
        self.consec_fail = 0
        self.est_done = self.act_done = 0.0

    # ------------------------------------------------------------------ bookkeeping
    def done_ids(self) -> set[str]:
        return {r["run"] for r in read_jsonl(self.runs_path)}

    def set_state(self, **kw) -> None:
        self.state.update(kw, updated=now_iso(), restarts=getattr(self.sess, "restarts", 0))
        write_json(self.root / "state.json", self.state)

    def write_meta(self, info: dict) -> dict:
        mp = self.root / "meta.json"
        meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
        if meta:
            for k in ("car_id", "track_id"):
                if meta.get(k) and info.get(k) and meta[k] != info[k]:
                    raise Stop("not_ready", EXIT_NOT_READY, f"session {self.root.name} was recorded with {k} "
                               f"{meta[k]}, the game now has {info[k]}: use another --session")
        meta.setdefault("session", self.root.name)
        meta.setdefault("created", now_iso())
        meta.update({"env": self.opts.env_name, "track_id": info.get("track_id") or meta.get("track_id"),
                     "car_id": info.get("car_id") or meta.get("car_id"), "area": asdict(self.area),
                     "keepout": self.keepout, "lanes": asdict(self.lanes), "vehicle": asdict(self.veh),
                     "format": "laplab-sysid-campaign/1"})
        meta.setdefault("invocations", []).append({"start": now_iso(), "wall_t0": round(time.time(), 3)})
        write_json(mp, meta)
        self.meta = meta
        return meta

    def close_invocation(self, code: int, status: str) -> None:
        mp = self.root / "meta.json"
        if not mp.exists():
            return
        meta = json.loads(mp.read_text(encoding="utf-8"))
        if meta.get("invocations"):
            meta["invocations"][-1].update({"end": now_iso(), "wall_t1": round(time.time(), 3), "exit": code,
                                            "status": status, "runs_new": self.n_new})
        write_json(mp, meta)

    def log_run(self, rid: str, e: dict, rec: dict) -> dict:
        traj = {k: rec.pop(k) for k in ("traj_fields", "traj") if k in rec}
        rec = {"run": rid, "pass": e.get("pass", 0), "group": e["group"], "role": e.get("role", "catalog"),
               "time": now_iso(), **rec}
        if traj:
            write_json(self.root / "traj" / f"{rid}.json", traj)
        with self.runs_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        return rec

    # ------------------------------------------------------------------ one run with retries
    def run_entry(self, rid: str, e: dict) -> dict | None:
        last = ""
        for attempt in range(self.opts.retries + 1):
            if not self.sess.game_alive():
                raise Stop("game_gone", EXIT_GAME_GONE, "the game process is gone (AC crashed or was closed)")
            man = sc.make(e["kind"], **e["params"])
            try:
                rec = run_one(self.sess.env, man, self.area, self.veh, self.cfg, self.lanes)
                rec["attempts"] = attempt + 1
                return rec
            except Interrupted as ex:
                if ex.human:
                    raise
                last = ex.reason
                self.log(f"  {rid}: interrupted ({ex.reason}), attempt {attempt + 1}/{self.opts.retries + 1}")
                self._recover(ex.reason)
        with self.fail_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run": rid, "time": now_iso(), "reason": last}) + "\n")
        return None

    def _recover(self, reason: str) -> None:
        from drive import is_stale
        if not self.sess.game_alive():
            raise Stop("game_gone", EXIT_GAME_GONE, "the game process is gone (AC crashed or was closed)")
        if reason == "game_paused":
            t0 = time.time()
            self.set_state(status="waiting", detail="game paused")
            while self.sess.paused():
                if time.time() - t0 > self.opts.pause_wait_s:
                    raise Stop("paused", EXIT_PAUSED, f"game paused for more than {self.opts.pause_wait_s:.0f} s")
                if not self.sess.game_alive():
                    raise Stop("game_gone", EXIT_GAME_GONE, "the game process is gone")
                self.sess.spin(1.0) if hasattr(self.sess, "spin") else time.sleep(1.0)
            self.set_state(status="running", detail="")
            return
        if is_stale(reason) and self.sess.game:
            try:
                self.sess.reopen()
            except TimeoutError as ex:
                raise Stop("relay_stall", EXIT_NOT_READY, str(ex)) from ex
            return
        try:
            self.sess.env.release()
        except Exception:  # noqa: BLE001
            pass
        if hasattr(self.sess, "spin"):
            self.sess.spin(2.0)

    # ------------------------------------------------------------------ phases
    def probe(self) -> sc.Probe:
        pp = self.root / "probe.json"
        if pp.exists():
            return sc.Probe(**json.loads(pp.read_text(encoding="utf-8")))
        if self.opts.probe:
            pr = sc.Probe(**{**asdict(sc.Probe.fallback()), "notes": [], **self.opts.probe, "source": "given"})
            write_json(pp, asdict(pr))
            return pr
        self.set_state(phase="probe", status="running")
        recs = {r["run"]: r for r in read_jsonl(self.runs_path) if r.get("role") == "probe"}
        out: dict[str, dict] = {}
        ents = sc.probe_entries(self.area, self.lanes)
        for e in ents:
            rid = f"probe_{e['kind']}"
            if rid in recs:
                out[e["kind"]] = recs[rid]
                continue
            rec = self.run_entry(rid, e)
            if rec is not None:
                out[e["kind"]] = self.log_run(rid, e, rec)
                self.log(f"  {rid}: {rec['status']} ({rec['reason']}) vmax {rec['v_max']:.1f} ay {rec['ay_max']:.1f}")
        v_top = float(out["launch"]["v_max"]) if out.get("launch") else sc.Probe.fallback().v_top
        e = sc.probe_brake_entry(v_top)
        rid = "probe_brake"
        if rid in recs:
            out["brake"] = recs[rid]
        else:
            rec = self.run_entry(rid, e)
            if rec is not None:
                out["brake"] = self.log_run(rid, e, rec)
                self.log(f"  {rid}: {rec['status']} decel {rec['marks'].get('decel_mean')}")
        pr = sc.probe_from_runs(out)
        write_json(pp, asdict(pr))
        self.log(f"probe: v_top {pr.v_top} m/s, ay_lim {pr.ay_lim} m/s^2, ax_brake {pr.ax_brake} m/s^2, "
                 f"a_launch {pr.a_launch} m/s^2 {pr.notes or ''}")
        return pr

    def plan(self, pr: sc.Probe) -> dict:
        pp = self.root / "plan.json"
        if pp.exists():
            return json.loads(pp.read_text(encoding="utf-8"))
        if self.opts.catalog == "thermal":
            cat = sc.build_thermal(pr, self.area, self.veh, self.lanes)
        elif self.opts.act:
            cat = sc.build_catalog_act(pr, self.area, self.veh, self.lanes, act=act_config(self.opts.act, pr))
        else:
            cat = sc.build_catalog(pr, self.area, self.veh, self.lanes)
        runs = sc.expand(cat, self.opts.passes)
        for r in runs:
            r["est_s"] = round(estimate_s(r, pr), 1)
        plan = {"created": now_iso(), "probe": asdict(pr), "passes": self.opts.passes, "catalog": cat,
                "catalog_kind": self.opts.catalog,
                "runs": [{k: r[k] for k in ("id", "kind", "group", "role", "params", "est_s")} for r in runs],
                "excites": sc.EXCITES}
        if self.opts.act:
            plan["actuator"] = act_config(self.opts.act, pr)
            plan["excites"] = {**sc.EXCITES, **sc.ACT_EXCITES}
        write_json(pp, plan)
        return plan

    def selected(self, plan: dict) -> list[dict]:
        sel = plan["runs"]
        if self.opts.only:
            sel = [r for r in sel if r["kind"] in self.opts.only or r["group"] in self.opts.only]
        return sel

    def run(self) -> int:
        self.set_state(session=self.root.name, status="running", phase="start", started=now_iso(),
                       car_id=self.meta.get("car_id"), track_id=self.meta.get("track_id"),
                       resume_cmd=self.opts.resume_cmd)
        pr = self.probe()
        self.cfg.brake_decel = max(4.0, min(0.6 * pr.ax_brake, 10.0))
        plan = self.plan(pr)
        sel = self.selected(plan)
        done = self.done_ids()
        todo = [r for r in sel if r["id"] not in done]
        total, n_done = len(sel), len(sel) - len(todo)
        self.log(f"campaign {self.root} | {total} runs selected, {n_done} done, {len(todo)} to go, est. "
                 f"{sum(r['est_s'] + RESET_OVERHEAD_S for r in todo) / 60:.0f} min")
        deadline = self.t_start + self.opts.hours * 3600.0 if self.opts.hours > 0 else math.inf
        counts = {"ok": 0, "truncated": 0, "aborted": 0, "failed": 0}
        for k, r in enumerate(todo):
            if time.time() >= deadline or (self.opts.max_runs and self.n_new >= self.opts.max_runs):
                self.set_state(status="budget", phase="catalog", done=n_done, total=total)
                self.log("budget reached: stopping (rerun to resume)")
                return 0
            rem = todo[k:]
            self.set_state(phase="catalog", status="running", done=n_done, total=total, current=r["id"],
                           counts=counts, **self.eta(rem))
            e = {**r, "pass": int(r["id"].split("_")[0][1:]) if r["id"].startswith("p") else 0}
            rec = self.run_entry(r["id"], e)
            if rec is None:
                counts["failed"] += 1
                self.consec_fail += 1
                self.log(f"  {r['id']}: gave up")
                if self.consec_fail >= self.opts.max_fail:
                    raise Stop("failing", EXIT_FAIL, f"{self.consec_fail} runs in a row failed")
                continue
            self.consec_fail = 0
            self.n_new += 1
            n_done += 1
            counts[rec["status"]] = counts.get(rec["status"], 0) + 1
            self.est_done += r["est_s"]
            self.act_done += rec["t_stopped"] - rec["t0"]
            rec = self.log_run(r["id"], e, rec)
            self.log(f"  [{n_done}/{total}] {r['id']}: {rec['status']} ({rec['reason']}) {rec['duration_s']:.1f} s "
                     f"vmax {rec['v_max']:.1f} ay {rec['ay_max']:.1f} ax_min {rec['ax_min']:.1f} "
                     f"beta {rec['beta_max']:.1f} edge {rec['edge_min_m']}")
        missing = [r["id"] for r in sel if r["id"] not in self.done_ids()]
        self.set_state(status="done" if not missing else "incomplete", phase="catalog", done=total - len(missing),
                       total=total, current=None, counts=counts, missing=len(missing), remaining_s=0)
        return 0 if not missing else EXIT_FAIL

    def eta(self, rem: list[dict]) -> dict:
        ratio = self.act_done / self.est_done if self.est_done > 30.0 else 1.0
        left = sum(r["est_s"] * ratio + RESET_OVERHEAD_S for r in rem)
        return {"remaining_s": round(left), "eta": (dt.datetime.now().astimezone()
                                                    + dt.timedelta(seconds=left)).isoformat(timespec="seconds"),
                "est_ratio": round(ratio, 3)}


def act_config(act: dict, pr: sc.Probe) -> dict:
    """Options.act ({"probe": bool, "profile": path, "steer_rate": 1/s, "margin"}) -> build_catalog_act's act:
    the shaping rate is the given one, else the profile's steering rate at the slower of standstill and
    (0.7 v_top, 0.5 ay_lim) (it drops with load)."""
    out = {"probe": bool(act.get("probe")), "margin": float(act.get("margin", 0.8)), "steer_rate": None}
    if act.get("steer_rate"):
        out["steer_rate"] = float(act["steer_rate"])
    elif act.get("profile"):
        from actuator import load_profile, steer_rate
        prof = load_profile(act["profile"])
        r = min(steer_rate(prof, 0.0, 0.0), steer_rate(prof, 0.7 * pr.v_top, 0.5 * pr.ay_lim))
        out["steer_rate"] = round(r, 4) if math.isfinite(r) else None
        out["profile"] = str(act["profile"])
    return out


def estimate_s(r: dict, pr: sc.Probe) -> float:
    """Rough sim seconds of a run including the stop (refined at run time by the observed / estimated ratio)."""
    p, k = r["params"], r["kind"]
    if k in sc.ACT_KINDS:
        v = float(p.get("v", 0.0))
        return (2.0 if v <= 0.5 else v / max(pr.a_launch * 0.7, 2.0) + 7.5 + v / 4.0) + float(p.get("dur_s", 10.0))
    a_up = max(pr.a_launch * 0.7, 2.0)
    v = float(p.get("v", p.get("v0", 10.0)))
    up = v / a_up + 1.5
    stop = v / max(0.5 * pr.ax_brake, 3.0) + 0.5
    if k == "circle":
        vl = min(math.sqrt(pr.ay_lim * float(p["r"]) * 1.1), float(p["v_end"]))
        return up + 6.0 + max(vl - v, 0.0) / float(p["rate"]) + p.get("hold_s", 4.0) + stop
    if k == "circle_stairs":
        lv = p["levels"]
        return lv[0] / a_up + len(lv) * (p.get("hold_s", 4.0) + 3.0) + lv[-1] / 4.0
    if k == "steer_slow":
        return len(p["levels"]) * p.get("hold_s", 3.0) + 2.0
    if k in ("steer_chirp", "steer_prbs"):
        return up + 6.0 + p.get("dur_s", 20.0) + v / 4.0
    if k == "sine_dwell":
        return up + 1.5 + 1.0 / p.get("f", 0.7) + p.get("dwell_s", 0.5) + p.get("post_s", 1.75) + stop
    if k == "lane_change":
        return up + (float(p.get("run_m", 50.0)) + 110.0) / max(v, 1.0) + v / 4.0
    if k == "step_steer":
        return up + 1.5 + p.get("hold_s", 2.5) + stop
    if k == "ramp_steer":
        return up + 1.5 + 0.3 / p.get("rate", 0.05) + stop
    if k == "circle_pedal":
        return up + p.get("settle_s", 8.0) + 2.0 + p.get("dur_s", 1.5) + stop
    if k == "trail_brake":
        return up + 1.5 + v / max(0.5 * float(p["brake"]) * pr.ax_brake, 1.5) + 1.0
    if k == "exit_throttle":
        return up + 6.0 + 2.0 * math.pi * float(p["r"]) / max(v, 1.0) * 0.6 + p.get("dur_s", 5.0) + 3.0
    if k == "launch":
        ve = min(float(p.get("v_end", pr.v_top)), pr.v_top)
        return p.get("hold_s", 1.5) + ve / max(pr.a_launch * 0.8, 2.0) + ve / max(0.5 * pr.ax_brake, 3.0)
    if k == "thr_step":
        return up + 1.5 + p.get("dur_s", 4.0) + stop + 1.0
    if k == "brake":
        return up + 1.5 + v / max(float(p["brake"]) * pr.ax_brake, 1.0) + 0.5
    if k in ("throttle_off", "coast"):
        return up + 1.5 + min(p.get("off_s", 6.0), (v - float(p.get("v_end", 0.3))) / 1.5) + stop
    if k == "coast_circle":
        return up + 2.0 + min(p.get("off_s", 120.0), v / 1.2)
    return 20.0


# ============================================================================ area / keep-out
def resolve_area(track_id: str, mode: str = "auto", tracks_dir: Path = TRACKS_DIR) -> mv.Area:
    """auto: the track's events.open_area, else its pad (maneuvers.Area.from_track: the ACL `all` layout -> the
    250 x 320 m open area, the `open` layout -> its whole empty 480 x 320 m pad). open_area / pad force one."""
    if mode == "auto":
        return mv.Area.from_track(track_id, tracks_dir)
    j = json.loads((Path(tracks_dir) / f"{track_id}.json").read_text(encoding="utf-8"))
    a = ((j.get("events") or {}).get("open_area") or j.get("open_area")) if mode == "open_area" else j.get("pad")
    if not isinstance(a, dict):
        raise ValueError(f"{track_id}: no {mode} in the track JSON")
    return mv.Area(float(a["x_min"]), float(a["x_max"]), float(a["y_min"]), float(a["y_max"]))


def default_keepout(track_id: str) -> list:
    return [tuple(map(tuple, s)) for s in ACL_KEEPOUT] if track_id.startswith("acl_proving_ground") else []


def parse_keepout(specs: list[str]) -> list:
    out = []
    for s in specs:
        x1, y1, x2, y2 = (float(v) for v in s.split(","))
        out.append(((x1, y1), (x2, y2)))
    return out


def parse_probe(spec: str) -> dict:
    out = {}
    for part in spec.split(","):
        if part.strip():
            k, v = part.split("=", 1)
            out[k.strip()] = float(v)
    return out


# ============================================================================ design check
def design_check(root: Path, min_edge_m: float = 3.0, min_keepout_m: float = 15.0) -> dict:
    """Margins and durations of a finished session (offline design check or a game session): every run's closest
    approach to the area edges (trajectory points: rear axle; the car reaches ~2 m ahead) and to the keep-out
    segments, statuses, sim duration per kind, the game time estimate. -> design.json + design.md."""
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    area = mv.Area(**meta["area"])
    keepout = [tuple(map(tuple, k)) for k in meta.get("keepout") or []]
    runs = read_jsonl(root / "runs.jsonl")
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8")) if (root / "plan.json").exists() else {}
    by_kind: dict[str, dict] = {}
    viol = []
    for r in runs:
        tp = root / "traj" / f"{r['run']}.json"
        edge, ko = r.get("edge_min_m"), r.get("keepout_min_m")
        if tp.exists():
            tr = json.loads(tp.read_text(encoding="utf-8"))["traj"]
            pts = [(p[1], p[2]) for p in tr]
            if pts:
                e2 = min(min(x - area.x_min, area.x_max - x, y - area.y_min, area.y_max - y) for x, y in pts)
                edge = e2 if edge is None else min(edge, e2)
                if keepout:
                    k2 = min(sc.seg_distance(p, k) for p in pts for k in keepout)
                    ko = k2 if ko is None else min(ko, k2)
        wall = (r["t_stopped"] - r["t0"]) + RESET_OVERHEAD_S
        d = by_kind.setdefault(r["kind"], {"n": 0, "ok": 0, "truncated": 0, "aborted": 0, "sim_s": 0.0,
                                           "game_s": 0.0, "edge_min_m": math.inf, "keepout_min_m": math.inf,
                                           "reasons": {}, "group": sc.group_of(r["kind"])})
        d["n"] += 1
        d[r["status"]] = d.get(r["status"], 0) + 1
        d["sim_s"] += r["duration_s"]
        d["game_s"] += wall
        if r["status"] != "ok":
            d["reasons"][r["reason"]] = d["reasons"].get(r["reason"], 0) + 1
        if edge is not None:
            d["edge_min_m"] = min(d["edge_min_m"], edge)
            if edge < min_edge_m:
                viol.append({"run": r["run"], "issue": "edge", "value": round(edge, 2)})
        if ko is not None and math.isfinite(ko):
            d["keepout_min_m"] = min(d["keepout_min_m"], ko)
            if ko < min_keepout_m:
                viol.append({"run": r["run"], "issue": "keepout", "value": round(ko, 2)})
        if r["status"] == "aborted":
            viol.append({"run": r["run"], "issue": f"aborted:{r['reason']}"})
    for d in by_kind.values():
        for k in ("sim_s", "game_s"):
            d[k] = round(d[k], 1)
        for k in ("edge_min_m", "keepout_min_m"):
            d[k] = round(d[k], 2) if math.isfinite(d[k]) else None
    total = sum(d["game_s"] for d in by_kind.values())
    planned = len(plan.get("runs", [])) + 3 if plan else None
    out = {"session": root.name, "env": meta.get("env"), "area": meta["area"], "runs": len(runs),
           "planned_runs": planned, "game_time_s": round(total), "game_time_h": round(total / 3600.0, 2),
           "by_kind": by_kind, "violations": viol, "probe": plan.get("probe"), "checked": now_iso()}
    write_json(root / "design.json", out)
    lines = [f"# Design check: {root.name} ({meta.get('env')})", "",
             f"- area x {area.x_min:g}..{area.x_max:g}, y {area.y_min:g}..{area.y_max:g}; keep-out {keepout}",
             f"- runs {len(runs)} (planned {planned}); estimated game time {total / 60:.0f} min "
             f"({total / 3600:.2f} h, sim time + {RESET_OVERHEAD_S} s reset per run)",
             f"- probe {plan.get('probe')}", f"- violations: {len(viol)}", "",
             "| kind | group | runs | ok / trunc / abort | game min | edge min m | keep-out min m | not-ok reasons |",
             "| --- | --- | ---: | --- | ---: | ---: | ---: | --- |"]
    for k, d in by_kind.items():
        lines.append(f"| {k} | {d['group']} | {d['n']} | {d['ok']} / {d['truncated']} / {d['aborted']} | "
                     f"{d['game_s'] / 60:.1f} | {d['edge_min_m']} | {d['keepout_min_m']} | {d['reasons'] or ''} |")
    if viol:
        lines += ["", "## Violations", ""] + [f"- {v}" for v in viol[:60]]
    (root / "design.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


# ============================================================================ post-step: bags -> npz
def _parse_stamp(name: str) -> float | None:
    import re
    m = re.search(r"(\d{8})_(\d{6})", name)
    if not m:
        return None
    try:
        return dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").timestamp()
    except ValueError:
        return None


PIECE_S = 2400.0                 # bag recorder piece length (30 min) + margin


def bag_pieces(bags_root: Path) -> list[dict]:
    """Every .mcap piece under bags_root/<bag>/ with its wall-clock span: end = file mtime, start = the previous
    piece's mtime (or the bag directory's timestamp for piece _0)."""
    from bagdata import bag_files
    out = []
    root = Path(bags_root)
    if not root.exists():
        return out
    for bag in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            files = [f for f in bag_files(bag) if f.suffix == ".mcap"]
        except FileNotFoundError:
            continue
        prev = _parse_stamp(bag.name)
        for f in files:
            stt = f.stat()
            start = prev if prev is not None else stt.st_ctime
            out.append({"path": str(f), "bag": bag.name, "start": start, "end": stt.st_mtime, "size": stt.st_size,
                        "last": f == files[-1]})
            prev = stt.st_mtime
    return out


def campaign_windows(root: Path) -> list[tuple[float, float]]:
    """Wall-clock windows of the campaign's runs (merged when closer than 5 min)."""
    w = sorted((r["wall_t0"], r["wall_t1"]) for r in read_jsonl(Path(root) / "runs.jsonl") if "wall_t0" in r)
    out: list[list[float]] = []
    for a, b in w:
        if out and a - out[-1][1] < 300.0:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def post_convert(root: Path, bags_root: Path = BAGS_ROOT, log=print, slack_s: float = 120.0,
                 timeout_s: float = 3600.0) -> dict:
    """Convert the bag pieces overlapping the campaign's windows to npz with maneuver labels (bagdata.py --runs).
    A piece converted before and unchanged (size, mtime) is skipped; a piece still being written is converted and
    marked partial (rerun --post-only later)."""
    root = Path(root)
    wins = campaign_windows(root)
    pieces = [p for p in bag_pieces(bags_root)
              if any(p["start"] - slack_s <= b and p["end"] + slack_s >= a for a, b in wins)]
    pp = root / "post.json"
    prev = json.loads(pp.read_text(encoding="utf-8")) if pp.exists() else {"pieces": {}}
    (root / "npz").mkdir(exist_ok=True)
    res = {"windows": wins, "bags_root": str(bags_root), "pieces": dict(prev.get("pieces", {})), "updated": now_iso()}
    flags = 0x4000 if sys.platform == "win32" else 0          # BELOW_NORMAL_PRIORITY_CLASS
    for p in pieces:
        key = f"{p['bag']}/{Path(p['path']).name}"
        out = root / "npz" / f"{p['bag']}__{Path(p['path']).stem}.npz"
        old = res["pieces"].get(key)
        if (old and old.get("size") == p["size"] and old.get("mtime") == p["end"] and out.exists() and old.get("ok")
                and not (old.get("partial") and not p.get("last"))):
            continue
        # still being written: the newest piece of its bag, modified within a piece length (on Windows the mtime of
        # an open file can lag far behind its writes); a newer piece in the bag means the recorder has closed it
        partial = bool(p.get("last")) and time.time() - p["end"] < PIECE_S
        log(f"post: {key} -> {out.name}{' (still being written)' if partial else ''}")
        cmd = [sys.executable, str(HERE / "bagdata.py"), p["path"], "-o", str(out), "--runs", str(root / "runs.jsonl")]
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, creationflags=flags)
            ok = cp.returncode == 0
            msg = (cp.stdout.strip().splitlines() or [""])[-1] if ok else (cp.stderr.strip().splitlines() or [""])[-1]
        except (subprocess.TimeoutExpired, OSError) as e:
            ok, msg = False, str(e)
        tyre = None
        if ok and (root / "tyretemp").is_dir():
            try:
                import numpy as np
                import tyretemp
                d = dict(np.load(out, allow_pickle=False))
                d, tyre = tyretemp.merge(d, tyretemp.load_samples(root / "tyretemp"))
                tmp = out.with_name(out.stem + ".tmp.npz")
                np.savez_compressed(tmp, **d)
                tmp.replace(out)
            except (OSError, ValueError, KeyError) as e:
                tyre = {"error": str(e)[:200]}
        res["pieces"][key] = {"npz": str(out), "size": p["size"], "mtime": p["end"], "ok": ok, "partial": partial,
                              "message": msg[:300], **({"tyre": tyre} if tyre is not None else {})}
        log(f"  {'ok' if ok else 'FAILED'}: {msg[:200]}")
        write_json(pp, res)
    write_json(pp, res)
    npz = [v["npz"] for v in res["pieces"].values() if v.get("ok")]
    if npz:
        log(f"post: {len(npz)} npz in {root / 'npz'}; fit e.g.\n  pixi run python apps/laplab/dynfit.py "
            f"{root / 'npz'}/*.npz --structured --limit-session {root} -o bridge/recordings/models/<car>_campaign.json")
    return res


# ============================================================================ main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="", help="session name (bridge/recordings/sysid/<session>/)")
    ap.add_argument("--env", choices=["ros", "dyn", "kinematic"], default="ros")
    ap.add_argument("--dyn-model", default="", help="--env dyn: model JSON (default: synthetic defaults)")
    ap.add_argument("--track", default="", help="track id (default: the game's; offline acl_proving_ground-all)")
    ap.add_argument("--area", choices=["auto", "open_area", "pad"], default="auto")
    ap.add_argument("--area-box", default="", help="x_min,x_max,y_min,y_max instead of a track JSON (tests)")
    ap.add_argument("--keepout", action="append", default=None,
                    help="x1,y1,x2,y2 segment to keep away from (repeat; default: the ACL timing line on ACL tracks)")
    ap.add_argument("--output-root", default=str(SYSID_ROOT))
    ap.add_argument("--agent", default="", help="name in the game lock file")
    ap.add_argument("--passes", type=int, default=1, help="passes over the whole catalog (fixed at plan creation)")
    ap.add_argument("--only", default="", help="comma-separated kinds or groups (steady, transient, combined, "
                                               "longitudinal) to run now")
    ap.add_argument("--max-runs", type=int, default=0)
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this long (resume later)")
    ap.add_argument("--retries", type=int, default=2, help="retries of an interrupted run")
    ap.add_argument("--max-fail", type=int, default=3, help="stop after this many failed runs in a row")
    ap.add_argument("--pause-wait-s", type=float, default=600.0)
    ap.add_argument("--stale-s", type=float, default=1.0)
    ap.add_argument("--relay-retries", type=int, default=3)
    ap.add_argument("--game-process", default="acs.exe", help="comma-separated process names of the game")
    ap.add_argument("--no-game-check", action="store_true")
    ap.add_argument("--probe", default="", help="v_top=..,ay_lim=..,ax_brake=..,a_launch=.. (skip the probe phase)")
    ap.add_argument("--probe-json", default="", help="probe.json of another session (skip the probe phase)")
    ap.add_argument("--list", action="store_true", help="print the plan (needs --probe/--probe-json or a session "
                                                        "with probe.json) and exit")
    ap.add_argument("--check", default="", help="design check of a session (name or path) and exit")
    ap.add_argument("--post-only", default="", help="bag -> npz post-step of a session (name or path) and exit")
    ap.add_argument("--no-post", action="store_true")
    ap.add_argument("--bags-root", default=str(BAGS_ROOT))
    ap.add_argument("--traj-hz", type=float, default=10.0)
    ap.add_argument("--act-probe", action="store_true", help="new plan: actuator probe runs first (docs/14)")
    ap.add_argument("--act-profile", default="", help="new plan: rate-limit step / PRBS steering by this vehicle "
                                                      "profile's steering rate (actuator.py)")
    ap.add_argument("--act-steer-rate", type=float, default=0.0, help="new plan: rate limit (normalized/s) instead")
    ap.add_argument("--catalog", choices=["default", "thermal"], default="default",
                    help="new plan: thermal = the ~20 min tyre-temperature session (sysid_catalog.build_thermal)")
    ap.add_argument("--tyre-temp", action="store_true",
                    help="game: sample tyre temperatures / pressures (tyretemp.py) into <session>/tyretemp/")
    args = ap.parse_args(argv)

    def sdir(name: str) -> Path:
        return Path(name) if Path(name).is_dir() else Path(args.output_root) / name

    if args.check:
        res = design_check(sdir(args.check))
        print(json.dumps({k: res[k] for k in ("runs", "planned_runs", "game_time_h")}),
              f"violations {len(res['violations'])} -> {sdir(args.check) / 'design.md'}")
        return 0
    if args.post_only:
        post_convert(sdir(args.post_only), Path(args.bags_root))
        return 0
    if not args.session:
        ap.error("--session is required")
    root = Path(args.output_root) / args.session
    probe = None
    if args.probe_json:
        probe = {k: v for k, v in json.loads(Path(args.probe_json).read_text(encoding="utf-8")).items()
                 if k in ("v_top", "ay_lim", "ax_brake", "a_launch", "r_probe")}
    elif args.probe:
        probe = parse_probe(args.probe)
    only = tuple(k.strip() for k in args.only.split(",") if k.strip())
    bad = set(only) - set(sc.KINDS) - set(sc.GROUPS) - set(sc.ACT_KINDS) - {sc.ACT_GROUP}
    if bad:
        ap.error(f"unknown kinds / groups {sorted(bad)}")
    resume = "pixi run python apps/laplab/campaign.py " + " ".join(a for a in (argv if argv is not None else sys.argv[1:]))
    opts = Options(passes=args.passes, only=only, max_runs=args.max_runs, hours=args.hours, retries=args.retries,
                   max_fail=args.max_fail, pause_wait_s=args.pause_wait_s, probe=probe, traj_hz=args.traj_hz,
                   resume_cmd=resume, env_name=args.env, catalog=args.catalog)
    if args.act_probe or args.act_profile or args.act_steer_rate > 0:
        opts.act = {"probe": args.act_probe, "profile": args.act_profile, "steer_rate": args.act_steer_rate or None}

    if args.list:
        return _list(args, root, probe, opts)
    if args.env != "ros":
        from lowprio import below_normal
        below_normal()
        return _run_offline(args, root, opts)
    return _run_game(args, root, opts)


def _area_for(args, track_id: str) -> mv.Area:
    if args.area_box:
        x0, x1, y0, y1 = (float(v) for v in args.area_box.split(","))
        return mv.Area(x0, x1, y0, y1)
    return resolve_area(track_id, args.area)


def _keepout_for(args, track_id: str) -> list:
    return parse_keepout(args.keepout) if args.keepout is not None else default_keepout(track_id)


def _list(args, root: Path, probe: dict | None, opts: Options) -> int:
    track = args.track or "acl_proving_ground-all"
    area = _area_for(args, track)
    if probe is None and (root / "probe.json").exists():
        probe = json.loads((root / "probe.json").read_text(encoding="utf-8"))
    pr = sc.Probe(**{**asdict(sc.Probe.fallback()), "notes": [], **(probe or {}),
                     "source": "given" if probe else "fallback"})
    lanes = sc.Lanes.of(area, keepout=_keepout_for(args, track))
    if opts.catalog == "thermal":
        cat = sc.build_thermal(pr, area, VehicleInfo(), lanes)
    elif opts.act:
        cat = sc.build_catalog_act(pr, area, VehicleInfo(), lanes, act=act_config(opts.act, pr))
    else:
        cat = sc.build_catalog(pr, area, VehicleInfo(), lanes)
    runs = sc.expand(cat, args.passes)
    tot = 0.0
    by: dict[str, list] = {}
    for r in runs:
        r["est_s"] = estimate_s(r, pr)
        tot += r["est_s"] + RESET_OVERHEAD_S
        by.setdefault(r["kind"], []).append(r)
        if opts.only and r["kind"] not in opts.only and r["group"] not in opts.only:
            continue
        print(f"{r['id']}  ~{r['est_s']:.0f} s  {r.get('role', '')}")
    print(f"probe {asdict(pr)}")
    print(f"area {area}, lanes {lanes}")
    for k, rs in by.items():
        print(f"  {k:14s} {len(rs):4d} runs  ~{sum(r['est_s'] for r in rs) / 60:5.1f} min  ({sc.excites(k)[:90]})")
    print(f"{len(runs)} runs (+3 probe), ~{tot / 60:.0f} min estimated")
    return 0


def _finish(camp: Campaign | None, code: int, status: str, detail: str = "") -> int:
    if camp is not None:
        camp.set_state(status=status, exit_code=code, detail=detail)
        camp.close_invocation(code, status)
    return code


def _drive(camp: Campaign) -> tuple[int, str, str]:
    try:
        code = camp.run()
        return code, camp.state.get("status", "done"), ""
    except Stop as s:
        camp.log(f"stopping: {s.status} ({s.detail}); rerun the same command to resume")
        return s.code, s.status, s.detail
    except Interrupted as e:
        if e.human:
            camp.log(f"human takeover ({e.reason}): stopping")
            return EXIT_HUMAN, "human_takeover", e.reason
        camp.log(f"interrupted ({e.reason})")
        return EXIT_FAIL, "interrupted", e.reason
    except KeyboardInterrupt:
        return 130, "ctrl_c", ""
    except Exception as e:  # noqa: BLE001
        camp.log(traceback.format_exc())
        return EXIT_FAIL, "error", f"{type(e).__name__}: {e}"


def _run_offline(args, root: Path, opts: Options, env=None) -> int:
    track = args.track or "acl_proving_ground-all"
    if env is None:
        if args.env == "dyn":
            from dynenv import DynEnv
            env = DynEnv(args.dyn_model or None)
        else:
            from envs import KinematicConfig, KinematicEnv
            env = KinematicEnv(cfg=KinematicConfig(a_drive_max=12.0, traction_mps2=8.0))
    sess = OfflineSession(env, {"track_id": track, "car_id": f"dyn:{Path(args.dyn_model).stem}" if args.dyn_model
                                else args.env})
    area = _area_for(args, track)
    camp = Campaign(sess, root, area, env.vehicle, _keepout_for(args, track), opts, log=lambda *a: print(*a, flush=True))
    try:
        camp.write_meta(sess.info)
    except Stop as s:
        print(s, file=sys.stderr)
        return s.code
    code, status, detail = _drive(camp)
    code = _finish(camp, code, status, detail)
    if (root / "meta.json").exists() and read_jsonl(root / "runs.jsonl"):
        res = design_check(root)
        print(f"design check: {res['runs']} runs, game time ~{res['game_time_h']} h, {len(res['violations'])} "
              f"violations -> {root / 'design.md'}", flush=True)
    return code


def _run_game(args, root: Path, opts: Options) -> int:
    from gamelock import GameLock, GameLockHeld
    names = tuple(n.strip() for n in args.game_process.split(",") if n.strip())
    if not args.no_game_check and process_running(names) is False:
        print(f"the game is not running ({', '.join(names)} not found); not starting", file=sys.stderr)
        return EXIT_NOT_READY
    lock = GameLock(args.agent or f"campaign.py {args.session}")
    try:
        lock.acquire()
    except GameLockHeld as e:
        print(f"{e}; not starting", file=sys.stderr)
        return EXIT_NOT_READY
    camp = None
    code, status = EXIT_FAIL, "error"
    sampler = None
    if args.tyre_temp:    # its own process: a sampler thread here could stall the driver loop past the command lease
        (root / "tyretemp").mkdir(parents=True, exist_ok=True)
        stop_file = root / "tyretemp" / ".stop"
        stop_file.unlink(missing_ok=True)
        sampler = subprocess.Popen([sys.executable, str(HERE / "tyretemp.py"), "record", "--out", str(root / "tyretemp"),
                                    "--until-file", str(stop_file)],
                                   creationflags=0x4000 if sys.platform == "win32" else 0)   # below normal
    try:
        sess = GameSession(args.stale_s, args.relay_retries, names, check_process=not args.no_game_check)
        try:
            sess.open()
        except TimeoutError as e:
            print(f"relay not ready: {e}", file=sys.stderr)
            return EXIT_NOT_READY
        track = args.track or sess.info.get("track_id", "")
        try:
            area = _area_for(args, track)
        except (OSError, ValueError) as e:
            print(f"no open area for track '{track}': {e}", file=sys.stderr)
            sess.close()
            return EXIT_NOT_READY
        camp = Campaign(sess, root, area, sess.env.vehicle, _keepout_for(args, track), opts,
                        log=lambda *a: print(*a, flush=True))
        try:
            camp.write_meta(sess.info)
        except Stop as s:
            print(s, file=sys.stderr)
            sess.close()
            return s.code
        code, status, detail = _drive(camp)
        sess.close()
        _finish(camp, code, status, detail)
    finally:
        if sampler is not None:
            (root / "tyretemp" / ".stop").write_text("stop")
            try:
                sampler.wait(timeout=15)
            except subprocess.TimeoutExpired:
                sampler.kill()
        lock.release()
    if camp is not None and code == 0 and status == "done" and not args.no_post:
        camp.set_state(phase="post", status="converting")
        try:
            post_convert(root, Path(args.bags_root))
            camp.set_state(phase="post", status="done")
        except Exception as e:  # noqa: BLE001
            camp.set_state(phase="post", status="post_failed", detail=f"{type(e).__name__}: {e}")
            print(f"post-step failed ({e}); rerun with --post-only {args.session}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
