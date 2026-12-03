"""Imitation data in DynEnv with domain randomization (docs/11_imitation.md): a teacher drives (BC) or the student /
a beta-mixture drives with the teacher labelling in shadow (DAgger). Observations always come from the estimator
(contract ac-drive-policy, docs/09): DatasetRecorder runs its own estimator on what the car sensed and commits the
EXECUTED command, exactly as at deployment.

  # BC data: the trim teacher (set C) on the KSAE skidpad, 200 randomized episodes
  pixi run python apps/laplab/policy/collect.py --name skid_bc0 --episodes 200 \
      --teacher "name=C,driver=trim,params=bridge/recordings/imitation/teacher_C_dynrob.json,transitions=clothoid"
  # DAgger data: the student drives (beta 0: never the teacher), the teacher labels in shadow
  pixi run python apps/laplab/policy/collect.py --name skid_dg1 --episodes 120 --student <x.onnx> --beta 0 ...

Teacher: any bench.py candidate spec (bench.driver_stack), so the NMPC teacher is a config change:
  --teacher "name=mpc,driver=mpc.driver:make,est=st,params=<mpc.json>"
By default the teacher sees the TRUE state (privileged; --teacher-obs seen: what the car sensed, through its own
est= if any). Its estimator (if any) is committed with the executed command.

Teacher state in shadow (DAgger): a stateful teacher (trim: pedal slew state, integrators, slip filters) that only
labels sees the student's trajectory with its own memory. Trajectory-driven state (integrals of the path error,
slip filters, speed PI) follows the executed trajectory anyway. --sync own (default) leaves the teacher's actuator
memory as its own commands made it; --sync exec sets it to the executed command every frame (trim: the slewed
throttle / brake; a driver may define sync_executed(cmd) instead). With trim, exec anchors the long label to the
student's own pedal (one slew step away) and the student drifts slower over the iterations; own gave the better
closed loop (docs/11 section 7). --twin runs a second teacher with the other sync mode and reports how far the two
label sets differ (label_rmse_twin).

Domain randomization per episode (sample_specs): model (v0 / v1 / ...), front and rear tyre friction, actuator
delay +0/+1 frame, start pose, a sensing condition from bench.CONDITIONS (localization noise / latency; the
teacher keeps the wheel signals). Seeds of the training data start at 10000 (bench evaluation seeds are small).

Output: bridge/recordings/datasets/<name>/ (one shard per episode, dataset.json, episodes.jsonl). Never in git.
Resources: while the game lock is held by a live process, at most 2 workers (below-normal priority).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAPLAB = HERE.parent
REPO = LAPLAB.parents[1]
# run as a script: apps/laplab/policy must NOT shadow apps/laplab (policy/driver.py vs laplab/driver.py)
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != HERE]
if str(LAPLAB) not in sys.path:
    sys.path.insert(0, str(LAPLAB))

import numpy as np  # noqa: E402

from policy import contract as C  # noqa: E402
from policy.dataset import DatasetRecorder, DatasetWriter, index_dataset  # noqa: E402

DATASETS = REPO / "bridge" / "recordings" / "datasets"
MODELS = {k: f"bridge/recordings/models/ucm_2016_dyn_{k}.json" for k in ("v0", "v1", "v2", "v3", "v3c")}
# v3 / v3c: the game's tyres cold / warm (+10-18 % peak mu between sessions, docs/12 section 7-9): randomize grip across
# that range with --models v3,v3c (and --grip) rather than the bench's x0.95 / x1.05.
DEFAULT_TEACHER = ("name=C,driver=trim,params=bridge/recordings/imitation/teacher_C_dynrob.json,"
                   "transitions=clothoid")
DEFAULT_EVENT = "skidpad:acl_proving_ground-all:ksae"
# sensing conditions of the randomization (bench.CONDITIONS names) and their weights
DR_CONDS = {"nominal": 0.4, "loc low": 0.15, "loc mid": 0.15, "loc high": 0.1, "latency 2f": 0.1, "latency 3f": 0.1}
SEED0 = 10000


# ----------------------------------------------------------------------------------------------- resources
def budget(max_workers: int = 4) -> tuple[int, str, dict | None]:
    """(workers, torch device, lock holder): <= 2 workers and the CPU while a live process holds the game lock."""
    from gamelock import holder
    h = holder()
    if h is not None:
        return min(2, max_workers), "cpu", h
    dev = "cpu"
    try:
        import torch
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # noqa: BLE001
        pass
    return max_workers, dev, None


def resolve(p: str) -> str:
    """Repo-relative paths -> absolute (worker processes and other cwds)."""
    q = Path(p)
    return str(q if q.is_absolute() else (REPO / q)).replace("\\", "/")


def abs_spec(spec):
    """abs_spec for a spec string or a {event kind: spec} dict (policy/layouts.py)."""
    if isinstance(spec, dict):
        return {k: _abs_spec(v) for k, v in spec.items()}
    return _abs_spec(spec)


def _abs_spec(spec: str) -> str:
    """A bench candidate spec string with its params= / model= file paths made absolute."""
    if not isinstance(spec, str):
        return spec
    parts = []
    for kv in (x for x in spec.split(",") if x.strip()):
        k, _, v = kv.partition("=")
        if k.strip() in ("params", "model") and v:
            v = resolve(v)
        parts.append(f"{k}={v}")
    return ",".join(parts)


# ----------------------------------------------------------------------------------------------- episodes
@dataclass
class EpisodeSpec:
    ep: int
    model: str = "v0"                    # MODELS key or a model JSON path
    front: float = 1.0                   # tyre friction factors
    rear: float = 1.0
    delay: int = 0                       # extra actuator delay (frames)
    start: tuple = (0.0, 0.0, 0.0)       # (lateral m, forward m, yaw rad)
    cond: str = "nominal"                # bench.CONDITIONS name (sensing)
    seed: int = 0
    event: str = DEFAULT_EVENT

    @property
    def tag(self) -> str:
        return (f"{Path(self.model).stem if self.model not in MODELS else self.model}|f{self.front:.3f}"
                f" r{self.rear:.3f} d{self.delay}|{self.cond}")


def sample_specs(n: int, seed: int = 0, models=("v0", "v1"), conds: dict | None = None, ep0: int = 0,
                 events=(DEFAULT_EVENT,), grip=(0.92, 1.08), balance=(0.96, 1.04), p_delay: float = 0.3,
                 start_lat: float = 0.15, start_fwd: float = 0.10, start_yaw_deg: float = 1.5) -> list[EpisodeSpec]:
    """n randomized episodes (deterministic in seed)."""
    rng = np.random.default_rng([SEED0, int(seed)])
    conds = conds or DR_CONDS
    names = list(conds)
    w = np.asarray([conds[k] for k in names], float)
    w /= w.sum()
    out = []
    for i in range(n):
        f = float(rng.uniform(*grip))
        r = float(np.clip(f * rng.uniform(*balance), grip[0] - 0.02, grip[1] + 0.02))
        out.append(EpisodeSpec(
            ep=ep0 + i, model=models[i % len(models)], front=round(f, 4), rear=round(r, 4),
            delay=int(rng.random() < p_delay),
            start=(float(rng.uniform(-start_lat, start_lat)), float(rng.uniform(-start_fwd, start_fwd)),
                   math.radians(float(rng.uniform(-start_yaw_deg, start_yaw_deg)))),
            cond=names[int(rng.choice(len(names), p=w))], seed=SEED0 + 1000 * int(seed) + i,
            event=events[i % len(events)]))
    return out


_MODEL_CACHE: dict[str, dict] = {}


def model_json(key: str) -> dict:
    """MODELS key, a model JSON path, or 'default' (the synthetic DynEnv defaults; tests)."""
    from dynenv import default_params as dyn_defaults, load_params
    if key == "default":
        return dyn_defaults()
    path = resolve(MODELS.get(key, key))
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = load_params(path)
    return _MODEL_CACHE[path]


class TrueTap:
    """Env wrapper that keeps the last TRUE observation (for a privileged teacher) and forwards observe()."""

    def __init__(self, env, trace: bool = False):
        self.env = env
        self.vehicle = env.vehicle
        self.last_true = None
        self._observe = getattr(env, "observe", None)
        self.trace = [] if trace else None     # (steer, long, vx, vy, r) per step: smoothness()

    def reset(self, x, y, yaw):
        self.last_true = self.env.reset(x, y, yaw)
        return self.last_true

    def step(self, cmd):
        self.last_true = self.env.step(cmd)
        if self.trace is not None:
            o = self.last_true
            self.trace.append((float(cmd.steer), float(cmd.throttle) - float(cmd.brake), float(o.vx), float(o.vy),
                               float(o.yaw_rate)))
        return self.last_true

    def observe(self, o):
        return self._observe(o) if self._observe is not None else o

    def release(self):
        self.env.release()

    def __getattr__(self, name):
        if name == "env":
            raise AttributeError(name)
        return getattr(self.env, name)


def _unwrap(d):
    """The innermost driver behind EstimatedDriver (.inner) / bench.PolicyAdapter (.d)."""
    seen = set()
    while id(d) not in seen:
        seen.add(id(d))
        nxt = d.__dict__.get("inner") or d.__dict__.get("d")
        if nxt is None:
            return d
        d = nxt
    return d


def sync_state(driver, cmd) -> bool:
    """Make a teacher's actuator memory follow the executed command: driver.sync_executed(cmd) if it has one,
    else the innermost driver's commit_executed(cmd) (MpcDriver: x0's steering and Fx start from the command
    the car really got), else the trim driver's slewed pedal state (thr, brk). Returns whether anything was
    synced. (An EstimatedDriver's commit_executed only commits its estimator: that is done for every
    external_commit teacher in either mode.)"""
    d = _unwrap(driver)
    for name in ("sync_executed", "commit_executed"):
        f = getattr(d, name, None)
        if callable(f):
            f(cmd)
            return True
    if hasattr(d, "thr") and hasattr(d, "brk"):
        d.thr, d.brk = float(cmd.throttle), float(cmd.brake)
        return True
    return False


class ImitationDriver:
    """The teacher and (optionally) the student see the same frame; one of them drives.

    beta: probability that the teacher drives a segment of `hold` frames (1: BC, 0: the student only). The
    command that was sent is committed to every external-commit estimator (student, teacher's own est=).
    shadow_cmds = {"teacher": ..., "student": ..., "teacher_twin": ...} for the DatasetRecorder (teacher=
    "teacher"). dart: (steer std, long std) of AR(1) noise added to the TEACHER's executed command (labels stay
    clean). After the scored part the teacher brings the car to a stop."""

    def __init__(self, teacher, student=None, tap: TrueTap | None = None, beta: float = 1.0, hold: int = 30,
                 rng=None, sync: str = "own", teacher_obs: str = "true", twin=None, dart=(0.0, 0.0),
                 dart_rho: float = 0.95):
        if sync not in ("exec", "own"):
            raise ValueError("sync must be 'exec' or 'own'")
        self.teacher, self.student, self.tap, self.twin = teacher, student, tap, twin
        self.beta, self.hold = float(beta), max(1, int(hold))
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.sync, self.teacher_obs = sync, teacher_obs
        self.dart = tuple(float(x) for x in dart)
        self.dart_rho = float(dart_rho)
        self.oracle = True            # log the teacher's internal state (t_*) for the feature recorder
        self._stop = False
        self.reset_stats()

    def reset_stats(self):
        self.k = 0
        self.use_teacher = True
        self.n_teacher = self.n_student = 0
        self.d_ts = []            # (teacher - student) action per frame while not stopping
        self.d_twin = []          # (teacher - twin teacher) action per frame
        self.noise = np.zeros(2)
        self.shadow_cmds = {}
        self.log = {}

    @property
    def stop_mode(self):
        return self._stop

    @stop_mode.setter
    def stop_mode(self, v):
        self._stop = bool(v)
        for d in (self.teacher, self.student, self.twin):
            if d is not None:
                d.stop_mode = self._stop

    def reset(self):
        self._stop = False
        for d in (self.teacher, self.student, self.twin):
            if d is not None:
                d.reset()
        self.reset_stats()

    def predicted_time(self) -> float:
        return self.teacher.predicted_time()

    def _noisy(self, cmd):
        from driver import Command
        if not any(self.dart) or self._stop:
            return cmd
        r = self.dart_rho
        self.noise = r * self.noise + math.sqrt(1.0 - r * r) * self.rng.normal(0.0, 1.0, 2) * np.asarray(self.dart)
        c = C.action_to_command(np.clip(C.command_to_action(cmd) + self.noise, -1.0, 1.0))
        return Command(steer=c.steer, throttle=c.throttle, brake=c.brake, gear=cmd.gear)

    def act(self, o):
        o_t = self.tap.last_true if (self.teacher_obs == "true" and self.tap is not None
                                     and self.tap.last_true is not None) else o
        ct = self.teacher.act(o_t)
        ctw = self.twin.act(o_t) if self.twin is not None else None
        cs = self.student.act(o) if self.student is not None else None
        if self.k % self.hold == 0:
            self.use_teacher = self.student is None or self.rng.random() < self.beta
        self.k += 1
        teacher_drives = self._stop or self.use_teacher or cs is None
        cmd = self._noisy(ct) if teacher_drives else cs
        if not self._stop:
            if teacher_drives:
                self.n_teacher += 1
            else:
                self.n_student += 1
            at = C.command_to_action(ct)
            if cs is not None:
                self.d_ts.append(at - C.command_to_action(cs))
            if ctw is not None:
                self.d_twin.append(at - C.command_to_action(ctw))
        for d in (self.teacher, self.student, self.twin):
            if d is not None and getattr(d, "external_commit", False):
                d.commit_executed(cmd)
        if cs is not None and cmd is not cs:
            f = getattr(_unwrap(self.student), "replace_executed", None)
            if callable(f):
                f(cmd)                          # the student's action history = what was sent
        if self.sync == "exec":
            sync_state(self.teacher, cmd)
        elif self.twin is not None:
            sync_state(self.twin, cmd)          # the twin runs the other mode
        self.shadow_cmds = {"teacher": ct}
        if cs is not None:
            self.shadow_cmds["student"] = cs
        if ctw is not None:
            self.shadow_cmds["teacher_twin"] = ctw
        self.log = {"stop_mode": self._stop, "teacher_drives": teacher_drives}
        if self.oracle:
            from policy.features import teacher_state
            self.log.update(teacher_state(self.teacher, float(getattr(o_t, "t", 0.0))))
        return cmd

    def stats(self) -> dict:
        def rmse(v):
            if not v:
                return None
            a = np.asarray(v)
            return [round(float(np.sqrt(np.mean(a[:, 0] ** 2))), 4), round(float(np.sqrt(np.mean(a[:, 1] ** 2))), 4)]
        n = self.n_teacher + self.n_student
        return {"teacher_frac": round(self.n_teacher / n, 4) if n else None,
                "label_rmse_student": rmse(self.d_ts), "label_rmse_twin": rmse(self.d_twin)}


def smoothness(trace, dt: float = C.DT) -> dict:
    """Smoothness of a run: p99 / max steering rate (1/s, normalized steer), p99 steering acceleration (1/s^2),
    p99 long-action rate, p99 lateral jerk (m/s^3, a_y = vx r + dvy/dt of the true state); frames with vx > 2 m/s."""
    if not trace or len(trace) < 5:
        return {}
    a = np.asarray(trace, dtype=np.float64)
    a = a[a[:, 2] > 2.0]                  # moving only (the episode end zeroes the steering at standstill)
    if len(a) < 5:
        return {}
    ds = np.diff(a[:, 0]) / dt
    dds = np.diff(ds) / dt
    dl = np.diff(a[:, 1]) / dt
    ay = a[1:, 2] * a[1:, 4] + np.diff(a[:, 3]) / dt
    jerk = np.diff(ay) / dt
    q = lambda v: round(float(np.percentile(np.abs(v), 99)), 3)  # noqa: E731
    return {"steer_rate_p99": q(ds), "steer_rate_max": round(float(np.abs(ds).max()), 3), "steer_acc_p99": q(dds),
            "long_rate_p99": q(dl), "lat_jerk_p99": q(jerk)}


def student_template(teacher_spec) -> dict:
    """The parts of the student's candidate that come from the teacher: the path parameters (params, e.g. the
    skidpad 'line') and the course options (transitions, friction circle). The student must see the path the
    teacher was trained on, at training and at deployment."""
    import bench
    t = bench.as_candidate(teacher_spec)
    return {"params": dict(t.params), "source": t.source, "transitions": t.transitions,
            "friction_circle": t.friction_circle}


def student_spec(onnx: str, teacher_spec, est: str = "st", name: str = "student"):
    """bench.py candidate spec of an ONNX student with the teacher's path parameters (a dict of them for a
    {event kind: teacher spec} dict)."""
    if isinstance(teacher_spec, dict):
        return {k: student_spec(onnx, v, est, name) for k, v in teacher_spec.items()}
    tpl = student_template(teacher_spec)
    drv = "policy.driver:make"
    try:
        from policy.features import X_CONTRACT
        if C.read_onnx_metadata(resolve(onnx)).get("contract") == X_CONTRACT:
            drv = "policy.features:make"           # experimental extra-input student (docs/11 section 8)
    except (OSError, ValueError, ImportError):
        pass
    s = f"name={name},driver={drv},est={est},model={resolve(onnx)}"
    if tpl["source"]:
        s += f",params={resolve(tpl['source'])}"
    if tpl["transitions"] != "tangent":
        s += f",transitions={tpl['transitions']}"
    if tpl["friction_circle"] != "auto":
        s += f",fc={tpl['friction_circle']}"
    return s


def act_pick(seed: int, frac: float) -> bool:
    """Whether an episode (by its seed) gets the actuator DR when only a fraction of the episodes does."""
    return frac >= 1.0 or (frac > 0.0 and float(np.random.default_rng([int(seed), 0xAC7]).random()) < frac)


def dart_for(job: dict, actuated: bool) -> tuple:
    """The DART noise of an episode; job['dart_act'] False: none in actuator-DR episodes. On by default since A4's
    mpc_exec_band (0bae7bc): before it the MPC teacher planned from the noisy executed steering, integrated the
    noise into a random walk at the example EPS's rate limit and lost the car (4 of 4 off course at 0.02); with it
    0 of 8 (docs/11 section 11.8)."""
    d = tuple(float(x) for x in job.get("dart", (0.0, 0.0)))
    return d if (not actuated or job.get("dart_act", True)) else (0.0, 0.0)


def run_job(job: dict) -> dict:
    """One episode (top level for worker processes). job: spec (EpisodeSpec dict), teacher (spec), student (spec
    or None), est, root, prefix, beta, hold, sync, teacher_obs, twin, dart."""
    import bench
    from policy.layouts import course as make_course, teacher_for
    from driver import default_params
    from dynenv import DynEnv
    from episode import EpisodeConfig, run_episode
    from noise import NoisyEnv, loc_noise
    import robust
    w0 = time.time()
    sp = EpisodeSpec(**{**job["spec"], "start": tuple(job["spec"]["start"])})
    ev = bench.parse_event(sp.event)
    base = model_json(sp.model)
    m = robust.scale_mu(base, sp.front, sp.rear) if (sp.front, sp.rear) != (1.0, 1.0) else base
    if sp.delay:
        m = robust.add_delay(m, sp.delay)
    ss = np.random.SeedSequence([sp.seed, zlib.crc32(sp.cond.encode()), zlib.crc32(sp.event.encode())])
    r_env, r_mix, r_act = (np.random.default_rng(s) for s in ss.spawn(3))
    act_draw = None
    if job.get("act_profile"):
        # actuator-dynamics DR (docs/14): one draw of the vehicle profile's dr ranges, in the plant (DynEnv)
        import actuator
        prof = actuator.sample_profile(actuator.load_profile(job["act_profile"]), r_act)
        act_draw = prof.get("sampled_from", {}).get("draw")
        m = actuator.attach(m, prof)
        act_info = actuator.mpc_limits(prof, base)
    env = DynEnv(m)
    veh = env.vehicle
    cond = bench.CONDITIONS[sp.cond]
    if cond.get("perc") or cond.get("model"):
        raise ValueError(f"condition '{sp.cond}': sensing conditions only (no perception, no model)")
    lcfg = loc_noise(cond.get("loc"))
    if (not lcfg.is_zero) or (not cond.get("privileged", True)) or not cond.get("vy", True):
        env = NoisyEnv(env, lcfg, privileged=cond.get("privileged", True), slip_est=cond.get("slip_est", False),
                       seed=r_env, vy=cond.get("vy", True))
    tap = TrueTap(env, trace=bool(job.get("student_only")) or not job.get("root"))

    tc = bench.as_candidate(teacher_for(job["teacher"], sp.event))
    if act_draw is not None and tc.estimator and tc.est_delay is None:
        # privileged teacher: its estimator predicts over the drawn actuator's dead time too (A4: est_delay 2 for
        # the example EPS = 1 frame of the plant + the actuator's)
        from dataclasses import replace as _replace
        tc = _replace(tc, est_delay=1 + int(act_info["steer_delay_frames"]))
    tpar = {**default_params(), **tc.params}
    course = make_course(ev["track"], veh, event=ev["kind"], scoring=ev["scoring"], **bench.course_options(tc))
    tpath = course.path(tpar)
    teacher, _ = bench.driver_stack(tc, tpath, veh, tpar, course, base, external_commit=True)
    if act_draw is not None:
        # the teacher knows the drawn actuator (MPC: input-rate bounds, lag state, trim fallback slew; docs/14)
        import actuator
        actuator.notify_actuator(teacher, prof)
    twin = None
    if job.get("twin"):
        twin, _ = bench.driver_stack(tc, tpath, veh, tpar, course, base, external_commit=True)
    # the student's course and path: the student template (teacher's path parameters, course options; path driver)
    tpl = student_template(tc)
    spar = {**default_params(), **tpl["params"]}
    scourse = make_course(ev["track"], veh, event=ev["kind"], scoring=ev["scoring"], driver="path",
                          transitions=tpl["transitions"], friction_circle=tpl["friction_circle"])
    spath = scourse.path(spar)
    student = None
    if job.get("student"):
        sc = bench.as_candidate(teacher_for(job["student"], sp.event))
        student, _ = bench.driver_stack(sc, spath, veh, spar, scourse, base, external_commit=True)
    if job.get("student_only"):
        # validation: the student drives alone (no teacher, nothing recorded)
        drv, _ = bench.driver_stack(sc, spath, veh, spar, scourse, base)
        res = run_episode(tap, drv, scourse.make_timer(spath), robust.shifted(scourse.start_pose(spath), sp.start),
                          EpisodeConfig(traj_hz=0.0))
        return {"ep": sp.ep, "tag": sp.tag, "spec": asdict(sp), "act_draw": act_draw, "status": res["status"],
                "reason": res.get("reason", ""), "cost": res["cost"], "cones": len(res.get("cones_hit", [])),
                "frames": 0, "progress_m": res.get("progress_m"), "teacher_frac": 0.0,
                "smooth": smoothness(tap.trace), "wall_s": round(time.time() - w0, 2)}
    drv = ImitationDriver(teacher, student, tap, beta=job.get("beta", 1.0), hold=job.get("hold", 30), rng=r_mix,
                          sync=job.get("sync", "own"), teacher_obs=job.get("teacher_obs", "true"), twin=twin,
                          dart=dart_for(job, act_draw is not None))
    est = job.get("est", "st")
    if not job.get("root"):
        # reference run of the teacher (validation): nothing recorded
        res = run_episode(tap, drv, course.make_timer(tpath), robust.shifted(course.start_pose(tpath), sp.start),
                          EpisodeConfig(traj_hz=0.0))
        return {"ep": sp.ep, "tag": sp.tag, "spec": asdict(sp), "act_draw": act_draw, "status": res["status"],
                "reason": res.get("reason", ""), "cost": res["cost"], "cones": len(res.get("cones_hit", [])),
                "frames": 0, "progress_m": res.get("progress_m"), **drv.stats(), "smooth": smoothness(tap.trace),
                "wall_s": round(time.time() - w0, 2)}
    from policy.features import FeatureBuilder
    writer = DatasetWriter(job["root"], teacher=tc.spec(), obs_source=C.obs_source(est),
                           prefix=f"{job['prefix']}{sp.ep:05d}", shard_frames=10 ** 9,
                           extra={"episode": asdict(sp), "student": job.get("student"), "act_draw": act_draw})
    corridor = scourse.corridor(spath) if hasattr(scourse, "corridor") else None
    rec = DatasetRecorder(writer, spath, corridor, event=ev["kind"], vehicle=veh, model_params=base, estimator=est,
                          cond=f"{sp.model}/{sp.cond}", ep=sp.ep, teacher="teacher",
                          features=FeatureBuilder(veh, oracle=True) if job.get("features", True) else None)
    res = run_episode(tap, drv, course.make_timer(tpath), robust.shifted(course.start_pose(tpath), sp.start),
                      EpisodeConfig(traj_hz=0.0), recorder=rec)
    writer.close()
    return {"ep": sp.ep, "tag": sp.tag, "spec": asdict(sp), "act_draw": act_draw, "status": res["status"], "reason": res.get("reason", ""),
            "cost": res["cost"], "cones": len(res.get("cones_hit", [])), "frames": rec.frames,
            "progress_m": res.get("progress_m"), **drv.stats(), "wall_s": round(time.time() - w0, 2)}


def collect(name: str, specs: list[EpisodeSpec], teacher: str = DEFAULT_TEACHER, student: str | None = None,
            est: str = "st", beta: float = 1.0, hold: int = 30, sync: str = "own", teacher_obs: str = "true",
            twin: bool = False, dart=(0.0, 0.0), workers: int = 4, root: Path | None = None, prefix: str = "e",
            overwrite: bool = False, verbose: bool = True, act_profile: str = "", act_frac: float = 1.0) -> dict:
    """Runs the episodes (worker processes at below-normal priority), indexes the dataset, writes episodes.jsonl
    and returns {"dataset": dataset.json, "episodes": rows, "summary": ...}."""
    from lowprio import below_normal, low_priority_pool
    below_normal()
    teacher = abs_spec(teacher)
    student = abs_spec(student) if student else None
    root = Path(root) if root is not None else DATASETS / name
    if root.exists() and any(root.glob("shard_*.npz")):
        if not overwrite:
            raise FileExistsError(f"{root} has shards (overwrite=True to replace)")
        for p in list(root.glob("shard_*.npz")) + list(root.glob("tmp_*.npz")):
            p.unlink()
    root.mkdir(parents=True, exist_ok=True)
    jobs = [{"spec": asdict(s), "teacher": teacher, "student": student, "est": est, "root": str(root),
             "prefix": prefix, "beta": beta, "hold": hold, "sync": sync, "teacher_obs": teacher_obs, "twin": twin,
             "dart": list(dart),
             "act_profile": resolve(act_profile) if act_profile and act_pick(s.seed, act_frac) else ""}
            for s in specs]
    t0 = time.time()
    rows = []

    def show(r):
        if verbose:
            print(f"  [{len(rows):4d}/{len(jobs)}] ep {r['ep']:5d} {r['tag']:42s} {r['status']:3s} cost "
                  f"{r['cost']:8.3f} cones {r['cones']} frames {r['frames']:5d} teacher {r['teacher_frac']}"
                  f" {time.time() - t0:6.0f} s", flush=True)

    if workers <= 1:
        for j in jobs:
            rows.append(run_job(j))
            show(rows[-1])
    else:
        from concurrent.futures import as_completed
        with low_priority_pool(workers) as ex:
            futs = [ex.submit(run_job, j) for j in jobs]
            for f in as_completed(futs):
                rows.append(f.result())
                show(rows[-1])
    rows.sort(key=lambda r: r["ep"])
    with open(root / "episodes.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    summ = summarize(rows)
    from estimator import estimator_config
    ecfg = estimator_config(est)
    meta = index_dataset(root, teacher=bench_spec(teacher), extra={
        "student": student, "beta": beta, "hold": hold, "sync": sync, "teacher_obs": teacher_obs, "dart": list(dart),
        "act_profile": act_profile, "act_frac": act_frac,
        "estimator": est, "estimator_label": ecfg.label if ecfg is not None else "none",
        "est_delay_frames": {k: _delay_frames(k, est) for k in sorted({s.model for s in specs})},
        "events": sorted({s.event for s in specs}), "summary": summ, "wall_s": round(time.time() - t0, 1)})
    if verbose:
        print(f"{name}: {meta['frames']} frames, {meta['episodes']} episodes, DNF {summ['dnf']}, "
              f"{time.time() - t0:.0f} s", flush=True)
    return {"dataset": meta, "episodes": rows, "summary": summ}


def bench_spec(spec):
    import bench
    if isinstance(spec, dict):
        return {k: bench.as_candidate(v).spec() for k, v in spec.items()}
    return bench.as_candidate(spec).spec()


def _delay_frames(model_key: str, est: str) -> dict:
    """Actuator dead time the estimator assumes (frames): the spec's act= or the nominal model JSON's."""
    from estimator import estimator_config
    c = estimator_config(est)
    m = model_json(model_key)
    ds = int(m.get("steering", {}).get("delay_frames", 1))
    dp = int(m.get("powertrain", {}).get("delay_frames", 1))
    if c is not None and c.steer_delay_frames is not None:
        ds = int(c.steer_delay_frames)
    if c is not None and c.pedal_delay_frames is not None:
        dp = int(c.pedal_delay_frames)
    return {"steer": ds, "pedal": dp}


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r["status"] == "ok"]
    def mean(k, rs):
        v = [r[k] for r in rs if r.get(k) is not None]
        return round(float(np.mean(v)), 4) if v else None
    out = {"episodes": len(rows), "dnf": len(rows) - len(ok), "cones": sum(r["cones"] for r in rows),
           "frames": sum(r["frames"] for r in rows), "mean_cost_ok": mean("cost", ok),
           "teacher_frac": mean("teacher_frac", rows)}
    for k in ("label_rmse_student", "label_rmse_twin"):
        v = [r[k] for r in rows if r.get(k)]
        out[k] = [round(float(np.mean([x[0] for x in v])), 4), round(float(np.mean([x[1] for x in v])), 4)] if v else None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="dataset name (bridge/recordings/datasets/<name>/)")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="randomization seed (training data: 10000 + 1000*seed + i)")
    ap.add_argument("--teacher", default=DEFAULT_TEACHER, help="bench.py candidate spec of the teacher, or a "
                    "teacher set per event kind: trim | mpc (policy/layouts.py TEACHERS)")
    ap.add_argument("--layouts", default="", help="layout distribution: skid=40,endu=40 = the first 40 TRAIN layouts "
                    "of each family (policy/layouts.py); --event adds fixed events to it (layouts.with_fixed)")
    ap.add_argument("--student", default="", help="student ONNX (DAgger) or a full bench spec")
    ap.add_argument("--beta", type=float, default=1.0, help="P(teacher drives a segment); 1 = BC")
    ap.add_argument("--hold", type=int, default=30, help="segment length of the beta mixture (frames)")
    ap.add_argument("--sync", choices=["exec", "own"], default="own", help="teacher actuator memory in shadow")
    ap.add_argument("--twin", action="store_true", help="also run a teacher with the other sync mode (label diff)")
    ap.add_argument("--teacher-obs", choices=["true", "seen"], default="true")
    ap.add_argument("--act-profile", default="", help="vehicle profile (laplab-vehicle-profile/1): actuator "
                    "dynamics in the plant, one draw of its dr ranges per episode (docs/14)")
    ap.add_argument("--act-frac", type=float, default=1.0, help="share of the episodes with the actuator DR")
    ap.add_argument("--dart", default="auto", help="AR(1) noise std on the teacher's executed steer,long; auto: "
                    "layouts.MPC_DART for an MPC teacher driving alone (beta 1), else 0,0")
    ap.add_argument("--est", default="st", help="estimator spec of the observations (obs_source)")
    ap.add_argument("--models", default="v0,v1")
    ap.add_argument("--event", action="append", default=[], help=f"bench event spec (repeat; default {DEFAULT_EVENT})")
    ap.add_argument("--conds", default="", help="sensing conditions name:weight,... (default DR_CONDS)")
    ap.add_argument("--grip", default="0.92,1.08", help="front tyre friction factor range lo,hi (rear = front x U(0.96, 1.04))")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)
    workers, _, h = budget(args.workers)
    if h is not None:
        print(f"game lock held by PID {h.get('pid')} ({h.get('agent')}): {workers} workers", flush=True)
    conds = None
    if args.conds:
        conds = {}
        for kv in args.conds.split(","):
            k, _, v = kv.partition(":")
            conds[k.strip()] = float(v or 1.0)
    from policy.layouts import MPC_DART, is_mpc_teacher, parse_layouts, resolve_teacher, with_fixed
    args.teacher = resolve_teacher(args.teacher)
    if args.dart == "auto":
        args.dart = ",".join(map(str, MPC_DART if is_mpc_teacher(args.teacher) and args.beta >= 1.0 else (0.0, 0.0)))
        print(f"dart {args.dart}", flush=True)
    events = with_fixed(parse_layouts(args.layouts), args.event) if args.layouts else (args.event or [DEFAULT_EVENT])
    specs = sample_specs(args.episodes, args.seed, models=tuple(args.models.split(",")), conds=conds,
                         events=tuple(events), grip=tuple(float(x) for x in args.grip.split(",")))
    student = None
    if args.student:
        student = args.student if "driver=" in args.student else student_spec(args.student, args.teacher, args.est)
    collect(args.name, specs, teacher=args.teacher, student=student, est=args.est, beta=args.beta, hold=args.hold,
            sync=args.sync, teacher_obs=args.teacher_obs, twin=args.twin,
            dart=tuple(float(x) for x in args.dart.split(",")), workers=workers, overwrite=args.overwrite,
            act_profile=args.act_profile, act_frac=args.act_frac)
    return 0


if __name__ == "__main__":
    sys.exit(main())
