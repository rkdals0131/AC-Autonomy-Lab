"""Localization noise: what the driver sees instead of the ground truth (GT) state.

    env = NoisyEnv(DynEnv(model), loc="mid", privileged=False, slip_est=True, seed=3)
    obs = env.reset(x, y, yaw)        # TRUE state (for the timer, cone hits, logs)
    seen = env.observe(obs)           # what the driver gets (run_episode calls this when the env has it)

The wrapper keeps the environment interface (reset / step / release); `step` and `reset` return the true
observation so that timers and penalties stay on GT, and `observe(obs)` returns the estimate for the same frame.
episode.run_episode feeds the timer with the return value of `step` and the driver with `env.observe(...)`.

Noise model (all per episode, seeded; `LocNoise` holds the numbers, `LOC_LEVELS` the presets):
- position: white noise (sigma_pos_m, per axis, world frame) + a slowly drifting bias per axis, a first-order
  Gauss-Markov process (stationary std pos_bias_m, correlation time bias_tau_s). Drift is what odometry/SLAM and
  GNSS multipath look like over a lap; white noise alone averages out in a controller.
- yaw: white (sigma_yaw_deg) + Gauss-Markov bias (yaw_bias_deg, same tau);
- speed: a scale error constant over the episode (speed_scale, std of the factor - 1; wheel radius / odometry
  calibration) + white noise (sigma_v_mps) on vx and vy;
- yaw rate: a constant bias (yaw_rate_bias_dps, gyro offset) + white noise (sigma_yaw_rate_dps);
- latency (latency_s): the driver gets the newest frame that is at least this old;
- dropouts: per frame a dropout starts with probability dropout_p and lasts a geometric number of frames with mean
  dropout_mean_frames; meanwhile the last delivered estimate is held.
  In both cases the driver's clock (Obs.t) is the current time, only the state is stale: a controller runs on its
  own clock with the newest estimate it has.

privileged=False strips what a real car does not measure directly: per-wheel slip angles, slip ratios and wheel
loads (Obs.slip_angle_deg / slip_ratio / wheel_load_n = None). vy stays (an INS with dual-antenna GNSS or an
optical sensor measures it) with the noise above. slip_est=True then fills the slip angles back in with a
single-track (bicycle) estimate from the noisy vx, vy, yaw rate and the last steering command:
    alpha_f = delta - atan((vy_ref + r (L - p_ref)) / vx),   alpha_r = -atan((vy_ref - r p_ref) / vx)
(p_ref: where on the car vy is measured, from the rear axle; delta: command x max wheel angle, no delay model).
Slip ratios have no such estimate (they need wheel speeds); they stay None. (The formula lives in
estimator.single_track_slip; estimator.py also predicts it forward over latency and actuator dead time.)
vy=False: the stack has no lateral-velocity measurement; Obs.vy is 0 (the slip estimate then assumes vy = 0).
Obs.stamp of the estimate is the time of the true frame it was made from (latency, dropouts).
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass, fields, replace

import numpy as np

from driver import Command, Obs
from estimator import single_track_slip


@dataclass(frozen=True)
class LocNoise:
    sigma_pos_m: float = 0.0          # white, per axis
    pos_bias_m: float = 0.0           # Gauss-Markov bias std, per axis
    sigma_yaw_deg: float = 0.0
    yaw_bias_deg: float = 0.0
    bias_tau_s: float = 20.0          # correlation time of both biases
    speed_scale: float = 0.0          # std of the (constant) speed scale factor error
    sigma_v_mps: float = 0.0
    yaw_rate_bias_dps: float = 0.0    # std of the (constant) gyro bias
    sigma_yaw_rate_dps: float = 0.0
    latency_s: float = 0.0
    dropout_p: float = 0.0            # chance per frame that a dropout starts
    dropout_mean_frames: float = 5.0

    def only(self, *groups: str) -> "LocNoise":
        """Copy with just these components (pos, yaw, speed, yaw_rate, latency, dropout); the rest zero."""
        keep = set()
        for g in groups:
            keep |= set(LOC_GROUPS[g])
        zero = {f.name: 0.0 for f in fields(self) if f.name not in keep and f.name not in ("bias_tau_s",
                                                                                         "dropout_mean_frames")}
        return replace(self, **zero)

    def scaled(self, k: float) -> "LocNoise":
        return replace(self, **{f.name: getattr(self, f.name) * k for f in fields(self)
                                if f.name not in ("bias_tau_s", "dropout_mean_frames")})

    @property
    def is_zero(self) -> bool:
        return all(getattr(self, f.name) == 0.0 for f in fields(self)
                   if f.name not in ("bias_tau_s", "dropout_mean_frames"))

    def to_dict(self) -> dict:
        return asdict(self)


LOC_GROUPS = {
    "pos": ("sigma_pos_m", "pos_bias_m"),
    "yaw": ("sigma_yaw_deg", "yaw_bias_deg"),
    "speed": ("speed_scale", "sigma_v_mps"),
    "yaw_rate": ("yaw_rate_bias_dps", "sigma_yaw_rate_dps"),
    "latency": ("latency_s",),
    "dropout": ("dropout_p",),
}

# Presets. low ~ RTK-GNSS + tactical INS; mid ~ good LiDAR odometry / SLAM with a consumer IMU; high ~ a stack
# that works but drifts (visual odometry, cheap IMU, loaded CPU). The numbers are judgement, not measurements.
LOC_LEVELS: dict[str, LocNoise] = {
    "none": LocNoise(),
    "low": LocNoise(sigma_pos_m=0.02, pos_bias_m=0.03, sigma_yaw_deg=0.2, yaw_bias_deg=0.2, bias_tau_s=30.0,
                    speed_scale=0.005, sigma_v_mps=0.02, yaw_rate_bias_dps=0.2, sigma_yaw_rate_dps=0.3,
                    latency_s=0.02, dropout_p=0.0),
    "mid": LocNoise(sigma_pos_m=0.05, pos_bias_m=0.10, sigma_yaw_deg=0.5, yaw_bias_deg=0.5, bias_tau_s=20.0,
                    speed_scale=0.01, sigma_v_mps=0.05, yaw_rate_bias_dps=0.5, sigma_yaw_rate_dps=0.6,
                    latency_s=0.04, dropout_p=0.005, dropout_mean_frames=5.0),
    "high": LocNoise(sigma_pos_m=0.10, pos_bias_m=0.25, sigma_yaw_deg=1.0, yaw_bias_deg=1.5, bias_tau_s=10.0,
                     speed_scale=0.02, sigma_v_mps=0.10, yaw_rate_bias_dps=1.0, sigma_yaw_rate_dps=1.2,
                     latency_s=0.08, dropout_p=0.02, dropout_mean_frames=6.0),
}


def loc_noise(spec) -> LocNoise:
    """A LocNoise from a preset name, 'high:pos+yaw' (preset limited to those components), 'mid*2' (scaled),
    a dict of fields (optionally with 'base': preset), or a LocNoise."""
    if spec is None:
        return LOC_LEVELS["none"]
    if isinstance(spec, LocNoise):
        return spec
    if isinstance(spec, dict):
        d = dict(spec)
        base = loc_noise(d.pop("base", "none"))
        return replace(base, **{k: float(v) for k, v in d.items()})
    s = str(spec)
    k = 1.0
    if "*" in s:
        s, ks = s.split("*", 1)
        k = float(ks)
    groups = None
    if ":" in s:
        s, g = s.split(":", 1)
        groups = [x for x in g.split("+") if x]
    if s not in LOC_LEVELS:
        raise ValueError(f"unknown localization noise level '{s}' (have {', '.join(LOC_LEVELS)})")
    n = LOC_LEVELS[s]
    if groups:
        bad = [x for x in groups if x not in LOC_GROUPS]
        if bad:
            raise ValueError(f"unknown noise components {bad} (have {', '.join(LOC_GROUPS)})")
        n = n.only(*groups)
    return n.scaled(k) if k != 1.0 else n


class GaussMarkov:
    """First-order Gauss-Markov process (stationary std sigma, correlation time tau), exact discretization."""

    def __init__(self, sigma: float, tau: float, rng: np.random.Generator, dim: int = 1):
        self.sigma, self.tau, self.rng = sigma, max(tau, 1e-3), rng
        self.x = rng.normal(0.0, sigma, dim) if sigma > 0 else np.zeros(dim)

    def step(self, dt: float) -> np.ndarray:
        if self.sigma > 0 and dt > 0:
            a = math.exp(-dt / self.tau)
            self.x = a * self.x + self.sigma * math.sqrt(1.0 - a * a) * self.rng.normal(0.0, 1.0, self.x.shape)
        return self.x


class LocalizationNoise:
    """The estimator stand-in: estimate(true_obs) -> noisy Obs (pose, velocities; nothing about wheels)."""

    def __init__(self, cfg: LocNoise, rng: np.random.Generator):
        self.cfg, self.rng = cfg, rng
        self.pos_bias = GaussMarkov(cfg.pos_bias_m, cfg.bias_tau_s, rng, 2)
        self.yaw_bias = GaussMarkov(math.radians(cfg.yaw_bias_deg), cfg.bias_tau_s, rng, 1)
        self.scale = 1.0 + (rng.normal(0.0, cfg.speed_scale) if cfg.speed_scale > 0 else 0.0)
        self.r_bias = math.radians(rng.normal(0.0, cfg.yaw_rate_bias_dps)) if cfg.yaw_rate_bias_dps > 0 else 0.0
        self.last_t: float | None = None

    def pose(self, x: float, y: float, yaw: float, t: float) -> tuple[float, float, float]:
        """Noisy pose at time t (advances the bias processes to t)."""
        c = self.cfg
        dt = 0.0 if self.last_t is None else max(0.0, t - self.last_t)
        self.last_t = t
        b = self.pos_bias.step(dt)
        by = float(self.yaw_bias.step(dt)[0])
        wx, wy = (self.rng.normal(0.0, c.sigma_pos_m, 2) if c.sigma_pos_m > 0 else (0.0, 0.0))
        wyaw = math.radians(self.rng.normal(0.0, c.sigma_yaw_deg)) if c.sigma_yaw_deg > 0 else 0.0
        yaw_n = (yaw + by + wyaw + math.pi) % (2.0 * math.pi) - math.pi
        return x + float(b[0]) + wx, y + float(b[1]) + wy, yaw_n

    def estimate(self, o: Obs) -> Obs:
        c = self.cfg
        x, y, yaw = self.pose(o.x, o.y, o.yaw, o.t)
        wv = self.rng.normal(0.0, c.sigma_v_mps, 2) if c.sigma_v_mps > 0 else (0.0, 0.0)
        wr = math.radians(self.rng.normal(0.0, c.sigma_yaw_rate_dps)) if c.sigma_yaw_rate_dps > 0 else 0.0
        return replace(o, x=x, y=y, yaw=yaw, vx=o.vx * self.scale + float(wv[0]), vy=o.vy * self.scale + float(wv[1]),
                       yaw_rate=o.yaw_rate + self.r_bias + wr)


class NoisyEnv:
    """Environment wrapper: the true observation from reset/step, the estimate from observe().

    loc: LocNoise, preset name or spec (see loc_noise). privileged: keep the per-wheel signals. slip_est: with
    privileged=False, estimate the slip angles (single-track model). vy_ref_m: where Obs.vy is measured, from the
    rear axle (default: the DynEnv model's value, else 0). perception: optional object with
    on_frame(true_obs, est_pose) called every frame (perception.OnlineMapping keeps mapping during the run).
    loc_process: a LocalizationNoise to continue at the next reset (e.g. the one a pre-run cone map was built
    with, so the run starts with the same pose bias the map has); seed may also be a numpy Generator."""

    def __init__(self, env, loc=None, privileged: bool = True, slip_est: bool = False, seed=0,
                 vy_ref_m: float | None = None, perception=None, loc_process: "LocalizationNoise | None" = None,
                 vy: bool = True):
        self.env = env
        self.vehicle = env.vehicle
        self.cfg = loc_noise(loc)
        self.privileged = privileged
        self.slip_est = slip_est
        self.vy_measured = vy
        self.rng = np.random.default_rng(seed)
        self.perception = perception
        if vy_ref_m is None:
            vy_ref_m = float(getattr(getattr(env, "model", None), "obs_ref", 0.0) or 0.0)
        self.vy_ref_m = vy_ref_m
        self._proc = None
        self._reset_state()
        self._proc = loc_process       # used from the next reset()

    # ---------------------------------------------------------------- env interface
    def reset(self, x: float, y: float, yaw: float) -> Obs:
        o = self.env.reset(x, y, yaw)
        self._reset_state()
        self._push(o)
        return o

    def step(self, cmd: Command) -> Obs:
        self.last_cmd = cmd
        o = self.env.step(cmd)
        self._push(o)
        return o

    def release(self) -> None:
        self.env.release()

    def close(self) -> None:
        getattr(self.env, "close", lambda: None)()

    def observe(self, o: Obs) -> Obs:
        """The estimate for the frame `o` (the last one returned by reset/step)."""
        if o is self._last_true:
            return self._seen
        return self._make(o)        # someone else's frame: estimate it without touching the history

    # ---------------------------------------------------------------- internals
    def _reset_state(self) -> None:
        if self._proc is not None:     # continue the given process (its clock restarts at the next frame)
            self.loc, self._proc = self._proc, None
            self.loc.last_t = None
        else:
            self.loc = LocalizationNoise(self.cfg, self.rng)
        self.buf: deque = deque()   # (t, estimated obs)
        self.drop_left = 0
        self.held: Obs | None = None
        self.last_cmd = Command()
        self._last_true: Obs | None = None
        self._seen: Obs | None = None
        # pos_err / yaw_err: what the driver sees against the true state of the same frame (includes latency and
        # dropouts); est_err: the estimator alone (noise at the measurement time)
        self.stats = {"frames": 0, "dropped": 0, "pos_err2": 0.0, "yaw_err2": 0.0, "pos_err_max": 0.0,
                      "est_err2": 0.0}

    def _push(self, o: Obs) -> None:
        est = self._finish(self.loc.estimate(o))     # slip estimate with the command of this frame's time
        self.stats["est_err2"] += (est.x - o.x) ** 2 + (est.y - o.y) ** 2
        if self.perception is not None:
            self.perception.on_frame(o, (est.x, est.y, est.yaw))
        self.buf.append((o.t, est))
        # latency: the newest estimate at least latency_s old (at the start, the oldest there is)
        thr = o.t - self.cfg.latency_s + 1e-9
        while len(self.buf) > 1 and self.buf[1][0] <= thr:
            self.buf.popleft()
        cand = self.buf[0][1]
        # dropouts: hold the last delivered estimate
        if self.drop_left > 0:
            self.drop_left -= 1
            dropped = True
        elif self.cfg.dropout_p > 0 and self.held is not None and self.rng.random() < self.cfg.dropout_p:
            self.drop_left = int(self.rng.geometric(1.0 / max(1.0, self.cfg.dropout_mean_frames))) - 1
            dropped = True
        else:
            dropped = False
        base = self.held if dropped else cand
        if not dropped:
            self.held = cand
        seen = replace(base, t=o.t, gear=o.gear, rpm=o.rpm, stamp=base.t)
        self._last_true, self._seen = o, seen
        s = self.stats
        s["frames"] += 1
        s["dropped"] += int(dropped)
        e = math.hypot(seen.x - o.x, seen.y - o.y)
        s["pos_err2"] += e * e
        s["pos_err_max"] = max(s["pos_err_max"], e)
        s["yaw_err2"] += ((seen.yaw - o.yaw + math.pi) % (2 * math.pi) - math.pi) ** 2

    def _make(self, o: Obs) -> Obs:
        return self._finish(self.loc.estimate(o))

    def _finish(self, est: Obs) -> Obs:
        if not self.vy_measured:
            est = replace(est, vy=0.0)
        if self.privileged:
            return est          # wheel signals as delayed / held as the rest of the frame
        sa = self._slip_estimate(est) if self.slip_est else None
        return replace(est, slip_ratio=None, slip_angle_deg=sa, wheel_load_n=None)

    def _slip_estimate(self, o: Obs) -> tuple | None:
        veh = self.vehicle
        delta = max(-1.0, min(1.0, self.last_cmd.steer)) * veh.max_wheel_steer_rad
        a_f, a_r = single_track_slip(o.vx, o.vy, o.yaw_rate, delta, veh.wheelbase_m, self.vy_ref_m)
        return (a_f, a_f, a_r, a_r)

    def summary(self) -> dict:
        s = self.stats
        n = max(1, s["frames"])
        return {"pos_rms_m": round(math.sqrt(s["pos_err2"] / n), 4),
                "est_pos_rms_m": round(math.sqrt(s["est_err2"] / n), 4), "pos_max_m": round(s["pos_err_max"], 4),
                "yaw_rms_deg": round(math.degrees(math.sqrt(s["yaw_err2"] / n)), 4),
                "dropped_frac": round(s["dropped"] / n, 4), "speed_scale": round(self.loc.scale, 5),
                "yaw_rate_bias_dps": round(math.degrees(self.loc.r_bias), 4)}
