"""One lap episode: standing start behind the line, timed lap(s), stop, release."""
from __future__ import annotations

import time
from dataclasses import dataclass

from driver import Command, PathDriver
from envs import Interrupted
from timing import LapTimer, TimingConfig, episode_cost
from track import Track


@dataclass
class EpisodeConfig:
    start_offset_m: float = 6.0     # standing start this far behind the start/finish line
    stop_timeout_s: float = 12.0    # braking to a standstill after the last lap
    traj_hz: float = 10.0           # trajectory samples kept in the result (0 = none)


def run_lap_episode(env, track: Track, driver: PathDriver, timing: TimingConfig,
                    cfg: EpisodeConfig | None = None) -> dict:
    """Runs one episode and returns a JSON-able result. Raises Interrupted (nothing to score).

    `track` is the timing reference (centerline with the cone corridor as widths); the driver follows its own
    path, whose point i corresponds to centerline point i."""
    cfg = cfg or EpisodeConfig()
    i0 = track.index_at(-cfg.start_offset_m)
    x0, y0 = (float(v) for v in driver.track.xy[i0])
    yaw0 = float(driver.track.seg_heading[i0])
    wall0 = time.time()
    obs = env.reset(x0, y0, yaw0)
    driver.reset()
    timer = LapTimer(track, driver.vehicle, timing)
    traj: list[list[float]] = []
    next_sample = -1.0
    t_start = obs.t
    cmd = Command()
    hint = i0
    while True:
        pr = track.project(obs.x, obs.y, hint)
        hint = pr.index
        res = timer.update(obs, pr)
        if cfg.traj_hz > 0 and obs.t >= next_sample:
            next_sample = obs.t + 1.0 / cfg.traj_hz
            traj.append([round(obs.t - t_start, 3), round(obs.x, 3), round(obs.y, 3), round(obs.speed, 3),
                         round(cmd.steer, 3), round(cmd.throttle, 3), round(cmd.brake, 3), round(pr.d, 3)])
        if timer.done:
            break
        cmd = driver.act(obs)
        obs = env.step(cmd)

    out = res.to_dict()
    out["cost"] = round(episode_cost(res, track.length, timing.laps), 4)
    out["predicted_lap_s"] = round(driver.predicted_lap_time(), 3)
    if traj:
        out["traj_fields"] = ["t", "x", "y", "v", "steer", "throttle", "brake", "d"]
        out["traj"] = traj

    # Stop (keep steering along the track), then give control back. The score is already decided:
    # an interruption here is reported with the result instead of discarding it.
    try:
        driver.stop_mode = True
        t_stop = obs.t
        while obs.speed > 0.3 and obs.t - t_stop < cfg.stop_timeout_s:
            cmd = driver.act(obs)
            obs = env.step(cmd)
        hold_until = obs.t + 0.3
        while obs.t < hold_until:
            obs = env.step(Command(steer=0.0, throttle=0.0, brake=1.0))
    except Interrupted as e:
        out["post_issue"] = e.reason
        out["post_human"] = e.human
    env.release()
    out["wall_s"] = round(time.time() - wall0, 2)
    return out


def lap_line(res: dict) -> str:
    if res.get("status") == "ok":
        laps = ", ".join(f"{t:.3f}" + (f"+{p:g}" if p else "") for t, p in zip(res["lap_times"], res["lap_penalties"]))
        return f"ok  cost {res['cost']:.3f}  laps [{laps}]  cones {len(res['cones_hit'])}  OC {res['off_course']}"
    return f"DNF ({res.get('reason')}) at {res.get('progress_m', 0):.0f} m  cost {res['cost']:.1f}"
