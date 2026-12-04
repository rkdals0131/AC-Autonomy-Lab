"""One episode: standing start, scored run, stop, release. The course supplies the path, the start pose and a timer."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from driver import Command, PathDriver
from envs import Interrupted


@dataclass
class EpisodeConfig:
    start_offset_m: float = 6.0     # circuits: standing start this far behind the start/finish line
    stop_timeout_s: float = 12.0    # braking to a standstill after the scored part
    traj_hz: float = 10.0           # trajectory samples kept in the result (0 = none)


def run_episode(env, driver: PathDriver, timer, start_pose: tuple[float, float, float],
                cfg: EpisodeConfig | None = None, recorder=None) -> dict:
    """Runs one episode and returns a JSON-able result. Raises Interrupted (nothing to score).

    timer: update(obs) each frame, .done, .result() -> dict (with 'cost'), .lateral(obs) -> offset for logs.
    The timer always gets the true frame from env.step; when the env has observe(obs) (noise.NoisyEnv), the
    driver gets that estimate instead.

    recorder (optional, e.g. frames.FrameRecorder): every frame where a command is computed,
        recorder.on_frame(t, obs_true, obs_seen, cmd, shadows, driver_log)
    with shadows = driver.shadow_cmds ({name: Command or None}; drive.ShadowedDriver) or {}, driver_log =
    driver.log (dict or None), recorded after env.step(cmd) has sent the command (also when it raises), so
    whatever the recorder reads (drive.ShadowedDriver's shadows) does not delay the command. Optional hooks:
    on_episode_start(start_pose), on_phase('stop') when the scored part ends (the stop frames are recorded too),
    on_episode_end(result), on_episode_abort(reason) on Interrupted."""
    cfg = cfg or EpisodeConfig()
    if recorder is not None:
        try:
            return _run(env, driver, timer, start_pose, cfg, recorder)
        except Interrupted as e:
            if hasattr(recorder, "on_episode_abort"):
                recorder.on_episode_abort(e.reason)
            raise
    return _run(env, driver, timer, start_pose, cfg, None)


def _record(recorder, obs, seen, cmd, driver) -> None:
    recorder.on_frame(obs.t, obs, seen, cmd, getattr(driver, "shadow_cmds", None) or {},
                      getattr(driver, "log", None))


def _run(env, driver, timer, start_pose, cfg: EpisodeConfig, recorder) -> dict:
    see = getattr(env, "observe", None) or (lambda o: o)
    wall0 = time.time()
    obs = env.reset(*start_pose)
    driver.reset()
    if recorder is not None and hasattr(recorder, "on_episode_start"):
        recorder.on_episode_start(start_pose)
    traj: list[list[float]] = []
    next_sample = -1.0
    t_start = obs.t
    cmd = None
    while True:
        timer.update(obs)
        if cfg.traj_hz > 0 and obs.t >= next_sample:
            next_sample = obs.t + 1.0 / cfg.traj_hz
            c = cmd or Command()
            traj.append([round(obs.t - t_start, 3), round(obs.x, 3), round(obs.y, 3), round(obs.speed, 3),
                         round(c.steer, 3), round(c.throttle, 3), round(c.brake, 3), round(timer.lateral(obs), 3),
                         round(obs.yaw_rate, 3), round(obs.vy, 3), *_wheel_cols(obs)])
        if timer.done:
            break
        seen = see(obs)
        cmd = driver.act(seen)
        try:
            nxt = env.step(cmd)
        finally:
            if recorder is not None:
                _record(recorder, obs, seen, cmd, driver)
        obs = nxt

    out = timer.result()
    out["predicted_s"] = round(driver.predicted_time(), 3)
    if traj:
        out["traj_fields"] = ["t", "x", "y", "v", "steer", "throttle", "brake", "d", "yaw_rate", "vy",
                              "sa_f", "sa_r", "sr_f", "sr_r"]
        out["traj"] = traj

    # Stop (keep steering along the path), then give control back. The score is already decided:
    # an interruption here is reported with the result instead of discarding it.
    # stop_m / stop_s: distance and time from the end of the scored part to a standstill (rules: stop inside a
    # zone after the finish line); stop_d_max: largest lateral offset from the path while braking.
    try:
        driver.stop_mode = True
        if recorder is not None and hasattr(recorder, "on_phase"):
            recorder.on_phase("stop")
        t_stop, x0, y0 = obs.t, obs.x, obs.y
        d_max = abs(timer.lateral(obs))
        while obs.speed > 0.3 and obs.t - t_stop < cfg.stop_timeout_s:
            seen = see(obs)
            cmd = driver.act(seen)
            try:
                nxt = env.step(cmd)
            finally:
                if recorder is not None:
                    _record(recorder, obs, seen, cmd, driver)
            obs = nxt
            d_max = max(d_max, abs(timer.lateral(obs)))
        out["stop_m"] = round(math.hypot(obs.x - x0, obs.y - y0), 2)
        out["stop_s"] = round(obs.t - t_stop, 2)
        out["stop_d_max"] = round(d_max, 2)
        out["stopped"] = obs.speed <= 0.3
        out["final_pose"] = [round(obs.x, 3), round(obs.y, 3), round(obs.yaw, 4)]
        if hasattr(timer, "final"):     # e.g. skidpad: the standstill inside the stop area
            out.update(timer.final(obs))
        hold_until = obs.t + 0.3
        while obs.t < hold_until:
            obs = env.step(Command(steer=0.0, throttle=0.0, brake=1.0))
    except Interrupted as e:
        out["post_issue"] = e.reason
        out["post_human"] = e.human
    if hasattr(env, "episode_end"):     # AcRosEnv with the AS gate: mission done / failed -> FINISHED
        env.episode_end(out)
    env.release()
    out["wall_s"] = round(time.time() - wall0, 2)
    if recorder is not None and hasattr(recorder, "on_episode_end"):
        recorder.on_episode_end(out)
    return out


def _wheel_cols(o) -> list[float]:
    """Mean front/rear slip angle (deg) and slip ratio; zeros without wheel data."""
    if not o.slip_angle_deg or not o.slip_ratio:
        return [0.0, 0.0, 0.0, 0.0]
    a, r = o.slip_angle_deg, o.slip_ratio
    return [round(0.5 * (a[0] + a[1]), 2), round(0.5 * (a[2] + a[3]), 2),
            round(0.5 * (r[0] + r[1]), 3), round(0.5 * (r[2] + r[3]), 3)]


def result_line(res: dict) -> str:
    if res.get("status") == "ok":
        laps = ", ".join(f"{t:.3f}" for t in res.get("lap_times", []))
        pen = sum(res.get("lap_penalties", []) or [0.0])
        rec = (f"  record {res['record_s']:.3f} s ({res['record_rule']})" if res.get("record_s") is not None
               else "")
        sa = res.get("stop_area")
        stop = (f"  stop {'in' if sa['in'] else 'OUT of'} area ({sa['source']}, nose {sa['nose_to_last_cone_m']:+.2f} m "
                f"behind the last exit cone)" if sa else "")
        return (f"ok  cost {res['cost']:.3f}{rec}  laps [{laps}]" + (f" +{pen:g}s" if pen else "")
                + f"  cones {len(res.get('cones_hit', []))}  OC {res.get('off_course', 0)}"
                + f"  vmax {res.get('v_max', 0):.1f}  ay {res.get('lat_acc_max', 0):.1f}" + stop)
    return f"DNF ({res.get('reason')}) at {res.get('progress_m', 0):.0f} m  cost {res['cost']:.1f}"
