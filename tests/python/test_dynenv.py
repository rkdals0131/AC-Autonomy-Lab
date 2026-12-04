"""apps/laplab/dynenv.py: the fitted double-track model, run here with synthetic parameters only (no bag data)."""
from __future__ import annotations

import copy
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "apps" / "laplab"))

from driver import Command  # noqa: E402
from dynenv import FORMAT, DynEnv, default_params, load_params, save_params  # noqa: E402

G = 9.81


def drive(env: DynEnv, frames: int, steer: float = 0.0, throttle=0.0, brake: float = 0.0):
    """Steps the env; throttle may be a callable obs -> throttle. Returns the list of observations."""
    out = []
    obs = None
    for _ in range(frames):
        thr = throttle(obs) if callable(throttle) else throttle
        obs = env.step(Command(steer=steer, throttle=thr, brake=brake, gear=1))
        out.append(obs)
    return out


def speed_hold(v_target: float, gain: float = 0.3):
    return lambda o: 0.5 if o is None else float(np.clip(gain * (v_target - o.vx) + 0.15, 0.0, 1.0))


class DynEnvTests(unittest.TestCase):
    def test_standstill_stays_put(self):
        p = default_params()
        env = DynEnv(p)
        o0 = env.reset(3.0, -2.0, 0.7)
        self.assertAlmostEqual(o0.x, 3.0, places=6)
        self.assertAlmostEqual(o0.y, -2.0, places=6)
        self.assertAlmostEqual(sum(o0.wheel_load_n), p["chassis"]["mass"] * G, delta=0.03 * p["chassis"]["mass"] * G)
        for brake in (0.0, 1.0):
            obs = drive(env, 180, brake=brake)
            last = obs[-1]
            self.assertLess(math.hypot(last.x - 3.0, last.y + 2.0), 0.01)
            self.assertLess(abs(last.vx) + abs(last.vy) + abs(last.yaw_rate), 1e-3)
            self.assertAlmostEqual(last.yaw, 0.7, places=4)
            self.assertTrue(all(abs(k) < 1e-3 for k in last.slip_ratio))

    @pytest.mark.slow
    def test_steady_circle_is_consistent(self):
        p = default_params()
        env = DynEnv(p)
        env.reset(0.0, 0.0, 0.0)
        u, v_t = 0.3, 4.0
        obs = drive(env, 600, steer=u, throttle=speed_hold(v_t))
        tail = obs[-120:]
        v = np.array([o.vx for o in tail])
        r = np.array([o.yaw_rate for o in tail])
        self.assertLess(np.std(v), 0.05)
        self.assertLess(np.std(r), 0.01)
        self.assertAlmostEqual(float(v.mean()), v_t, delta=0.5)   # P control: small offset
        # the path radius from positions (rear axle) agrees with speed / yaw rate
        xy = np.array([(o.x, o.y) for o in tail])
        a = np.c_[2 * xy, np.ones(len(xy))]
        cx, cy, c = np.linalg.lstsq(a, (xy ** 2).sum(1), rcond=None)[0]
        r_geo = math.sqrt(c + cx * cx + cy * cy)
        r_rear = float(v.mean()) / abs(float(r.mean()))
        self.assertAlmostEqual(r_geo, r_rear, delta=0.05 * r_rear)
        # at low lateral acceleration the radius is near the kinematic (Ackermann) radius
        delta = p["steering"]["poly_fl"][0] * u
        r_kin = p["chassis"]["wheelbase"] / math.tan(delta)
        self.assertAlmostEqual(r_geo, r_kin, delta=0.15 * r_kin)
        # left turn: positive yaw rate, the tyres carry the centripetal force
        self.assertGreater(r.mean(), 0.0)
        ay = float(v.mean() * r.mean())
        self.assertLess(ay, 0.5 * p["tyre_front"]["mu_y"] * G)
        fl, fr, rl, rr = tail[-1].wheel_load_n
        self.assertGreater(fr + rr, fl + rl)        # load moves to the outside (right) wheels

    def test_wheelspin_with_too_much_throttle(self):
        p = default_params()
        calm = DynEnv(p)
        calm.reset(0.0, 0.0, 0.0)
        obs = drive(calm, 90, throttle=1.0)
        self.assertLess(max(o.slip_ratio[0] for o in obs[30:]), 0.3)
        self.assertGreater(obs[-1].vx, 2.0)
        hot = copy.deepcopy(p)
        hot["powertrain"]["front_wheel_nm"] = [[0.0, 0.0], [600.0, 600.0]]
        hot["powertrain"]["power_limit_w"] = 0.0
        spin = DynEnv(hot)
        spin.reset(0.0, 0.0, 0.0)
        obs = drive(spin, 90, throttle=1.0)
        self.assertGreater(max(o.slip_ratio[0] for o in obs), 0.5)
        self.assertGreater(min(o.slip_ratio[0] for o in obs[30:]), 0.3)
        self.assertTrue(np.isfinite([o.vx for o in obs]).all())
        # traction-limited: the car cannot out-accelerate the tyres' friction limit
        self.assertLess(obs[-1].vx, 1.5 * p["tyre_front"]["mu_x"] * G * 1.5)

    def test_reported_slip_ratio_lags(self):
        p = default_params()
        p["powertrain"]["front_wheel_nm"] = [[0.0, 0.0], [600.0, 600.0]]
        p["sim"]["slip_obs_relax_m"] = 0.2
        env = DynEnv(p)
        env.reset(0.0, 0.0, 0.0)
        obs = drive(env, 6, throttle=1.0)
        self.assertLess(obs[-1].slip_ratio[0], 0.8 * float(env.s.kappa[0, 0]))
        obs = drive(env, 120, throttle=1.0)
        self.assertAlmostEqual(obs[-1].slip_ratio[0], float(env.s.kappa[0, 0]), delta=0.1)

    def test_json_round_trip(self):
        p = default_params()
        p["chassis"]["iz"] = 175.5
        p["validation"] = {"note": "synthetic"}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m" / "model.json"
            save_params(p, path)
            q = load_params(path)
            self.assertEqual(q, p)
            self.assertEqual(q["format"], FORMAT)
            a, b = DynEnv(p), DynEnv(str(path))
            for env in (a, b):
                env.reset(1.0, 2.0, 0.3)
            oa = drive(a, 120, steer=0.2, throttle=0.6)[-1]
            ob = drive(b, 120, steer=0.2, throttle=0.6)[-1]
            self.assertEqual((oa.x, oa.y, oa.yaw, oa.vx), (ob.x, ob.y, ob.yaw, ob.vx))
            bad = Path(tmp) / "bad.json"
            bad.write_text('{"format": "something-else"}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_params(bad)

    def test_command_delay_and_reset(self):
        p = default_params()
        env = DynEnv(p)
        env.reset(0.0, 0.0, 0.0)
        drive(env, 60, throttle=0.5)
        t0 = env.t
        o = env.reset(5.0, 5.0, 1.0)
        self.assertGreater(o.t, t0)                    # time keeps increasing across episodes
        self.assertEqual(o.vx, 0.0)
        # the first command (steer delay frames ahead) has not reached the wheels yet
        o1 = env.step(Command(steer=1.0, throttle=0.0, brake=0.0, gear=1))
        self.assertEqual(o1.slip_angle_deg, (0.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()


class RobustTests(unittest.TestCase):
    def test_perturbations_change_only_their_part(self):
        import robust
        base = default_params()
        m, off = robust.perturbed(base, "front grip x0.95")
        self.assertAlmostEqual(m["tyre_front"]["mu_y"], 0.95 * base["tyre_front"]["mu_y"])
        self.assertAlmostEqual(m["tyre_rear"]["mu_y"], base["tyre_rear"]["mu_y"])
        self.assertEqual(off, (0.0, 0.0, 0.0))
        m, _ = robust.perturbed(base, "delay +1 frame")
        self.assertEqual(m["steering"]["delay_frames"], base["steering"]["delay_frames"] + 1)
        self.assertEqual(base["steering"]["delay_frames"], default_params()["steering"]["delay_frames"])  # copy
        x, y, yaw = robust.shifted((1.0, 2.0, math.pi / 2), (0.1, 0.0, 0.0))
        self.assertAlmostEqual(x, 0.9)   # 0.1 m to the left of a car heading +y
        self.assertAlmostEqual(y, 2.0)
        self.assertEqual(set(robust.TUNE_SET) <= set(robust.SCENARIOS), True)

    @pytest.mark.slow
    def test_less_grip_is_slower_on_the_skidpad(self):
        import robust
        from driver import default_params as driver_params
        kw = {"track_id": "skidpad_std", "event": "skidpad", "driver": "path"}
        r = robust.check({**driver_params(), "a_lat": 6.0}, default_params(), kw, ["nominal", "grip x0.95"],
                         verbose=False)
        nominal, low = r["rows"]
        self.assertEqual(nominal["status"], "ok", nominal)
        self.assertEqual(r["summary"]["scenarios"], 2)
        if low["status"] == "ok":
            self.assertGreaterEqual(low["cost"], nominal["cost"] - 0.05)
