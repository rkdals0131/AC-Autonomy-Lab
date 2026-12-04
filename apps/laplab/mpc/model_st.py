"""Single-track (bicycle) vehicle model for the MPC, distilled from the DynEnv double-track model.

    st = fit_st(dyn_params)          # StParams (+ st.fit: fit quality report)
    xdot = st_rhs(x, u, st.as_dict(), kappa, NP)     # numpy; the OCP builds the same expressions with casadi

State x = [s, n, mu, vx, vy, r, delta, Fx] (Frenet: arc length, lateral offset + left, heading error; body
velocities and yaw rate at the centre of gravity; mean front wheel angle; total longitudinal tyre force demand),
input u = [delta_dot, Fx_dot].

Model (one expression set, `st_terms`, evaluated with numpy or casadi):
- axle loads: Fz = fz0 + k_ax * ax + k_v2 * vx^2 with ax = (Fx - drag) / m (the axle sums of the DynEnv load
  regression; no lateral transfer at axle level);
- axle lateral force: Magic Formula shape of the normalized slip alpha / alpha_pk with peak
  D = mu_y Fz (Fz / fz_ref)^(ls_y - 1) (1 - k_lt (ay / g)^2) (1 + k_vy vx^2) - k_lt stands for what lateral load
  transfer costs an axle (ay = vx r), k_vy for the speed-dependent lateral grip of DynEnv format /2 (0 without it);
- longitudinal: Fx is split front/rear with a drive share (Fx > 0) or a brake share (Fx < 0), blended smoothly;
  the lateral force shrinks with the longitudinal use of the axle, Fy = Fy0 sqrt(1 - (Fx_axle / Dx)^2) (friction
  ellipse, Dx = mu_x Fz (Fz / fz_ref)^(ls_x - 1));
- drag c_drag vx^2 + rolling resistance.

Distillation (`fit_st`): synthetic manoeuvres (steering ramps at constant speed, steps, sines, braking and full
throttle in a turn, straight-line acceleration and braking) are driven open/closed loop in the DynEnv double-track
model itself (no game data). Per frame the body lateral force and yaw moment are split into the two axle forces
the single-track equations need (so the track-width yaw moments of unequal wheel forces end up in the effective
axle curves), and the axle tyre parameters are least-squares fitted to them. Validation: the same manoeuvres
re-simulated with the fitted single-track model (steady state: lateral acceleration vs steering and the limit
per speed; transients: 1 s open-loop replays from double-track states with the same inputs).
"""
from __future__ import annotations

import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

G = 9.81

# order of the vehicle parameters in the OCP parameter vector (ocp.py appends the stage / track values)
ST_NAMES = ["m", "iz", "lf", "lr",
            "fz0_f", "fz0_r", "kax_f", "kax_r", "kv2_f", "kv2_r",
            "mu_y_f", "ls_y_f", "fzref_f", "apk_f", "B_f", "C_f", "E_f", "klt_f", "mu_x_f", "ls_x_f",
            "mu_y_r", "ls_y_r", "fzref_r", "apk_r", "B_r", "C_r", "E_r", "klt_r", "mu_x_r", "ls_x_r",
            "share_drive_f", "share_brake_f", "c_drag", "f_res", "kvy_f", "kvy_r"]


# ----------------------------------------------------------------------------------------------- math backends
class NP:
    """numpy backend of st_terms."""
    sin, cos, atan, sqrt, tanh = np.sin, np.cos, np.arctan, np.sqrt, np.tanh

    @staticmethod
    def pow(a, b):
        return np.power(a, b)


def casadi_ops():
    import casadi as ca

    class CA:
        sin, cos, atan, sqrt, tanh = ca.sin, ca.cos, ca.atan, ca.sqrt, ca.tanh

        @staticmethod
        def pow(a, b):
            return ca.power(a, b)
    return CA


def smax(M, a, b, eps: float = 1e-2):
    """Smooth max(a, b)."""
    return 0.5 * (a + b + M.sqrt((a - b) * (a - b) + eps * eps))


def softclip(M, z):
    """Smooth saturation of z at +-1: z / (1 + z^6)^(1/6) (within 0.3 % of z for |z| <= 0.5)."""
    z2 = z * z
    return z / M.pow(1.0 + z2 * z2 * z2, 1.0 / 6.0)


def mf(M, s, B, C, E):
    bs = B * s
    return M.sin(C * M.atan(bs - E * (bs - M.atan(bs))))


# ----------------------------------------------------------------------------------------------- the model
def st_terms(x, u, P, kappa, M=NP) -> dict:
    """All model terms. x, u: indexable (8,) / (2,) (numpy arrays of any trailing batch shape, or casadi);
    P: name -> value (floats or casadi symbols); kappa: path curvature at s (+ left).
    Steering lag (A4, the OCP): with "w_lag" in P, x has a 9th state delta_a, the actual wheel angle, which follows
    the commanded delta at rate k_lag (1 / time constant); the tyres see delta + w_lag (delta_a - delta), so
    w_lag = 0 is the model without the lag (delta_a then only integrates, unused)."""
    s, n, mu, vx, vy, r, delta_cmd, Fx = (x[i] for i in range(8))
    lag = "w_lag" in P
    delta = delta_cmd + P["w_lag"] * (x[8] - delta_cmd) if lag else delta_cmd
    m, iz, lf, lr = P["m"], P["iz"], P["lf"], P["lr"]
    vxs = smax(M, vx, 1.0, 0.1)
    drag = P["c_drag"] * vx * vx + P["f_res"]
    ax = (Fx - drag) / m
    sat = "w_fxsat" in P
    if sat:
        # friction-limited longitudinal force (recovery, docs/10 section 15): the demand Fx is not what the tyres
        # can give. The acceleration that moves the load is capped at the static friction of the car and each
        # axle's force at its friction (below); weight w_fxsat (0 = the demand as before, the same expressions)
        ax_lim = (P["mu_x_f"] * P["fz0_f"] + P["mu_x_r"] * P["fz0_r"]) / m
        ax = ax + P["w_fxsat"] * (ax_lim * softclip(M, ax / ax_lim) - ax)
    fzf = smax(M, P["fz0_f"] + P["kax_f"] * ax + P["kv2_f"] * vx * vx, 0.1 * P["fz0_f"], 20.0)
    fzr = smax(M, P["fz0_r"] + P["kax_r"] * ax + P["kv2_r"] * vx * vx, 0.1 * P["fz0_r"], 20.0)
    alpha_f = delta - M.atan((vy + lf * r) / vxs)
    alpha_r = -M.atan((vy - lr * r) / vxs)
    ay = vx * r
    lt = ay * ay / (G * G)
    # longitudinal split (smooth between the brake and the drive share)
    w = 0.5 * (1.0 + M.tanh(Fx / 150.0))
    sh = P["share_brake_f"] + (P["share_drive_f"] - P["share_brake_f"]) * w
    fxf, fxr = sh * Fx, (1.0 - sh) * Fx
    out = {"alpha_f": alpha_f, "alpha_r": alpha_r, "fz_f": fzf, "fz_r": fzr, "fx_f": fxf, "fx_r": fxr, "ax": ax,
           "ay": ay}
    for ax_, fz, alpha, fx in (("f", fzf, alpha_f, fxf), ("r", fzr, alpha_r, fxr)):
        rel = fz / P[f"fzref_{ax_}"]
        gv = smax(M, 1.0 + P[f"kvy_{ax_}"] * vx * vx, 0.2, 0.01)      # speed grip (format /2), 1 without it
        dy = P[f"mu_y_{ax_}"] * fz * M.pow(rel, P[f"ls_y_{ax_}"] - 1.0) * (1.0 - P[f"klt_{ax_}"] * lt) * gv
        dx = P[f"mu_x_{ax_}"] * fz * M.pow(rel, P[f"ls_x_{ax_}"] - 1.0)
        fy0 = dy * mf(M, alpha / P[f"apk_{ax_}"], P[f"B_{ax_}"], P[f"C_{ax_}"], P[f"E_{ax_}"])
        rho_d = fx / dx                   # the demand's share of the axle friction
        if sat:
            fx = fx + P["w_fxsat"] * (dx * softclip(M, rho_d) - fx)
            out[f"fx_{ax_}"] = fx
        rho = fx / dx
        red = M.sqrt(smax(M, 1.0 - rho * rho, 0.02, 0.02))
        fy = fy0 * red
        out[f"dy_{ax_}"], out[f"dx_{ax_}"], out[f"fy_{ax_}"], out[f"rho_{ax_}"] = dy, dx, fy, rho
        # friction ellipse use of the axle (1 = at the peak), of the demand: a demand past the friction (which the
        # saturated force no longer shows) stays visible to the constraint
        out[f"ell_{ax_}"] = rho_d * rho_d + (fy / dy) * (fy / dy)
    fyf, fyr = out["fy_f"], out["fy_r"]
    fxf, fxr = out["fx_f"], out["fx_r"]
    cd, sd = M.cos(delta), M.sin(delta)
    sdot = (vx * M.cos(mu) - vy * M.sin(mu)) / (1.0 - n * kappa)
    out["xdot"] = [
        sdot,
        vx * M.sin(mu) + vy * M.cos(mu),
        r - kappa * sdot,
        (fxr + fxf * cd - fyf * sd - drag) / m + vy * r,
        (fyr + fxf * sd + fyf * cd) / m - vx * r,
        (lf * (fyf * cd + fxf * sd) - lr * fyr) / iz,
        u[0],
        u[1],
    ]
    if lag:
        out["xdot"].append(P["k_lag"] * (delta_cmd - x[8]))
    out["delta_t"] = delta
    return out


def st_rhs(x, u, P, kappa=0.0, M=NP):
    return st_terms(x, u, P, kappa, M)["xdot"]


# ----------------------------------------------------------------------------------------------- parameters
@dataclass
class StParams:
    """Single-track parameters (all SI, angles in rad) + what the driver needs around the model."""
    m: float
    iz: float
    lf: float
    lr: float
    fz0_f: float
    fz0_r: float
    kax_f: float
    kax_r: float
    kv2_f: float
    kv2_r: float
    mu_y_f: float
    ls_y_f: float
    fzref_f: float
    apk_f: float
    B_f: float
    C_f: float
    E_f: float
    klt_f: float
    mu_x_f: float
    ls_x_f: float
    mu_y_r: float
    ls_y_r: float
    fzref_r: float
    apk_r: float
    B_r: float
    C_r: float
    E_r: float
    klt_r: float
    mu_x_r: float
    ls_x_r: float
    share_drive_f: float
    share_brake_f: float
    c_drag: float
    f_res: float
    kvy_f: float = 0.0               # lateral grip factor 1 + kvy vx^2 (speed grip; 0 = none, older fits)
    kvy_r: float = 0.0
    # around the model (not OCP dynamics parameters)
    fx_drive_max: float = 3000.0     # N, drive force limit at low speed (thr = 1)
    p_drive: float = 60000.0         # W, drive force <= p_drive / vx
    fx_brake_max: float = 5000.0     # N, full brake
    delta_max: float = 0.4           # rad, mean front wheel angle at full lock
    steer_a1: float = 0.4            # mean wheel angle = a1 u + a3 u^3
    steer_a3: float = 0.0
    d_steer: int = 1                 # actuator dead time (frames)
    d_pedal: int = 1
    dt: float = 1.0 / 60.0
    obs_ref: float = 0.0             # where Obs.vy is measured (m ahead of the rear axle)
    fit: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {k: float(getattr(self, k)) for k in ST_NAMES}

    def vector(self) -> np.ndarray:
        return np.array([getattr(self, k) for k in ST_NAMES], dtype=float)

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "StParams":
        return StParams(**d)

    def steer_cmd(self, delta: float) -> float:
        """Inverse steering map: command u in [-1, 1] for a mean front wheel angle (rad)."""
        a1, a3 = self.steer_a1, self.steer_a3
        if abs(a3) < 1e-9:
            return max(-1.0, min(1.0, delta / a1))
        dmax = a1 + a3
        if abs(delta) >= abs(dmax):
            return math.copysign(1.0, delta * dmax)
        u = delta / a1
        for _ in range(8):
            f = a1 * u + a3 * u ** 3 - delta
            u -= f / (a1 + 3.0 * a3 * u * u)
        return max(-1.0, min(1.0, u))

    def steer_delta(self, u: float) -> float:
        u = max(-1.0, min(1.0, u))
        return self.steer_a1 * u + self.steer_a3 * u ** 3


def scale_grip(st: StParams, front: float, rear: float | None = None) -> StParams:
    """Copy with the axle friction coefficients scaled (robustness checks of the MPC's own model)."""
    rear = front if rear is None else rear
    d = st.to_json()
    d["mu_y_f"] *= front
    d["mu_x_f"] *= front
    d["mu_y_r"] *= rear
    d["mu_x_r"] *= rear
    return StParams.from_json(d)


# ----------------------------------------------------------------------------------------------- pedals
class Pedals:
    """The DynEnv powertrain and brake model as a map (throttle, brake, speed) <-> total longitudinal tyre force
    (quasi-static: wheel speeds settled, gear engaged)."""

    THR_GRID = np.linspace(0.0, 1.0, 41)

    def __init__(self, dyn_params: dict):
        from dynenv import DynModel
        self.dm = DynModel(dyn_params)
        self.R = self.dm.R
        self.b_max = 2.0 * float(self.dm.tb[0] + self.dm.tb[2]) / self.R

    def drive(self, thr, v) -> np.ndarray:
        thr = np.atleast_1d(np.asarray(thr, float))
        v = np.broadcast_to(np.atleast_1d(np.asarray(v, float)), thr.shape)
        tf, tr = self.dm.drive_torques(thr, v, np.ones(thr.shape, dtype=bool))
        return (2.0 * tf + tr) / self.R

    def force(self, thr: float, brk: float, v: float) -> float:
        f = float(self.drive(min(max(thr, 0.0), 1.0), max(v, 0.0))[0])
        if v > 0.05:
            f -= self.b_max * min(max(brk, 0.0), 1.0)
        return f

    def invert(self, fx: float, v: float) -> tuple[float, float]:
        """(throttle, brake) for a total longitudinal tyre force (N) at speed v."""
        fg = self.drive(self.THR_GRID, np.full(len(self.THR_GRID), max(v, 0.0)))
        fg = np.maximum.accumulate(fg)
        if fx >= fg[0]:
            if fx >= fg[-1]:
                return 1.0, 0.0
            return float(np.interp(fx, fg, self.THR_GRID)), 0.0
        return 0.0, float(min(1.0, (fg[0] - fx) / max(self.b_max, 1.0)))

    def drive_share_front(self, v: np.ndarray) -> float:
        thr = np.ones_like(v)
        tf, tr = self.dm.drive_torques(thr, v, np.ones(v.shape, dtype=bool))
        tot = 2.0 * tf + tr
        ok = tot > 1.0
        return float(np.mean(2.0 * tf[ok] / tot[ok])) if ok.any() else 0.5


# ----------------------------------------------------------------------------------------------- distillation
def initial_st(dyn: dict, speed_grip: bool = False) -> StParams:
    """Axle-level starting point from the DynEnv model (loads: axle sums; tyres: the wheel curves at axle load).
    speed_grip: take the model's speed-dependent lateral grip (format /2 mu_y_v2) as kvy (else kvy = 0)."""
    from dynenv import mf_b_for_peak
    c, ld, pt = dyn["chassis"], dyn["loads"], dyn["powertrain"]
    grip = float(dyn.get("surface_grip", 1.0))
    L, lf = float(c["wheelbase"]), float(c["lf"])
    fz0, kax, kv2 = (np.asarray(ld[k], float) for k in ("fz0", "k_ax", "k_v2"))
    tyre = {}
    for ax_, t in (("f", dyn["tyre_front"]), ("r", dyn["tyre_rear"])):
        tyre.update({f"mu_y_{ax_}": t["mu_y"] * grip, f"ls_y_{ax_}": t["ls_y"], f"fzref_{ax_}": 2.0 * t["fz_ref"],
                     f"apk_{ax_}": math.radians(t["alpha_pk_deg"]), f"B_{ax_}": mf_b_for_peak(t["c_y"], t["e_y"]),
                     f"C_{ax_}": t["c_y"], f"E_{ax_}": t["e_y"], f"klt_{ax_}": 0.0, f"mu_x_{ax_}": t["mu_x"] * grip,
                     f"ls_x_{ax_}": t["ls_x"], f"kvy_{ax_}": float(t.get("mu_y_v2", 0.0) or 0.0) if speed_grip else 0.0})
    ped = Pedals(dyn)
    v = np.linspace(4.0, 30.0, 27)
    f1 = ped.drive(np.ones_like(v), v)
    fmax = float(f1.max())
    p_dr = float(np.max(f1 * v)) if fmax > 0 else 1.0
    br = dyn["brakes"]
    a = dyn["steering"]["poly_fl"]
    st = StParams(m=float(c["mass"]), iz=float(c["iz"]), lf=lf, lr=L - lf,
                  fz0_f=float(fz0[:2].sum()), fz0_r=float(fz0[2:].sum()), kax_f=float(kax[:2].sum()),
                  kax_r=float(kax[2:].sum()), kv2_f=float(kv2[:2].sum()), kv2_r=float(kv2[2:].sum()),
                  share_drive_f=ped.drive_share_front(v),
                  share_brake_f=float(br["front_nm"]) / max(float(br["front_nm"] + br["rear_nm"]), 1e-6),
                  c_drag=float(dyn["aero"]["drag_n_per_v2"]),
                  f_res=float(dyn["aero"].get("rolling_n", 0.0)) + 4.0 * float(pt.get("rolling_nm", 0.0)) / ped.R,
                  fx_drive_max=fmax, p_drive=p_dr, fx_brake_max=ped.b_max,
                  delta_max=float(a[0] + a[2]), steer_a1=float(a[0]), steer_a3=float(a[2]),
                  d_steer=int(dyn["steering"].get("delay_frames", 1)), d_pedal=int(pt.get("delay_frames", 1)),
                  dt=float(dyn["sim"]["dt"]), obs_ref=float(c.get("obs_vy_ref_m", L - lf)), **tyre)
    return st


@dataclass
class Programs:
    """B synthetic manoeuvres for the double-track model: speed target, steering program and pedal overrides."""
    names: list
    v0: np.ndarray
    kind: list
    a: np.ndarray        # steering amplitude / rate
    f: np.ndarray        # frequency (sine) or event time (s)
    frames: int


def make_programs(seconds: float = 8.0, dt: float = 1.0 / 60.0) -> Programs:
    names, v0, kind, a, f = [], [], [], [], []

    def add(k, v, amp, fr):
        names.append(f"{k} v{v:g} a{amp:g} f{fr:g}")
        v0.append(v)
        kind.append(k)
        a.append(amp)
        f.append(fr)

    for v in (6.0, 9.0, 12.0, 15.0, 18.0, 21.0):
        add("ramp", v, 0.12, 0.0)          # steering command rate (1/s), speed held
        add("ramp", v, -0.12, 0.0)
        for amp in (0.08, 0.18, 0.3, 0.45):
            add("step", v, amp, 0.5)
        add("sine", v, 0.25, 0.7)
        add("sine", v, 0.12, 1.6)
        add("brake_turn", v, 0.12, 3.0)
        add("throttle_turn", v, 0.12, 3.0)
    for v in (5.0, 8.0):
        add("accel", v, 0.0, 0.5)
    for v in (15.0, 22.0):
        add("brake", v, 0.5, 1.0)
        add("brake", v, 1.0, 1.0)
    return Programs(names, np.array(v0), kind, np.array(a), np.array(f), int(round(seconds / dt)))


def _program_inputs(pr: Programs, k: int, dt: float, vx: np.ndarray, integ: np.ndarray):
    """Steering command, throttle, brake for every car at frame k (speed held by a PI unless overridden)."""
    t = k * dt
    B = len(pr.v0)
    u = np.zeros(B)
    err = pr.v0 - vx
    integ += err * dt
    np.clip(integ, -5.0, 5.0, out=integ)
    hold = 0.25 + 0.4 * err + 0.08 * integ
    thr = np.clip(hold, 0.0, 1.0)
    brk = np.clip(-hold, 0.0, 1.0)
    for i, kd in enumerate(pr.kind):
        if kd == "ramp":
            u[i] = np.clip(pr.a[i] * max(t - 0.3, 0.0), -0.95, 0.95)
        elif kd == "step":
            u[i] = pr.a[i] if t >= pr.f[i] else 0.0
        elif kd == "sine":
            u[i] = pr.a[i] * math.sin(2.0 * math.pi * pr.f[i] * max(t - 0.3, 0.0))
        elif kd in ("brake_turn", "throttle_turn"):
            u[i] = pr.a[i] if t >= 0.3 else 0.0
            if pr.f[i] <= t < pr.f[i] + 1.5:
                if kd == "brake_turn":
                    thr[i], brk[i] = 0.0, 0.45
                else:
                    thr[i], brk[i] = 1.0, 0.0
        elif kd == "accel":
            if t >= pr.f[i]:
                thr[i], brk[i] = 1.0, 0.0
        elif kd == "brake":
            if t >= pr.f[i]:
                thr[i], brk[i] = 0.0, pr.a[i]
    return u, thr, brk


def simulate_dt(dyn: dict, pr: Programs) -> dict:
    """Runs the programs in the double-track model. Returns per-frame arrays (frames, B): the CG state before the
    last sub-step of each frame and the forces of that sub-step."""
    from dynenv import DynModel, State
    dm = DynModel(dyn)
    B, F = len(pr.v0), pr.frames
    s = State(B)
    s.vx[:] = pr.v0
    dm.settle_omega(s)
    s.gear_on[:] = True
    s.thr_f[:] = 0.25
    s.fz[:] = dm.loads(s)
    integ = np.zeros(B)
    h = dm.dt / dm.n_sub
    keys = ("vx", "vy", "r", "delta", "thr", "brk", "u", "fyb", "mz", "fxf", "fxr", "fyf_w", "ax", "X", "Y", "psi",
            "fx_dem")
    rec = {k: np.zeros((F, B)) for k in keys}
    ped = Pedals(dyn)
    alive = np.ones(B, dtype=bool)
    for k in range(F):
        u, thr, brk = _program_inputs(pr, k, dm.dt, s.vx, integ)
        delta = dm.wheel_angles(u)
        for i in range(dm.n_sub):
            if i == dm.n_sub - 1:
                pre = (s.vx.copy(), s.vy.copy(), s.r.copy(), s.X.copy(), s.Y.copy(), s.psi.copy())
            s.thr_f = s.thr_f + (thr - s.thr_f)
            dm.substep(s, delta, s.thr_f, brk, h)
        cd, sd = np.cos(s.delta), np.sin(s.delta)
        fxb = s.fl * cd - s.ft * sd
        fyb = s.fl * sd + s.ft * cd
        dmean = 0.5 * (s.delta[:, 0] + s.delta[:, 1])
        cm, sm = np.cos(dmean), np.sin(dmean)
        rec["vx"][k], rec["vy"][k], rec["r"][k] = pre[0], pre[1], pre[2]
        rec["X"][k], rec["Y"][k], rec["psi"][k] = pre[3], pre[4], pre[5]
        rec["delta"][k] = dmean
        rec["thr"][k], rec["brk"][k], rec["u"][k] = thr, brk, u
        rec["fyb"][k] = fyb.sum(1)
        rec["mz"][k] = (dm.wx * fyb - dm.wy * fxb).sum(1)
        rec["fxf"][k] = (fxb[:, :2] * cm[:, None] + fyb[:, :2] * sm[:, None]).sum(1)
        rec["fyf_w"][k] = (-fxb[:, :2] * sm[:, None] + fyb[:, :2] * cm[:, None]).sum(1)
        rec["fxr"][k] = fxb[:, 2:].sum(1)
        drag = dm.c_drag * pre[0] * np.abs(pre[0]) + dm.f_roll * np.tanh(pre[0] / 0.5)
        rec["ax"][k] = (fxb.sum(1) - drag) / dm.m
        rec["fx_dem"][k] = [ped.force(thr[j], brk[j], pre[0][j]) for j in range(B)]
        alive &= np.isfinite(s.vx) & (s.vx > 1.0) & (np.abs(s.vy) < 0.6 * np.maximum(s.vx, 1.0))
        rec.setdefault("alive", np.zeros((F, B), dtype=bool))[k] = alive
    return rec


def _axle_targets(rec: dict, st: StParams) -> dict:
    """Effective axle lateral forces of the single-track equations from body Fy and yaw moment."""
    d = rec["delta"]
    L = st.lf + st.lr
    A = (rec["mz"] + st.lr * rec["fyb"]) / L        # = Fy_f cos d + Fx_f sin d
    fyr = rec["fyb"] - A
    fyf = (A - rec["fxf"] * np.sin(d)) / np.cos(d)
    return {"fy_f": fyf, "fy_r": fyr}


def _features(rec: dict, st: StParams) -> dict:
    vx, vy, r, d = rec["vx"], rec["vy"], rec["r"], rec["delta"]
    vxs = 0.5 * (vx + 1.0 + np.sqrt((vx - 1.0) ** 2 + 0.01))
    ax = rec["ax"]
    fzf = np.maximum(st.fz0_f + st.kax_f * ax + st.kv2_f * vx * vx, 0.1 * st.fz0_f)
    fzr = np.maximum(st.fz0_r + st.kax_r * ax + st.kv2_r * vx * vx, 0.1 * st.fz0_r)
    return {"alpha_f": d - np.arctan((vy + st.lf * r) / vxs), "alpha_r": -np.arctan((vy - st.lr * r) / vxs),
            "fz_f": fzf, "fz_r": fzr, "ay": vx * r, "fx_f": rec["fxf"], "fx_r": rec["fxr"], "vx": vx}


# kvy (speed grip) is NOT fitted: it is taken from the DynEnv model (format /2 mu_y_v2). Fitted, it trades off
# against the load sensitivity under the aero load (both grow with v^2) and the rear peak slip dropped by 1 deg
TYRE_FIT = ("mu_y", "ls_y", "apk", "C", "E", "klt", "mu_x")
_BOUNDS = {"mu_y": (0.3, 4.0), "ls_y": (0.3, 1.2), "apk": (math.radians(2.0), math.radians(25.0)),
           "C": (1.05, 1.95), "E": (-3.0, 0.95), "klt": (-0.2, 0.3), "mu_x": (0.3, 4.0)}


def _axle_force(theta: np.ndarray, fz, alpha, fx, ay, fzref, ls_x, vx=0.0, kvy=0.0):
    from dynenv import mf_b_for_peak
    mu_y, ls_y, apk, C, E, klt, mu_x = theta
    B = mf_b_for_peak(C, E)
    rel = fz / fzref
    gv = np.maximum(1.0 + kvy * np.asarray(vx) ** 2, 0.2)
    dy = mu_y * fz * rel ** (ls_y - 1.0) * (1.0 - klt * ay * ay / (G * G)) * gv
    dx = mu_x * fz * rel ** (ls_x - 1.0)
    rho = fx / dx
    g = 1.0 - rho * rho
    red = np.sqrt(0.5 * (g + 0.02 + np.sqrt((g - 0.02) ** 2 + 0.02 ** 2)))
    bs = B * alpha / apk
    return dy * np.sin(C * np.arctan(bs - E * (bs - np.arctan(bs)))) * red


def fit_st(dyn_params: dict, seconds: float = 8.0, validate: bool = True, speed_grip: bool = False) -> StParams:
    """Single-track parameters distilled from a DynEnv model (dict as dynenv.load_params returns). The fit report
    (st.fit) holds only error metrics."""
    from dynenv import mf_b_for_peak
    from scipy.optimize import least_squares
    st = initial_st(dyn_params, speed_grip)
    pr = make_programs(seconds, st.dt)
    rec = simulate_dt(dyn_params, pr)
    tgt = _axle_targets(rec, st)
    fe = _features(rec, st)
    mask = rec["alive"] & (rec["vx"] > 3.0) & (np.abs(fe["alpha_f"]) < 0.4) & (np.abs(fe["alpha_r"]) < 0.4)
    report = {"frames": int(mask.sum()), "manoeuvres": len(pr.v0)}
    for ax_ in ("f", "r"):
        fz, al, fx, ay = (fe[f"fz_{ax_}"][mask], fe[f"alpha_{ax_}"][mask], fe[f"fx_{ax_}"][mask], fe["ay"][mask])
        vx = fe["vx"][mask]
        kvy = float(getattr(st, f"kvy_{ax_}"))
        y = tgt[f"fy_{ax_}"][mask]
        fzref = getattr(st, f"fzref_{ax_}")
        ls_x = getattr(st, f"ls_x_{ax_}")
        th0 = np.array([getattr(st, f"{k}_{ax_}") for k in TYRE_FIT])
        lo = np.array([_BOUNDS[k][0] for k in TYRE_FIT])
        hi = np.array([_BOUNDS[k][1] for k in TYRE_FIT])
        scale = float(getattr(st, f"fz0_{ax_}"))
        res = least_squares(lambda th: (_axle_force(th, fz, al, fx, ay, fzref, ls_x, vx, kvy) - y) / scale,
                            np.clip(th0, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), loss="soft_l1", f_scale=0.05)
        th = res.x
        for k, v in zip(TYRE_FIT, th):
            setattr(st, f"{k}_{ax_}", float(v))
        setattr(st, f"B_{ax_}", mf_b_for_peak(th[3], th[4]))
        pred = _axle_force(th, fz, al, fx, ay, fzref, ls_x, vx, kvy)
        pred0 = _axle_force(th0, fz, al, fx, ay, fzref, ls_x, vx, kvy)
        ss = float(np.sum((y - y.mean()) ** 2))
        report[f"axle_{ax_}"] = {"r2": round(1.0 - float(np.sum((pred - y) ** 2)) / ss, 4),
                                 "rms_n": round(float(np.sqrt(np.mean((pred - y) ** 2))), 1),
                                 "r2_unfitted": round(1.0 - float(np.sum((pred0 - y) ** 2)) / ss, 4),
                                 "rms_rel_static": round(float(np.sqrt(np.mean((pred - y) ** 2))) / scale, 4)}
    if validate:
        report.update(validate_st(st, dyn_params, pr, rec))
    st.fit = report
    return st


# ----------------------------------------------------------------------------------------------- validation
def simulate_st(st: StParams, pr: Programs, dyn: dict, x0: dict | None = None, rec_inputs: dict | None = None,
                k0: int = 0, frames: int | None = None, sub: int = 5) -> dict:
    """Single-track simulation (RK4). Closed loop with the programs' own speed hold (rec_inputs None) or replaying
    recorded inputs (delta, fx_dem) from frame k0 for `frames` frames, starting from x0 (vx, vy, r, X, Y, psi)."""
    P = st.as_dict()
    B = len(pr.v0)
    F = frames or pr.frames
    ped = Pedals(dyn)
    if x0 is None:
        vx, vy, r = pr.v0.astype(float).copy(), np.zeros(B), np.zeros(B)
        X, Y, psi = np.zeros(B), np.zeros(B), np.zeros(B)
    else:
        vx, vy, r, X, Y, psi = (np.asarray(x0[k], float).copy() for k in ("vx", "vy", "r", "X", "Y", "psi"))
    out = {k: np.zeros((F, B)) for k in ("vx", "vy", "r", "X", "Y", "psi", "ay")}
    integ = np.zeros(B)
    dt = st.dt
    h = dt / sub
    z = np.zeros(B)
    for k in range(F):
        if rec_inputs is None:
            u, thr, brk = _program_inputs(pr, k, dt, vx, integ)
            delta = st.steer_a1 * u + st.steer_a3 * u ** 3
            fx = np.array([ped.force(thr[j], brk[j], vx[j]) for j in range(B)])
        else:
            delta = rec_inputs["delta"][k0 + k]
            fx = rec_inputs["fx_dem"][k0 + k]
        out["vx"][k], out["vy"][k], out["r"][k] = vx, vy, r
        out["X"][k], out["Y"][k], out["psi"][k] = X, Y, psi
        for _ in range(sub):
            def f(vx_, vy_, r_, psi_):
                xd = st_rhs([z, z, z, vx_, vy_, r_, delta, fx], [z, z], P)
                c, s_ = np.cos(psi_), np.sin(psi_)
                return xd[3], xd[4], xd[5], vx_ * c - vy_ * s_, vx_ * s_ + vy_ * c, r_
            k1 = f(vx, vy, r, psi)
            k2 = f(vx + 0.5 * h * k1[0], vy + 0.5 * h * k1[1], r + 0.5 * h * k1[2], psi + 0.5 * h * k1[5])
            k3 = f(vx + 0.5 * h * k2[0], vy + 0.5 * h * k2[1], r + 0.5 * h * k2[2], psi + 0.5 * h * k2[5])
            k4 = f(vx + h * k3[0], vy + h * k3[1], r + h * k3[2], psi + h * k3[5])
            inc = [h / 6.0 * (a + 2 * b + 2 * c + d) for a, b, c, d in zip(k1, k2, k3, k4)]
            vx, vy, r = vx + inc[0], vy + inc[1], r + inc[2]
            X, Y, psi = X + inc[3], Y + inc[4], psi + inc[5]
        out["ay"][k] = vx * r
    return out


def validate_st(st: StParams, dyn: dict, pr: Programs, rec: dict) -> dict:
    """Steady state (ramps: lateral acceleration vs steering, limit per speed) and 1 s open-loop transients."""
    out: dict = {}
    sim = simulate_st(st, pr, dyn)
    # steady state: positive ramps; limit = max |ay| while the car is still 'alive' in both models
    lim = []
    ay_err = []
    for i, kd in enumerate(pr.kind):
        if kd != "ramp" or pr.a[i] <= 0:
            continue
        al = rec["alive"][:, i]
        ay_dt = np.abs(rec["vx"][:, i] * rec["r"][:, i])[al]
        ay_st = np.abs(sim["ay"][:, i])
        k_pk = int(np.argmax(ay_dt)) if len(ay_dt) else 0
        lim.append({"v": float(pr.v0[i]), "ay_max_dt": round(float(ay_dt.max()), 2) if len(ay_dt) else None,
                    "ay_max_st": round(float(np.nanmax(ay_st[np.isfinite(ay_st)])), 2)})
        # below the double-track peak: ay error at the same steering
        k = min(k_pk, len(ay_st) - 1)
        if k > 30:
            ay_err.append(np.abs(ay_st[30:k] - ay_dt[30:k]))
    out["steady_limit"] = lim
    if ay_err:
        e = np.concatenate(ay_err)
        out["steady_ay_err"] = {"mean": round(float(np.mean(e)), 3), "p90": round(float(np.percentile(e, 90)), 3)}
    # transients: 1 s replays starting every 0.5 s on the step / sine / turn programs
    sel = [i for i, kd in enumerate(pr.kind) if kd in ("step", "sine", "brake_turn", "throttle_turn")]
    H = int(round(1.0 / st.dt))
    errs = {"r_dps": [], "vy": [], "vx": [], "pos_m": [], "yaw_deg": []}
    for k0 in range(30, pr.frames - H, 30):
        al = rec["alive"][k0 + H - 1, sel] & (rec["vx"][k0, sel] > 4.0)
        if not al.any():
            continue
        idx = np.array(sel)[al]
        x0 = {k: rec[k][k0, idx] for k in ("vx", "vy", "r", "X", "Y", "psi")}
        sub = Programs([pr.names[i] for i in idx], pr.v0[idx], [pr.kind[i] for i in idx], pr.a[idx], pr.f[idx], H)
        ri = {k: rec[k][:, idx] for k in ("delta", "fx_dem")}
        sim_t = simulate_st(st, sub, dyn, x0=x0, rec_inputs=ri, k0=k0, frames=H)
        kk = H - 1
        errs["r_dps"].append(np.degrees(np.abs(sim_t["r"][kk] - rec["r"][k0 + kk, idx])))
        errs["vy"].append(np.abs(sim_t["vy"][kk] - rec["vy"][k0 + kk, idx]))
        errs["vx"].append(np.abs(sim_t["vx"][kk] - rec["vx"][k0 + kk, idx]))
        errs["pos_m"].append(np.hypot(sim_t["X"][kk] - rec["X"][k0 + kk, idx], sim_t["Y"][kk] - rec["Y"][k0 + kk, idx]))
        errs["yaw_deg"].append(np.degrees(np.abs(sim_t["psi"][kk] - rec["psi"][k0 + kk, idx])))
    out["transient_1s"] = {k: {"median": round(float(np.median(np.concatenate(v))), 3),
                               "p90": round(float(np.percentile(np.concatenate(v), 90)), 3)}
                           for k, v in errs.items() if v}
    return out


def limits_min(sts: list[StParams]) -> dict:
    """Constraint limits as the minimum over models (plan: min(v0, v1)): front/rear peak slip angle and friction
    scale relative to the first model."""
    return {"apk_f": min(s.apk_f for s in sts), "apk_r": min(s.apk_r for s in sts),
            "mu_scale_f": min(s.mu_y_f for s in sts) / sts[0].mu_y_f,
            "mu_scale_r": min(s.mu_y_r for s in sts) / sts[0].mu_y_r}


def steady_ay_max(st: StParams, v: float, alim_f: float, alim_r: float, lam: float = 1.0) -> float:
    """Largest steady-state lateral acceleration (m/s^2) at speed v that the single-track model holds with both
    axle slip angles within their limits and the axle forces within lam of the peak (no longitudinal force)."""
    from math import atan, sin
    L = st.lf + st.lr

    def axle_max(ax: str, alim: float, fz: float, ay: float) -> float:
        dy = (getattr(st, f"mu_y_{ax}") * fz * (fz / getattr(st, f"fzref_{ax}")) ** (getattr(st, f"ls_y_{ax}") - 1.0)
              * (1.0 - getattr(st, f"klt_{ax}") * ay * ay / (G * G))
              * max(1.0 + getattr(st, f"kvy_{ax}", 0.0) * v * v, 0.2))
        B, C, E, apk = (getattr(st, f"{k}_{ax}") for k in ("B", "C", "E", "apk"))
        best = 0.0
        for a in np.linspace(0.0, alim, 60):
            bs = B * a / apk
            best = max(best, sin(C * atan(bs - E * (bs - atan(bs)))))
        return dy * min(best, lam)

    drag = st.c_drag * v * v + st.f_res
    ax = 0.0
    fzf = st.fz0_f + st.kax_f * ax + st.kv2_f * v * v
    fzr = st.fz0_r + st.kax_r * ax + st.kv2_r * v * v
    lo, hi = 0.0, 40.0
    for _ in range(40):
        ay = 0.5 * (lo + hi)
        need_f, need_r = st.m * ay * st.lr / L, st.m * ay * st.lf / L
        ok = axle_max("f", alim_f, fzf, ay) >= need_f and axle_max("r", alim_r, fzr, ay) >= need_r
        lo, hi = (ay, hi) if ok else (lo, ay)
    del drag
    return lo
