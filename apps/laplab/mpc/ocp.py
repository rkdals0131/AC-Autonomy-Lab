"""Frenet tracking NMPC with acados: formulation, build cache, solver handle.

    cfg = MpcConfig()
    sol = build_solver(cfg)               # generates + compiles once per structure (cached), then loads
    sol.set_model(st, limits)             # StParams (model_st.fit_st) and limits -> runtime parameters / bounds
    status = sol.solve(x0, stage)         # stage: (N+1, len(STAGE_NAMES)) track data per shooting node
    X, U = sol.x, sol.u
    sol.close()                           # unloads the DLL (Windows keeps a loaded DLL locked)

OCP: x = [s, n, mu, vx, vy, r, delta, Fx, delta_a], u = [delta_dot, Fx_dot] (delta: commanded, delta_a: actual wheel angle, A4); dynamics model_st.st_terms with the path
curvature kappa(s) = kappa0 + dkappa (s - s_hat) per node (linearized around the node's predicted arc length).
Cost (nonlinear least squares, Gauss-Newton): lateral offset, course angle error mu + atan(vy / vx), speed error
vs v_ref, yaw rate error vs vx kappa, input rates. Soft constraints (L1 + small L2 slack penalties) at the
intermediate and terminal nodes:
  corridor     (n - c) / hw in [-1, 1]            (c, hw: corridor centre and half width after margins)
  friction     ell_f / lam^2 <= 1, ell_r / lam^2 <= 1   (axle friction-ellipse use, model_st)
  slip         alpha_f / alim_f in [-1, 1], alpha_r / alim_r in [-1, 1]
  power        Fx vx / p_drive <= 1
and soft bounds on delta (+-delta_max) and Fx ([-fx_brake_max, fx_drive_max]); hard bounds on the input rates.
Every fitted value and every track value is a runtime parameter (p per node) or a runtime bound: the generated C
code is built with the synthetic dynenv.default_params() values as placeholders only, and one build serves any
model, course and scenario.

Solver: SQP_RTI, PARTIAL_CONDENSING_HPIPM, ERK (4 stages) with per-node step counts so that no integration step is
longer than `h_max`, non-uniform shooting intervals (first ones one frame long).

Build cache: <repo>/data/build/acados/<hash> (the gitignored local data root; ACAC_BUILD_ROOT overrides; without
it ~/.cache/laplab_acados), hash of
the formulation source + the structural config. The build runs once (file lock; parallel callers wait) with the
compiler at below-normal priority and 2 jobs; later loads use generate=False, build=False.
"""
from __future__ import annotations

import contextlib
import hashlib
import inspect
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from mpc import model_st  # noqa: E402
from mpc.model_st import ST_NAMES, StParams, casadi_ops, st_terms  # noqa: E402

STAGE_NAMES = ["kappa0", "dkappa", "s_hat", "c_corr", "hw_corr", "v_ref", "lam", "alim_f", "alim_r", "p_drive"]
DIST_NAMES = ["dax", "day", "dr"]       # disturbance accelerations (offset-free tracking), constant over the horizon
LAG_NAMES = ["w_lag", "k_lag"]          # steering lag (A4): weight 0/1 of the lagged wheel angle, 1 / time constant
SAT_NAMES = ["w_fxsat"]                 # friction-limited longitudinal force (recovery): weight 0/1
P_NAMES = ST_NAMES + STAGE_NAMES + DIST_NAMES + LAG_NAMES + SAT_NAMES
NX, NU = 9, 2
IX = {k: i for i, k in enumerate(["s", "n", "mu", "vx", "vy", "r", "delta", "Fx", "delta_a"])}
LAG_OFF = (0.0, 20.0)                   # w_lag, k_lag without a lag (delta_a integrates harmlessly)
NH = 6
STATUS_BAD_INPUT = -3                   # solve() refused: non-finite initial state, parameters or guess
STATUS_HUNG = -4
STATUS_NAN = 1                      # acados ACADOS_NAN_DETECTED                        # a guarded solve did not return before its deadline (solver now dead)
H_NAMES = ["corridor", "fric_f", "fric_r", "slip_f", "slip_r", "power"]
def _build_root() -> Path:
    """Where generated solvers live: ACAC_BUILD_ROOT, else the repo's gitignored local data root (data/), else a
    per-user cache (never a tracked path)."""
    if os.environ.get("ACAC_BUILD_ROOT"):
        return Path(os.environ["ACAC_BUILD_ROOT"])
    data = Path(__file__).resolve().parents[3] / "data"
    return data / "build" / "acados" if data.exists() else Path.home() / ".cache" / "laplab_acados"


BUILD_ROOT = _build_root()
FORMULATION_VERSION = 2


def default_time_steps() -> tuple:
    return tuple([1.0 / 60.0] * 3 + [0.05] * 6 + [0.1] * 17)


@dataclass
class MpcConfig:
    """Structure of the OCP (hashed: a change means a new build) + runtime defaults (not hashed)."""
    time_steps: tuple = field(default_factory=default_time_steps)
    h_max: float = 0.05               # longest ERK step (s)
    qp_cond_N: int = 6
    qp_iter_max: int = 50
    levenberg_marquardt: float = 1e-4
    hpipm_mode: str = "SPEED"
    qp_tol: float = 1e-4
    name: str = "lnmpc"
    # ---- runtime (not part of the structure hash)
    w_n: float = 30.0                 # cost weights (diagonal, per second of horizon)
    w_chi: float = 4.0
    w_v: float = 8.0
    w_r: float = 0.2
    w_ddelta: float = 10.0
    w_dfx: float = 0.02               # per (kN/s)^2
    w_term: float = 2.0               # terminal weights = w_term x (w_n, w_chi, w_v, w_r)
    z_l1: tuple = (200.0, 400.0, 400.0, 200.0, 100.0, 100.0)   # L1 slack weights of H_NAMES
    z_l2: tuple = (50.0, 50.0, 50.0, 50.0, 20.0, 20.0)
    z_bx: tuple = (500.0, 1.0)        # L1 slack weights of the delta / Fx bounds (Fx in kN below)
    ddelta_max: float = 3.0           # rad/s
    dfx_max: float = 40000.0          # N/s
    build_jobs: int = 2

    STRUCT = ("time_steps", "h_max", "qp_cond_N", "qp_iter_max", "levenberg_marquardt", "hpipm_mode", "qp_tol", "name")

    @property
    def N(self) -> int:
        return len(self.time_steps)

    @property
    def tf(self) -> float:
        return float(sum(self.time_steps))

    def node_times(self) -> np.ndarray:
        return np.concatenate([[0.0], np.cumsum(self.time_steps)])

    def structure(self) -> dict:
        d = asdict(self)
        return {k: (list(d[k]) if isinstance(d[k], tuple) else d[k]) for k in self.STRUCT}


def structure_hash(cfg: MpcConfig) -> str:
    import acados_template
    src = inspect.getsource(st_terms) + inspect.getsource(model_st.smax) + inspect.getsource(model_st.mf)
    src += inspect.getsource(model_st.softclip)
    src += inspect.getsource(build_ocp)
    blob = json.dumps({"cfg": cfg.structure(), "src": src, "v": FORMULATION_VERSION, "P": P_NAMES,
                       "acados": getattr(acados_template, "__version__", "")}, sort_keys=True)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


def placeholder_params() -> np.ndarray:
    """Synthetic parameter values compiled into the C code as defaults (dynenv.default_params, never game data)."""
    from dynenv import default_params
    st = model_st.initial_st(default_params())
    stage = {"kappa0": 0.0, "dkappa": 0.0, "s_hat": 0.0, "c_corr": 0.0, "hw_corr": 2.0, "v_ref": 10.0, "lam": 0.9,
             "alim_f": 0.15, "alim_r": 0.15, "p_drive": 60000.0}
    return np.concatenate([st.vector(), [stage[k] for k in STAGE_NAMES], np.zeros(len(DIST_NAMES)), LAG_OFF, [0.0]])


def build_ocp(cfg: MpcConfig, name: str, export_dir: Path):
    import casadi as ca
    from acados_template import AcadosModel, AcadosOcp
    M = casadi_ops()
    x = ca.SX.sym("x", NX)
    u = ca.SX.sym("u", NU)
    p = ca.SX.sym("p", len(P_NAMES))
    P = {k: p[i] for i, k in enumerate(P_NAMES)}
    s, n, mu, vx, vy, r, delta, Fx = (x[i] for i in range(8))
    kappa = P["kappa0"] + P["dkappa"] * (s - P["s_hat"])
    T = st_terms(x, u, P, kappa, M)
    model = AcadosModel()
    model.name = name
    model.x, model.u, model.p = x, u, p
    model.xdot = ca.SX.sym("xdot", NX)
    xd = list(T["xdot"])
    xd[3], xd[4], xd[5] = xd[3] + P["dax"], xd[4] + P["day"], xd[5] + P["dr"]
    model.f_expl_expr = ca.vertcat(*xd)
    model.f_impl_expr = model.xdot - model.f_expl_expr
    vxs = model_st.smax(M, vx, 1.0, 0.1)
    chi = mu + ca.atan(vy / vxs)
    y_x = [n, chi, vx - P["v_ref"], r - vx * kappa]
    model.cost_y_expr = ca.vertcat(*y_x, u[0], u[1] / 1000.0)
    model.cost_y_expr_e = ca.vertcat(*y_x)
    lam2 = P["lam"] * P["lam"]
    h = ca.vertcat((n - P["c_corr"]) / P["hw_corr"], T["ell_f"] / lam2, T["ell_r"] / lam2,
                   T["alpha_f"] / P["alim_f"], T["alpha_r"] / P["alim_r"], Fx * vx / P["p_drive"])
    model.con_h_expr = h
    model.con_h_expr_e = h

    ocp = AcadosOcp()
    ocp.name = name
    ocp.model = model
    ocp.parameter_values = placeholder_params()
    N = cfg.N
    so = ocp.solver_options
    so.N_horizon = N
    so.time_steps = np.array(cfg.time_steps, dtype=float)
    so.tf = cfg.tf
    so.integrator_type = "ERK"
    so.sim_method_num_stages = 4
    so.sim_method_num_steps = np.array([max(1, int(math.ceil(dt / cfg.h_max - 1e-9))) for dt in cfg.time_steps])
    so.nlp_solver_type = "SQP_RTI"
    so.qp_solver = "PARTIAL_CONDENSING_HPIPM"
    so.qp_solver_cond_N = min(cfg.qp_cond_N, N)
    so.qp_solver_iter_max = cfg.qp_iter_max
    so.qp_solver_warm_start = 1
    so.hessian_approx = "GAUSS_NEWTON"
    so.levenberg_marquardt = cfg.levenberg_marquardt
    so.hpipm_mode = cfg.hpipm_mode
    so.qp_solver_tol_stat = so.qp_solver_tol_eq = so.qp_solver_tol_ineq = so.qp_solver_tol_comp = cfg.qp_tol
    so.print_level = 0

    ny, ny_e = 6, 4
    ocp.cost.cost_type = "NONLINEAR_LS"
    ocp.cost.cost_type_e = "NONLINEAR_LS"
    ocp.cost.yref = np.zeros(ny)
    ocp.cost.yref_e = np.zeros(ny_e)
    ocp.cost.W = np.diag([cfg.w_n, cfg.w_chi, cfg.w_v, cfg.w_r, cfg.w_ddelta, cfg.w_dfx])
    ocp.cost.W_e = cfg.w_term * np.diag([cfg.w_n, cfg.w_chi, cfg.w_v, cfg.w_r])

    c = ocp.constraints
    c.x0 = np.array([0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    c.idxbu = np.array([0, 1])
    c.lbu = np.array([-cfg.ddelta_max, -cfg.dfx_max])
    c.ubu = np.array([cfg.ddelta_max, cfg.dfx_max])
    c.idxbx = np.array([IX["delta"], IX["Fx"]])
    c.lbx = np.array([-0.4, -5000.0])
    c.ubx = np.array([0.4, 3000.0])
    c.idxsbx = np.array([0, 1])
    c.lh = -np.ones(NH)
    c.uh = np.ones(NH)
    c.lh[5] = -1e3                     # power: one-sided (braking gives large negative values)
    c.lh[1] = c.lh[2] = -1.0
    c.idxsh = np.arange(NH)
    c.lh_e, c.uh_e = c.lh.copy(), c.uh.copy()
    c.idxsh_e = np.arange(NH)
    zl1 = np.concatenate([cfg.z_bx, cfg.z_l1])          # order: soft bx first, then soft h
    zl2 = np.concatenate([[cfg.z_bx[0], 0.0], cfg.z_l2])
    ocp.cost.zl = ocp.cost.zu = zl1
    ocp.cost.Zl = ocp.cost.Zu = zl2
    ocp.cost.zl_e = ocp.cost.zu_e = np.array(cfg.z_l1)
    ocp.cost.Zl_e = ocp.cost.Zu_e = np.array(cfg.z_l2)

    ocp.code_gen_options.code_export_directory = str(export_dir / "c_generated_code")
    ocp.code_gen_options.json_file = f"{name}.json"      # acados writes it into the export directory
    return ocp


def _builder(jobs: int):
    from acados_template import ocp_get_default_cmake_builder
    b = ocp_get_default_cmake_builder()
    b.generator = "Ninja"
    base = b.get_cmd2_build

    def cmd2():
        c = base()
        import re
        return re.sub(r"-j\d+", f"-j{max(1, int(jobs))}", c)
    b.get_cmd2_build = cmd2
    return b


@contextlib.contextmanager
def _lock(path: Path, timeout_s: float = 900.0):
    """Exclusive build lock (a file created with O_EXCL); a stale lock older than timeout_s is taken over."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > timeout_s:
                    path.unlink(missing_ok=True)
                    continue
            except FileNotFoundError:
                continue
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"acados build lock {path} held too long")
            time.sleep(0.5)
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def build_dir(cfg: MpcConfig) -> Path:
    return BUILD_ROOT / structure_hash(cfg)


def _lib_path(d: Path, name: str) -> Path:
    from acados_template.utils import get_shared_lib_ext, get_shared_lib_prefix
    return d / "c_generated_code" / f"{get_shared_lib_prefix()}acados_ocp_solver_{name}{get_shared_lib_ext()}"


def ensure_built(cfg: MpcConfig, verbose: bool = False) -> dict:
    """Generates and compiles the solver for this structure unless the cache has it. Returns build info."""
    h = structure_hash(cfg)
    d = BUILD_ROOT / h
    name = f"{cfg.name}_{h[:8]}"
    info_path = d / "build_info.json"
    if _lib_path(d, name).exists() and info_path.exists():
        return json.loads(info_path.read_text(encoding="utf-8"))
    from acados_template import AcadosOcpSolver
    from lowprio import below_normal
    with _lock(BUILD_ROOT / f"{h}.lock"):
        if _lib_path(d, name).exists() and info_path.exists():
            return json.loads(info_path.read_text(encoding="utf-8"))
        below_normal()                  # the compiler processes inherit the priority class
        d.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        os.chdir(d)                     # acados_template may drop helper files into the cwd
        try:
            t0 = time.time()
            ocp = build_ocp(cfg, name, d)
            AcadosOcpSolver.generate(ocp, cmake_builder=_builder(cfg.build_jobs), verbose=verbose)
            t1 = time.time()
            AcadosOcpSolver.build(ocp.code_gen_options.code_export_directory, cmake_builder=_builder(cfg.build_jobs),
                                  verbose=verbose)
            t2 = time.time()
        finally:
            os.chdir(cwd)
        if not _lib_path(d, name).exists():
            raise RuntimeError(f"acados build failed: {_lib_path(d, name)} missing")
        info = {"hash": h, "name": name, "generate_s": round(t1 - t0, 2), "compile_s": round(t2 - t1, 2),
                "codegen_s": round(t2 - t0, 2), "structure": cfg.structure(), "nx": NX, "nu": NU,
                "np": len(P_NAMES), "N": cfg.N, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
        info_path.write_text(json.dumps(info, indent=1), encoding="utf-8")
        return info


# ----------------------------------------------------------------------------------------------- handle
@dataclass
class MpcLimits:
    """Constraint limits (runtime). alpha limits in rad; lam: friction-ellipse fraction of the peak."""
    lam: float = 0.9
    alim_f: float = math.radians(8.0)
    alim_r: float = math.radians(8.0)
    delta_max: float = 0.4
    fx_drive_max: float = 3000.0
    fx_brake_max: float = 5000.0
    p_drive: float = 60000.0


class MpcSolver:
    """Loaded solver (one per driver / process). Not thread safe."""

    def __init__(self, cfg: MpcConfig, verbose: bool = False, chdir: bool = True):
        """chdir=False: load without changing the process cwd (a spare loaded on a worker thread; loading a built
        solver writes nothing into the cwd)."""
        from acados_template import AcadosOcpSolver
        self.cfg = cfg
        self.info = ensure_built(cfg, verbose=verbose)
        d = BUILD_ROOT / self.info["hash"]
        name = self.info["name"]
        ocp = build_ocp(cfg, name, d)
        cwd = os.getcwd()
        if chdir:
            os.chdir(d)
        try:
            self.solver = AcadosOcpSolver(ocp, generate=False, build=False, verbose=False, check_reuse_possible=False)
        finally:
            if chdir:
                os.chdir(cwd)
        self.N = cfg.N
        self.np = len(P_NAMES)
        self.t_nodes = cfg.node_times()
        self.veh = None
        self.dist = np.zeros(len(DIST_NAMES))
        self.lag = np.array(LAG_OFF)      # (w_lag, k_lag), runtime (driver: mpc_steer_tau)
        self.fxsat = 0.0                  # w_fxsat, runtime (driver: mpc_recover)
        self.grip = 1.0                   # friction scale on the fitted model (online grip estimate)
        self.slip_f_lo = None             # (N+1,) signed floor of alpha_f / alim_f per node (driver: the front slip
        #                                   band in an understeer; 0 = none); None: the symmetric bound [-1, 1]
        self._slip_f_set = False
        self.lim_nodes = None             # (N+1, 4) per-node [lam, alim_f, alim_r, p_drive] (driver: recovery
        #                                   funnel); None: set_model's limits at every node
        self.dead = False                 # not usable any more: a guarded solve did not return in time (hung) or a
        self.hung = False                 # NaN QP retired it (the call after one has hung HPIPM)
        self._job = None
        self.x = np.zeros((self.N + 1, NX))
        self.u = np.zeros((self.N, NU))
        self.stats: dict = {}
        self._apply_weights()

    # ------------------------------------------------------------------ setup
    def _apply_weights(self, cfg: MpcConfig | None = None) -> None:
        """Cost weights and slack penalties (runtime fields of cfg; the structure must match the build)."""
        cfg = cfg or self.cfg
        sol = self.solver
        W = np.diag([cfg.w_n, cfg.w_chi, cfg.w_v, cfg.w_r, cfg.w_ddelta, cfg.w_dfx])
        We = cfg.w_term * np.diag([cfg.w_n, cfg.w_chi, cfg.w_v, cfg.w_r])
        for k in range(self.N):
            sol.cost_set(k, "W", W, api="new")   # acados scales by the interval length
        sol.cost_set(self.N, "W", We, api="new")
        zl1 = np.concatenate([cfg.z_bx, cfg.z_l1])
        zl2 = np.concatenate([[cfg.z_bx[0], 0.0], cfg.z_l2])
        for k in range(1, self.N):
            for f, v in (("zl", zl1), ("zu", zl1), ("Zl", zl2), ("Zu", zl2)):
                sol.cost_set(k, f, v, api="new")
        for f, v in (("zl", cfg.z_l1), ("zu", cfg.z_l1), ("Zl", cfg.z_l2), ("Zu", cfg.z_l2)):
            sol.cost_set(self.N, f, np.array(v, dtype=float), api="new")
        for k in range(self.N):
            sol.constraints_set(k, "lbu", np.array([-cfg.ddelta_max, -cfg.dfx_max]), api="new")
            sol.constraints_set(k, "ubu", np.array([cfg.ddelta_max, cfg.dfx_max]), api="new")

    def set_input_bounds(self, ddelta_max: float, dfx_max: float) -> None:
        """Input-rate bounds (runtime; an actuator profile's rate limits at the current speed)."""
        for k in range(self.N):
            self.solver.constraints_set(k, "lbu", np.array([-ddelta_max, -dfx_max]), api="new")
            self.solver.constraints_set(k, "ubu", np.array([ddelta_max, dfx_max]), api="new")

    def set_model(self, st: StParams, lim: MpcLimits, cfg: MpcConfig | None = None) -> None:
        """Vehicle parameters, bounds and (with cfg) weights; call when they change, not per frame."""
        if cfg is not None:
            self._apply_weights(cfg)
        self.lim_nodes = None
        self.fxsat = 0.0
        self.veh = st.vector()
        self._mu_cols = [ST_NAMES.index(k) for k in ("mu_y_f", "mu_y_r", "mu_x_f", "mu_x_r")]
        self.lim = lim
        sol = self.solver
        for k in range(1, self.N):
            sol.constraints_set(k, "lbx", np.array([-lim.delta_max, -lim.fx_brake_max]), api="new")
            sol.constraints_set(k, "ubx", np.array([lim.delta_max, lim.fx_drive_max]), api="new")
        self._lim_stage = np.array([lim.lam, lim.alim_f, lim.alim_r, lim.p_drive])

    def params(self, stage: np.ndarray) -> np.ndarray:
        """(N+1, np) parameter matrix from the (N+1, 6) track part [kappa0, dkappa, s_hat, c, hw, v_ref]; vehicle,
        limits and disturbances from set_model / self.dist."""
        P = np.empty((self.N + 1, self.np))
        P[:, :len(ST_NAMES)] = self.veh
        if self.grip != 1.0:              # online grip estimate (driver): scales the axle friction coefficients
            P[:, self._mu_cols] *= self.grip
        P[:, len(ST_NAMES):len(ST_NAMES) + 6] = stage
        n0 = len(ST_NAMES) + 6
        P[:, n0:n0 + 4] = self._lim_stage if self.lim_nodes is None else self.lim_nodes
        P[:, n0 + 4:n0 + 4 + len(DIST_NAMES)] = self.dist
        P[:, n0 + 4 + len(DIST_NAMES):n0 + 4 + len(DIST_NAMES) + len(LAG_NAMES)] = self.lag
        P[:, -1] = self.fxsat
        return P

    # ------------------------------------------------------------------ solve
    def solve(self, x0: np.ndarray, stage: np.ndarray, x_init: np.ndarray | None = None,
              u_init: np.ndarray | None = None, iters: int = 1, deadline_s: float | None = None) -> int:
        """One RTI step (iters SQP iterations). deadline_s: run it on the solver's worker thread and give up after
        that long: the solver is then marked dead (STATUS_HUNG; ctypes releases the GIL, so the caller keeps
        driving while the stuck call holds this instance, which is never used or freed again)."""
        if self.dead:
            return STATUS_HUNG
        if deadline_s is None:
            return self._solve(x0, stage, x_init, u_init, iters)
        import threading
        if self._job is None:
            self._job = {"go": threading.Event(), "done": threading.Event()}
            threading.Thread(target=self._worker, name="mpc-solver", daemon=True).start()
        j = self._job
        j["args"], j["out"] = (x0, stage, x_init, u_init, iters), None
        j["done"].clear()
        j["go"].set()
        if not j["done"].wait(deadline_s):
            self.dead = self.hung = True
            self.stats = {"status": STATUS_HUNG, "time_s": deadline_s, "slack_max": 0.0}
            return STATUS_HUNG
        if isinstance(j["out"], BaseException):
            raise j["out"]
        return j["out"]

    def _worker(self) -> None:
        j = self._job
        while True:
            j["go"].wait()
            j["go"].clear()
            stall, self.stall_next = getattr(self, "stall_next", 0.0), 0.0
            t_go = time.perf_counter()
            if stall > 0.0:               # test hook (driver mpc_hang_at): this call misses its deadline
                time.sleep(stall)
            try:
                j["out"] = self._solve(*j["args"])
            except BaseException as e:  # noqa: BLE001 - handed to the caller
                j["out"] = e
            if getattr(self, "hung", False):  # the late return of a call the caller gave up on (diagnostics)
                self.hung_return = {"wall_s": time.perf_counter() - t_go, **dict(self.stats)}
            j["done"].set()

    def _solve(self, x0: np.ndarray, stage: np.ndarray, x_init: np.ndarray | None = None,
               u_init: np.ndarray | None = None, iters: int = 1) -> int:
        sol = self.solver
        P = self.params(stage)
        if not (np.isfinite(x0).all() and np.isfinite(P).all()
                and (x_init is None or np.isfinite(x_init).all()) and (u_init is None or np.isfinite(u_init).all())):
            self.stats = {"status": STATUS_BAD_INPUT, "time_s": 0.0, "slack_max": 0.0}
            return STATUS_BAD_INPUT
        sol.constraints_set(0, "lbx", x0, api="new")
        sol.constraints_set(0, "ubx", x0, api="new")
        sol.set_flat("p", P.ravel())
        self._slip_f_bounds()
        if x_init is not None:
            sol.set_flat("x", np.ascontiguousarray(x_init, dtype=float).ravel())
        if u_init is not None:
            sol.set_flat("u", np.ascontiguousarray(u_init, dtype=float).ravel())
        t_tot = 0.0
        status = 0
        qp_it = 0
        for _ in range(max(1, iters)):
            status = sol.solve()
            t_tot += float(sol.get_stats("time_tot"))
            with contextlib.suppress(Exception):
                qp_it += int(np.sum(sol.get_stats("qp_iter")))
            if status not in (0, 2):
                break
        self.x = sol.get_flat("x").reshape(self.N + 1, NX)
        self.u = sol.get_flat("u").reshape(self.N, NU)
        sl, su = sol.get_flat("sl"), sol.get_flat("su")
        self.stats = {"status": int(status), "time_s": t_tot, "qp_iter": qp_it,
                      "slack_max": float(max(sl.max(initial=0.0), su.max(initial=0.0)))}
        finite = bool(np.isfinite(self.x).all() and np.isfinite(self.u).all())
        if status not in (0, 2) or not finite:
            # a failed QP (max iterations, NaN) leaves its iterates / multipliers in the solver memory: start clean
            sol.reset(reset_qp_solver_mem=True)
            self.stats["reset"] = True
            qp_nan = False
            with contextlib.suppress(Exception):
                qp_nan = bool(np.any(np.asarray(sol.get_stats("qp_stat")) == STATUS_NAN))
            self.stats["qp_nan"] = qp_nan
            # a QP failure (status 4) whose QP reported NaN is the same case: on the kinematic plant the call
            # after one hung for good (F1, 2026-12-04: it never came back)
            if status == STATUS_NAN or not finite or qp_nan:
                # seen twice in A2 benches: the call after a NaN QP never returned from HPIPM (spinning a core), even
                # after the reset. Retire the instance instead (dead, but nothing is stuck in it: close() frees it)
                self.dead = True
        return status

    H_LO = np.array([-1.0, -1.0, -1.0, -1.0, -1.0, -1e3])     # build_ocp's lh (runtime-changeable bounds)
    H_UP = np.ones(NH)

    def _slip_f_bounds(self) -> None:
        """The front slip constraint's bounds per node (h[3] = alpha_f / alim_f): slip_f_lo > 0 a floor (and the
        upper bound 1), < 0 a ceiling of the negative side at its value (and the lower bound -1); 0 or None the
        symmetric [-1, 1]. Runtime bounds: the build is unchanged. Written only while a floor is set or to clear it."""
        lo = self.slip_f_lo
        if lo is None and not self._slip_f_set:
            return
        for k in range(1, self.N + 1):
            l, u = self.H_LO.copy(), self.H_UP.copy()
            v = 0.0 if lo is None else float(lo[k])
            if v > 0.0:
                l[3] = min(v, 1.0)
            elif v < 0.0:
                u[3] = max(v, -1.0)
            self.solver.constraints_set(k, "lh", l, api="new")
            self.solver.constraints_set(k, "uh", u, api="new")
        self._slip_f_set = lo is not None

    def revive(self) -> bool:
        """A hung instance whose late call has come back (a transient miss: the machine was busy) is usable again:
        its solver memory is reset and the late result dropped. False while the call is still out, for an instance
        retired after a NaN QP (the call after one has hung HPIPM, even after a reset), or when it is not dead."""
        j = self._job
        if not (self.dead and getattr(self, "hung", False)) or j is None or not j["done"].is_set():
            return False
        if self.stats.get("status") == STATUS_NAN or not (np.isfinite(self.x).all() and np.isfinite(self.u).all()):
            return False                  # the late call itself went NaN: retired for good
        self.solver.reset(reset_qp_solver_mem=True)
        self.x[:] = 0.0
        self.u[:] = 0.0
        self.stats = {}
        self.dead = self.hung = False
        self.revivals = getattr(self, "revivals", 0) + 1
        return True

    def slacks(self) -> tuple[np.ndarray, np.ndarray]:
        return self.solver.get_flat("sl"), self.solver.get_flat("su")

    def close(self) -> None:
        if getattr(self, "hung", False):
            return                        # a call is stuck inside this instance: never free it
        if getattr(self, "solver", None) is not None:
            del self.solver
            self.solver = None

    def __del__(self):
        with contextlib.suppress(Exception):
            self.close()


def build_solver(cfg: MpcConfig | None = None, verbose: bool = False) -> MpcSolver:
    """The plan's entry point: a loaded solver for this configuration (built once per structure)."""
    return MpcSolver(cfg or MpcConfig(), verbose=verbose)


def acados_available() -> bool:
    try:
        import acados_template  # noqa: F401
        import casadi  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    src = os.environ.get("ACADOS_SOURCE_DIR")
    if src and Path(src).exists():
        return True
    try:
        from acados_template.utils import get_acados_path
        return Path(get_acados_path()).exists()
    except Exception:  # noqa: BLE001
        return False
