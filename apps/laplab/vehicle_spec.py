"""Vehicle spec (`laplab-vehicle-spec/1`): what a team knows about its car from CAD and data sheets -> every model the
lab uses (DynEnv /2 model, actuator profile, MPC config, sensor preset fragment) plus domain-randomization ranges.

  pixi run python apps/laplab/vehicle_spec.py validate <spec.json>
  pixi run python apps/laplab/vehicle_spec.py build <spec.json> -o <dir> [--name n]       # model + profile + mpc + sensors
  pixi run python apps/laplab/vehicle_spec.py sample <spec.json> -n 16 --seed 0 -o <dir>  # DR model set
  pixi run python apps/laplab/vehicle_spec.py fields                                       # the schema table
  pixi run python apps/laplab/vehicle_spec.py from-ac --car-dir <AC>/content/cars/<car>/data -o <git-ignored json>

Spec file: JSON, SI units; the unit is in every key's suffix (_kg, _m, _deg, _nm, _kw, _rpm, ...). A numeric leaf is a
bare number or {"value": x, "unc": {"abs": a} | {"rel": r} | {"range": [lo, hi]}, "source": "cad|datasheet|measured|
estimate|..."}. `unc` is the +- half width of a uniform DR range (treat it as ~2 sigma in the prior). A leaf without
`unc` gets the schema's default uncertainty, a missing optional leaf the schema default with its (usually larger)
default uncertainty; both are listed in the build report so nothing is silently assumed. Unknown keys are errors.
See FIELDS (or `fields`) and docs/15_vehicle_spec.md.

Tyres: either the minimal set (peak friction, load-sensitivity exponent, peak slip angle or cornering stiffness, peak
slip ratio, relaxation length) or an "mf" block of Magic Formula coefficients (TTC-style fit, Pacejka 2002 names);
"mf" is reduced to the minimal set (friction, power-law load sensitivity, peak slip from the cornering stiffness).
`surface_mu_scale` carries the test-rig -> road friction factor (TTC belt vs asphalt; the team's choice).

Data policy: specs in the repo (docs, tests) are invented numbers. `from-ac` builds a PROXY spec from a game car's
plain data folder for validating this pipeline; it refuses to write anywhere that git does not ignore.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from dynenv import FORMAT_V2, G, mf_b_for_peak  # noqa: E402

FORMAT = "laplab-vehicle-spec/1"
MPC_FORMAT = "laplab-mpc-config/1"
SENSOR_FORMAT = "laplab-sensor-fragment/1"
AXLES = ("front", "rear")
SECTIONS = {"format", "name", "notes", "source", "chassis", "dimensions", "suspension", "tyres", "aero", "powertrain",
            "brakes", "steering", "actuator", "sensors", "simulator"}


@dataclass(frozen=True)
class Field:
    path: str            # dotted; "{axle}" expands to front / rear
    unit: str
    required: bool
    default: float | None   # used when missing (optional fields); None = derived or not needed
    unc: tuple          # default uncertainty ("abs", a) | ("rel", r)
    lo: float           # sanity bounds (catch unit mistakes)
    hi: float
    doc: str


F = Field
FIELDS_RAW = [
    # chassis
    F("chassis.mass_kg", "kg", True, None, ("rel", 0.02), 80, 900, "mass as driven (driver / ballast included)"),
    F("chassis.front_weight_fraction", "-", True, None, ("abs", 0.01), 0.2, 0.8, "static front axle load / total"),
    F("chassis.cg_height_m", "m", True, None, ("abs", 0.02), 0.05, 1.0, "CG height above ground, static"),
    F("chassis.iz_kgm2", "kg m^2", False, None, ("rel", 0.25), 10, 2000,
      "yaw inertia (CAD). Missing: m lf lr with +-25 %"),
    F("chassis.ix_kgm2", "kg m^2", False, None, ("rel", 0.25), 1, 1000, "roll inertia (not used by DynEnv yet)"),
    F("chassis.iy_kgm2", "kg m^2", False, None, ("rel", 0.25), 1, 2000, "pitch inertia (not used by DynEnv yet)"),
    F("chassis.wheelbase_m", "m", True, None, ("abs", 0.005), 1.0, 4.0, "wheelbase"),
    F("chassis.track_front_m", "m", True, None, ("abs", 0.005), 0.6, 2.5, "front track"),
    F("chassis.track_rear_m", "m", True, None, ("abs", 0.005), 0.6, 2.5, "rear track"),
    # dimensions (footprint around base_link = rear-axle ground point; corridor half width, cone checks)
    F("dimensions.width_m", "m", False, 1.40, ("abs", 0.02), 0.5, 3.0, "overall width (corridor half width = /2)"),
    F("dimensions.front_overhang_m", "m", False, 0.55, ("abs", 0.02), 0.0, 2.0, "nose ahead of the front axle"),
    F("dimensions.rear_overhang_m", "m", False, 0.45, ("abs", 0.02), 0.0, 2.0, "tail behind the rear axle"),
    F("dimensions.height_m", "m", False, 1.2, ("abs", 0.05), 0.3, 3.0, "overall height (sensor views, AC mod)"),
    # suspension (quasi-static load transfer)
    F("suspension.roll_stiffness_front_share", "-", False, 0.5, ("abs", 0.10), 0.05, 0.95,
      "front share of the total roll stiffness (springs + ARB) = front share of lateral load transfer"),
    F("suspension.load_tau_s", "s", False, 0.03, ("abs", 0.02), 0.0, 0.3, "load transfer lag (roll / pitch response)"),
    # tyres, per axle (minimal set; an "mf" block may replace the friction / stiffness entries)
    F("tyres.{axle}.mu_y_peak", "-", True, None, ("rel", 0.10), 0.3, 3.5, "peak lateral friction at fz_ref_n"),
    F("tyres.{axle}.mu_x_peak", "-", True, None, ("rel", 0.10), 0.3, 3.5, "peak longitudinal friction at fz_ref_n"),
    F("tyres.{axle}.fz_ref_n", "N", True, None, ("rel", 0.0), 50, 10000, "reference load of the friction values"),
    F("tyres.{axle}.load_sens_exp_y", "-", False, 0.8, ("abs", 0.08), 0.3, 1.0,
      "mu_y(Fz) = mu_y_peak (Fz / fz_ref)^(exp - 1)"),
    F("tyres.{axle}.load_sens_exp_x", "-", False, 0.8, ("abs", 0.08), 0.3, 1.0, "same, longitudinal"),
    F("tyres.{axle}.alpha_peak_deg", "deg", False, None, ("rel", 0.20), 2, 25,
      "slip angle of the peak lateral force (or give cornering_stiffness_n_per_rad)"),
    F("tyres.{axle}.cornering_stiffness_n_per_rad", "N/rad", False, None, ("rel", 0.15), 1000, 300000,
      "dFy/dalpha at alpha 0, at fz_ref_n (used when alpha_peak_deg is missing)"),
    F("tyres.{axle}.kappa_peak", "-", False, 0.12, ("abs", 0.04), 0.03, 0.4, "slip ratio of the peak drive/brake force"),
    F("tyres.{axle}.shape_c_y", "-", False, 1.45, ("abs", 0.12), 1.05, 1.95, "MF shape factor C (lateral)"),
    F("tyres.{axle}.shape_e_y", "-", False, -0.5, ("abs", 0.4), -3.0, 0.95, "MF curvature E (lateral)"),
    F("tyres.{axle}.shape_c_x", "-", False, 1.55, ("abs", 0.12), 1.05, 1.95, "MF shape factor C (longitudinal)"),
    F("tyres.{axle}.shape_e_x", "-", False, 0.0, ("abs", 0.4), -3.0, 0.95, "MF curvature E (longitudinal)"),
    F("tyres.{axle}.relax_length_m", "m", False, 0.15, ("abs", 0.10), 0.0, 1.5, "lateral relaxation length"),
    F("tyres.{axle}.radius_m", "m", True, None, ("abs", 0.003), 0.1, 0.5, "loaded rolling radius"),
    F("tyres.{axle}.wheel_inertia_kgm2", "kg m^2", False, 0.25, ("rel", 0.2), 0.01, 5.0,
      "tyre + rim + hub + brake disc spin inertia (motor rotor added from the powertrain)"),
    F("tyres.{axle}.surface_mu_scale", "-", False, 1.0, ("abs", 0.10), 0.3, 1.5,
      "test rig -> road friction factor on mu (TTC belt vs asphalt; 0.6-0.7 is common for raw TTC fits)"),
    F("tyres.{axle}.drive_mu_scale", "-", False, 1.0, ("abs", 0.05), 0.5, 1.5, "friction scale under drive slip"),
    # aero
    F("aero.cla_m2", "m^2", False, 0.0, ("rel", 0.20), 0.0, 10.0, "downforce coefficient x area (positive = down)"),
    F("aero.cda_m2", "m^2", False, 1.0, ("rel", 0.20), 0.0, 5.0, "drag coefficient x area"),
    F("aero.balance_front", "-", False, 0.45, ("abs", 0.08), 0.0, 1.0, "front share of the downforce"),
    F("aero.air_density_kg_m3", "kg/m^3", False, 1.2, ("abs", 0.03), 0.9, 1.4, "air density"),
    F("aero.rolling_resistance_coeff", "-", False, 0.015, ("abs", 0.005), 0.0, 0.1, "rolling resistance F = c m g"),
    # powertrain (per axle; an axle without the block is undriven)
    F("powertrain.{axle}.motors", "count", False, None, ("abs", 0), 0, 4, "motors on this axle (1 = through a diff)"),
    F("powertrain.{axle}.gear_ratio", "-", False, 1.0, ("rel", 0.0), 0.1, 30, "motor turns per wheel turn"),
    F("powertrain.{axle}.efficiency", "-", False, 0.95, ("abs", 0.03), 0.5, 1.0, "motor shaft -> wheel efficiency"),
    F("powertrain.{axle}.torque_scale", "-", False, 1.0, ("abs", 0.05), 0.5, 1.5,
      "uncertainty knob on the whole torque curve (inverter calibration)"),
    F("powertrain.{axle}.rotor_inertia_kgm2", "kg m^2", False, 0.0, ("rel", 0.2), 0.0, 1.0,
      "motor rotor inertia (reflected x gear_ratio^2 to the wheel)"),
    F("powertrain.{axle}.coast_regen_nm", "N m", False, 0.0, ("rel", 0.3), 0.0, 2000,
      "motor braking torque per motor at zero pedal (coast / regen)"),
    F("powertrain.power_limit_kw", "kW", False, None, ("rel", 0.03), 1, 1000, "accumulator power limit (FS: 80)"),
    F("powertrain.power_efficiency", "-", False, 0.9, ("abs", 0.04), 0.5, 1.0, "accumulator -> wheel efficiency"),
    F("powertrain.lsd_c0_nm_s_per_rad", "N m s/rad", False, 2.0, ("rel", 0.5), 0.0, 100,
      "rear coupling (rear_coupling = lsd): viscous part"),
    F("powertrain.lsd_c1_s_per_rad", "s/rad", False, 0.01, ("rel", 0.5), 0.0, 1.0,
      "rear coupling (lsd): torque-sensitive part"),
    # brakes (per wheel)
    F("brakes.front_nm", "N m", True, None, ("rel", 0.10), 10, 10000, "max brake torque per front wheel"),
    F("brakes.rear_nm", "N m", True, None, ("rel", 0.10), 0, 10000, "max brake torque per rear wheel"),
    # steering
    F("steering.max_wheel_angle_deg", "deg", True, None, ("abs", 0.3), 5, 60,
      "mean front road-wheel angle at full command"),
    F("steering.ratio", "-", False, None, ("rel", 0.05), 1, 30, "hand-wheel / road-wheel ratio (information)"),
    F("steering.ackermann_pct", "%", False, 0.0, ("abs", 40.0), -100, 150,
      "Ackermann share at full lock (100 = ideal, 0 = parallel, < 0 = anti)"),
    F("steering.cubic_share", "-", False, 0.0, ("abs", 0.05), -0.5, 0.5,
      "non-linearity of the steering map: share of the full-lock angle in the u^3 term"),
    F("steering.compliance_tau_s", "s", False, 0.0, ("abs", 0.01), 0.0, 0.2,
      "road-wheel lag behind the rack while driving (rack / tyre compliance)"),
    # simulator interface (describes the simulation and measurement, not the car)
    F("simulator.frame_dt_s", "s", False, 1.0 / 60.0, ("abs", 0.0), 0.001, 0.1, "control frame"),
    F("simulator.transport_delay_frames", "frames", False, 1, ("abs", 0), 0, 10,
      "command -> plant transport delay of the simulator (the actuator profile adds the car's own delays)"),
    F("simulator.substeps", "count", False, 5, ("abs", 0), 1, 50, "integration sub-steps per frame"),
    F("simulator.slip_obs_relax_m", "m", False, 0.0, ("abs", 0.0), 0.0, 2.0,
      "relaxation of the reported slip ratio (game telemetry); 0 = from wheel speeds"),
    F("simulator.obs_vy_ref_m", "m", False, None, ("abs", 0.0), -1.0, 4.0,
      "where Obs.vy is reported, m ahead of the rear axle (default: the CG)"),
]
FIELDS: dict[str, Field] = {}
for _f in FIELDS_RAW:
    for _ax in (AXLES if "{axle}" in _f.path else (None,)):
        p = _f.path.format(axle=_ax) if _ax else _f.path
        FIELDS[p] = Field(p, *[getattr(_f, k) for k in ("unit", "required", "default", "unc", "lo", "hi", "doc")])

# non-numeric / structured keys allowed per section
EXTRA_KEYS = {
    "tyres.{axle}": {"mf", "name"},
    "powertrain": {"rear_coupling", "front", "rear", "pedal_map"},
    "powertrain.{axle}": {"torque_curve_rpm", "torque_curve_nm", "motor_on"},
    "actuator": {"steer", "throttle", "brake", "dr", "notes"},
    "sensors": {"imu", "gnss", "cameras", "lidars", "cone_detector", "mount_unc_m", "mount_unc_deg"},
}
MF_KEYS = {"FNOMIN", "PCY1", "PDY1", "PDY2", "PEY1", "PEY2", "PKY1", "PKY2", "PCX1", "PDX1", "PDX2", "PEX1", "PKX1",
           "PKX2", "PKX3", "LMUY", "LMUX", "unc_rel"}
COUPLINGS = ("independent", "open", "lsd", "spool")
FZ_REF = 700.0          # reference load of the built tyres (dynfit's)


# ============================================================================ access
def _get(spec: dict, path: str):
    cur = spec
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _set(spec: dict, path: str, value) -> None:
    keys = path.split(".")
    cur = spec
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = value


def leaf_value(leaf):
    if isinstance(leaf, dict):
        return leaf.get("value")
    return leaf


def has(spec: dict, path: str) -> bool:
    return leaf_value(_get(spec, path)) is not None


def val(spec: dict, path: str, default=None):
    """Value of a numeric leaf (the schema default when missing)."""
    v = leaf_value(_get(spec, path))
    if v is None:
        f = FIELDS.get(path)
        v = f.default if (f is not None and default is None) else default
    return v


def unc_range(spec: dict, path: str, value: float | None = None) -> tuple[float, float]:
    """(lo, hi) of the leaf's uncertainty (uniform DR range), clipped to the field's sanity bounds."""
    leaf = _get(spec, path)
    f = FIELDS.get(path)
    v = float(value if value is not None else val(spec, path))
    u = leaf.get("unc") if isinstance(leaf, dict) and leaf.get("unc") else None
    if u is None:
        kind, a = f.unc if f else ("abs", 0.0)
        u = {kind: a}
    if "range" in u:
        lo, hi = float(u["range"][0]), float(u["range"][1])
    elif "rel" in u:
        lo, hi = v - abs(v) * float(u["rel"]), v + abs(v) * float(u["rel"])
    else:
        a = float(u.get("abs", 0.0))
        lo, hi = v - a, v + a
    if f is not None:
        lo, hi = max(lo, f.lo), min(hi, f.hi)
    return lo, hi


def driven_axles(spec: dict) -> list[str]:
    pt = spec.get("powertrain") or {}
    return [ax for ax in AXLES if isinstance(pt.get(ax), dict) and pt[ax].get("torque_curve_nm") is not None]


# ============================================================================ validation
def _check_leaf(path: str, leaf, errors: list[str]) -> None:
    f = FIELDS[path]
    if isinstance(leaf, dict):
        bad = set(leaf) - {"value", "unc", "source", "note"}
        if bad:
            errors.append(f"{path}: unknown keys {sorted(bad)}")
        u = leaf.get("unc")
        if u is not None:
            if not isinstance(u, dict) or len(set(u) & {"abs", "rel", "range"}) != 1:
                errors.append(f"{path}: unc must be one of {{abs}}, {{rel}}, {{range: [lo, hi]}}")
            elif "range" in u and (len(u["range"]) != 2 or float(u["range"][0]) > float(u["range"][1])):
                errors.append(f"{path}: unc.range must be [lo, hi]")
            elif any(k in u and float(u[k]) < 0 for k in ("abs", "rel")):
                errors.append(f"{path}: negative uncertainty")
    v = leaf_value(leaf)
    if v is None:
        errors.append(f"{path}: empty [{f.unit}] (fill it in, or delete the key to use the default)")
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
        errors.append(f"{path}: not a finite number ({v!r})")
        return
    if not (f.lo <= float(v) <= f.hi):
        errors.append(f"{path} = {v} outside [{f.lo}, {f.hi}] {f.unit} (unit mistake?)")


def validate(spec: dict) -> tuple[dict, list[str]]:
    """Raises ValueError listing every problem; returns (spec, warnings)."""
    errors, warns = [], []
    if not isinstance(spec, dict) or spec.get("format") != FORMAT:
        raise ValueError(f"not a {FORMAT} spec")
    bad = set(spec) - SECTIONS
    if bad:
        errors.append(f"unknown sections {sorted(bad)}")
    numeric_sections = {p.split(".")[0] for p in FIELDS}

    def gen(prefix):
        return ".".join("{axle}" if (i == 1 and k in AXLES) else k for i, k in enumerate(prefix.split(".")))

    def walk(node, prefix):
        for k, v in node.items():
            path = f"{prefix}.{k}"
            if path in FIELDS:
                _check_leaf(path, v, errors)
            elif isinstance(v, dict) and any(p.startswith(path + ".") for p in FIELDS):
                walk(v, path)
            elif k in EXTRA_KEYS.get(gen(prefix), set()):
                continue
            else:
                errors.append(f"unknown key {path}")

    for sec in numeric_sections:
        if sec in spec:
            if not isinstance(spec[sec], dict):
                errors.append(f"{sec}: must be an object")
            else:
                walk(spec[sec], sec)
    for path, f in FIELDS.items():
        if not f.required or has(spec, path):
            continue
        ax = path.split(".")[1] if path.startswith("tyres.") else None
        if ax and isinstance(_get(spec, f"tyres.{ax}.mf"), dict) and path.split(".")[-1] in ("mu_y_peak", "mu_x_peak",
                                                                                              "fz_ref_n"):
            continue
        errors.append(f"missing required {path} [{f.unit}]: {f.doc}")
    for ax in AXLES:
        mf = _get(spec, f"tyres.{ax}.mf")
        if mf is not None:
            if not isinstance(mf, dict):
                errors.append(f"tyres.{ax}.mf must be an object")
            else:
                if set(mf) - MF_KEYS:
                    errors.append(f"tyres.{ax}.mf: unknown keys {sorted(set(mf) - MF_KEYS)}")
                for k in ("FNOMIN", "PDY1", "PKY1", "PDX1", "PKX1"):
                    if k not in mf:
                        errors.append(f"tyres.{ax}.mf: missing {k}")
        elif not has(spec, f"tyres.{ax}.alpha_peak_deg") and not has(spec, f"tyres.{ax}.cornering_stiffness_n_per_rad"):
            warns.append(f"tyres.{ax}: neither alpha_peak_deg nor cornering_stiffness_n_per_rad: 8 deg +- 3 assumed")
    pt = spec.get("powertrain") or {}
    if pt.get("rear_coupling") is not None and pt["rear_coupling"] not in COUPLINGS:
        errors.append(f"powertrain.rear_coupling must be one of {COUPLINGS}")
    axles = driven_axles(spec)
    if not axles:
        errors.append("powertrain: no driven axle (front/rear with torque_curve_rpm + torque_curve_nm)")
    for ax in axles:
        a = pt[ax]
        rpm, nm = a.get("torque_curve_rpm"), a.get("torque_curve_nm")
        nm_v = nm
        if not isinstance(rpm, list) or not isinstance(nm_v, list) or len(rpm) != len(nm_v) or len(rpm) < 2:
            errors.append(f"powertrain.{ax}: torque_curve_rpm / torque_curve_nm must be lists of the same length >= 2")
        elif any(b <= a_ for a_, b in zip(rpm, rpm[1:])):
            errors.append(f"powertrain.{ax}.torque_curve_rpm must increase")
        elif max(nm_v) <= 0 or max(nm_v) > 5000:
            errors.append(f"powertrain.{ax}.torque_curve_nm: peak {max(nm_v)} N m implausible (motor shaft torque)")
        if a.get("motor_on", "axle") not in ("axle", "wheel"):
            errors.append(f"powertrain.{ax}.motor_on must be 'axle' (one motor through a diff) or 'wheel' (hub)")
        if not has(spec, f"powertrain.{ax}.motors"):
            errors.append(f"powertrain.{ax}: missing motors (count)")
    if pt.get("pedal_map") not in (None, "torque_linear"):
        errors.append("powertrain.pedal_map: only 'torque_linear' (torque request = pedal x curve) is supported")
    if spec.get("actuator") is not None:
        try:
            actuator_profile(spec)
        except (ValueError, KeyError, TypeError) as e:
            errors.append(f"actuator: {e}")
    sens = spec.get("sensors") or {}
    for name, s in _sensor_items(sens):
        if "mount_pos_base_m" not in s or len(s["mount_pos_base_m"]) != 3:
            errors.append(f"sensors.{name}: mount_pos_base_m [x, y, z] (m, base_link = rear-axle ground point) needed")
        if "mount_rpy_deg" in s and len(s["mount_rpy_deg"]) != 3:
            errors.append(f"sensors.{name}: mount_rpy_deg must be [roll, pitch, yaw]")
    if errors:
        raise ValueError("; ".join(errors))
    if not has(spec, "chassis.iz_kgm2"):
        warns.append("chassis.iz_kgm2 missing: m lf lr +- 25 % assumed")
    return spec, warns


def _sensor_items(sens: dict):
    for k in ("imu", "gnss", "cone_detector"):
        if isinstance(sens.get(k), dict):
            yield k, sens[k]
    for k in ("cameras", "lidars"):
        for i, s in enumerate(sens.get(k) or []):
            yield f"{k}[{i}]", s


def load_spec(path: str | Path) -> dict:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    validate(spec)
    return spec


# ============================================================================ tyres
def mf_to_simple(mf: dict, fz_ref: float | None = None) -> dict:
    """Magic Formula (Pacejka 2002 names, pure slip) -> the minimal set at fz_ref (default FNOMIN): peak friction,
    power-law load-sensitivity exponent (log-log fit over 0.5..1.5 fz_ref), peak slip from the cornering / slip
    stiffness and the shape C, E. Scaling factors LMUY / LMUX multiply the friction."""
    fz0 = float(mf["FNOMIN"])
    fz_ref = float(fz_ref or fz0)
    lmy, lmx = float(mf.get("LMUY", 1.0)), float(mf.get("LMUX", 1.0))

    def mu_y(fz):
        return abs(float(mf["PDY1"]) + float(mf.get("PDY2", 0.0)) * (fz - fz0) / fz0) * lmy

    def mu_x(fz):
        return abs(float(mf["PDX1"]) + float(mf.get("PDX2", 0.0)) * (fz - fz0) / fz0) * lmx

    fzs = fz_ref * np.array([0.5, 0.75, 1.0, 1.25, 1.5])
    ex_y = 1.0 + float(np.polyfit(np.log(fzs / fz_ref), np.log([mu_y(f) for f in fzs]), 1)[0])
    ex_x = 1.0 + float(np.polyfit(np.log(fzs / fz_ref), np.log([mu_x(f) for f in fzs]), 1)[0])
    c_y, c_x = float(mf.get("PCY1", 1.45)), float(mf.get("PCX1", 1.55))
    dfz = (fz_ref - fz0) / fz0
    e_y = float(mf.get("PEY1", -0.5)) + float(mf.get("PEY2", 0.0)) * dfz
    e_x = float(mf.get("PEX1", 0.0))
    kya = abs(float(mf["PKY1"]) * fz0 * math.sin(2.0 * math.atan(fz_ref / (float(mf.get("PKY2", 2.0)) * fz0))))
    kxk = abs(fz_ref * (float(mf["PKX1"]) + float(mf.get("PKX2", 0.0)) * dfz) * math.exp(float(mf.get("PKX3", 0.0)) * dfz))
    c_y_, e_y_ = min(max(c_y, 1.05), 1.95), min(e_y, 0.95)
    c_x_, e_x_ = min(max(c_x, 1.05), 1.95), min(e_x, 0.95)
    by, bx = mf_b_for_peak(c_y_, e_y_), mf_b_for_peak(c_x_, e_x_)
    a_pk = mu_y(fz_ref) * fz_ref * by * c_y_ / max(kya, 1e-6)
    k_pk = mu_x(fz_ref) * fz_ref * bx * c_x_ / max(kxk, 1e-6)
    return {"mu_y_peak": mu_y(fz_ref), "mu_x_peak": mu_x(fz_ref), "fz_ref_n": fz_ref, "load_sens_exp_y": ex_y,
            "load_sens_exp_x": ex_x, "alpha_peak_deg": math.degrees(a_pk), "kappa_peak": k_pk, "shape_c_y": c_y_,
            "shape_e_y": e_y_, "shape_c_x": c_x_, "shape_e_x": e_x_}


def resolve_tyres(spec: dict) -> dict:
    """Copy of the spec with every tyre given as the minimal set (an "mf" block is reduced; its unc_rel becomes the
    friction uncertainty)."""
    s = copy.deepcopy(spec)
    for ax in AXLES:
        t = _get(s, f"tyres.{ax}")
        if not isinstance(t, dict) or not isinstance(t.get("mf"), dict):
            continue
        mf = t.pop("mf")
        simple = mf_to_simple(mf, leaf_value(t.get("fz_ref_n")))
        r = float(mf.get("unc_rel", 0.10))
        for k, v in simple.items():
            if leaf_value(t.get(k)) is not None:
                continue                      # explicit entries win over the MF reduction
            t[k] = {"value": v, "unc": {"rel": r}, "source": "mf"} if k in ("mu_y_peak", "mu_x_peak") else \
                {"value": v, "source": "mf"}
    return s


def tyre_block(spec: dict, ax: str) -> dict:
    """DynEnv tyre dict of one axle (reference load fz_ref_n)."""
    p = f"tyres.{ax}."
    scale = val(spec, p + "surface_mu_scale")
    mu_y = val(spec, p + "mu_y_peak") * scale
    mu_x = val(spec, p + "mu_x_peak") * scale
    fz_ref = val(spec, p + "fz_ref_n")
    c_y, e_y = val(spec, p + "shape_c_y"), val(spec, p + "shape_e_y")
    if has(spec, p + "alpha_peak_deg"):
        a_pk = val(spec, p + "alpha_peak_deg")
    elif has(spec, p + "cornering_stiffness_n_per_rad"):
        # small-slip slope of mu Fz f(alpha / a_pk) is mu Fz B C / a_pk (the rig friction, before the surface scale)
        # surface_mu_scale keeps the given stiffness (the peak slip moves), like MF's LMUY
        b = mf_b_for_peak(c_y, e_y)
        a_pk = math.degrees(mu_y * fz_ref * b * c_y / val(spec, p + "cornering_stiffness_n_per_rad"))
    else:
        a_pk = 8.0
    ls_y, ls_x = val(spec, p + "load_sens_exp_y"), val(spec, p + "load_sens_exp_x")
    # re-referenced to dynfit's reference load (exact for the power law): models compare and fuse directly
    k = FZ_REF / fz_ref
    return {"mu_y": round(mu_y * k ** (ls_y - 1.0), 5), "mu_x": round(mu_x * k ** (ls_x - 1.0), 5), "fz_ref": FZ_REF,
            "ls_y": ls_y, "ls_x": ls_x,
            "alpha_pk_deg": round(a_pk, 4), "kappa_pk": val(spec, p + "kappa_peak"),
            "c_y": c_y, "e_y": e_y, "c_x": val(spec, p + "shape_c_x"), "e_x": val(spec, p + "shape_e_x"),
            "mu_x_drive": val(spec, p + "drive_mu_scale"), "relax_m": val(spec, p + "relax_length_m"),
            "mu_y_v2": 0.0}


# ============================================================================ build
def _lf(spec: dict) -> float:
    return val(spec, "chassis.wheelbase_m") * (1.0 - val(spec, "chassis.front_weight_fraction"))


def _motor_torque(curve_rpm, curve_nm, rpm):
    """Motor shaft torque at rpm (0 beyond the curve's last point: the motor's speed limit)."""
    r = np.asarray(curve_rpm, float)
    t = np.asarray(curve_nm, float)
    out = np.interp(rpm, r, t)
    return np.where(rpm > r[-1], 0.0, out)


def axle_wheel_torque(spec: dict, ax: str, v: np.ndarray) -> np.ndarray:
    """Full-pedal drive torque at the wheels of one axle (whole axle, N m) vs road speed."""
    a = spec["powertrain"][ax]
    R = val(spec, f"tyres.{ax}.radius_m")
    gr = val(spec, f"powertrain.{ax}.gear_ratio")
    rpm = np.abs(v) / R * gr * 60.0 / (2.0 * math.pi)
    t = _motor_torque(a["torque_curve_rpm"], a["torque_curve_nm"], rpm)
    n = val(spec, f"powertrain.{ax}.motors")
    return t * gr * val(spec, f"powertrain.{ax}.efficiency") * n * val(spec, f"powertrain.{ax}.torque_scale")


def v_max_estimate(spec: dict) -> float:
    vs = []
    for ax in driven_axles(spec):
        a = spec["powertrain"][ax]
        rpm_max = float(a["torque_curve_rpm"][-1])
        vs.append(rpm_max * 2.0 * math.pi / 60.0 / val(spec, f"powertrain.{ax}.gear_ratio")
                  * val(spec, f"tyres.{ax}.radius_m"))
    return max(vs) if vs else 40.0


def powertrain_block(spec: dict, delay: int) -> dict:
    thr = [0.0, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 0.9, 1.0]
    vmax = v_max_estimate(spec)
    v_knots = sorted(set([0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 12.5, 15.0, 17.5, 20.0, 25.0, 30.0, 35.0, 40.0]
                         + [round(min(vmax, 60.0), 2), round(min(vmax * 1.02 + 0.5, 62.0), 2)]))
    v = np.array(v_knots)
    tabs = {}
    for ax in AXLES:
        if ax in driven_axles(spec):
            full = axle_wheel_torque(spec, ax, v)
            gr = val(spec, f"powertrain.{ax}.gear_ratio")
            coast = (val(spec, f"powertrain.{ax}.coast_regen_nm") * gr * val(spec, f"powertrain.{ax}.motors")
                     * np.ones_like(v))
            rows = [t * full if t > 0 else -coast for t in thr]
        else:
            rows = [np.zeros_like(v) for _ in thr]
        tabs[ax] = np.array(rows)
    p_lim = val(spec, "powertrain.power_limit_kw")
    pt = spec.get("powertrain") or {}
    coupling = pt.get("rear_coupling") or ("independent" if (pt.get("rear") or {}).get("motor_on") == "wheel" else "lsd")
    c0 = {"independent": 0.0, "open": 0.0, "spool": 50.0}.get(coupling, val(spec, "powertrain.lsd_c0_nm_s_per_rad"))
    c1 = val(spec, "powertrain.lsd_c1_s_per_rad") if coupling == "lsd" else 0.0

    def inertia(ax):
        j = val(spec, f"tyres.{ax}.wheel_inertia_kgm2")
        if ax in driven_axles(spec):
            n = val(spec, f"powertrain.{ax}.motors")
            gr = val(spec, f"powertrain.{ax}.gear_ratio")
            # rotor inertia reflected to the wheels, shared by the two wheels of the axle
            j += val(spec, f"powertrain.{ax}.rotor_inertia_kgm2") * gr * gr * n / 2.0
        return round(j, 5)

    return {"thr_knots": thr, "v_knots": [float(x) for x in v_knots],
            "front_wheel_nm": (tabs["front"] / 2.0).round(3).tolist(),   # per front wheel
            "rear_axle_nm": tabs["rear"].round(3).tolist(),              # whole rear axle
            "power_limit_w": round(p_lim * 1000.0 * val(spec, "powertrain.power_efficiency"), 1) if p_lim else 0.0,
            "lsd_c0": c0, "lsd_c1": c1, "wheel_inertia_f": inertia("front"), "wheel_inertia_r": inertia("rear"),
            "wheel_radius": round(0.5 * (val(spec, "tyres.front.radius_m") + val(spec, "tyres.rear.radius_m")), 5),
            "rolling_nm": 0.0, "delay_frames": int(delay), "throttle_tau_s": 0.0, "_coupling": coupling}


def steering_block(spec: dict, delay: int) -> dict:
    """poly_fl of the FL wheel: a1 u + a2 u^2 + a3 u^3 (mean angle a1 u + a3 u^3; a2 = half the inner-outer split)."""
    dm = math.radians(val(spec, "steering.max_wheel_angle_deg"))
    cub = val(spec, "steering.cubic_share")
    L, tf = val(spec, "chassis.wheelbase_m"), val(spec, "chassis.track_front_m")
    # ideal Ackermann at full lock with the same mean angle: cot(do) - cot(di) = tf / L
    lo, hi = 0.0, dm
    for _ in range(80):
        h = 0.5 * (lo + hi)
        di, do = dm + h, dm - h
        g = 1.0 / math.tan(do) - 1.0 / math.tan(di) - tf / L
        lo, hi = (h, hi) if g < 0 else (lo, h)
    split = 2.0 * 0.5 * (lo + hi) * val(spec, "steering.ackermann_pct") / 100.0
    return {"poly_fl": [dm * (1.0 - cub), split / 2.0, dm * cub], "delay_frames": int(delay),
            "compliance_tau_s": val(spec, "steering.compliance_tau_s"), "compliance_v_full": 2.0}


def build_model(spec: dict, name: str | None = None) -> dict:
    """spec -> DynEnv laplab-dynenv/2 parameters (nominal values)."""
    spec = resolve_tyres(spec)
    m = val(spec, "chassis.mass_kg")
    L = val(spec, "chassis.wheelbase_m")
    wf = val(spec, "chassis.front_weight_fraction")
    lf = L * (1.0 - wf)
    lr = L - lf
    tf, tr = val(spec, "chassis.track_front_m"), val(spec, "chassis.track_rear_m")
    h = val(spec, "chassis.cg_height_m")
    iz = val(spec, "chassis.iz_kgm2") if has(spec, "chassis.iz_kgm2") else m * lf * lr
    share = val(spec, "suspension.roll_stiffness_front_share")
    kx = m * h / (2.0 * L)                       # per wheel, N per m/s^2 of ax
    kf = m * h * share / tf                      # per wheel, N per m/s^2 of ay (+ right wheel under +ay)
    kr = m * h * (1.0 - share) / tr
    rho = val(spec, "aero.air_density_kg_m3")
    q = 0.5 * rho
    cla, bal = val(spec, "aero.cla_m2"), val(spec, "aero.balance_front")
    kv_f, kv_r = q * cla * bal / 2.0, q * cla * (1.0 - bal) / 2.0
    fzf, fzr = m * G * wf / 2.0, m * G * (1.0 - wf) / 2.0
    delay = int(val(spec, "simulator.transport_delay_frames"))
    obs_ref = val(spec, "simulator.obs_vy_ref_m")
    pt = powertrain_block(spec, delay)
    coupling = pt.pop("_coupling")
    p = {
        "format": FORMAT_V2,
        "meta": {"model": name or f"{spec.get('name', 'spec')}_spec", "car_id": spec.get("name", "spec"),
                 "fit_date": None, "data": [], "source": "vehicle_spec.build_model", "spec_format": FORMAT,
                 "notes": "built from a vehicle spec (no data fit); speed grip 0; residual none",
                 "rear_coupling": coupling},
        "chassis": {"mass": m, "iz": round(iz, 3), "lf": round(lf, 5), "wheelbase": L, "track_f": tf, "track_r": tr,
                    "obs_vy_ref_m": round(lr if obs_ref is None else obs_ref, 5)},
        "loads": {"fz0": [round(x, 3) for x in (fzf, fzf, fzr, fzr)],
                  "k_ax": [round(x, 4) for x in (-kx, -kx, kx, kx)],
                  "k_ay": [round(x, 4) for x in (-kf, kf, -kr, kr)],
                  "k_v2": [round(x, 5) for x in (kv_f, kv_f, kv_r, kv_r)],
                  "tau_s": val(spec, "suspension.load_tau_s"), "fz_min": 0.0},
        "tyre_front": tyre_block(spec, "front"),
        "tyre_rear": tyre_block(spec, "rear"),
        "surface_grip": 1.0,
        "steering": steering_block(spec, delay),
        "powertrain": pt,
        "brakes": {"front_nm": val(spec, "brakes.front_nm"), "rear_nm": val(spec, "brakes.rear_nm")},
        "aero": {"drag_n_per_v2": round(q * val(spec, "aero.cda_m2"), 5),
                 "rolling_n": round(val(spec, "aero.rolling_resistance_coeff") * m * G, 3)},
        "sim": {"dt": val(spec, "simulator.frame_dt_s"), "substeps": int(val(spec, "simulator.substeps")),
                "v_eps": 1.0, "slip_obs_relax_m": val(spec, "simulator.slip_obs_relax_m"), "slip_obs_relax_v0": 0.0},
        "validation": {},
    }
    return p


# ============================================================================ actuator profile
def actuator_profile(spec: dict, name: str | None = None) -> dict | None:
    """Spec "actuator" (physical units) -> laplab-vehicle-profile/1 (normalized commands, docs/14).

    steer: delay_s, model (none|first_order|second_order), tau_s | wn_rad_s + zeta, rate_max_deg_s (road wheel,
    no load), rate_derate {k_v, k_ay, min_frac, v_knots, v_scale}, backlash_deg, deadzone_deg (road wheel).
    throttle / brake: the profile's keys (delay_s, tau_s, rate_up, rate_down; 1/s of the normalized pedal).
    dr: the profile's dr entries; with physical keys steer.rate_max_deg_s / steer.backlash_deg allowed (converted)."""
    a = spec.get("actuator")
    if not a:
        return None
    import actuator as A
    dmax = val(spec, "steering.max_wheel_angle_deg")
    blk = {}
    if a.get("steer"):
        st = dict(a["steer"])
        out = {}
        for k, v in st.items():
            if k == "rate_max_deg_s":
                out["rate_max"] = float(v) / dmax
            elif k == "backlash_deg":
                out["backlash"] = float(v) / dmax
            elif k == "deadzone_deg":
                out["deadzone"] = float(v) / dmax
            else:
                out[k] = v
        blk["steer"] = out
    for ch in ("throttle", "brake"):
        if a.get(ch):
            blk[ch] = dict(a[ch])
    dr = {}
    for k, v in (a.get("dr") or {}).items():
        if k in ("steer.rate_max_deg_s", "steer.backlash_deg"):
            v = dict(v)
            if "range" in v:
                v["range"] = [x / dmax for x in v["range"]]
            if "add" in v:
                v["add"] = [x / dmax for x in v["add"]]
            k = "steer.rate_max" if k.endswith("rate_max_deg_s") else "steer.backlash"
        dr[k] = v
    prof = {"format": A.PROFILE_FORMAT, "name": name or f"{spec.get('name', 'spec')}_profile",
            "notes": f"built from vehicle spec {spec.get('name')}; steering normalized by max wheel angle {dmax} deg",
            "frame_dt": val(spec, "simulator.frame_dt_s"), "actuator": blk, "dr": dr, "source": "vehicle_spec"}
    return A.validate_profile(prof)


# ============================================================================ MPC config, sensors, vehicle info
def vehicle_info(spec: dict):
    from driver import VehicleInfo
    L = val(spec, "chassis.wheelbase_m")
    return VehicleInfo(wheelbase_m=L, max_wheel_steer_rad=math.radians(val(spec, "steering.max_wheel_angle_deg")),
                       gear_count=1, auto_shift=False, front_m=L + val(spec, "dimensions.front_overhang_m"),
                       rear_m=val(spec, "dimensions.rear_overhang_m"), half_width_m=val(spec, "dimensions.width_m") / 2.0)


def platform_config(path: str | Path) -> dict:
    """The /ac/sensors/config-shaped dict ("vehicle" + "sensors") of a vehicle spec (laplab-vehicle-spec/1: its sensor
    fragment) or of a sensor fragment / preset file: what the stack uses on a platform that does not publish
    /ac/sensors/config (drive.py / perception_course.py --vehicle)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if "chassis" in d:
        validate(d)
        return sensor_fragment(d)
    return d if "vehicle" in d else {"vehicle": d}


def vehicle_from_config(v: dict):
    """VehicleInfo from a config "vehicle" block, with the footprint keys (front_m, rear_m, half_width_m) when given."""
    from driver import VehicleInfo
    vi = VehicleInfo.from_config(v)
    for k in ("front_m", "rear_m", "half_width_m"):
        if k in v:
            setattr(vi, k, float(v[k]))
    return vi


def vehicle_info_file(path: str | Path):
    """VehicleInfo of a vehicle spec or a sensor fragment / preset file (platform_config)."""
    return vehicle_from_config(platform_config(path).get("vehicle", {}))


def mpc_config(spec: dict, model: dict, profile: dict | None, model_path: str = "", profile_path: str = "",
               fit_st: bool = False) -> dict:
    """What the MPC needs from a car: the DynEnv model it distils (LAPLAB_MPC_MODEL), the footprint (corridor margin
    = half width + cone radius + clearance), the actuator rate limits (mpc_ddelta_max / mpc_dfx_max at reference
    states; MpcDriver.set_actuator refreshes them online from the profile)."""
    vi = vehicle_info(spec)
    out = {"format": MPC_FORMAT, "name": spec.get("name"),
           "env": {"LAPLAB_MPC_MODEL": model_path} if model_path else {},
           "vehicle": {"wheelbase_m": vi.wheelbase_m, "max_wheel_steer_deg": math.degrees(vi.max_wheel_steer_rad),
                       "half_width_m": vi.half_width_m, "front_m": vi.front_m, "rear_m": vi.rear_m},
           "act_profile": profile_path or None, "limits": [], "candidate_params": {}}
    if profile:
        import actuator as A
        for v, ay in ((0.0, 0.0), (5.0, 0.0), (15.0, 0.0), (15.0, 12.0), (25.0, 15.0)):
            lim = A.mpc_limits(profile, model, v=v, ay=ay)
            out["limits"].append({"v": v, "ay": ay, **{k: (round(x, 4) if isinstance(x, float) else x)
                                                      for k, x in lim.items() if not callable(x)}})
        ref = A.mpc_limits(profile, model, v=15.0, ay=0.0)
        if ref.get("ddelta_max") is not None:
            out["candidate_params"]["mpc_ddelta_max"] = round(float(ref["ddelta_max"]), 4)
        if ref.get("dfx_max") is not None:
            out["candidate_params"]["mpc_dfx_max"] = round(float(ref["dfx_max"]), 1)
    if fit_st:
        from mpc import model_st
        st = model_st.fit_st(model, validate=False)
        out["st"] = {k: (round(v, 5) if isinstance(v, float) else v) for k, v in st.__dict__.items() if k != "fit"}
    return out


def sensor_fragment(spec: dict) -> dict:
    """Preset fragment for bridge/presets/<car>.json: "vehicle" (the keys VehicleInfo.from_config and the relay read)
    and "sensors" (mounts in base_link = rear-axle ground point, FLU). Mount uncertainty -> cone_detector extrinsic
    bias DR range (reported in "dr")."""
    sens = copy.deepcopy(spec.get("sensors") or {})
    mu_m, mu_deg = float(sens.pop("mount_unc_m", 0.01)), float(sens.pop("mount_unc_deg", 0.3))
    for _, s in _sensor_items(sens):
        s.setdefault("mount_rpy_deg", [0.0, 0.0, 0.0])
    L = val(spec, "chassis.wheelbase_m")
    veh = {"wheelbase_m": L, "track_front_m": val(spec, "chassis.track_front_m"),
           "track_rear_m": val(spec, "chassis.track_rear_m"), "cg_location": val(spec, "chassis.front_weight_fraction"),
           "mass_kg": val(spec, "chassis.mass_kg"), "max_wheel_steer_deg": val(spec, "steering.max_wheel_angle_deg"),
           "tyre_radius_m": val(spec, "tyres.rear.radius_m"), "gear_count": 1, "auto_shift": False,
           "half_width_m": val(spec, "dimensions.width_m") / 2.0, "front_m": L + val(spec, "dimensions.front_overhang_m"),
           "rear_m": val(spec, "dimensions.rear_overhang_m")}
    if has(spec, "steering.ratio"):
        veh["steer_ratio"] = val(spec, "steering.ratio")
    # VehicleState.steering_deg_applied at full command (+ right): the hand-wheel angle with a steering ratio, else
    # the road-wheel angle (the car_bridge reports the same quantity; ros_env turns it into Obs.steer_meas)
    veh["steer_lock_deg"] = veh["max_wheel_steer_deg"] * (veh.get("steer_ratio") or 1.0)
    return {"format": SENSOR_FORMAT, "name": spec.get("name"), "vehicle": veh, "sensors": sens,
            "dr": {"cone_detector.extrinsic_pos_bias_m": {"range": [-mu_m, mu_m]},
                   "cone_detector.extrinsic_yaw_bias_deg": {"range": [-mu_deg, mu_deg]}}}


# ============================================================================ uncertainty -> DR
def numeric_leaves(spec: dict) -> list[str]:
    """Every schema leaf that applies to this spec (present or defaulted), for DR and sensitivity."""
    s = resolve_tyres(spec)
    axles = driven_axles(s)
    out = []
    for path, f in FIELDS.items():
        if path.startswith("powertrain.front.") or path.startswith("powertrain.rear."):
            if path.split(".")[1] not in axles or path.endswith(".motors") or path.endswith(".gear_ratio"):
                continue
        if path.startswith("simulator.") or path in ("chassis.ix_kgm2", "chassis.iy_kgm2", "steering.ratio",
                                                     "dimensions.height_m"):
            continue
        if path.endswith("cornering_stiffness_n_per_rad") and (has(s, path.replace("cornering_stiffness_n_per_rad",
                                                                                   "alpha_peak_deg")) or not has(s, path)):
            continue
        if path.endswith("alpha_peak_deg") and not has(s, path) and has(s, path.replace("alpha_peak_deg",
                                                                                       "cornering_stiffness_n_per_rad")):
            continue
        if path.endswith("fz_ref_n"):
            continue                   # a reference point, not a physical property
        if path in ("powertrain.power_limit_kw", "powertrain.power_efficiency") and not has(s, "powertrain.power_limit_kw"):
            continue
        if path.startswith("powertrain.lsd_") and ((s.get("powertrain") or {}).get("rear_coupling") or "lsd") != "lsd":
            continue
        out.append(path)
    return out


def _nominal(spec: dict, path: str) -> float:
    v = val(spec, path)
    if v is None and path == "chassis.iz_kgm2":
        m, L, wf = val(spec, "chassis.mass_kg"), val(spec, "chassis.wheelbase_m"), val(spec, "chassis.front_weight_fraction")
        v = m * L * (1 - wf) * L * wf
    if v is None and path.endswith("alpha_peak_deg"):
        v = 8.0
    return float(v)


def dr_ranges(spec: dict) -> dict:
    """{path: {"nominal", "lo", "hi", "unit", "given"}} for every leaf that DR draws."""
    s = resolve_tyres(spec)
    out = {}
    for path in numeric_leaves(s):
        v = _nominal(s, path)
        if path == "chassis.iz_kgm2" and not has(s, path):
            lo, hi = v * 0.75, v * 1.25
        elif path.endswith("alpha_peak_deg") and not has(s, path):
            lo, hi = 5.0, 11.0
        else:
            lo, hi = unc_range(s, path, v)
        if hi - lo <= 0.0:
            continue
        out[path] = {"nominal": v, "lo": lo, "hi": hi, "unit": FIELDS[path].unit, "given": has(spec, path)}
    return out


def with_value(spec: dict, path: str, value: float) -> dict:
    """Copy of the (tyre-resolved) spec with one leaf set to a plain number (keeps no uncertainty on it)."""
    s = resolve_tyres(spec)
    leaf = _get(s, path)
    if isinstance(leaf, dict):
        leaf = dict(leaf)
        leaf["value"] = float(value)
        _set(s, path, leaf)
    else:
        _set(s, path, float(value))
    return s


def sample_spec(spec: dict, rng: np.random.Generator, ranges: dict | None = None, scale: float = 1.0) -> dict:
    """One DR draw: every leaf uniform in its range (scale < 1 shrinks the ranges about the nominal). The torque
    curves are scaled through torque_scale; the draw is stored under spec["notes"]-independent key "_draw"."""
    s = resolve_tyres(spec)
    ranges = dr_ranges(spec) if ranges is None else ranges
    draw = {}
    for path, r in ranges.items():
        lo = r["nominal"] + scale * (r["lo"] - r["nominal"])
        hi = r["nominal"] + scale * (r["hi"] - r["nominal"])
        x = float(rng.uniform(lo, hi))
        draw[path] = x
        leaf = _get(s, path)
        _set(s, path, {**leaf, "value": x} if isinstance(leaf, dict) else x)
    s["_draw"] = draw
    return s


def dr_models(spec: dict, n: int, seed: int = 0, scale: float = 1.0) -> list[dict]:
    """n DynEnv models from DR draws of the spec (deterministic for a seed); model meta carries the draw."""
    rng = np.random.default_rng(seed)
    ranges = dr_ranges(spec)
    out = []
    for k in range(n):
        s = sample_spec(spec, rng, ranges, scale)
        draw = s.pop("_draw")
        m = build_model(s, name=f"{spec.get('name', 'spec')}_dr{seed}_{k}")
        m["meta"]["dr_draw"] = {p: round(v, 6) for p, v in draw.items()}
        out.append(m)
    return out


# ============================================================================ prior -> sysid -> posterior
# spec leaf -> (model quantity getter) for the fusion of a spec prior with an identified model
def _q_iz(p):
    return p["chassis"]["iz"]


FUSION_QUANTITIES = {
    # quantity: (getter on model params, setter(params, value), spec leaf giving the prior range)
    "mass": (lambda p: p["chassis"]["mass"], None, "chassis.mass_kg"),
    "lf": (lambda p: p["chassis"]["lf"], ("chassis", "lf"), "chassis.front_weight_fraction"),
    "iz": (_q_iz, ("chassis", "iz"), "chassis.iz_kgm2"),
    "mu_y_front": (lambda p: p["tyre_front"]["mu_y"], ("tyre_front", "mu_y"), "tyres.front.mu_y_peak"),
    "mu_y_rear": (lambda p: p["tyre_rear"]["mu_y"], ("tyre_rear", "mu_y"), "tyres.rear.mu_y_peak"),
    "mu_x_front": (lambda p: p["tyre_front"]["mu_x"], ("tyre_front", "mu_x"), "tyres.front.mu_x_peak"),
    "mu_x_rear": (lambda p: p["tyre_rear"]["mu_x"], ("tyre_rear", "mu_x"), "tyres.rear.mu_x_peak"),
    "alpha_pk_front": (lambda p: p["tyre_front"]["alpha_pk_deg"], ("tyre_front", "alpha_pk_deg"), "tyres.front.alpha_peak_deg"),
    "alpha_pk_rear": (lambda p: p["tyre_rear"]["alpha_pk_deg"], ("tyre_rear", "alpha_pk_deg"), "tyres.rear.alpha_peak_deg"),
    "relax_front": (lambda p: p["tyre_front"].get("relax_m", 0.0), ("tyre_front", "relax_m"), "tyres.front.relax_length_m"),
    "drag": (lambda p: p["aero"]["drag_n_per_v2"], ("aero", "drag_n_per_v2"), "aero.cda_m2"),
    "brake_front": (lambda p: p["brakes"]["front_nm"], ("brakes", "front_nm"), "brakes.front_nm"),
    "brake_rear": (lambda p: p["brakes"]["rear_nm"], ("brakes", "rear_nm"), "brakes.rear_nm"),
}
# 1-sigma relative identification uncertainty of a realcar-sensor campaign (docs/15 section 3: assumptions to be
# replaced by the campaign's own repeat scatter / bootstrap)
IDENT_SIGMA_REL = {"mass": 0.005, "lf": 0.01, "iz": 0.06, "mu_y_front": 0.03, "mu_y_rear": 0.03, "mu_x_front": 0.05,
                   "mu_x_rear": 0.05, "alpha_pk_front": 0.10, "alpha_pk_rear": 0.10, "relax_front": 0.5, "drag": 0.10,
                   "brake_front": 0.08, "brake_rear": 0.10}


def prior_sigmas(spec: dict, prior_model: dict) -> dict:
    """1-sigma of each fusion quantity from the spec's uncertainty (range half width / 2, scaled into the model's
    units through the nominal ratio)."""
    rng = dr_ranges(spec)
    out = {}
    for q, (get, _, leaf) in FUSION_QUANTITIES.items():
        r = rng.get(leaf)
        if r is None:
            continue
        rel = (r["hi"] - r["lo"]) / 2.0 / max(abs(r["nominal"]), 1e-9) / 2.0
        if q == "lf":                            # lf = L (1 - wf): absolute wf range -> m
            out[q] = (r["hi"] - r["lo"]) / 4.0 * val(spec, "chassis.wheelbase_m")
        else:
            out[q] = rel * abs(get(prior_model))
    return out


def fuse(prior_model: dict, prior_sigma: dict, ident_model: dict, ident_sigma_rel: dict | None = None,
         conflict_k: float = 3.0) -> tuple[dict, dict]:
    """Bayesian-ish per-quantity fusion (independent Gaussians): posterior = precision-weighted mean of the spec
    prior and the identified value, posterior sigma = (1/sp^2 + 1/si^2)^-1/2. Returns (posterior model = the
    identified model with the fused quantities, table). Quantities the campaign does not identify (sigma None)
    keep the prior. Prior-data conflict: when |ident - prior| > conflict_k sqrt(sp^2 + si^2) the prior is wrong
    (e.g. data-sheet friction vs the real surface, docs/15 section 5): it is dropped (posterior = identified) and the
    quantity is flagged, instead of pulling the identified value towards it."""
    ident_sigma_rel = IDENT_SIGMA_REL if ident_sigma_rel is None else ident_sigma_rel
    post = copy.deepcopy(ident_model)
    rows = {}
    for q, (get, path, _) in FUSION_QUANTITIES.items():
        if q not in prior_sigma:
            continue
        xp, sp = float(get(prior_model)), float(prior_sigma[q])
        xi = float(get(ident_model))
        ri = ident_sigma_rel.get(q)
        si = None if ri is None else ri * max(abs(xi), 1e-9)
        conflict, w = False, 1.0
        if si is None or si <= 0:
            xpost, spost = xp, sp
        elif sp <= 0:
            xpost, spost = xp, 0.0
        elif conflict_k and abs(xi - xp) > conflict_k * math.hypot(sp, si):
            conflict, w = True, 0.0
            xpost, spost = xi, si
        else:
            w = (1 / sp ** 2) / (1 / sp ** 2 + 1 / si ** 2)
            xpost, spost = w * xp + (1 - w) * xi, (1 / sp ** 2 + 1 / si ** 2) ** -0.5
        if path is not None:
            post[path[0]][path[1]] = xpost
        rows[q] = {"prior": xp, "prior_sigma": sp, "ident": xi, "ident_sigma": si, "post": xpost, "post_sigma": spost,
                   "prior_weight": None if si is None else round(w, 4), "conflict": conflict}
    post.setdefault("meta", {})["fusion"] = {"method": "per-quantity Gaussian, spec prior x identified",
                                             "quantities": sorted(rows),
                                             "conflicts": sorted(q for q, r in rows.items() if r["conflict"])}
    return post, rows


def coverage(spec: dict, ident_model: dict) -> dict:
    """Is an identified model inside the spec's DR envelope? Per fusion quantity z = (ident - prior) / prior sigma
    (sigma = range half width / 2): |z| <= 2 means inside the uniform DR range. Outside -> widen that leaf's
    uncertainty before trusting policies trained on the spec DR (docs/16 section 4)."""
    prior = build_model(spec)
    sig = prior_sigmas(spec, prior)
    rows = {}
    for q, (get, _, leaf) in FUSION_QUANTITIES.items():
        if q not in sig or sig[q] <= 0:
            continue
        xp, xi = float(get(prior)), float(get(ident_model))
        z = (xi - xp) / sig[q]
        rows[q] = {"leaf": leaf, "rel_err_pct": round(100.0 * (xp - xi) / max(abs(xi), 1e-9), 1), "z": round(z, 2),
                   "inside": bool(abs(z) <= 2.0)}
    return {"rows": rows, "outside": sorted(q for q, r in rows.items() if not r["inside"])}


def dynfit_priors(spec: dict) -> dict:
    """Spec -> what dynfit / realcar take today (acdata.priors format for the initial values + realcar's geometry and
    CG-height prior) plus 1-sigma for a future prior-penalized fit (proposed `dynfit --prior-spec`, C2)."""
    s = resolve_tyres(spec)
    m = build_model(s)
    pri = {"iz": m["chassis"]["iz"]}
    for ax, key in (("front", "tyre_front"), ("rear", "tyre_rear")):
        t = m[key]
        sc = (700.0 / t["fz_ref"])
        pri[key] = {"mu_y": t["mu_y"] * sc ** (t["ls_y"] - 1.0), "mu_x": t["mu_x"] * sc ** (t["ls_x"] - 1.0),
                    "ls_y": t["ls_y"], "ls_x": t["ls_x"], "alpha_pk_deg": t["alpha_pk_deg"]}
    pri["relax_m"] = m["tyre_front"]["relax_m"]
    return {"init": pri,
            "sigma": prior_sigmas(s, m),
            "realcar_args": {"wheelbase": val(s, "chassis.wheelbase_m"),
                             "track_width": 0.5 * (val(s, "chassis.track_front_m") + val(s, "chassis.track_rear_m")),
                             "cg_height_m": val(s, "chassis.cg_height_m"),
                             "roll_front": val(s, "suspension.roll_stiffness_front_share")},
            "design": {"wheel_inertia_f": m["powertrain"]["wheel_inertia_f"],
                       "wheel_inertia_r": m["powertrain"]["wheel_inertia_r"],
                       "lsd_c0": m["powertrain"]["lsd_c0"], "lsd_c1": m["powertrain"]["lsd_c1"],
                       "brake_ratio": m["brakes"]["front_nm"] / max(m["brakes"]["rear_nm"], 1e-9)}}


# ============================================================================ proxy spec from a game car (local only)
def from_ac(car_dir: str | Path, name: str = "") -> dict:
    """PROXY spec from a game car's plain data folder (acdata.parse_ini / answer_key). For validating this pipeline
    against identified models only; the result holds game values: keep it git-ignored, never commit it.
    Items a team would know (mass, geometry, CG, tyre data sheet, motor curves, brakes, aero) are taken from the
    files; items the files do not state get the schema defaults with their uncertainty."""
    import acdata
    d = Path(car_dir)
    ini = lambda n: acdata.parse_ini(d / n) if (d / n).exists() else {}  # noqa: E731
    car, sus, ty, br, eng, ers, drv = (ini("car.ini"), ini("suspensions.ini"), ini("tyres.ini"), ini("brakes.ini"),
                                       ini("engine.ini"), ini("ers.ini"), ini("drivetrain.ini"))
    key = acdata.answer_key(d)
    f = acdata._f
    sb = sus.get("BASIC", {})
    wf = f(sb, "CG_LOCATION")
    tyres = {}
    for ax, sec in (("front", "FRONT"), ("rear", "REAR")):
        t = ty.get(sec, {})
        tyres[ax] = {"name": t.get("NAME", ""), "mu_y_peak": {"value": f(t, "DY_REF"), "source": "datasheet"},
                     "mu_x_peak": {"value": f(t, "DX_REF"), "source": "datasheet"}, "fz_ref_n": f(t, "FZ0"),
                     "load_sens_exp_y": f(t, "LS_EXPY"), "load_sens_exp_x": f(t, "LS_EXPX"),
                     "alpha_peak_deg": f(t, "FRICTION_LIMIT_ANGLE"), "relax_length_m": f(t, "RELAXATION_LENGTH"),
                     "radius_m": f(t, "RADIUS"), "wheel_inertia_kgm2": f(t, "ANGULAR_INERTIA")}
    # static CG height: tyre radius + BASEY per axle, weighted by the axle loads
    hf = (f(ty.get("FRONT", {}), "RADIUS") or 0.0) + (f(sus.get("FRONT", {}), "BASEY") or 0.0)
    hr = (f(ty.get("REAR", {}), "RADIUS") or 0.0) + (f(sus.get("REAR", {}), "BASEY") or 0.0)
    h = wf * hf + (1 - wf) * hr
    # roll stiffness split: springs + ARB as wheel rates (0.5 t^2 k), tyre vertical rate in series
    def roll_k(sec, t_track, arb):
        k = f(sus.get(sec, {}), "SPRING_RATE") or 0.0
        kt = f(ty.get(sec, {}), "RATE") or 1e9
        kw = 1.0 / (1.0 / max(k + (arb or 0.0), 1.0) + 1.0 / kt)
        return 0.5 * t_track ** 2 * kw
    tf_, tr_ = f(sus.get("FRONT", {}), "TRACK"), f(sus.get("REAR", {}), "TRACK")
    kf = roll_k("FRONT", tf_, f(sus.get("ARB", {}), "FRONT"))
    kr = roll_k("REAR", tr_, f(sus.get("ARB", {}), "REAR"))
    b = car.get("BASIC", {})
    steer_lock, ratio = f(car.get("CONTROLS", {}), "STEER_LOCK"), f(car.get("CONTROLS", {}), "STEER_RATIO")
    pt = {}
    gear = (f(drv.get("GEARS", {}), "GEAR_1") or 1.0) * (f(drv.get("GEARS", {}), "FINAL") or 1.0)
    for ax, sec in (("rear", "KINETIC"), ("front", "FRONT_MOTORS")):
        lut = ers.get(sec, {}).get("TORQUE_CURVE")
        if not lut:
            continue
        arr = acdata.parse_lut(d / lut)
        if not len(arr):
            continue
        blk = {"motors": 1, "motor_on": "axle", "gear_ratio": gear if ax == "rear" else 1.0,
               "torque_curve_rpm": arr[:, 0].tolist(), "torque_curve_nm": arr[:, 1].tolist(), "efficiency": 1.0}
        coast = ers.get(sec, {}).get("COAST_CURVE")
        if coast:
            ca = acdata.parse_lut(d / coast)
            if len(ca):
                blk["coast_regen_nm"] = float(np.median(ca[:, 1]))
        if ax == "rear":
            blk["rotor_inertia_kgm2"] = f(eng.get("ENGINE_DATA", {}), "INERTIA") or 0.0
        pt[ax] = blk
    lim = f(eng.get("ENGINE_DATA", {}), "LIMITER")
    for ax in pt:                     # the limiter ends the curve (game: rpm of the rear axle)
        if lim and pt[ax]["torque_curve_rpm"][-1] > lim:
            r_, t_ = pt[ax]["torque_curve_rpm"], pt[ax]["torque_curve_nm"]
            keep = [i for i, r in enumerate(r_) if r < lim]
            pt[ax]["torque_curve_rpm"] = [r_[i] for i in keep] + [float(lim)]
            pt[ax]["torque_curve_nm"] = [t_[i] for i in keep] + [float(np.interp(lim, r_, t_))]
    pt["rear_coupling"] = "lsd"
    spec = {"format": FORMAT, "name": name or f"proxy_{d.parent.name}",
            "notes": "PROXY spec from a game car's plain data files (vehicle_spec.from_ac). Game values: local only, "
                     "never commit.", "source": "from_ac",
            "chassis": {"mass_kg": f(b, "TOTALMASS"), "front_weight_fraction": wf, "cg_height_m": round(h, 4),
                        "iz_kgm2": {"value": key.get("iz_box_kgm2"), "unc": {"rel": 0.2}, "source": "estimate (box)"},
                        "wheelbase_m": f(sb, "WHEELBASE"), "track_front_m": tf_, "track_rear_m": tr_},
            "suspension": {"roll_stiffness_front_share": round(kf / (kf + kr), 4)},
            "tyres": tyres,
            "aero": {"cla_m2": key.get("cl_a_total") or 0.0, "cda_m2": key.get("cd_a_total") or 1.0,
                     "balance_front": key.get("downforce_front_share") if key.get("downforce_front_share") is not None
                     else 0.45, "air_density_kg_m3": 1.22},
            "powertrain": pt,
            "brakes": {"front_nm": key.get("brake_front_nm_per_wheel"), "rear_nm": key.get("brake_rear_nm_per_wheel")},
            "steering": {"max_wheel_angle_deg": abs(steer_lock / ratio) if steer_lock and ratio else 22.0,
                         "ratio": abs(ratio) if ratio else None},
            "simulator": {}}
    spec["steering"] = {k: v for k, v in spec["steering"].items() if v is not None}
    validate(spec)
    return spec


def _git_ignored(path: Path) -> bool:
    try:
        r = subprocess.run(["git", "check-ignore", "-q", str(path)], cwd=str(HERE.parents[1]), capture_output=True)
        return r.returncode == 0
    except OSError:
        return False


def _inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(HERE.parents[1].resolve())
        return True
    except ValueError:
        return False


# ============================================================================ CLI
def build_all(spec: dict, out_dir: Path, name: str = "", fit_st: bool = False) -> dict:
    validate(spec)
    name = name or spec.get("name", "spec")
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(spec, name=f"{name}_spec")
    files = {"model": out_dir / f"{name}_dyn.json"}
    from dynenv import save_params
    save_params(model, files["model"])
    prof = actuator_profile(spec, name=f"{name}_profile")
    if prof:
        files["profile"] = out_dir / f"{name}_profile.json"
        files["profile"].write_text(json.dumps(prof, indent=1), encoding="utf-8")
    mpc = mpc_config(spec, model, prof, str(files["model"]), str(files.get("profile", "")), fit_st=fit_st)
    files["mpc"] = out_dir / f"{name}_mpc.json"
    files["mpc"].write_text(json.dumps(mpc, indent=1), encoding="utf-8")
    files["sensors"] = out_dir / f"{name}_sensors.json"
    files["sensors"].write_text(json.dumps(sensor_fragment(spec), indent=1), encoding="utf-8")
    rep = {"spec": spec.get("name"), "defaults_used": [p for p in numeric_leaves(spec) if not has(resolve_tyres(spec), p)],
           "dr_ranges": dr_ranges(spec), "dynfit_priors": dynfit_priors(spec)}
    files["report"] = out_dir / f"{name}_build.json"
    files["report"].write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8")
    return {k: str(v) for k, v in files.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("validate")
    a.add_argument("spec")
    a = sub.add_parser("build")
    a.add_argument("spec")
    a.add_argument("-o", "--out", required=True)
    a.add_argument("--name", default="")
    a.add_argument("--fit-st", action="store_true", help="also distil the MPC single-track model (slow)")
    a = sub.add_parser("sample")
    a.add_argument("spec")
    a.add_argument("-n", type=int, default=8)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--scale", type=float, default=1.0, help="shrink (< 1) the DR ranges about the nominal")
    a.add_argument("-o", "--out", required=True)
    sub.add_parser("fields")
    a = sub.add_parser("from-ac")
    a.add_argument("--car-dir", required=True)
    a.add_argument("--name", default="")
    a.add_argument("-o", "--out", required=True, help="git-ignored path (e.g. bridge/recordings/vehicle_spec/...)")
    args = ap.parse_args(argv)
    if args.cmd == "fields":
        print("| key | unit | required | default | default unc | doc |\n|---|---|---|---|---|---|")
        for f in FIELDS_RAW:
            print(f"| `{f.path}` | {f.unit} | {'yes' if f.required else ''} | "
                  f"{'' if f.default is None else round(f.default, 4)} | {f.unc[0]} {f.unc[1]} | {f.doc} |")
        return 0
    if args.cmd == "from-ac":
        out = Path(args.out)
        if _inside_repo(out) and not _git_ignored(out):
            print(f"refusing to write game-derived values to {out}: not git-ignored", file=sys.stderr)
            return 2
        spec = from_ac(args.car_dir, args.name)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(spec, indent=1), encoding="utf-8")
        print(f"-> {out} (game values: keep local)")
        return 0
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    _, warns = validate(spec)
    for w in warns:
        print("warning:", w)
    if args.cmd == "validate":
        print(f"ok: {args.spec}; {len(dr_ranges(spec))} DR leaves")
        return 0
    if args.cmd == "build":
        files = build_all(spec, Path(args.out), args.name, fit_st=args.fit_st)
        for k, v in files.items():
            print(f"{k}: {v}")
        return 0
    if args.cmd == "sample":
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        from dynenv import save_params
        for m in dr_models(spec, args.n, args.seed, args.scale):
            save_params(m, out / f"{m['meta']['model']}.json")
        print(f"{args.n} models -> {out}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
