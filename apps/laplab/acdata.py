"""Reader for a car's plain-text physics folder (content/cars/<car>/data/*.ini, *.lut): an answer key for system
identification, and optional priors for dynfit.

  pixi run python apps/laplab/acdata.py --car-dir <AC>/content/cars/<car>/data --model <fitted model.json>
      [-o bridge/recordings/models/answerkey_<model>.json]

Only the unpacked data/ folder is read (plain INI / LUT text); packed data archives are not read or decoded. The
key quantities are derived with the usual meaning of the INI fields (mass, front weight fraction, box-formula yaw
inertia, tyre reference friction / load exponent / limit angle / relaxation length, brake torque split, motor
torque curve peaks, wing lookup tables present or not). compare() returns identified-vs-file relative errors.

Data policy: the values come from game files. Keep the output JSON under bridge/recordings/ (git-ignored), report
only relative errors; never copy the values into code, tests, docs or commit messages. The tests use a synthetic
folder written by the test itself.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


# ============================================================================ parsing
def parse_ini(path: str | Path) -> dict[str, dict[str, str]]:
    """INI with ';' comments, [SECTION] headers and KEY=VALUE lines (values kept as text)."""
    out: dict[str, dict[str, str]] = {}
    sec = ""
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and "]" in line:
            sec = line[1:line.index("]")].strip()
            out.setdefault(sec, {})
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            out.setdefault(sec, {})[k.strip()] = v.strip()
    return out


def parse_lut(path: str | Path) -> np.ndarray:
    """'x|y' lines -> (n, 2) array (empty if the file is missing)."""
    path = Path(path)
    if not path.exists():
        return np.zeros((0, 2))
    rows = []
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.split(";", 1)[0].strip()
        if "|" in line:
            a, b = line.split("|", 1)
            try:
                rows.append((float(a), float(b)))
            except ValueError:
                pass
    return np.array(rows, float).reshape(-1, 2)


def _f(sec: dict, key: str, default=None):
    v = sec.get(key)
    if v is None or v == "":
        return default
    try:
        return float(v.split(",")[0])
    except ValueError:
        return default


def _vec(sec: dict, key: str):
    v = sec.get(key)
    if not v:
        return None
    try:
        return [float(x) for x in v.split(",")]
    except ValueError:
        return None


# ============================================================================ answer key
def answer_key(car_dir: str | Path) -> dict:
    """Quantities a vehicle-dynamics fit identifies, derived from the plain data folder (None where missing)."""
    d = Path(car_dir)
    ini = lambda name: parse_ini(d / name) if (d / name).exists() else {}  # noqa: E731
    car, sus, ty, br, ae, ers = ini("car.ini"), ini("suspensions.ini"), ini("tyres.ini"), ini("brakes.ini"), \
        ini("aero.ini"), ini("ers.ini")
    key: dict = {"source": "plain data folder", "missing": []}
    b = car.get("BASIC", {})
    m = _f(b, "TOTALMASS")
    key["mass_kg"] = m
    inertia = _vec(b, "INERTIA")          # box dimensions (width, height, length) the game derives inertia from
    if m and inertia and len(inertia) == 3:
        w, _, ln = inertia
        key["iz_box_kgm2"] = m * (w * w + ln * ln) / 12.0
    sb = sus.get("BASIC", {})
    key["wheelbase_m"] = _f(sb, "WHEELBASE")
    key["front_weight_fraction"] = _f(sb, "CG_LOCATION")
    key["track_f_m"] = _f(sus.get("FRONT", {}), "TRACK")
    key["track_r_m"] = _f(sus.get("REAR", {}), "TRACK")
    for axle, sec in (("front", "FRONT"), ("rear", "REAR")):
        t = ty.get(sec, {})
        if not t:
            key["missing"].append(f"tyres.ini [{sec}]")
            continue
        key[f"tyre_{axle}"] = {
            "fz0_n": _f(t, "FZ0"), "mu_y_ref": _f(t, "DY_REF"), "mu_x_ref": _f(t, "DX_REF"),
            "ls_y": _f(t, "LS_EXPY"), "ls_x": _f(t, "LS_EXPX"), "alpha_limit_deg": _f(t, "FRICTION_LIMIT_ANGLE"),
            "relax_m": _f(t, "RELAXATION_LENGTH"), "radius_m": _f(t, "RADIUS"),
            "angular_inertia": _f(t, "ANGULAR_INERTIA"), "speed_sensitivity": _f(t, "SPEED_SENSITIVITY"),
            "pressure_static": _f(t, "PRESSURE_STATIC"), "pressure_ideal": _f(t, "PRESSURE_IDEAL"),
            "has_thermal_curve": bool(ty.get(f"THERMAL_{sec}", {}).get("PERFORMANCE_CURVE"))}
    bd = br.get("DATA", {})
    tmax, fs = _f(bd, "MAX_TORQUE"), _f(bd, "FRONT_SHARE")
    if tmax is not None and fs is not None:
        key["brake_front_nm_per_wheel"] = tmax * fs
        key["brake_rear_nm_per_wheel"] = tmax * (1.0 - fs)
        key["brake_front_share"] = fs
    # electric motors (ERS): peak of the torque curves (motor side)
    for name, sec in (("rear", "KINETIC"), ("front", "FRONT_MOTORS")):
        lut = ers.get(sec, {}).get("TORQUE_CURVE")
        if lut:
            arr = parse_lut(d / lut)
            if len(arr):
                key[f"motor_{name}_peak_nm"] = float(arr[:, 1].max())
            else:
                key["missing"].append(lut)
    # aero: drag area of the wings with a drag table (CD at 0 deg x chord x span), and which tables exist
    wings = []
    for sec, w in sorted(ae.items()):
        if not sec.startswith("WING_"):
            continue
        area = (_f(w, "CHORD", 0.0) or 0.0) * (_f(w, "SPAN", 0.0) or 0.0)
        cl, cd = parse_lut(d / w.get("LUT_AOA_CL", "")) if w.get("LUT_AOA_CL") else np.zeros((0, 2)), \
            parse_lut(d / w.get("LUT_AOA_CD", "")) if w.get("LUT_AOA_CD") else np.zeros((0, 2))
        ang = _f(w, "ANGLE", 0.0) or 0.0
        row = {"name": w.get("NAME", sec), "area_m2": area, "z_m": (_vec(w, "POSITION") or [0, 0, 0])[2],
               "cl_table": bool(len(cl)), "cd_table": bool(len(cd))}
        if len(cl):
            row["cl_a"] = float(np.interp(ang, cl[:, 0], cl[:, 1])) * area * (_f(w, "CL_GAIN", 1.0) or 1.0)
        if len(cd):
            row["cd_a"] = float(np.interp(ang, cd[:, 0], cd[:, 1])) * area * (_f(w, "CD_GAIN", 1.0) or 1.0)
        if not len(cl) and w.get("LUT_AOA_CL"):
            key["missing"].append(w["LUT_AOA_CL"])
        if not len(cd) and w.get("LUT_AOA_CD"):
            key["missing"].append(w["LUT_AOA_CD"])
        wings.append(row)
    key["wings"] = wings
    complete = wings and all(w["cl_table"] and w["cd_table"] for w in wings)
    key["aero_complete"] = bool(complete)
    if complete:
        rho = 1.22
        key["cl_a_total"] = sum(w.get("cl_a", 0.0) for w in wings)
        key["cd_a_total"] = sum(w.get("cd_a", 0.0) for w in wings)
        key["downforce_n_per_v2"] = 0.5 * rho * key["cl_a_total"]
        key["drag_n_per_v2"] = 0.5 * rho * key["cd_a_total"]
        L, fwf = key.get("wheelbase_m"), key.get("front_weight_fraction")
        if L and fwf is not None and key["cl_a_total"]:
            lr = L * fwf                 # CG to rear axle (z positions are from the CG, + forward)
            key["downforce_front_share"] = sum(w.get("cl_a", 0.0) * (lr + w["z_m"]) / L for w in wings) / key["cl_a_total"]
    return key


# ============================================================================ priors and comparison
def priors(key: dict, fz_ref: float = 700.0) -> dict:
    """Initial values for dynfit (the fit stays data-driven): tyre friction converted to the fit's reference
    load with the file's load exponent, load exponents, peak slip angle, relaxation length, yaw inertia."""
    out: dict = {}
    for axle in ("front", "rear"):
        t = key.get(f"tyre_{axle}")
        if not t or not t.get("fz0_n"):
            continue
        sc = lambda mu, ls: None if mu is None or ls is None else mu * (fz_ref / t["fz0_n"]) ** (ls - 1.0)  # noqa: E731
        out[f"tyre_{axle}"] = {k: v for k, v in {"mu_y": sc(t["mu_y_ref"], t["ls_y"]), "mu_x": sc(t["mu_x_ref"], t["ls_x"]),
                                                 "ls_y": t["ls_y"], "ls_x": t["ls_x"],
                                                 "alpha_pk_deg": t["alpha_limit_deg"]}.items() if v is not None}
        if t.get("relax_m"):
            out.setdefault("relax_m", t["relax_m"])
    if key.get("iz_box_kgm2"):
        out["iz"] = key["iz_box_kgm2"]
    return out


def _rel(ident, ref):
    if ident is None or ref is None or not np.isfinite(ident) or ref == 0:
        return None
    return round(100.0 * (float(ident) - float(ref)) / abs(float(ref)), 2)


def identified(params: dict) -> dict:
    """The same quantities from a fitted DynEnv model (format /1 or /2)."""
    c, ld = params["chassis"], params["loads"]
    fz0 = np.asarray(ld["fz0"], float)
    out = {"mass_kg": c["mass"], "front_weight_fraction": float(fz0[:2].sum() / fz0.sum()),
           "front_weight_fraction_from_lf": 1.0 - c["lf"] / c["wheelbase"], "iz_kgm2": c["iz"]}
    for axle in ("front", "rear"):
        t = params[f"tyre_{axle}"]
        fz_ref = t["fz_ref"]
        out[f"tyre_{axle}"] = {"mu_y_at": lambda fz, t=t: t["mu_y"] * (fz / t["fz_ref"]) ** (t["ls_y"] - 1.0),
                               "mu_x_at": lambda fz, t=t: t["mu_x"] * (fz / t["fz_ref"]) ** (t["ls_x"] - 1.0),
                               "ls_y": t["ls_y"], "ls_x": t["ls_x"], "alpha_pk_deg": t["alpha_pk_deg"],
                               "relax_m": t.get("relax_m"), "mu_y_v2": t.get("mu_y_v2", 0.0), "fz_ref": fz_ref}
    pt, br = params["powertrain"], params["brakes"]
    out["wheel_radius_m"] = pt["wheel_radius"]
    out["wheel_inertia_f"], out["wheel_inertia_r"] = pt["wheel_inertia_f"], pt["wheel_inertia_r"]
    out["front_wheel_nm_max"] = float(np.max(pt["front_wheel_nm"]))
    out["rear_axle_nm_max"] = float(np.max(pt["rear_axle_nm"]))
    out["brake_front_nm"], out["brake_rear_nm"] = br["front_nm"], br["rear_nm"]
    out["downforce_n_per_v2"] = float(np.sum(ld["k_v2"]))
    out["downforce_front_share"] = float(np.sum(ld["k_v2"][:2]) / max(np.sum(ld["k_v2"]), 1e-9))
    out["drag_n_per_v2"] = params["aero"]["drag_n_per_v2"]
    return out


def compare(params: dict, key: dict) -> list[dict]:
    """Rows {quantity, rel_err_pct, note}: identified vs file (values kept out of the rows on purpose)."""
    ide = identified(params)
    rows = []

    def add(q, i, r, note=""):
        rows.append({"quantity": q, "rel_err_pct": _rel(i, r), "note": note})

    add("mass", ide["mass_kg"], key.get("mass_kg"))
    add("front weight fraction (static wheel loads)", ide["front_weight_fraction"], key.get("front_weight_fraction"))
    add("front weight fraction (rollout-fitted lf)", ide["front_weight_fraction_from_lf"], key.get("front_weight_fraction"))
    add("yaw inertia Iz", ide["iz_kgm2"], key.get("iz_box_kgm2"), "file: box formula from car.ini INERTIA")
    for axle in ("front", "rear"):
        t, ti = key.get(f"tyre_{axle}"), ide[f"tyre_{axle}"]
        if not t:
            continue
        add(f"{axle} tyre peak mu_y at the file's reference load", ti["mu_y_at"](t["fz0_n"]), t["mu_y_ref"],
            "game grip also depends on tyre temperature, pressure and camber (not modelled)")
        add(f"{axle} tyre peak mu_x at the file's reference load", ti["mu_x_at"](t["fz0_n"]), t["mu_x_ref"])
        add(f"{axle} tyre load sensitivity exponent (lateral)", ti["ls_y"], t["ls_y"])
        add(f"{axle} tyre load sensitivity exponent (longitudinal)", ti["ls_x"], t["ls_x"])
        add(f"{axle} tyre peak slip angle", ti["alpha_pk_deg"], t["alpha_limit_deg"])
        add(f"{axle} tyre relaxation length", ti.get("relax_m"), t["relax_m"],
            "format /2 only; rollout-fitted, absorbs other lags")
    add("loaded wheel radius", ide["wheel_radius_m"], (key.get("tyre_front") or {}).get("radius_m"),
        "file: unloaded radius")
    add("front wheel inertia", ide["wheel_inertia_f"], (key.get("tyre_front") or {}).get("angular_inertia"),
        "identified value includes the motor / drivetrain inertia")
    add("rear wheel inertia", ide["wheel_inertia_r"], (key.get("tyre_rear") or {}).get("angular_inertia"),
        "identified value includes the motor / drivetrain inertia")
    add("brake torque front wheel", ide["brake_front_nm"], key.get("brake_front_nm_per_wheel"))
    add("brake torque rear wheel", ide["brake_rear_nm"], key.get("brake_rear_nm_per_wheel"))
    add("max drive torque front axle (both wheels) vs front motor curve peak", 2.0 * ide["front_wheel_nm_max"],
        key.get("motor_front_peak_nm"), "gear ratio 1 assumed; the curve is taken as the front axle total")
    add("max drive torque rear axle vs rear motor curve peak", ide["rear_axle_nm_max"], key.get("motor_rear_peak_nm"),
        "gear ratio 1 assumed")
    if key.get("aero_complete"):
        add("downforce coefficient (N per (m/s)^2)", ide["downforce_n_per_v2"], key.get("downforce_n_per_v2"))
        add("downforce front share", ide["downforce_front_share"], key.get("downforce_front_share"),
            "file: wing lift at the wing positions, static attitude")
        add("drag coefficient (N per (m/s)^2)", ide["drag_n_per_v2"], key.get("drag_n_per_v2"))
    else:
        rows.append({"quantity": "aero downforce / drag", "rel_err_pct": None,
                     "note": "not gradable: wing lift/drag tables missing from the plain folder"})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--car-dir", required=True)
    ap.add_argument("--model", action="append", default=[], help="fitted model JSON (repeatable)")
    ap.add_argument("-o", "--output", default="", help="JSON with the key and the comparisons (keep it git-ignored)")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dynenv import load_params
    key = answer_key(args.car_dir)
    res = {"key": key, "priors": priors(key), "models": {}}
    for mp in args.model:
        rows = compare(load_params(mp), key)
        res["models"][Path(mp).stem] = rows
    names = list(res["models"])
    if names:
        print("| quantity | " + " | ".join(names) + " |")
        print("|---|" + "---:|" * len(names))
        for i, r in enumerate(res["models"][names[0]]):
            vals = [next((x["rel_err_pct"] for x in res["models"][n] if x["quantity"] == r["quantity"]), None)
                    for n in names]
            print(f"| {r['quantity']} | " + " | ".join("-" if v is None else f"{v:+.1f} %" for v in vals) + " |")
    if key["missing"]:
        print("missing in the plain folder:", ", ".join(sorted(set(key["missing"]))))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        print(f"-> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
