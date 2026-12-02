"""Read-only plant parameter extractor for locally installed Assetto Corsa FS cars (unpacked data/ folders) and FSK tracks.

Outputs are derived parameters for research; the cars' own files are never copied into the repo.
See research/README.md for the data policy.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from ac_paths import require_ac_root  # noqa: E402

AC_CARS_DIR: Path = Path()  # set in main() from --ac-root / AC_ROOT / Steam libraries
TRACKS_DIR = REPO_ROOT / "tracks"
RESEARCH_VEHICLES_DIR = REPO_ROOT / "research" / "vehicles"
PLANT_JSON_OUT = RESEARCH_VEHICLES_DIR / "plant_summary.json"
DOCS_OVERVIEW_OUT = REPO_ROOT / "docs" / "05_vehicles_and_tracks.md"
DOCS_PLANT_OUT = REPO_ROOT / "docs" / "06_vehicle_plant_parameters.md"

TARGET_CARS = [
    "m17c",
    "ucm_2016",
    "madformulateam_mft01",
    "madformulateam_mft01_evo",
    "madformulateam_mft01_fsgp",
    "madformulateam_mft02",
    "madformulateam_mft02_evo",
    "madformulateam_mft02_hy",
    "madformulateam_mftc3",
    "madformulateam_mftc3_evo",
]


def parse_ini_loose(text: str) -> dict[str, dict[str, str]]:
    """Fault-tolerant AC INI parser preserving last value per key within each uppercase section."""
    sections: dict[str, dict[str, str]] = {}
    cur = ""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        for marker in (";", "//"):
            if marker in line:
                line = line.split(marker, 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and "]" in line:
            cur = line[1 : line.index("]")].strip().upper()
            sections.setdefault(cur, {})
        elif "=" in line and cur:
            k, v = line.split("=", 1)
            sections[cur][k.strip().upper()] = v.strip()
    return sections


def _get_str(ini: dict[str, dict[str, str]], sec: str, key: str, default: str = "") -> str:
    return ini.get(sec.upper(), {}).get(key.upper(), default)


def _get_float(ini: dict[str, dict[str, str]], sec: str, key: str) -> float | None:
    s = _get_str(ini, sec, key, "")
    if not s:
        return None
    try:
        return float(s.split(",")[0].strip())
    except ValueError:
        return None


def _get_int(ini: dict[str, dict[str, str]], sec: str, key: str) -> int | None:
    v = _get_float(ini, sec, key)
    return int(round(v)) if v is not None else None


def _get_vec3(ini: dict[str, dict[str, str]], sec: str, key: str) -> list[float] | None:
    s = _get_str(ini, sec, key, "")
    if not s:
        return None
    parts = [p.strip() for p in s.split(",") if p.strip()]
    if len(parts) < 3:
        return None
    try:
        return [float(parts[0]), float(parts[1]), float(parts[2])]
    except ValueError:
        return None


def parse_lut(text: str) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for raw_line in text.splitlines():
        line = raw_line.split(";", 1)[0].split("//", 1)[0].strip()
        if "|" not in line:
            continue
        a, b = line.split("|", 1)
        try:
            pts.append((float(a.strip()), float(b.strip())))
        except ValueError:
            pass
    return pts


def load_car_data(car_id: str) -> dict:
    car_dir = AC_CARS_DIR / car_id
    result: dict = {"car_id": car_id, "source": "none"}

    ui_path = car_dir / "ui" / "ui_car.json"
    if ui_path.exists():
        ui = json.loads(ui_path.read_text(encoding="utf-8-sig", errors="replace"), strict=False)
        result["name"] = ui.get("name", car_id)
        result["brand"] = ui.get("brand", "")
        result["tags"] = ui.get("tags", [])
        result["ui_specs"] = ui.get("specs", {})

    # Only plain data/ folders are read. This tool does not decode data.acd archives; unpack the car
    # yourself (e.g. Content Manager's unpack option) where the car's author allows it.
    files: dict[str, str] = {}
    data_dir = car_dir / "data"
    if data_dir.is_dir() and (data_dir / "car.ini").exists():
        result["source"] = "data/"
        for p in data_dir.iterdir():
            if p.is_file() and p.suffix.lower() in (".ini", ".lut", ".rto"):
                files[p.name.lower()] = p.read_text(encoding="utf-8", errors="replace")
    elif (car_dir / "data.acd").exists():
        result["source"] = "data.acd (not unpacked, skipped)"
        print(f"[SKIP] {car_id}: only data.acd present; unpack data/ first", file=sys.stderr)

    result["file_count"] = len(files)

    # 1. car.ini
    if "car.ini" in files:
        ini = parse_ini_loose(files["car.ini"])
        mass = _get_float(ini, "BASIC", "TOTALMASS")
        inertia_box = _get_vec3(ini, "BASIC", "INERTIA")
        steer_lock = _get_float(ini, "CONTROLS", "STEER_LOCK")
        steer_ratio = _get_float(ini, "CONTROLS", "STEER_RATIO")
        rod_ratio = _get_float(ini, "CONTROLS", "LINEAR_STEER_ROD_RATIO")

        moments = None
        if mass is not None and inertia_box is not None:
            w, h, l = inertia_box
            moments = {
                "ixx_kgm2": round(mass * (h * h + l * l) / 12.0, 2),
                "iyy_kgm2": round(mass * (w * w + l * l) / 12.0, 2),
                "izz_kgm2": round(mass * (w * w + l * l) / 12.0, 2),
            }
            # Note: AC pitch is around X (width): I_pitch = m*(H^2 + L^2)/12, roll around Z (length): I_roll = m*(W^2 + H^2)/12, yaw around Y (height): I_yaw = m*(W^2 + L^2)/12
            moments = {
                "i_roll_kgm2": round(mass * (w * w + h * h) / 12.0, 2),
                "i_pitch_kgm2": round(mass * (h * h + l * l) / 12.0, 2),
                "i_yaw_kgm2": round(mass * (w * w + l * l) / 12.0, 2),
            }

        max_wheel_steer_deg = None
        if steer_lock is not None and steer_ratio is not None and abs(steer_ratio) > 1e-6:
            max_wheel_steer_deg = round(abs(steer_lock / steer_ratio), 2)

        result["chassis"] = {
            "total_mass_kg": mass,
            "inertia_box_whl_m": inertia_box,
            "inertia_cuboid": moments,
            "graphics_offset_m": _get_vec3(ini, "BASIC", "GRAPHICS_OFFSET"),
            "driver_eyes_m": _get_vec3(ini, "GRAPHICS", "DRIVEREYES"),
            "bonnet_cam_m": _get_vec3(ini, "GRAPHICS", "BONNET_CAMERA_POS"),
            "bumper_cam_m": _get_vec3(ini, "GRAPHICS", "BUMPER_CAMERA_POS"),
            "fuel_default_l": _get_float(ini, "FUEL", "FUEL"),
            "fuel_max_l": _get_float(ini, "FUEL", "MAX_FUEL"),
            "steer_lock_deg": steer_lock,
            "steer_ratio": steer_ratio,
            "linear_steer_rod_ratio": rod_ratio,
            "max_wheel_steer_deg": max_wheel_steer_deg,
        }

    # 2. suspensions.ini
    if "suspensions.ini" in files:
        ini = parse_ini_loose(files["suspensions.ini"])
        wb = _get_float(ini, "BASIC", "WHEELBASE")
        cg_loc = _get_float(ini, "BASIC", "CG_LOCATION")
        lf = round(wb * (1.0 - cg_loc), 4) if (wb is not None and cg_loc is not None) else None
        lr = round(wb * cg_loc, 4) if (wb is not None and cg_loc is not None) else None
        result["suspension"] = {
            "wheelbase_m": wb,
            "cg_location_front_frac": cg_loc,
            "lf_m": lf,
            "lr_m": lr,
            "track_front_m": _get_float(ini, "FRONT", "TRACK"),
            "track_rear_m": _get_float(ini, "REAR", "TRACK"),
            "basey_front_m": _get_float(ini, "FRONT", "BASEY"),
            "basey_rear_m": _get_float(ini, "REAR", "BASEY"),
            "hub_mass_front_kg": _get_float(ini, "FRONT", "HUB_MASS"),
            "hub_mass_rear_kg": _get_float(ini, "REAR", "HUB_MASS"),
            "spring_rate_front_nm": _get_float(ini, "FRONT", "SPRING_RATE"),
            "spring_rate_rear_nm": _get_float(ini, "REAR", "SPRING_RATE"),
            "arb_front_nm": _get_float(ini, "ARB", "FRONT"),
            "arb_rear_nm": _get_float(ini, "ARB", "REAR"),
            "static_camber_front_deg": _get_float(ini, "FRONT", "STATIC_CAMBER"),
            "static_camber_rear_deg": _get_float(ini, "REAR", "STATIC_CAMBER"),
            "toe_out_front_m": _get_float(ini, "FRONT", "TOE_OUT"),
            "toe_out_rear_m": _get_float(ini, "REAR", "TOE_OUT"),
        }

    # 3. drivetrain.ini + engine.ini + power.lut + ers.ini
    if "drivetrain.ini" in files:
        ini = parse_ini_loose(files["drivetrain.ini"])
        gcount = _get_int(ini, "GEARS", "COUNT") or 0
        gears = []
        for g in range(1, gcount + 1):
            val = _get_float(ini, "GEARS", f"GEAR_{g}")
            if val is not None:
                gears.append(val)
        result["drivetrain"] = {
            "traction_type": _get_str(ini, "TRACTION", "TYPE"),
            "gear_count": gcount,
            "gear_reverse": _get_float(ini, "GEARS", "GEAR_R"),
            "gear_ratios": gears,
            "final_ratio": _get_float(ini, "GEARS", "FINAL"),
            "diff_power": _get_float(ini, "DIFFERENTIAL", "POWER"),
            "diff_coast": _get_float(ini, "DIFFERENTIAL", "COAST"),
            "diff_preload_nm": _get_float(ini, "DIFFERENTIAL", "PRELOAD"),
            "shift_up_ms": _get_float(ini, "GEARBOX", "CHANGE_UP_TIME"),
            "shift_down_ms": _get_float(ini, "GEARBOX", "CHANGE_DN_TIME"),
            "auto_shift_up_rpm": _get_float(ini, "AUTO_SHIFTER", "UP"),
            "auto_shift_down_rpm": _get_float(ini, "AUTO_SHIFTER", "DOWN"),
            "has_ers": "ers.ini" in files,
        }

    if "engine.ini" in files:
        ini = parse_ini_loose(files["engine.ini"])
        peak_tq = None
        peak_tq_rpm = None
        peak_kw = None
        peak_kw_rpm = None
        if "power.lut" in files:
            pts = parse_lut(files["power.lut"])
            if pts:
                best_tq = max(pts, key=lambda x: x[1])
                peak_tq_rpm, peak_tq = round(best_tq[0], 1), round(best_tq[1], 2)
                best_pw = max(pts, key=lambda x: x[0] * x[1])
                peak_kw_rpm = round(best_pw[0], 1)
                peak_kw = round((best_pw[1] * best_pw[0] * 2.0 * math.pi / 60.0) / 1000.0, 2)
        result["engine"] = {
            "rpm_min": _get_float(ini, "ENGINE_DATA", "MINIMUM"),
            "rpm_limiter": _get_float(ini, "ENGINE_DATA", "LIMITER"),
            "engine_inertia": _get_float(ini, "ENGINE_DATA", "INERTIA"),
            "coast_ref_rpm": _get_float(ini, "COAST_REF", "RPM"),
            "coast_ref_torque_nm": _get_float(ini, "COAST_REF", "TORQUE"),
            "lut_peak_torque_nm": peak_tq,
            "lut_peak_torque_rpm": peak_tq_rpm,
            "lut_peak_power_kw": peak_kw,
            "lut_peak_power_rpm": peak_kw_rpm,
        }

    # 4. brakes.ini
    if "brakes.ini" in files:
        ini = parse_ini_loose(files["brakes.ini"])
        result["brakes"] = {
            "max_torque_nm": _get_float(ini, "DATA", "MAX_TORQUE"),
            "front_share": _get_float(ini, "DATA", "FRONT_SHARE"),
            "handbrake_torque_nm": _get_float(ini, "DATA", "HANDBRAKE_TORQUE"),
            "cockpit_adjustable": _get_int(ini, "DATA", "COCKPIT_ADJUSTABLE"),
        }

    # 5. tyres.ini
    if "tyres.ini" in files:
        ini = parse_ini_loose(files["tyres.ini"])
        def _tyre_sec(sec: str) -> dict:
            return {
                "name": _get_str(ini, sec, "NAME"),
                "width_m": _get_float(ini, sec, "WIDTH"),
                "radius_m": _get_float(ini, sec, "RADIUS"),
                "rim_radius_m": _get_float(ini, sec, "RIM_RADIUS"),
                "angular_inertia": _get_float(ini, sec, "ANGULAR_INERTIA"),
                "rate_nm": _get_float(ini, sec, "RATE"),
                "dy0": _get_float(ini, sec, "DY0"),
                "dx0": _get_float(ini, sec, "DX0"),
                "fz0_n": _get_float(ini, sec, "FZ0"),
                "ls_expy": _get_float(ini, sec, "LS_EXPY"),
                "ls_expx": _get_float(ini, sec, "LS_EXPX"),
                "relaxation_length_m": _get_float(ini, sec, "RELAXATION_LENGTH"),
                "friction_limit_angle_deg": _get_float(ini, sec, "FRICTION_LIMIT_ANGLE"),
                "pressure_static_psi": _get_float(ini, sec, "PRESSURE_STATIC"),
                "pressure_ideal_psi": _get_float(ini, sec, "PRESSURE_IDEAL"),
            }

        f_tyre = _tyre_sec("FRONT")
        r_tyre = _tyre_sec("REAR")
        result["tyres"] = {"front": f_tyre, "rear": r_tyre}

        # Derive static CG height from tyre radius + BASEY
        susp = result.get("suspension", {})
        if (
            f_tyre.get("radius_m") is not None
            and r_tyre.get("radius_m") is not None
            and susp.get("basey_front_m") is not None
            and susp.get("basey_rear_m") is not None
            and susp.get("cg_location_front_frac") is not None
        ):
            hf = f_tyre["radius_m"] + susp["basey_front_m"]
            hr = r_tyre["radius_m"] + susp["basey_rear_m"]
            wf = susp["cg_location_front_frac"]
            susp["cg_height_static_m"] = round(wf * hf + (1.0 - wf) * hr, 4)

    # 6. aero.ini
    if "aero.ini" in files:
        ini = parse_ini_loose(files["aero.ini"])
        wings = []
        for idx in range(16):
            sec = f"WING_{idx}"
            if sec not in ini:
                continue
            chord = _get_float(ini, sec, "CHORD") or 0.0
            span = _get_float(ini, sec, "SPAN") or 0.0
            wings.append(
                {
                    "name": _get_str(ini, sec, "NAME", sec),
                    "area_m2": round(chord * span, 3),
                    "angle_deg": _get_float(ini, sec, "ANGLE"),
                    "cl_gain": _get_float(ini, sec, "CL_GAIN"),
                    "cd_gain": _get_float(ini, sec, "CD_GAIN"),
                    "position_cg_m": _get_vec3(ini, sec, "POSITION"),
                }
            )
        result["aero"] = {"wing_count": len(wings), "wings": wings}

    return result


def inspect_tracks() -> list[dict]:
    out = []
    for p in sorted(TRACKS_DIR.glob("FSK-2026-*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        cones = obj.get("cones", [])
        sides: dict[str, int] = {}
        for c in cones:
            s = c.get("side", "unknown")
            sides[s] = sides.get(s, 0) + 1
        cl = obj.get("centerline", {})
        out.append(
            {
                "file": p.name,
                "name": obj.get("name", p.stem),
                "cones_total": len(cones),
                "sides": sides,
                "length_m": cl.get("length_m") if isinstance(cl, dict) else None,
                "closed": cl.get("closed") if isinstance(cl, dict) else None,
                "projection": obj.get("projection", {}),
            }
        )
    return out


def _fmt(v: float | int | None, digits: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, int):
        return str(v)
    return f"{v:.{digits}f}"


def write_overview_md(cars: list[dict], tracks: list[dict]) -> None:
    DOCS_OVERVIEW_OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Vehicles & Tracks Reference",
        "",
        "Generated automatically by `research/extract_plant_params.py` from the unpacked `data/` folders of locally installed Assetto Corsa cars and the FSK 2026 track JSON files.",
        "The cars are third-party mods; their files are not part of this repository and the values below are derived parameters for research (authors and licences: [SOURCES.md](../SOURCES.md)).",
        "For detailed MPC/control plant modeling parameters (inertia, steering, tire model, powertrain, brakes, aerodynamics), see [06_vehicle_plant_parameters.md](06_vehicle_plant_parameters.md).",
        "",
        "## Installed FSK Formula Student Vehicles (10 Cars)",
        "",
        "| Car ID | Name | Source | Drive | Gears | Mass (kg) | Wheelbase (m) | Track F/R (m) | CG F-frac | Steer Lock / Ratio | Max Wheel Steer | Tyre R (m) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in cars:
        ch = c.get("chassis", {})
        su = c.get("suspension", {})
        dt = c.get("drivetrain", {})
        ty = c.get("tyres", {})
        tf = _fmt(su.get("track_front_m"), 3)
        tr = _fmt(su.get("track_rear_m"), 3)
        rf = _fmt(ty.get("front", {}).get("radius_m"), 4)
        sl = _fmt(ch.get("steer_lock_deg"), 0)
        sr = _fmt(ch.get("steer_ratio"), 2)
        mws = _fmt(ch.get("max_wheel_steer_deg"), 1)
        drive = dt.get("traction_type", "-")
        if dt.get("has_ers"):
            drive += "+ERS"
        lines.append(
            f"| `{c['car_id']}` | {c.get('name', '-')} | `{c['source']}` | `{drive}` | "
            f"{_fmt(dt.get('gear_count'))} | {_fmt(ch.get('total_mass_kg'), 1)} | "
            f"{_fmt(su.get('wheelbase_m'), 3)} | {tf} / {tr} | {_fmt(su.get('cg_location_front_frac'), 3)} | "
            f"{sl}° / {sr} | {mws}° | {rf} |"
        )

    lines.extend(
        [
            "",
            "## FSK 2026 Tracks (RTK Survey GT)",
            "",
            "| Track | Length (m) | Closed | Cones | Breakdown | Projection Origin (`lat0`, `lng0`) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for t in tracks:
        proj = t.get("projection", {})
        lat0, lng0 = proj.get("lat0"), proj.get("lng0")
        origin = f"`{lat0:.7f}, {lng0:.7f}`" if lat0 is not None and lng0 is not None else "-"
        breakdown = ", ".join(f"{k}:{v}" for k, v in sorted(t["sides"].items()))
        lines.append(
            f"| `{t['name']}` (`{t['file']}`) | {_fmt(t.get('length_m'), 1)} | `{t.get('closed')}` | "
            f"{t['cones_total']} | {breakdown} | {origin} |"
        )

    lines.extend(
        [
            "",
            "## Coordinate Convention (Verified against `fast_lane.ai`)",
            "",
            "- Assetto Corsa world `(X_ac, Y_ac, Z_ac)` is right-handed `(East, Up, South)`.",
            "- ROS 2 `world` frame (ENU) matches `FSK-2026-*.json` `(x, y, z)` exactly:",
            "  - `x_enu = +X_ac`, `y_enu = -Z_ac`, `z_enu = +Y_ac`",
            "  - `lat = lat0 + y_enu / mlat`, `lng = lng0 + x_enu / mlng`",
            "- Vehicle `base_link` is the nominal ground point beneath the rear-axle center (`+x` forward, `+y` left, `+z` up).",
            "",
        ]
    )
    DOCS_OVERVIEW_OUT.write_text("\n".join(lines), encoding="utf-8")


def write_plant_parameters_md(cars: list[dict]) -> None:
    DOCS_PLANT_OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Vehicle Dynamics & Plant Parameters",
        "",
        "제어기(Pure Pursuit / Stanley / Dynamic Bicycle MPC / 최적 속도 프로파일러) 설계 및 시스템 식별을 위해, Assetto Corsa에 설치된 FSK 포뮬러 스튜던트 10종의 언팩 물리 파일(`car.ini`, `suspensions.ini`, `drivetrain.ini`, `engine.ini`, `power.lut`, `brakes.ini`, `tyres.ini`, `aero.ini`)에서 추출한 원본 플랜트 파라미터입니다.",
        "",
        "> **출처와 공개 범위**: 아래 값은 이 PC에 설치한 제3자 Assetto Corsa 차량 모드의 물리 파일에서 계산·발췌한 파라미터입니다. "
        "모드 파일 자체는 저장소에 넣지 않고, 값에 대한 권리는 각 제작자에게 있습니다(제작자와 배포처: [SOURCES.md](../SOURCES.md)). "
        "AC 모델의 값이지 실차 측정값이 아니며, 연구·교육용 참고값입니다.",
        "",
        "- 머신 리더블 JSON: [`research/vehicles/plant_summary.json`](../research/vehicles/plant_summary.json)",
        "- 재추출 도구: [`research/extract_plant_params.py`](../research/extract_plant_params.py) ([`research/README.md`](../research/README.md))",
        "",
        "---",
        "",
        "## 1. 질량·무게중심·관성모멘트 (Bicycle / 4-Wheel Dynamic Model)",
        "",
        "Assetto Corsa는 `car.ini`의 `TOTALMASS`(운전자 포함, 연료 제외 질량 $m$)와 `INERTIA = W, H, L`(직육면체 근사 치수)로부터 관성모멘트를 계산합니다:",
        "",
        "$$I_{\\text{yaw}} = \\frac{1}{12} m (W^2 + L^2), \\quad I_{\\text{pitch}} = \\frac{1}{12} m (H^2 + L^2), \\quad I_{\\text{roll}} = \\frac{1}{12} m (W^2 + H^2)$$",
        "",
        "`suspensions.ini`의 `CG_LOCATION`은 **전륜 하중 배분비** $w_f$이므로, 동역학 자전거 모델의 무게중심↔전/후축 거리는 $l_f = L_{\\text{wb}}(1 - w_f)$, $l_r = L_{\\text{wb}} w_f$ 입니다.",
        "",
        "| Car ID | Mass $m$ (kg) | $L_{\\text{wb}}$ (m) | $l_f$ (m) | $l_r$ (m) | $h_{cg}$ (m) | Inertia Box $W,H,L$ (m) | $I_{\\text{yaw}}$ (kg·m²) | Track F/R (m) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in cars:
        ch = c.get("chassis", {})
        su = c.get("suspension", {})
        box = ch.get("inertia_box_whl_m")
        box_s = f"{box[0]:.2f}, {box[1]:.2f}, {box[2]:.2f}" if box else "-"
        iyaw = (ch.get("inertia_cuboid") or {}).get("i_yaw_kgm2")
        lines.append(
            f"| `{c['car_id']}` | {_fmt(ch.get('total_mass_kg'), 1)} | {_fmt(su.get('wheelbase_m'), 3)} | "
            f"{_fmt(su.get('lf_m'), 3)} | {_fmt(su.get('lr_m'), 3)} | {_fmt(su.get('cg_height_static_m'), 3)} | "
            f"{box_s} | {_fmt(iyaw, 1)} | {_fmt(su.get('track_front_m'), 3)} / {_fmt(su.get('track_rear_m'), 3)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 2. 조향 기하학 및 주의사항 (`STEER_RATIO` 부호)",
            "",
            "- AC에서 `STEER_RATIO`가 음수인 차량(`madformulateam_mftc3`의 `-4.1` 등)은 타이로드/스티어링 랙이 킹핀 축 **뒤쪽(rear-steer)**에 배치되어 물리 조인트 변위 부호가 반전된 것입니다.",
            "- CSP Lua의 `ac.overrideCarControls(0).steer`는 항상 정규화된 **스티어링 휠 회전**(`-1..+1`)이므로 제어기 쪽에서 부호를 뒤집을 필요는 없으며, 최대 바퀴 조향각 크기는 $|\\text{STEER\\_LOCK} / \\text{STEER\\_RATIO}|$로 계산합니다.",
            "- 실제 제어기 정밀 캘리브레이션 시에는 `/ac/wheels/state`의 `steering_angle_rad[0..1]`(실제 전륜 휠 조향각)을 `steer_norm` 입력과 대조해 비선형 Ackermann LUT를 확인할 수 있습니다.",
            "",
            "| Car ID | `STEER_LOCK` (°) | `STEER_RATIO` | Max Wheel Steer $\\delta_{\\max}$ (°) | `LINEAR_STEER_ROD_RATIO` | Camber F/R (°) |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in cars:
        ch = c.get("chassis", {})
        su = c.get("suspension", {})
        lines.append(
            f"| `{c['car_id']}` | {_fmt(ch.get('steer_lock_deg'), 1)} | {_fmt(ch.get('steer_ratio'), 2)} | "
            f"{_fmt(ch.get('max_wheel_steer_deg'), 2)} | {_fmt(ch.get('linear_steer_rod_ratio'), 6)} | "
            f"{_fmt(su.get('static_camber_front_deg'), 2)} / {_fmt(su.get('static_camber_rear_deg'), 2)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. 파워트레인·변속·제동 (C-Formula vs E-Formula)",
            "",
            "| Car ID | Drive | Gears | Final | Peak Torque (`power.lut`) | Peak Power | RPM Min / Limiter | Auto-Shift Up / Down | Brake Max (Nm) | Front Bias |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in cars:
        dt = c.get("drivetrain", {})
        en = c.get("engine", {})
        br = c.get("brakes", {})
        drive = dt.get("traction_type", "-") + ("+ERS" if dt.get("has_ers") else "")
        tq_s = f"{_fmt(en.get('lut_peak_torque_nm'), 1)} Nm @{_fmt(en.get('lut_peak_torque_rpm'), 0)}" if en.get("lut_peak_torque_nm") is not None else "-"
        pw_s = f"{_fmt(en.get('lut_peak_power_kw'), 1)} kW" if en.get("lut_peak_power_kw") is not None else "-"
        rpm_s = f"{_fmt(en.get('rpm_min'), 0)} / {_fmt(en.get('rpm_limiter'), 0)}"
        sh_s = f"{_fmt(dt.get('auto_shift_up_rpm'), 0)} / {_fmt(dt.get('auto_shift_down_rpm'), 0)}"
        lines.append(
            f"| `{c['car_id']}` | `{drive}` | {_fmt(dt.get('gear_count'))} | {_fmt(dt.get('final_ratio'), 3)} | "
            f"{tq_s} | {pw_s} | {rpm_s} | {sh_s} | {_fmt(br.get('max_torque_nm'), 0)} | {_fmt(br.get('front_share'), 2)} |"
        )

    lines.extend(["", "### 차종별 기어비 상세", ""])
    for c in cars:
        dt = c.get("drivetrain", {})
        ratios = ", ".join(f"{r:.3f}" for r in dt.get("gear_ratios", []))
        lines.append(
            f"- **`{c['car_id']}`**: `GEARS=[{ratios}]`, `FINAL={_fmt(dt.get('final_ratio'), 3)}`, "
            f"`DIFF(P/C/Pre)={_fmt(dt.get('diff_power'), 2)} / {_fmt(dt.get('diff_coast'), 2)} / {_fmt(dt.get('diff_preload_nm'), 0)} Nm`"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 4. 타이어 모델 (`tyres.ini` — 전/후륜)",
            "",
            "| Car ID | Compound | Width / Radius (m) | $D_{y0}$ / $D_{x0}$ (F) | $F_{z0}$ (N) | Load Exp $L_y$ | Peak Slip F/R (°) | Relax Len (m) | Spring Rate (N/m) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in cars:
        ty = c.get("tyres", {})
        f = ty.get("front", {})
        r = ty.get("rear", {})
        lines.append(
            f"| `{c['car_id']}` | {f.get('name', '-')} | {_fmt(f.get('width_m'), 4)} / {_fmt(f.get('radius_m'), 4)} | "
            f"{_fmt(f.get('dy0'), 3)} / {_fmt(f.get('dx0'), 3)} | {_fmt(f.get('fz0_n'), 0)} | {_fmt(f.get('ls_expy'), 2)} | "
            f"{_fmt(f.get('friction_limit_angle_deg'), 1)} / {_fmt(r.get('friction_limit_angle_deg'), 1)} | "
            f"{_fmt(f.get('relaxation_length_m'), 4)} | {_fmt(f.get('rate_nm'), 0)} |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. 서스펜션 및 공력 요약 (`suspensions.ini`, `aero.ini`)",
            "",
            "| Car ID | Spring Rate F/R (N/m) | ARB F/R (N/m) | Hub Mass F/R (kg) | Aero Wings | Wing Names |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for c in cars:
        su = c.get("suspension", {})
        ae = c.get("aero", {})
        wnames = ", ".join(w["name"] for w in ae.get("wings", []))
        lines.append(
            f"| `{c['car_id']}` | {_fmt(su.get('spring_rate_front_nm'), 0)} / {_fmt(su.get('spring_rate_rear_nm'), 0)} | "
            f"{_fmt(su.get('arb_front_nm'), 0)} / {_fmt(su.get('arb_rear_nm'), 0)} | "
            f"{_fmt(su.get('hub_mass_front_kg'), 1)} / {_fmt(su.get('hub_mass_rear_kg'), 1)} | "
            f"{_fmt(ae.get('wing_count'))} | {wnames or '-'} |"
        )

    lines.append("")
    DOCS_PLANT_OUT.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    import argparse

    global AC_CARS_DIR
    parser = argparse.ArgumentParser(description="Extract plant parameters from unpacked AC car data/ folders.")
    parser.add_argument("--ac-root", help="Assetto Corsa folder (default: AC_ROOT env or Steam libraries)")
    AC_CARS_DIR = require_ac_root(parser.parse_args().ac_root) / "content" / "cars"
    RESEARCH_VEHICLES_DIR.mkdir(parents=True, exist_ok=True)
    cars = [load_car_data(c) for c in TARGET_CARS]
    tracks = inspect_tracks()

    PLANT_JSON_OUT.write_text(json.dumps({"cars": cars, "tracks": tracks}, indent=2) + "\n", encoding="utf-8")
    write_overview_md(cars, tracks)
    write_plant_parameters_md(cars)

    for c in cars:
        ch = c.get("chassis", {})
        su = c.get("suspension", {})
        dt = c.get("drivetrain", {})
        print(
            f"[OK] {c['car_id']:26s} | src={c['source']:8s} | m={ch.get('total_mass_kg')}kg | "
            f"wb={su.get('wheelbase_m')}m | cg={su.get('cg_location_front_frac')} | "
            f"steer={ch.get('steer_lock_deg')}/{ch.get('steer_ratio')} | gears={dt.get('gear_count')} ({dt.get('traction_type')})"
        )
    print(f"[OK] Wrote {PLANT_JSON_OUT}")
    print(f"[OK] Wrote {DOCS_OVERVIEW_OUT}")
    print(f"[OK] Wrote {DOCS_PLANT_OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
