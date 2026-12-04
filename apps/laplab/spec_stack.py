"""One command from a vehicle spec to the stack's files and its acceptance in DynEnv (docs/15 section 9).

    pixi run spec-stack <spec.json> [-o data/spec_stack/<name>] [--dr 8] [--runs 2] [--workers 4]

1. Files (vehicle_spec.build_all): <name>_dyn.json (DynEnv model, laplab-dynenv/2), <name>_profile.json (actuator
   profile), <name>_mpc.json (what the MPC needs: the model it distils = make(model=<name>_dyn.json), footprint,
   actuator rate limits), <name>_sensors.json (sensor preset fragment = /ac/sensors/config for car_bridge),
   <name>_build.json (defaults used, DR ranges, dynfit priors), dr/<name>_dr<k>.json (the spec DR set:
   vehicle_spec.dr_models, whole specs drawn and rebuilt).
2. MPC: mpc.driver.make(model=<name>_dyn.json) (the single-track model is distilled from the nominal spec model,
   once per model, cached), with the uncertainty-aware grip estimate and its store (mpc_grip_bayes 1, k =
   mpc_grip_k 1.5, a store file per plant: the plant's first run starts from the prior, the next from the stored
   posterior, as the car on a new day / the next run), the spec's actuator rate limits (mpc_ddelta_max /
   mpc_dfx_max), the spec's actuator profile in front of the plant (act_profile) and the st estimator on the nominal
   model (the car only knows its spec).
3. Acceptance over the spec DR: Accel (accel_std) and Skidpad (skidpad_std, KSAE) in DynEnv on the nominal model
   and every DR plant, --runs runs each. Pass: 0 DNF, 0 cones. Reported: the event's scored time per run (the
   timer's cost: accel 75 m; KSAE skidpad the four laps, cone penalties included), spread (max - min, std),
   the grip estimate the store ends at.
4. Policy: the learned students (docs/11) are trained on the game car's identified models; their observation and
   action scales and the dynamics they learned are that car's. They are not reused for a new car. The report has
   the retraining recipe (the same lay3 pipeline on the spec DR models) and the expected time.
5. report.md (Korean) + acceptance.json in the output folder.

Data policy: a team spec's numbers and everything built from it are team data: the output goes under data/
(git-ignored); the default output folder is data/spec_stack/<name>.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

EVENTS = {"accel": ("accel", "accel_std", ""), "skidpad": ("skidpad", "skidpad_std", "ksae")}
GAME_LOCK = REPO / "bridge" / "recordings" / ".game.lock"


SKID_TRANSITIONS = "clothoid"     # the skidpad route of a new car: curvature continuous (skidpad.py)


def mpc_params(mpc_cfg: dict | None) -> dict:
    """The MPC candidate's params for a new car (the same as realcar_bringup's). mpc_a_lat 0: the speed target's
    lateral limit is the model's steady-state limit at the planned grip (refs.PathRef.build), not the path
    follower's default a_lat (8 m/s^2: 52 % of the model's on a skidpad, so the grip posterior never got near
    the limit it learns from; docs/10 section 13.12). mpc_tc_slip 0.3: traction control on the slip ratio (on the
    car measured, slipmeas.py; docs/10 sections 13.3, 14): at low grip the full-throttle launch spins the wheels.
    mpc_recover 1 and mpc_abs 1: the slide recovery and the front-lock limit on the brake (docs/10 sections 15,
    15.10; the recovery benchmark on the fitted and the synthetic car)."""
    p = {"mpc_grip_bayes": 1.0, "mpc_grip_store": 1.0, "mpc_grip_k": 1.5, "mpc_grip_vref_max": 1.6,
         "mpc_a_lat": 0.0, "mpc_tc_slip": 0.3, "mpc_recover": 1.0, "mpc_abs": 1.0}
    p.update((mpc_cfg or {}).get("candidate_params", {}))
    return p


# ----------------------------------------------------------------------------------------------- one plant
def run_plant(job: dict) -> list[dict]:
    """--runs episodes of one event on one plant (worker process); the grip store carries over between them."""
    os.environ["LAPLAB_GRIP_STORE"] = job["store"]
    os.environ["LAPLAB_CAR"] = job["car"]
    import bench
    import drive
    import vehicle_spec as VS
    from actuator import bypass_plant_block
    from dynenv import DynEnv, load_params
    from episode import EpisodeConfig, run_episode
    from envs import Interrupted
    spec = json.loads(Path(job["spec"]).read_text(encoding="utf-8"))
    veh = VS.vehicle_info(spec)
    nominal = load_params(job["model"])
    kind, track, scoring = EVENTS[job["event"]]
    cand = bench.Candidate(name="mpc", driver="mpc.driver:make", params=dict(job["params"]), estimator="st",
                           model=job["model"], act_profile=job.get("profile") or "",
                           transitions=SKID_TRANSITIONS if kind == "skidpad" else "tangent")
    rows = []
    for r in range(job["runs"]):
        env = DynEnv(load_params(job["plant"]), vehicle=veh)
        if cand.act_profile:
            bypass_plant_block(env)
        w0 = time.time()
        sd = None
        try:
            sd, course, path = drive.build_drivers(cand, [], kind, track, scoring, veh, nominal)
            res = run_episode(env, sd, course.make_timer(path), course.start_pose(path), EpisodeConfig(traj_hz=0.0))
        except Interrupted as e:
            res = {"status": "dnf", "reason": f"interrupted: {e.reason}", "cost": None, "cones_hit": []}
        except Exception as e:  # noqa: BLE001  (a crash is a failed run, not a lost job)
            res = {"status": "dnf", "reason": f"{type(e).__name__}: {e}", "cost": None, "cones_hit": []}
        summ = bench.driver_summary(sd) if sd is not None else None
        grip = None
        st = json.loads(Path(job["store"]).read_text(encoding="utf-8")) if Path(job["store"]).exists() else {}
        if st:
            e = max(st.values(), key=lambda v: v.get("t_wall", 0) if isinstance(v, dict) else 0)
            grip = {"mu": e.get("mu"), "sd": round(math.sqrt(float(e.get("var", 0.0))), 4)}
        rows.append({"plant": job["plant_name"], "event": job["event"], "run": r, "status": res.get("status"),
                     "reason": res.get("reason"), "time_s": round(float(res["cost"]), 3) if res.get("status") == "ok" else None,
                     "cost": res.get("cost"), "cones": len(res.get("cones_hit") or []), "grip_store": grip,
                     "wall_s": round(time.time() - w0, 1),
                     "fallback_share": (summ or {}).get("fallback_share")})
    return rows


# ----------------------------------------------------------------------------------------------- pipeline
def build(spec_path: Path, out: Path, n_dr: int, seed: int) -> dict:
    import vehicle_spec as VS
    from dynenv import save_params
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    _, warns = VS.validate(spec)
    name = spec.get("name", spec_path.stem)
    files = VS.build_all(spec, out, name)
    dr_dir = out / "dr"
    dr_dir.mkdir(parents=True, exist_ok=True)
    files["dr"] = []
    for k, m in enumerate(VS.dr_models(spec, n_dr, seed)):
        p = dr_dir / f"{name}_dr{k}.json"
        save_params(m, p)
        files["dr"].append(str(p))
    return {"name": name, "spec": spec, "warnings": warns, "files": files}


def workers_allowed(requested: int) -> int:
    cap = 4 if GAME_LOCK.exists() else 8
    return max(1, min(int(requested), cap))


def accept(b: dict, out: Path, runs: int, workers: int, events=("accel", "skidpad"), log=print) -> list[dict]:
    from lowprio import below_normal, low_priority_pool
    below_normal()
    f = b["files"]
    mpc_cfg = json.loads(Path(f["mpc"]).read_text(encoding="utf-8"))
    params = mpc_params(mpc_cfg)
    plants = [("nominal", f["model"])] + [(Path(p).stem.split("_")[-1], p) for p in f["dr"]]
    stores = out / "grip_store"
    stores.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ev in events:
        for pname, ppath in plants:
            store = stores / f"{ev}_{pname}.json"
            if store.exists():
                store.unlink()                    # a fresh "car day" per plant: the first run starts from the prior
            jobs.append({"spec": str(b["spec_path"]), "model": f["model"], "profile": f.get("profile", ""),
                         "plant": ppath, "plant_name": pname, "event": ev, "runs": runs, "params": params,
                         "store": str(store), "car": b["name"]})
    rows = []
    t0 = time.time()
    with low_priority_pool(workers) as ex:
        for k, res in enumerate(ex.map(run_plant, jobs)):
            rows += res
            log(f"  [{k + 1}/{len(jobs)}] {res[0]['event']} {res[0]['plant']}: " + ", ".join(
                f"{r['status']} {r['time_s']} s c{r['cones']}" for r in res) + f"  ({time.time() - t0:.0f} s)")
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {}
    for ev in sorted({r["event"] for r in rows}):
        rs = [r for r in rows if r["event"] == ev]
        t = np.array([r["time_s"] for r in rs if r["status"] == "ok" and r["time_s"] is not None], float)
        dnf = sum(r["status"] != "ok" for r in rs)
        cones = sum(r["cones"] for r in rs)
        out[ev] = {"runs": len(rs), "dnf": dnf, "cones": cones, "pass": dnf == 0 and cones == 0,
                   "time_mean": round(float(t.mean()), 3) if len(t) else None,
                   "time_min": round(float(t.min()), 3) if len(t) else None,
                   "time_max": round(float(t.max()), 3) if len(t) else None,
                   "time_std": round(float(t.std()), 3) if len(t) else None,
                   "time_spread": round(float(t.max() - t.min()), 3) if len(t) else None}
    out["pass"] = all(v["pass"] for v in out.values())
    return out


# ----------------------------------------------------------------------------------------------- report
POLICY_RECIPE = """\
학습된 정책(docs/11, 계약 v3 학생 `lay3_it2` 등)은 이 차에 그대로 쓰지 않습니다. 학생은 게임 차의 식별 모델(v3/v3c)
위에서 MPC 교사를 흉내 내며 배웠고, 관측의 크기(속도·횡가속·조향)와 그 차의 동역학이 가중치에 들어 있습니다.
차가 바뀌면 같은 파이프라인으로 다시 배웁니다(이번 실행에서는 학습하지 않음).

```powershell
# 0) 교사 묶음: policy/layouts.py의 TEACHERS에 이 차의 MPC를 로컬로 더함(커밋하지 않음; 게임 차의 묶음은 그 차의 params)
#    "{name}_mpc": {{k: "{teacher}" for k in ("skidpad", "accel", "circuit")}}
#    (skidpad에는 ",transitions=clothoid", circuit에는 ",fc=on"을 붙임: 기존 "mpc" 묶음과 같은 경로 설정)
# 1) BC 수집: 교사 = 위 수락 시험의 MPC 후보(이 사양 모델, 그립 저장소, 사양 액추에이터 한계), 플랜트 = 사양 DR 모델
$M = "{models}"
pixi run python apps/laplab/policy/collect.py --name {name}_bc --episodes 120 --models $M --layouts skid=40,accel=24,endu=16 `
    --teacher {name}_mpc --act-profile {profile} --act-frac 0.5 --dart auto --workers {workers}
# 2) BC -> DAgger 4회 (회당 80 에피소드, beta 0.5/0.25/0/0, exec 동기, 앙상블 3, 조향률은 사양 프로필에서)
pixi run python apps/laplab/policy/dagger.py --run {name}_dg --bc-data {name}_bc --iters 4 --episodes 80 `
    --betas 0.5,0.25,0,0 --sync exec --ensemble 3 --models $M --layouts skid=40,accel=24,endu=16 --teacher {name}_mpc `
    --act-profile {profile} --act-frac 0.5 --steer-profile {profile} --workers {workers}
# 3) 검증 집합으로 회차 고르기(FS DNF 0 먼저, 그다음 격차), 그 뒤 합격 집합 한 번 (docs/11 11.4)
```

- 예상 시간: docs/11 11.3의 같은 구성(BC 120 + DAgger 4 × 80, 작업자 2–3개, 게임과 CPU 공유)이 1시간 42분이었습니다.
  작업자 {workers}개면 대략 {hours} 시간으로 봅니다(수집이 시간의 대부분이고 작업자 수에 거의 비례).
- 교사가 이 사양에서 먼저 합격해야 합니다(위 표: DNF 0, 콘 0). 교사가 떨어지는 DR 모델이 있으면 학생도 그 모델에서 배울 수 없습니다.
- 계약은 v3 그대로입니다(관측 76칸, `steer_meas`는 실차의 조향 엔코더). 실차 배포 제한은 사양 프로필의 조향 변화율입니다.
"""


def report(b: dict, rows: list[dict], summ: dict, out: Path, runs: int, workers: int, wall_s: float) -> Path:
    import vehicle_spec as VS
    f = b["files"]
    spec = b["spec"]
    rng = VS.dr_ranges(spec)
    mpc_cfg = json.loads(Path(f["mpc"]).read_text(encoding="utf-8"))
    sens = json.loads(Path(f["sensors"]).read_text(encoding="utf-8"))
    rel = lambda p: os.path.relpath(p, out)  # noqa: E731
    L = [f"# 사양 → 스택: `{b['name']}` ({dt.datetime.now().astimezone().isoformat(timespec='minutes')})", "",
         f"사양 `{b['spec_path']}` 하나로 만든 파일과, 사양 DR 위에서 MPC 수락 시험 결과입니다. "
         f"판정: **{'합격' if summ['pass'] else '불합격'}** (DNF 0, 콘 0 기준). 걸린 시간 {wall_s / 60:.1f}분, 작업자 {workers}개.", "",
         "## 1. 만든 파일", "",
         "| 파일 | 내용 | 쓰는 곳 |", "|---|---|---|",
         f"| `{rel(f['model'])}` | DynEnv 모델(laplab-dynenv/2) | DynEnv, `mpc.driver.make(model=)`, 추정기 |",
         f"| `{rel(f['mpc'])}` | MPC 설정: 증류할 모델, 차체 치수, 액추에이터 변화율 한계 | MPC 후보 params |",
         f"| `{rel(f['profile'])}` | 액추에이터 프로필(정규화) | `act_profile=`, 정책 조향률 |" if f.get("profile") else
         "| (없음) | 사양에 actuator 블록이 없음 | |",
         f"| `{rel(f['sensors'])}` | 센서 프리셋 조각(vehicle + sensors, `steer_lock_deg` 포함) | car_bridge의 `/ac/sensors/config`, relay 프리셋, `--vehicle` |",
         f"| `{rel(f['report'])}` | 기본값을 쓴 항목, DR 범위, dynfit 사전값 | 검토 |",
         f"| `dr/` ({len(f['dr'])}개) | 사양 DR 모델(사양 전체를 뽑아 다시 빌드) | 수락 시험, 정책 학습 |", "",
         f"- DR 항목 {len(rng)}개, 사양에 값이 없어 기본값을 쓴 항목 {len(json.loads(Path(f['report']).read_text(encoding='utf-8'))['defaults_used'])}개(`_build.json`의 `defaults_used`).",
         f"- 검증 경고 {len(b['warnings'])}개" + (": " + "; ".join(b["warnings"][:5]) if b["warnings"] else "."),
         "- MPC 후보 params에 들어간 사양 값: " + (", ".join(f"`{k}` {v}" for k, v in mpc_cfg.get("candidate_params", {}).items()) or "없음") + ".",
         f"- 센서 조각: 센서 {', '.join(sorted(k for k in sens.get('sensors', {}) if not k.startswith('mount')))}; 장착 불확실성은 콘 검출기 외부 파라미터 DR로 갑니다.", "",
         "## 2. 수락 시험 (DynEnv, 사양 DR)", "",
         f"- 플랜트: 명목 모델 + DR 모델 {len(f['dr'])}개. 플랜트마다 {runs}회(그립 저장소를 이어 씀: 1회차는 사전값, 이후는 저장된 사후값).",
         "- 후보: MPC(`mpc.driver:make`, `model=` 명목 사양 모델), 추정기 st(명목 모델), 사양 액추에이터 프로필, 그립 추정 bayes + 저장소, 여유 k = 1.5.",
         "- 코스: Accel `accel_std`(75 m), Skidpad `skidpad_std`(KSAE). 합성 레이아웃(규정 치수)이라 트랙 데이터가 필요 없습니다.", "",
         "| 종목 | 회 | DNF | 콘 | 평균 (s) | 최소 / 최대 (s) | 표준편차 (s) | 판정 |", "|---|---|---|---|---|---|---|---|"]
    for ev in ("accel", "skidpad"):
        s = summ.get(ev)
        if s:
            L.append(f"| {ev} | {s['runs']} | {s['dnf']} | {s['cones']} | {s['time_mean']} | {s['time_min']} / {s['time_max']} | "
                     f"{s['time_std']} | {'합격' if s['pass'] else '불합격'} |")
    L += ["", "플랜트별:", "", "| 종목 | 플랜트 | 회차별 시간 (s) | 콘 | 그립 저장소 끝 μ̂ ± σ | 실패 사유 |", "|---|---|---|---|---|---|"]
    for ev in ("accel", "skidpad"):
        for pn in dict.fromkeys(r["plant"] for r in rows if r["event"] == ev):
            rs = [r for r in rows if r["event"] == ev and r["plant"] == pn]
            g = rs[-1].get("grip_store") or {}
            why = "; ".join(sorted({str(r["reason"]) for r in rs if r["status"] != "ok"}))
            L.append(f"| {ev} | {pn} | {', '.join(str(r['time_s']) if r['status'] == 'ok' else 'DNF' for r in rs)} | "
                     f"{sum(r['cones'] for r in rs)} | {g.get('mu', '')} ± {g.get('sd', '')} | {why} |")
    models = ",".join(os.path.relpath(p, REPO).replace("\\", "/") for p in f["dr"])
    params_json = out / "mpc_params.json"
    params_json.write_text(json.dumps({"note": "spec_stack MPC candidate", "params": mpc_params(mpc_cfg)}, indent=1),
                           encoding="utf-8")
    teacher = (f"name=mpc,driver=mpc.driver:make,est=st,model={os.path.relpath(f['model'], REPO)},"
               f"params={os.path.relpath(params_json, REPO)}").replace(chr(92), "/")
    w = 4
    L += ["", "## 3. 학습된 정책", "",
          POLICY_RECIPE.format(models=models, name=b["name"], teacher=teacher, workers=w,
                               profile=os.path.relpath(f.get("profile", "<profile>"), REPO).replace("\\", "/"),
                               hours=f"{1.7 * 2.5 / w:.1f}–{1.7 * 3 / w:.1f}"),
          "## 4. 데이터 정책", "",
          "- 팀이 채운 사양과 여기서 만든 파일은 팀 데이터입니다. `data/`(git 제외) 아래에만 둡니다. 게임 차에서 나온 값은 커밋하지 않습니다.", ""]
    p = out / "report.md"
    p.write_text("\n".join(L), encoding="utf-8")
    return p


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spec")
    ap.add_argument("-o", "--out", default="", help="output folder (default data/spec_stack/<spec name>)")
    ap.add_argument("--dr", type=int, default=8, help="DR plants (plus the nominal model)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs", type=int, default=2, help="runs per plant and event (the grip store carries over)")
    ap.add_argument("--workers", type=int, default=4, help="at most 8, 4 while the game lock is held")
    ap.add_argument("--events", default="accel,skidpad")
    a = ap.parse_args(argv)
    spec_path = Path(a.spec).resolve()
    name = json.loads(spec_path.read_text(encoding="utf-8")).get("name", spec_path.stem)
    out = Path(a.out) if a.out else REPO / "data" / "spec_stack" / name
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    b = build(spec_path, out, a.dr, a.seed)
    b["spec_path"] = spec_path
    workers = workers_allowed(a.workers)
    print(f"built {len(b['files']['dr'])} DR models -> {out}; acceptance with {workers} workers", flush=True)
    rows = accept(b, out, a.runs, workers, tuple(a.events.split(",")))
    summ = summarize(rows)
    (out / "acceptance.json").write_text(json.dumps({"summary": summ, "rows": rows, "files": b["files"]}, indent=1),
                                         encoding="utf-8")
    rep = report(b, rows, summ, out, a.runs, workers, time.time() - t0)
    print(json.dumps(summ), flush=True)
    print(f"report: {rep}", flush=True)
    return 0 if summ["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
