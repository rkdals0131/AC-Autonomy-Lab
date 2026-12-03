"""Robustness of a driver over randomized Formula Student layouts (A4, docs/10 section 11): distributions of DNF,
cones and fallbacks, not best laps.

    pixi run python apps/laplab/mpc/randeval.py gen --endurance 101-108 --skidpad 201-206 --jitter 0.10
    pixi run python apps/laplab/mpc/randeval.py run --out a4_rand_endu --layouts endu --conds "nominal,grip x0.95" \
        --cand "name=mpc,driver=mpc.driver:make,est=st,fc=on,params=..." --cand "..." --workers 2
    pixi run python apps/laplab/mpc/randeval.py report bridge/recordings/bench/a4_rand_endu/results.json

Layouts (tools/trackgen, synthetic; written to bridge/recordings/tracks_rand/, git-ignored, never tracks/):
- endurance: tools/trackgen/endurance.generate(seed), FS-rule layouts (330-480 m, slaloms, hairpins, 4 m lanes);
- skidpad: the FS skidpad (fixed by the rules);
- every cone moved by N(0, jitter) in x and y (cones are never placed exactly; the course planner works from the
  nominal geometry, the car must miss the cones where they really are). With perception conditions (bench 'perc' /
  'real', skidpad only) the course is fitted from detected cones as in bench.py.
Runs bench.run_job unchanged; only Track.load / SkidpadGeometry.load read 'rand_*' ids from that folder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
for p in (HERE.parent, REPO / "tools" / "trackgen"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

RAND_DIR = REPO / "bridge" / "recordings" / "tracks_rand"
OUT_DIR = REPO / "bridge" / "recordings" / "bench"


# ----------------------------------------------------------------------------------------------- layouts
def _jitter(ev, sigma: float, seed: int) -> None:
    rng = np.random.default_rng(10_000 + seed)
    for c in ev.cones:
        c.x += float(rng.normal(0.0, sigma))
        c.y += float(rng.normal(0.0, sigma))


def gen_layout(kind: str, seed: int, jitter: float, out_dir: Path = RAND_DIR) -> str:
    """Writes one lab JSON; returns its track id."""
    import labjson
    import layouts as L
    ev = L.endurance_event(seed) if kind == "endu" else L.skidpad_event()
    events = {"endurance" if kind == "endu" else "skidpad": ev}
    labjson.number_cones(list(events.values()))
    if jitter > 0.0:
        _jitter(ev, jitter, seed)
    j = labjson.build("endurance" if kind == "endu" else "skidpad", events, seed)
    tid = f"rand_{kind}_s{seed}_j{int(round(jitter * 100)):02d}"
    j.setdefault("meta", {})["randeval"] = {"kind": kind, "seed": seed, "jitter_m": jitter}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{tid}.json").write_text(json.dumps(j), encoding="utf-8")
    return tid


# P1's calibrated detector table (docs/17; data/, gitignored), x2 as P1 recommends for robustness runs: the bench
# 'perc mid / high' presets are 5-8x more pessimistic than a LiDAR pipeline on the skidpad course fit.
PERC_TABLE = REPO / "data" / "recordings" / "perception" / "eval" / "table_hoop_real" / "perc_table.json"


def conditions() -> dict:
    """bench.CONDITIONS plus 'real <loc> table2': localization noise <loc>, the table detector x2, online refits,
    no wheel signals (as bench 'real <l>' otherwise)."""
    import bench
    out = dict(bench.CONDITIONS)
    for loc in ("mid", "high"):
        out[f"real {loc} table2"] = {"group": "real_table", "loc": loc, "perc": f"table:{PERC_TABLE.as_posix()}*2",
                                     "privileged": False, "slip_est": True, "protocol": "online"}
    return out


def _patch() -> None:
    """In this process: 'rand_*' track ids load from RAND_DIR (the default tracks/ for everything else)."""
    from skidpad import SkidpadGeometry
    from track import TRACKS_DIR, Track
    if getattr(Track, "_randeval", False):
        return
    t_load, g_load = Track.load, SkidpadGeometry.load

    def track_load(track_id, tracks_dir=TRACKS_DIR, reverse=None):
        return t_load(track_id, RAND_DIR if str(track_id).startswith("rand_") else tracks_dir, reverse)

    def geo_load(track_id="FSK-2026-Skidpad", tracks_dir=TRACKS_DIR):
        return g_load(track_id, RAND_DIR if str(track_id).startswith("rand_") else tracks_dir)

    Track.load = staticmethod(track_load)
    SkidpadGeometry.load = staticmethod(geo_load)
    Track._randeval = True


def run_job(job: dict) -> dict:
    import bench
    _patch()
    row = bench.run_job(job)
    row["layout"] = job["event"]["track"]
    return row


# ----------------------------------------------------------------------------------------------- run
def _ids(kind: str) -> list[str]:
    return sorted(p.stem for p in RAND_DIR.glob(f"rand_{kind}_*.json"))


def cmd_gen(a) -> int:
    for kind, spec in (("endu", a.endurance), ("skid", a.skidpad)):
        for seed in _range(spec):
            t0 = time.time()
            print(gen_layout(kind, seed, a.jitter), f"{time.time() - t0:.1f} s", flush=True)
    return 0


def _range(spec: str) -> list[int]:
    out: list[int] = []
    for part in (spec or "").split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def cmd_run(a) -> int:
    import bench
    from lowprio import below_normal, low_priority_pool
    below_normal()
    cands = [bench.Candidate.from_spec(c) for c in a.cand]
    kinds = {"endu": "circuit", "skid": "skidpad"}
    events = []
    for k in a.layouts.split(","):
        for tid in _ids(k):
            if a.only and not any(tid.startswith(x) for x in a.only.split(",")):
                continue
            events.append(bench.parse_event(f"{kinds[k]}:{tid}" + (":ksae" if k == "skid" else "")))
    known = conditions()
    conds = {n.strip(): known[n.strip()] for n in a.conds.split(",") if n.strip()}
    envs = [bench.parse_env(f"dyn:{a.model}")]
    jobs = bench.make_jobs(cands, events, envs, conds, a.seeds, a.seed0)
    print(f"{len(jobs)} runs on {len(events)} layouts, {a.workers} workers", flush=True)
    rows, t0 = [], time.time()
    with low_priority_pool(max(1, min(a.workers, bench.MAX_WORKERS))) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs)):
            r = f.result()
            rows.append(r)
            print(f"  [{i + 1}/{len(jobs)} {time.time() - t0:6.0f}s] {r['candidate']:14s} {r['layout']:22s} "
                  f"{r['condition']:20s} {r['status']:4s} {r.get('cost', 0):9.3f} cones {r.get('cones', 0)}",
                  flush=True)
    out = OUT_DIR / a.out
    out.mkdir(parents=True, exist_ok=True)
    meta = {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), "candidates": [c.__dict__ for c in cands],
            "events": events, "model": a.model, "conditions": conds, "seeds": a.seeds, "seed0": a.seed0,
            "wall_s": round(time.time() - t0, 1)}
    (out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1, default=str),
                                      encoding="utf-8")
    print(f"written to {out}")
    print(report(rows))
    return 0


# ----------------------------------------------------------------------------------------------- report
def report(rows: list[dict], ref_rows: list[dict] | None = None) -> str:
    """Per candidate (x actuator group if any): runs, DNF rate, cones per run (mean / p90 / max), share of runs with
    cones, fallback share (p50 / p90 / max), time relative to the same candidate's nominal run on that layout."""
    by = defaultdict(list)
    for r in rows:
        if r.get("status") == "n/a":
            continue
        by[r["candidate"]].append(r)
    nom = {(r["candidate"], r["layout"]): r for r in (ref_rows or rows)
           if r["condition"] == "nominal" and r["status"] == "ok"}
    lines = ["| candidate | runs | DNF | cones/run mean / p90 / max | runs with cones | fallback p50 / p90 / max "
             "| time vs own nominal (finished) | DNF reasons |", "|---|---|---|---|---|---|---|---|"]
    for c, rs in sorted(by.items()):
        cones = np.array([r.get("cones", 0) for r in rs], float)
        dnf = [r for r in rs if r["status"] != "ok"]
        fb = np.array([((r.get("driver") or {}).get("fallback_share") or 0.0) for r in rs], float)
        rel = [r["time"] / nom[(c, r["layout"])]["time"] - 1.0 for r in rs
               if r["status"] == "ok" and r.get("time") and (c, r["layout"]) in nom and nom[(c, r["layout"])].get("time")]
        why = Counter(r.get("reason", "") for r in dnf)
        t_rel = (f"{100 * np.median(rel):+.1f} % (p90 {100 * np.percentile(rel, 90):+.1f} %)" if rel else "-")
        lines.append(f"| {c} | {len(rs)} | {len(dnf)} ({100 * len(dnf) / len(rs):.0f} %) | {cones.mean():.2f} / "
                     f"{np.percentile(cones, 90):.0f} / {cones.max():.0f} | {100 * np.mean(cones > 0):.0f} % | "
                     f"{100 * np.median(fb):.1f} / {100 * np.percentile(fb, 90):.1f} / {100 * fb.max():.1f} % | "
                     f"{t_rel} | {dict(why) if why else ''} |")
    return "\n".join(lines)


def cmd_report(a) -> int:
    rows = json.loads(Path(a.results).read_text(encoding="utf-8"))["rows"]
    if a.group:
        for g in sorted({r.get("group", "") for r in rows}):
            print(f"\n### group {g}")
            print(report([r for r in rows if r.get("group", "") == g], rows))
    print("\n### all")
    print(report(rows))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen")
    g.add_argument("--endurance", default="")
    g.add_argument("--skidpad", default="")
    g.add_argument("--jitter", type=float, default=0.10, help="cone position noise, m (1 sigma per axis)")
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--layouts", default="endu", help="endu, skid or both (comma)")
    r.add_argument("--only", default="", help="track id prefixes to keep (comma)")
    r.add_argument("--conds", default="nominal")
    r.add_argument("--cand", action="append", required=True)
    r.add_argument("--model", default=str(REPO / "bridge/recordings/models/ucm_2016_dyn_v2.json"))
    r.add_argument("--seeds", type=int, default=1)
    r.add_argument("--seed0", type=int, default=100)
    r.add_argument("--workers", type=int, default=2)
    p = sub.add_parser("report")
    p.add_argument("results")
    p.add_argument("--group", action="store_true")
    a = ap.parse_args(argv)
    return {"gen": cmd_gen, "run": cmd_run, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
