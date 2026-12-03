"""P1 perception bench on recorded bags: detector runs per sensor source, colour classifier, the relay's virtual
detector, the fitted error table and the relay preset fit (docs/17_perception.md).

  pixi run python apps/laplab/perception_bench.py run --bags <dir> [<dir> ...] --source hoop_real --out <dir>
  pixi run python apps/laplab/perception_bench.py colour --bags ... --out <dir>     # train the colour classifier
  pixi run python apps/laplab/perception_bench.py offset --bags ... --source hoop  # stamp vs capture time
  pixi run python apps/laplab/perception_bench.py virtual --bags ... --out <dir>    # /ac/sensing/cones
  pixi run python apps/laplab/perception_bench.py table --runs <dir>/run_*.npz --out table.json

Sources (how a LiDAR scan is made from a recorded frame):
  nose       the relay's /ac/lidar/L_NOSE/points as recorded (16 rings from the nose camera's depth)
  hoop       the relay's algorithm (perception_sim.lidar_from_depth, a port of depth_lidar.cpp) on the C_FRONT depth:
             32 rings -16..+4 deg about the camera axis (pitched 6 deg down), 100 deg, 600 columns: a perfect LiDAR
  hoop_real  perception_sim.emulate_lidar on the C_FRONT depth: a 64-beam spinning sensor (0.35 deg columns,
             2 cm range noise, range-dependent dropouts, beam footprint / mixed pixels, motion distortion of the
             10 Hz sweep from the GT twist): the realistic case the error model is fitted on
The image bag of C_FRONT is `<bag>_front` (decimated to 10 Hz by the recorder). Poses: GT odometry at
stamp + t_offset (default -1/60 s: the relay stamps a camera frame one game frame after it was rendered,
measured with `offset`).
Outputs: run_<bag>_<source>.npz (per frame: t, pose, detections, colours; per GT cone rows for the metrics) and a
summary JSON. Everything stays under data/ (game-derived).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

import perception_color as C
import perception_data as D
import perception_eval as E
import perception_lidar as L
import perception_sim as S

T_OFFSET = None                      # None: per bag, BagFrames.camera_stamp_offset (0 for capture-stamped relays)
SELF_BOX = (-0.6, 2.5, 0.8)        # the car's body around base_link (x from, x to, |y|): a real LiDAR's self-mask
HOOP_LIDAR = S.RelayLidarCfg(rings=32, min_elev_deg=-16.0, max_elev_deg=4.0, horiz_fov_deg=100.0, horiz_samples=600,
                             min_range_m=0.5, max_range_m=45.0)


def gt_class(colour: np.ndarray) -> np.ndarray:
    """relay Cone.color (1 blue, 2 yellow, 3/4 orange) -> perception_color class (-1 unknown)."""
    c = np.asarray(colour, int)
    return np.where(c == 1, 0, np.where(c == 2, 1, np.where((c == 3) | (c == 4), 2, -1)))


def source_setup(bag: Path, source: str):
    if source == "nose":
        bf = D.BagFrames(bag)
        return bf, bf.camera(), bf.lidar_mount(), L.DetectorCfg(az_res_deg=110.0 / 319.0, el_res_deg=20.0 / 15.0, self_box=SELF_BOX), ("lidar", "rgb", "depth")
    front = bag.parent / (bag.name + "_front")
    bf = D.BagFrames(bag, camera="C_FRONT", data_bag=front)
    cam = bf.camera()
    if source == "hoop":
        cfg = L.DetectorCfg(az_res_deg=100.0 / 599.0, el_res_deg=20.0 / 31.0, self_box=SELF_BOX)
    elif source == "hoop_real":
        cfg = L.DetectorCfg(az_res_deg=0.35, el_res_deg=45.0 / 63.0, h_min_m=0.06, self_box=SELF_BOX)
    else:
        raise ValueError(source)
    return bf, cam, cam.mount, cfg, ("rgb", "depth")


def make_scan(source: str, fr: D.Frame, cam: S.CameraModel, rng: np.random.Generator) -> np.ndarray:
    if source == "nose":
        return fr.lidar
    if source == "hoop":
        return S.lidar_from_depth(fr.depth, cam.fov_deg, HOOP_LIDAR)
    spec = S.LidarSpec.model("os1_64", dropout_near=0.02, dropout_far=0.35)
    return S.emulate_lidar(fr.depth, cam, spec, rng, rgb=fr.rgb, twist=sensor_twist(fr, cam))


def sensor_twist(fr: D.Frame, cam: S.CameraModel) -> tuple[float, float, float]:
    """Planar twist of the sensor (v_base + w x r) from the frame's GT twist."""
    v, w, r = fr.pose.v, fr.pose.w, cam.mount.t
    return float(v[0] - w[2] * r[1]), float(v[1] + w[2] * r[0]), float(w[2])


def odom_twist(fr: D.Frame, cam: S.CameraModel, rng: np.random.Generator, scale_sigma: float = 0.02,
               yaw_sigma: float = 0.01) -> tuple[float, float, float]:
    """What the car's odometry would give for the deskew: GT twist with a 2 % speed scale error and 0.01 rad/s
    yaw-rate noise."""
    vx, vy, wz = sensor_twist(fr, cam)
    k = 1.0 + rng.normal(0.0, scale_sigma)
    return vx * k, vy * k, wz + rng.normal(0.0, yaw_sigma)


def run_bag(bag: Path, source: str, clf: C.ColourClassifier | None, t_offset: float | None = T_OFFSET,
            every: int = 1, static_every: int = 2, seed: int = 0, deskew_on: bool = True) -> dict:
    bf, cam, mount, dcfg, need = source_setup(bag, source)
    det = L.LidarConeDetector(dcfg, mount, seed)
    rng = np.random.default_rng(seed)
    ev = E.FrameEval(sensor_xy=tuple(mount.t[:2]), fov_deg=100.0 if source != "nose" else 110.0, max_range=40.0)
    rows = {"t": [], "pose": [], "speed": [], "det_xy": [], "det_col": [], "det_large": [], "lat_ms": []}
    if t_offset is None:
        t_offset = bf.camera_stamp_offset
    for fr in bf.frames(every, static_every, need=need, t_offset=t_offset):
        scan = make_scan(source, fr, cam, rng)
        t1 = time.perf_counter()
        out = det.detect(scan, twist=odom_twist(fr, cam, rng) if deskew_on else None)
        col = np.full(len(out), -1)
        if clf is not None and len(out):
            feats, ok = [], []
            for j in range(len(out)):
                f = C.patch_features(fr.rgb, C.cone_box(cam, out.xy[j], out.height[j]))
                ok.append(f is not None)
                feats.append(f if f is not None else np.zeros(C.N_BANDS * 4 + C.N_HUE))
            k, p = clf.predict(np.array(feats), min_prob=0.6)
            col = np.where(np.array(ok), k, -1)
        lat = 1e3 * (time.perf_counter() - t1)          # detector + colour (the scan emulation is not counted)
        lab = D.label_frame(bf.st, fr, cam, mount)
        ev.add(out.xy, np.column_stack([lab["x"], lab["y"]]) if len(lab["x"]) else np.zeros((0, 2)),
               gt_vis=lab["vis"], det_col=col, gt_col=gt_class(lab["colour"]), gt_nl=lab["n_lidar"], latency_ms=lat,
               gt_id=lab["idx"], t=fr.t)
        rows["t"].append(fr.t)
        rows["pose"].append((fr.pose.p[0], fr.pose.p[1], fr.pose.yaw))
        rows["speed"].append(float(np.hypot(fr.pose.v[0], fr.pose.v[1])))
        rows["det_xy"].append(out.xy)
        rows["det_col"].append(np.where(np.asarray(out.size) == "large", 3, col) if len(out) else col)
        rows["det_large"].append(np.asarray(out.size) == "large")
        rows["lat_ms"].append(lat)
    G, Dd = ev.arrays()
    return {"bag": bag.name, "source": source, "ev": ev, "G": G, "D": Dd, "rows": rows,
            "sensor_xy": tuple(mount.t[:2]), "totals": E.totals(ev), "summary": E.summary(ev)}


def save_run(res: dict, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    r = res["rows"]
    n = [len(x) for x in r["det_xy"]]
    f = out / f"run_{res['bag']}_{res['source']}.npz"
    np.savez_compressed(f, G=res["G"], D=res["D"], t=np.array(r["t"]), pose=np.array(r["pose"]).reshape(-1, 3),
                        speed=np.array(r["speed"]), n_det=np.array(n, int),
                        det_xy=np.concatenate([x.reshape(-1, 2) for x in r["det_xy"]]) if n else np.zeros((0, 2)),
                        det_col=np.concatenate([np.asarray(x, int) for x in r["det_col"]]) if n else np.zeros(0, int),
                        lat_ms=np.array(r["lat_ms"]), sensor_xy=np.array(res["sensor_xy"]),
                        n_frames=res["ev"].n_frames, fov_deg=res["ev"].fov_deg)
    return f


def load_ev(files: list[Path]) -> E.FrameEval:
    ev = None
    for f in files:
        z = np.load(f)
        if ev is None:
            ev = E.FrameEval(sensor_xy=tuple(z["sensor_xy"]), fov_deg=float(z["fov_deg"]), max_range=40.0)
        base = ev.n_frames
        k = files.index(f)
        # older runs have 10 columns (no gt_id / t); ids are made unique per file (tracks never span files)
        ev.gt_rows += [tuple(x[:9]) + (x[9] + base,) + ((x[10] + 100000 * k if x[10] >= 0 else -1, x[11])
                                                       if len(x) >= 12 else (-1, float("nan"))) for x in z["G"]]
        ev.det_rows += [tuple(x[:3]) + (x[3] + base,) + (tuple(x[4:9]) if len(x) >= 9 else (-2, np.nan, np.nan, -1, np.nan))
                        for x in z["D"]]
        ev.lat_ms += list(z["lat_ms"])
        ev.n_frames += int(z["n_frames"])
    return ev


# ----------------------------------------------------------------------------------------------- colour
def colour_samples(bag: Path, source: str, every: int = 2, vis_min: float = 0.6, min_px: int = 6):
    bf, cam, mount, _, need = source_setup(bag, source)
    X, y, r = [], [], []
    for fr in bf.frames(every, 10, need=tuple(n for n in need if n != "lidar"),
                        t_offset=bf.camera_stamp_offset):
        lab = D.label_frame(bf.st, fr, cam, mount)
        cls = gt_class(lab["colour"])
        for i in range(len(cls)):
            if cls[i] < 0 or lab["vis"][i] < vis_min or lab["box"][i][0] < 0:
                continue
            b = tuple(int(v) for v in lab["box"][i])
            if b[3] - b[1] < min_px:
                continue
            f = C.patch_features(fr.rgb, b)
            if f is not None:
                X.append(f)
                y.append(cls[i])
                r.append(lab["r"][i])
    return np.array(X), np.array(y, int), np.array(r)


# ----------------------------------------------------------------------------------------------- virtual detector
def virtual_eval(bag: Path, preset: dict, t_offset: float = 0.0) -> E.FrameEval:
    """The relay's /ac/sensing/cones against GT at each scan's stamp (the scans are stamped at capture)."""
    bf = D.BagFrames(bag)
    cd = preset["sensors"]["cone_detector"]
    m = cd["mount_pos_base_m"]
    ev = E.FrameEval(sensor_xy=(m[0], m[1]), fov_deg=cd["hfov_deg"], max_range=40.0)
    for t, xy, col in bf.st.sensing:
        if t + t_offset < bf.st.odom_t[0] or t + t_offset > bf.st.odom_t[-1]:
            continue
        pose = bf.st.pose_at(t + t_offset)
        cb = D.cones_base(bf.st, pose)
        ev.add(xy, cb[:, :2], det_col=gt_class(col), gt_col=gt_class(bf.st.cone_color))
    return ev


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "colour", "offset", "virtual", "table", "latency"])
    ap.add_argument("--bags", nargs="*", default=[])
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--source", default="hoop_real")
    ap.add_argument("--out", default="data/recordings/perception/eval")
    ap.add_argument("--clf", default="", help="colour classifier JSON (colour writes one)")
    ap.add_argument("--preset", default="bridge/presets/fsk_e_ucm2016.json")
    ap.add_argument("--every", type=int, default=1)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bags = [Path(b) for b in a.bags]
    if a.cmd == "run":
        clf = C.ColourClassifier.load(a.clf) if a.clf else None
        for b in bags:
            res = run_bag(b, a.source, clf, every=a.every)
            f = save_run(res, out)
            print(json.dumps({"bag": b.name, "source": a.source, **res["totals"]}), flush=True)
            with open(out / f"summary_{b.name}_{a.source}.json", "w") as fh:
                json.dump({"totals": res["totals"], "bins": res["summary"]}, fh, indent=1)
            print("  ->", f)
    elif a.cmd == "colour":
        Xs, ys, rs = [], [], []
        for b in bags:
            X, y, r = colour_samples(b, a.source)
            print(b.name, len(y), np.bincount(y, minlength=3) if len(y) else [])
            Xs.append(X), ys.append(y), rs.append(r)
        X, y = np.concatenate(Xs), np.concatenate(ys)
        clf = C.ColourClassifier.fit(X, y)
        k, _ = clf.predict(X)
        print("train acc", round(float((k == y).mean()), 4), "n", len(y))
        clf.save(a.clf or out / f"colour_{a.source}.json")
    elif a.cmd == "offset":
        for b in bags:
            for dt in (-0.05, -0.033, -0.017, 0.0, 0.017):
                res = run_bag(b, a.source, None, t_offset=dt, every=3, static_every=1000)
                G = res["G"]
                m = G[(G[:, 3] == 1)]
                print(f"{b.name} {a.source} dt {dt:+.3f}: matched {len(m)} recall {res['totals']['recall_vis']} "
                      f"range bias {np.median(m[:, 4]) if len(m) else float('nan'):+.4f} pos p50 "
                      f"{res['totals']['pos_err_p50_m']}", flush=True)
    elif a.cmd == "virtual":
        preset = json.load(open(a.preset, encoding="utf-8"))
        evs = []
        for b in bags:
            ev = virtual_eval(b, preset, t_offset=0.0)
            print(json.dumps({"bag": b.name, **E.totals(ev)}))
            evs.append(ev)
            np.savez_compressed(out / f"virtual_{b.name}.npz", G=ev.arrays()[0], D=ev.arrays()[1],
                                lat_ms=np.zeros(0), sensor_xy=np.array(ev.sensor_xy), n_frames=ev.n_frames,
                                fov_deg=ev.fov_deg)
    elif a.cmd == "latency":
        # detector (+ colour) time per scan, scans held in memory, best of 3 per scan (other processes on the
        # machine inflate single timings)
        clf = C.ColourClassifier.load(a.clf) if a.clf else None
        for b in bags:
            bf, cam, mount, dcfg, need = source_setup(b, a.source)
            det = L.LidarConeDetector(dcfg, mount)
            rng = np.random.default_rng(0)
            frames = []
            for fr in bf.frames(3, 1000, need=need, t_offset=bf.camera_stamp_offset):
                frames.append((fr, make_scan(a.source, fr, cam, rng)))
                if len(frames) >= 60:
                    break
            det.detect(frames[0][1])
            best = []
            for fr, scan in frames:
                ts = []
                for _ in range(3):
                    t1 = time.perf_counter()
                    out_ = det.detect(scan, twist=sensor_twist(fr, cam))
                    if clf is not None and len(out_):
                        F = [C.patch_features(fr.rgb, C.cone_box(cam, out_.xy[j], out_.height[j])) for j in range(len(out_))]
                        F = [f for f in F if f is not None]
                        if F:
                            clf.predict(np.array(F))
                    ts.append(1e3 * (time.perf_counter() - t1))
                best.append(min(ts))
            print(json.dumps({"bag": b.name, "source": a.source, "scans": len(best),
                              "points_mean": int(np.mean([len(s_) for _, s_ in frames])),
                              "latency_ms_p50": round(float(np.median(best)), 2),
                              "latency_ms_p95": round(float(np.percentile(best, 95)), 2)}), flush=True)
    elif a.cmd == "table":
        ev = load_ev([Path(f) for f in a.runs])
        t = E.fit_table(ev, source=",".join(Path(f).name for f in a.runs))
        t["temporal"] = E.fit_temporal(ev, t)
        E.save_table(t, out / "perc_table.json")
        pre = E.preset_from_table(t, max_range_m=40.0)
        with open(out / "cone_detector_fit.json", "w") as fh:
            json.dump(pre, fh, indent=1)
        print(json.dumps(E.totals(ev)))
        for r in E.summary(ev):
            print(json.dumps(r))
        print(json.dumps(pre))
    return 0


if __name__ == "__main__":
    sys.exit(main())
