"""Offline closed loop: recorded detections -> ConeMapper -> CourseEstimator (perception.py), course-fit errors
against the GT course, for several detection sources on the SAME recorded poses:

  run:<source>     a perception_bench.py detector run (run_<bag>_<source>.npz)
  virtual          the relay's /ac/sensing/cones scans in the bag
  model:<spec>     perception.py's ConeDetector with a PercNoise spec (e.g. 'mid', 'table:<perc_table.json>'),
                   drawn from the GT cones at the recorded poses (10 Hz)

  pixi run python apps/laplab/perception_loop.py --bags <bag> ... --runs-dir <eval dir> \
      --sources run:hoop_real run:hoop virtual model:mid model:table:<file> [--seeds 5]

Poses are GT (perfect localization: the comparison isolates perception). Protocols: static = the frames while the
car stands at the start (the first `look_s` seconds there), survey = every frame of the run from the start on.
Track / course: the bag's track id (acl_proving_ground-all), event from the bag name (skid / accel).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

import perception as P
import perception_data as D
from courses import make_course
from driver import VehicleInfo, default_params

LABEL = {0: "blue", 1: "yellow", 2: "orange", 3: "orange_large", -1: ""}


def gt_course(bag: str, track: str = "acl_proving_ground-all"):
    ev = "skidpad" if "skid" in bag else "accel"
    return make_course(track, VehicleInfo(), event=ev, scoring="ksae"), ev


def start_window(t: np.ndarray, pose: np.ndarray, speed: np.ndarray, start: tuple, look_s: float):
    """Indices of the static window (standing within 1.5 m of the start pose) and of the survey (from there on)."""
    d = np.hypot(pose[:, 0] - start[0], pose[:, 1] - start[1])
    at = np.nonzero((d < 1.5) & (speed < 0.3))[0]
    if not len(at):
        return np.zeros(0, int), np.zeros(0, int)
    t0 = t[at[0]]
    static = at[(t[at] >= t0) & (t[at] <= t0 + look_s)]
    survey = np.nonzero(t >= t0)[0]
    return static, survey


def make_mapper(kind: str = "plain"):
    if kind == "ghost":
        from perception_map import GhostAwareMapper
        return GhostAwareMapper()
    return P.ConeMapper()


def fit(course, frames, pose0, mapper=None) -> dict:
    """frames: iterable of (det_xy base (M,2), labels, pose (x, y, yaw)). mapper: a fresh ConeMapper-like object
    (default P.ConeMapper(); perception_map.GhostAwareMapper drops cone-on-ray ghosts)."""
    mapper = P.ConeMapper() if mapper is None else mapper
    for xy, labs, pose in frames:
        mapper.add(np.asarray(xy, float).reshape(-1, 2), list(labs), tuple(pose))
    est = P.CourseEstimator(course, VehicleInfo())
    xy, labs, _ = mapper.cones()
    try:
        c, diag = est.build(xy, labs, tuple(pose0))
        return {"ok": True, "map_cones": int(len(xy)), **est.errors(c, default_params()), **diag}
    except (ValueError, np.linalg.LinAlgError) as e:
        return {"ok": False, "map_cones": int(len(xy)), "reason": str(e)}


def source_frames(src: str, bag: Path, runs_dir: Path, bf: D.BagFrames | None, course, seed: int):
    """(t, pose (N,3), speed, frames list) for a source."""
    if src.startswith("run:"):
        z = np.load(runs_dir / f"run_{bag.name}_{src[4:]}.npz")
        n = z["n_det"]
        off = np.concatenate([[0], np.cumsum(n)])
        fr = [(z["det_xy"][off[i]:off[i + 1]], [LABEL.get(int(c), "") for c in z["det_col"][off[i]:off[i + 1]]],
               z["pose"][i]) for i in range(len(n))]
        return z["t"], z["pose"], z["speed"], fr
    st = bf.st
    if src == "virtual":
        tt, poses, sp, fr = [], [], [], []
        for t, xy, col in st.sensing:
            if t < st.odom_t[0] or t > st.odom_t[-1]:
                continue
            p = st.pose_at(t)
            tt.append(t)
            poses.append((p.p[0], p.p[1], p.yaw))
            sp.append(float(np.hypot(p.v[0], p.v[1])))
            cls = np.where(col == 1, 0, np.where(col == 2, 1, np.where(col == 3, 2, np.where(col == 4, 3, -1))))
            fr.append((xy, [LABEL[int(c)] for c in cls], poses[-1]))
        return np.array(tt), np.array(poses), np.array(sp), fr
    if src.startswith("model:"):
        cfg = P.perc_noise(src[6:])
        cones, labels = P.gt_cones(course)
        det = P.ConeDetector(cfg, cones, labels, np.random.default_rng(seed))
        tq = np.arange(st.odom_t[0], st.odom_t[-1], 1.0 / cfg.hz)
        tt, poses, sp, fr = [], [], [], []
        for t in tq:
            p = st.pose_at(t)
            pose = (p.p[0], p.p[1], p.yaw)
            xy, lab = det.detect(*pose)
            tt.append(t)
            poses.append(pose)
            sp.append(float(np.hypot(p.v[0], p.v[1])))
            fr.append((xy, lab, pose))
        return np.array(tt), np.array(poses), np.array(sp), fr
    raise ValueError(src)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bags", nargs="+")
    ap.add_argument("--runs-dir", default="data/recordings/perception/eval")
    ap.add_argument("--sources", nargs="+", default=["run:hoop_real", "virtual", "model:mid"])
    ap.add_argument("--seeds", type=int, default=3, help="model:* sources: seeds")
    ap.add_argument("--look-s", type=float, default=1.0)
    ap.add_argument("--mapper", choices=["plain", "ghost"], default="plain",
                    help="ghost: perception_map.GhostAwareMapper (drops cone-on-ray ghosts)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    rows = []
    for b in map(Path, a.bags):
        course, ev = gt_course(b.name)
        start = course.start_pose(course.path(default_params()))
        bf = None
        if any(not s.startswith("run:") for s in a.sources):
            bf = D.BagFrames(b)
        for src in a.sources:
            for seed in range(a.seeds if src.startswith("model:") else 1):
                try:
                    t, pose, sp, fr = source_frames(src, b, Path(a.runs_dir), bf, course, seed)
                except FileNotFoundError as e:
                    print(f"skip {src} {b.name}: {e}")
                    break
                sw, sv = start_window(t, pose, sp, start, a.look_s)
                if not len(sw):
                    print(f"{b.name} {src}: the car never stands at the start")
                    break
                pose0 = tuple(pose[sw[0]])
                for proto, idx in (("static", sw), ("survey", sv)):
                    r = fit(course, [fr[i] for i in idx], pose0, mapper=make_mapper(a.mapper))
                    row = {"bag": b.name, "event": ev, "source": src, "seed": seed, "protocol": proto, "mapper": a.mapper,
                           "frames": int(len(idx)), **r}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
