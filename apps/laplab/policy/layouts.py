"""Distributions of Formula Student layouts for imitation learning, generated in memory with tools/trackgen and
never written to tracks/. An event spec names them by family and seed:

    skidpad:gen-skid-<seed>:ksae      FS skidpad, rulebook geometry with randomized dimensions and cone noise
    circuit:gen-endu-<seed>           trackgen endurance / autocross-like closed lap (one lap), cone noise
    accel:gen-accel-<seed>            FS acceleration lane (75 m), randomized width and cone noise

TRAIN seeds are < HELDOUT_SEED0, HELD-OUT seeds >= HELDOUT_SEED0. A teacher is a spec string or {event kind: spec}.
"""
from __future__ import annotations

import functools
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
TRACKGEN = REPO / "tools" / "trackgen"
LAYOUT_SEED = 20261203
HELDOUT_SEED0 = 100000
FAMILIES = {"skid": "skidpad", "endu": "circuit", "accel": "accel"}
FAMILY_STREAM = {"skid": 1, "endu": 2, "accel": 3}

TEACHERS = {
    "trim": {"skidpad": "name=C,driver=trim,params=bridge/recordings/imitation/teacher_C_dynrob.json,transitions=clothoid",
             "circuit": "name=trim_fc,driver=trim,params=bridge/recordings/mpc/a2/endu_mpc.json,fc=on",
             "accel": "name=launch,params=bridge/recordings/imitation/teacher_C_dynrob.json"},
    "mpc": {"skidpad": "name=mpc,driver=mpc.driver:make,est=st,params=bridge/recordings/mpc/a2/skid_mpc.json,"
                       "transitions=clothoid",
            "circuit": "name=mpc,driver=mpc.driver:make,est=st,params=bridge/recordings/mpc/a2/endu_mpc.json,fc=on",
            "accel": "name=mpc,driver=mpc.driver:make,est=st,params=bridge/recordings/mpc/a2/skid_mpc.json"},
}


def is_generated(track: str) -> bool:
    return str(track).startswith("gen-")


def parse(track: str) -> tuple[str, int]:
    """'gen-skid-12' -> ('skid', 12)."""
    _, fam, seed = track.split("-", 2)
    if fam not in FAMILIES:
        raise ValueError(f"unknown layout family '{fam}' in '{track}' ({', '.join(FAMILIES)})")
    return fam, int(seed)


def event_of(fam: str, seed: int) -> str:
    if fam not in FAMILIES:
        raise ValueError(f"unknown layout family '{fam}' ({', '.join(FAMILIES)})")
    return {"skid": f"skidpad:gen-skid-{seed}:ksae", "endu": f"circuit:gen-endu-{seed}",
            "accel": f"accel:gen-accel-{seed}"}[fam]


def split_of(track: str) -> str:
    return "heldout" if parse(track)[1] >= HELDOUT_SEED0 else "train"


def events(fam: str, n: int, split: str = "train", start: int = 0) -> list[str]:
    s0 = HELDOUT_SEED0 if split == "heldout" else 0
    return [event_of(fam, s0 + start + i) for i in range(n)]


def _trackgen():
    if str(TRACKGEN) not in sys.path:
        sys.path.insert(0, str(TRACKGEN))
    import labjson
    import layouts as tl
    return tl, labjson


def _noise_cones(ev, rng) -> float:
    s = float(rng.uniform(0.0, 0.08))
    for c in ev.cones:
        c.x += float(rng.normal(0.0, s))
        c.y += float(rng.normal(0.0, s))
    return s


@functools.lru_cache(maxsize=256)
def lab_json(track: str) -> dict:
    """The lab JSON (as tracks/<id>.json) of a generated layout; deterministic in the id."""
    fam, seed = parse(track)
    tl, lj = _trackgen()
    rng = np.random.default_rng([LAYOUT_SEED, FAMILY_STREAM[fam], seed])
    if fam == "accel":
        ev = tl.accel_event(width=tl.ACCEL_WIDTH + float(rng.uniform(-0.15, 0.15)))
        s = _noise_cones(ev, rng)
        lj.number_cones([ev])
        j = lj.build("accel", {"accel": ev}, seed)
    elif fam == "skid":
        inner = tl.SKID_INNER_D + float(rng.uniform(-0.2, 0.2))
        ev = tl.skidpad_event(centre_dist=tl.SKID_CENTRE_DIST + float(rng.uniform(-0.25, 0.25)), inner_d=inner,
                              outer_d=inner + 6.0 + float(rng.uniform(-0.2, 0.2)))
        s = _noise_cones(ev, rng)
        lj.number_cones([ev])
        j = lj.build("skidpad", {"skidpad": ev}, seed)
    else:
        ev = tl.endurance_event(seed)
        s = _noise_cones(ev, rng)
        lj.number_cones([ev])
        j = lj.build("endurance", {"endurance": ev}, seed)
    j["meta"]["generated"] = {"family": fam, "seed": seed, "cone_noise_m": round(s, 4), "split": split_of(track)}
    return j


def make_course(track: str, vehicle, event: str = "auto", scoring: str = "fs", driver: str = "path",
                transitions: str = "tangent", friction_circle="auto", laps: int = 1, **_):
    """courses.make_course for generated layouts (same course classes, built from the in-memory JSON)."""
    from courses import CircuitCourse
    from skidpad import SkidpadCourse, SkidpadGeometry
    from track import Track
    fam, _ = parse(track)
    j = lab_json(track)
    if fam == "accel":
        from accel import AccelCourse
        return AccelCourse.from_json(j, vehicle, track_id=track)
    if fam == "skid":
        return SkidpadCourse(SkidpadGeometry.from_json(j, track_id=track), vehicle, driver=driver, scoring=scoring,
                             transitions=transitions)
    return CircuitCourse(Track.from_json_dict(j, track_id=track), vehicle, laps, "sum", 6.0, "alternate",
                         driver=driver if driver in ("path", "trim") else "path", friction_circle=friction_circle)


def course(track: str, vehicle, **kw):
    """Any event's course: generated layouts here, everything else courses.make_course."""
    if is_generated(track):
        return make_course(track, vehicle, **kw)
    from courses import make_course as mc
    return mc(track, vehicle, **kw)


def teacher_for(teacher, event: str) -> str:
    """The teacher spec for an event spec: a string is used for every event, a dict is keyed by event kind."""
    if isinstance(teacher, dict):
        kind = event.split(":", 1)[0]
        if kind not in teacher:
            raise KeyError(f"no teacher for event kind '{kind}' (have {sorted(teacher)})")
        return teacher[kind]
    return teacher


# MPC teachers are smooth, so BC from them copies its own action history: their data gets DART noise on the
# executed command and training gets action-history noise unless told otherwise (steering only and small: the
# MPC's skidpad line leaves ~0.23 m of room).
MPC_DART = (0.02, 0.0)
MPC_HIST_NOISE = 0.05


def is_mpc_teacher(teacher) -> bool:
    """True when every event kind's teacher is the MPC driver ('mpc', a TEACHERS['mpc']-like dict or a spec)."""
    t = resolve_teacher(teacher)
    specs = list(t.values()) if isinstance(t, dict) else [str(t)]
    return bool(specs) and all("mpc.driver" in str(s) for s in specs)


def resolve_teacher(arg):
    """'trim' / 'mpc' -> the TEACHERS dict; anything else unchanged (a spec string)."""
    return dict(TEACHERS[arg]) if isinstance(arg, str) and arg in TEACHERS else arg


def parse_layouts(spec: str, split: str = "train", start: int = 0) -> list[str]:
    """'skid=40,endu=40' -> event specs of the first 40 train layouts of each family (interleaved)."""
    per = []
    for part in (x for x in spec.split(",") if x.strip()):
        fam, _, n = part.partition("=")
        per.append(events(fam.strip(), int(n or 1), split, start))
    out = []
    for i in range(max((len(p) for p in per), default=0)):
        out += [p[i] for p in per if i < len(p)]
    return out


def with_fixed(events, fixed, share: float = 0.125) -> list[str]:
    """A layout distribution plus fixed events (ACL / FSK courses): each fixed event repeated so that together they
    are about `share` of the list (at least once each)."""
    events, fixed = list(events), list(fixed or [])
    if not fixed:
        return events
    return events + fixed * max(1, int(round(share * len(events) / len(fixed))))


def val_sets(spec: str, n_train: int = 16, n_heldout: int = 16) -> tuple:
    """Validation sets for a layout distribution: episodes on TRAIN layouts (new episode seeds) and on HELD-OUT
    layouts, per family. Generalization gap = held-out gap - train gap."""
    sets = []
    for k, part in enumerate(x for x in spec.split(",") if x.strip()):
        fam, _, n = part.partition("=")
        fam = fam.strip()
        sets.append((f"{fam}_train", tuple(events(fam, min(int(n or 1), n_train))), 920 + 2 * k, n_train))
        sets.append((f"{fam}_heldout", tuple(events(fam, n_heldout, "heldout")), 921 + 2 * k, n_heldout))
    return tuple(sets)
