"""Validate a generated AC track folder with the independent kn5 reader (kn5_read.py).

  pixi run python tools/trackgen/validate.py tools/trackgen/build/acl_proving_ground [--tracks-dir tracks]

Checks per layout: models_<layout>.ini references, kn5 structure (node tree, mesh buffers, materials,
textures), the AC_ dummies practice needs (AC_PIT_n, AC_START_n, AC_HOTLAP_START_0, AC_TIME_0_L/R) and that
each one stands over the physics mesh, physics mesh names against the surfaces.ini keys, triangle winding
against the vertex normals, data/map.ini, map.png and ui files, and that the visible cones in the kn5 match
the cones of the lab JSON (tracks/<folder>-<layout>.json) to the centimetre.
Exit code 0 when there are no errors (warnings are printed but allowed).
"""
from __future__ import annotations

import argparse
import configparser
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from kn5_read import read_kn5_file, walk  # noqa: E402

PHYS_NAME = re.compile(r"^(\d+)([A-Z]+)")
SYSTEM_KEYS = ("ROAD", "GRASS", "KERB", "SAND")      # defaults in <AC>/system/data/surfaces.ini
REQUIRED_DUMMIES = ("AC_PIT_0", "AC_START_0", "AC_HOTLAP_START_0", "AC_TIME_0_L", "AC_TIME_0_R")


class Report:
    def __init__(self):
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.notes: list[str] = []

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def note(self, msg: str) -> None:
        self.notes.append(msg)


def _ini(path: Path) -> configparser.ConfigParser:
    cp = configparser.ConfigParser(inline_comment_prefixes=(";",), strict=False)
    cp.optionxform = str
    cp.read_string(path.read_text(encoding="utf-8"))
    return cp


def _png_ok(path: Path) -> tuple[int, int] | None:
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    return struct.unpack(">II", data[16:24])


def _dds_ok(data: bytes) -> str:
    if data[:4] != b"DDS ":
        return "not DDS"
    h, w = struct.unpack_from("<II", data, 12)
    mips = struct.unpack_from("<I", data, 28)[0]
    bits = struct.unpack_from("<I", data, 88)[0]
    if bits != 32:
        return f"{bits}-bit"
    need = 128 + sum(max(1, w >> i) * max(1, h >> i) * 4 for i in range(max(1, mips)))
    if len(data) != need:
        return f"size {len(data)} != {need}"
    if w > 1024 or h > 1024:
        return f"{w}x{h} > 1024"
    return ""


def meshes_of(kn5: dict):
    for node, world in walk(kn5["root"]):
        if node["class"] == 2:
            pos = np.hstack([node["position"], np.ones((len(node["position"]), 1))]) @ world
            yield node, pos[:, :3]


def check_kn5(path: Path, rep: Report, tag: str) -> dict:
    try:
        kn5 = read_kn5_file(path)
    except Exception as e:                     # noqa: BLE001 - report any parse failure
        rep.err(f"{tag}: cannot parse {path.name}: {e}")
        return {}
    tex_names = [t["name"] for t in kn5["textures"]]
    if len(set(tex_names)) != len(tex_names):
        rep.err(f"{tag}: duplicate texture names")
    for t in kn5["textures"]:
        problem = _dds_ok(t["data"])
        if problem:
            rep.err(f"{tag}: texture {t['name']}: {problem}")
    for m in kn5["materials"]:
        if m["shader"] != "ksPerPixel":
            rep.warn(f"{tag}: material {m['name']} uses shader {m['shader']}")
        for k in ("ksAmbient", "ksDiffuse", "ksSpecular", "ksSpecularEXP", "ksEmissive", "ksAlphaRef"):
            if k not in m["properties"]:
                rep.err(f"{tag}: material {m['name']} lacks {k}")
        slots = {tm["slot_name"]: tm for tm in m["textures"]}
        if "txDiffuse" not in slots:
            rep.err(f"{tag}: material {m['name']} has no txDiffuse")
        for tm in m["textures"]:
            if tm["texture"] not in tex_names:
                rep.err(f"{tag}: material {m['name']} -> missing texture {tm['texture']}")
    names = []
    flipped_total = tris_total = 0
    for node, _world in walk(kn5["root"]):
        names.append(node["name"])
        if node["class"] == 1:
            M = node["matrix"]
            R = M[:3, :3]
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-5) or abs(np.linalg.det(R) - 1.0) > 1e-5:
                rep.err(f"{tag}: dummy {node['name']}: rotation not orthonormal/proper")
            if not np.allclose(M[:3, 3], 0.0) or abs(M[3, 3] - 1.0) > 1e-6:
                rep.err(f"{tag}: dummy {node['name']}: last column must be (0, 0, 0, 1)")
            continue
        idx, pos, nrm = node["indices"], node["position"], node["normal"]
        if len(idx) % 3 or len(idx) == 0:
            rep.err(f"{tag}: mesh {node['name']}: index count {len(idx)}")
            continue
        if idx.max() >= len(pos):
            rep.err(f"{tag}: mesh {node['name']}: index out of range")
            continue
        if not 0 <= node["material"] < len(kn5["materials"]):
            rep.err(f"{tag}: mesh {node['name']}: material {node['material']} out of range")
        if np.abs(np.linalg.norm(nrm, axis=1) - 1.0).max() > 1e-3:
            rep.err(f"{tag}: mesh {node['name']}: normals not unit length")
        used = np.zeros(len(pos), bool)
        used[idx] = True
        if not used.all():
            rep.warn(f"{tag}: mesh {node['name']}: {int((~used).sum())} unused vertices")
        r = np.linalg.norm(pos - node["sphere_centre"], axis=1).max()
        if r > node["sphere_radius"] * (1 + 1e-4) + 1e-4:
            rep.err(f"{tag}: mesh {node['name']}: bounding sphere too small")
        t = idx.reshape(-1, 3)
        geo = np.cross(pos[t[:, 1]] - pos[t[:, 0]], pos[t[:, 2]] - pos[t[:, 0]])
        avg = nrm[t[:, 0]] + nrm[t[:, 1]] + nrm[t[:, 2]]
        area2 = np.linalg.norm(geo, axis=1)
        if (area2 < 1e-10).any():
            rep.warn(f"{tag}: mesh {node['name']}: {int((area2 < 1e-10).sum())} degenerate triangles")
        flipped_total += int(((geo * avg).sum(axis=1) < 0).sum())
        tris_total += len(t)
    if len(set(names)) != len(names):
        dup = sorted({n for n in names if names.count(n) > 1})
        rep.err(f"{tag}: duplicate node names {dup}")
    return {"kn5": kn5, "names": names, "flipped": flipped_total, "tris": tris_total}


def physics_triangles(kn5s: list[dict]) -> dict[str, list[np.ndarray]]:
    out: dict[str, list[np.ndarray]] = {}
    for kn5 in kn5s:
        for node, pos in meshes_of(kn5):
            m = PHYS_NAME.match(node["name"])
            if m:
                out.setdefault(m.group(2), []).append(pos[node["indices"].reshape(-1, 3)])
    return out


def ground_key_below(tris: dict[str, list[np.ndarray]], x_ac: float, z_ac: float) -> tuple[str, float] | None:
    """Highest physics triangle under (x_ac, z_ac): (surface key, height)."""
    best = None
    for key, chunks in tris.items():
        for T in chunks:
            a, b, c = T[:, 0], T[:, 1], T[:, 2]
            # barycentric in the X-Z plane
            v0, v1 = b[:, [0, 2]] - a[:, [0, 2]], c[:, [0, 2]] - a[:, [0, 2]]
            v2 = np.array([x_ac, z_ac]) - a[:, [0, 2]]
            den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
            ok = np.abs(den) > 1e-12
            u = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / np.where(ok, den, 1), -1)
            v = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / np.where(ok, den, 1), -1)
            hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
            if hit.any():
                h = (a[:, 1] + u * (b[:, 1] - a[:, 1]) + v * (c[:, 1] - a[:, 1]))[hit].max()
                if best is None or h > best[1]:
                    best = (key, float(h))
    return best


def cone_clusters(kn5: dict) -> np.ndarray:
    """Cone centres (ENU x, y) from the visible cone meshes: the upward-facing vertices above 0.2 m (the small
    top caps, a few centimetres across) grouped by proximity, so even cones 0.4 m apart stay separate."""
    pts = []
    for node, pos in meshes_of(kn5):
        if node["name"].startswith("CONES_"):
            cap = pos[(pos[:, 1] > 0.2) & (np.abs(node["normal"][:, 1] - 1.0) < 1e-6)]
            pts.append(np.stack([cap[:, 0], -cap[:, 2]], axis=1))
    if not pts:
        return np.zeros((0, 2))
    p = np.vstack(pts)
    # greedy clustering on a 1 m hash grid: a cap's vertices lie within 0.05 m of each other
    seeds: list[np.ndarray] = []
    sums: list[np.ndarray] = []
    counts: list[int] = []
    cells: dict[tuple[int, int], list[int]] = {}
    for q in p:
        cx, cy = int(np.floor(q[0])), int(np.floor(q[1]))
        found = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for ci in cells.get((cx + dx, cy + dy), []):
                    if np.hypot(*(q - seeds[ci])) < 0.1:
                        found = ci
        if found is None:
            seeds.append(q)
            sums.append(q.copy())
            counts.append(1)
            cells.setdefault((cx, cy), []).append(len(seeds) - 1)
        else:
            sums[found] = sums[found] + q
            counts[found] += 1
    return np.array([s / n for s, n in zip(sums, counts)])


def validate(track_dir: Path, tracks_dir: Path | None = None, lab_prefix: str | None = None) -> Report:
    rep = Report()
    track_dir = Path(track_dir)
    folder = track_dir.name
    layouts = sorted(p.stem[len("models_"):] for p in track_dir.glob("models_*.ini"))
    if not layouts:
        rep.err("no models_<layout>.ini files")
        return rep
    kn5_cache: dict[str, dict] = {}
    for layout in layouts:
        tag = f"[{layout}]"
        cp = _ini(track_dir / f"models_{layout}.ini")
        files = []
        for sec in sorted(s for s in cp.sections() if s.startswith("MODEL_")):
            f = cp[sec].get("FILE", "")
            if not (track_dir / f).is_file():
                rep.err(f"{tag}: {sec} FILE {f} missing")
                continue
            if cp[sec].get("POSITION", "0,0,0").replace(" ", "") != "0,0,0":
                rep.warn(f"{tag}: {sec} has a POSITION offset")
            files.append(f)
            if f not in kn5_cache:
                kn5_cache[f] = check_kn5(track_dir / f, rep, f)
        parsed = [kn5_cache[f] for f in files if kn5_cache.get(f)]
        names = [n for p in parsed for n in p["names"]]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            rep.err(f"{tag}: node names repeated across the layout's kn5 files: {dup}")
        for d in REQUIRED_DUMMIES:
            if names.count(d) != 1:
                rep.err(f"{tag}: dummy {d} found {names.count(d)} times")
        pits = sorted(int(n[7:]) for n in names if re.fullmatch(r"AC_PIT_\d+", n))
        starts = sorted(int(n[9:]) for n in names if re.fullmatch(r"AC_START_\d+", n))
        if pits != list(range(len(pits))) or starts != list(range(len(starts))):
            rep.err(f"{tag}: AC_PIT/AC_START numbering not contiguous: {pits} / {starts}")
        # surfaces
        surf_path = track_dir / layout / "data" / "surfaces.ini"
        if not surf_path.is_file():
            rep.err(f"{tag}: data/surfaces.ini missing")
            keys = {}
        else:
            sp = _ini(surf_path)
            keys = {sp[s]["KEY"]: sp[s] for s in sp.sections() if s.startswith("SURFACE_")}
            for key in keys:
                clash = [d for d in SYSTEM_KEYS if d in key and d != key]
                if clash:
                    rep.warn(f"{tag}: surface key {key} contains the default key {clash[0]}")
            if "_SCRIPTING_PHYSICS" not in sp.sections():
                rep.warn(f"{tag}: surfaces.ini lacks [_SCRIPTING_PHYSICS] (lab teleports need it)")
        tris = physics_triangles([p["kn5"] for p in parsed])
        if not tris:
            rep.err(f"{tag}: no physics meshes (names like 1ROAD)")
        for key in tris:
            if key not in keys:
                rep.err(f"{tag}: physics mesh key {key} not in surfaces.ini")
        for key in keys:
            if key not in tris:
                rep.warn(f"{tag}: surfaces.ini key {key} has no mesh")
        for key, sec in keys.items():
            rep.note(f"{tag}: surface {key} FRICTION={sec.get('FRICTION')}")
        # dummies over the road
        world_dummies = {}
        for p in parsed:
            for node, world in walk(p["kn5"]["root"]):
                if node["class"] == 1 and node["name"].startswith("AC_"):
                    world_dummies[node["name"]] = world
        for name, W in world_dummies.items():
            x_ac, y_ac, z_ac = W[3, :3]
            g = ground_key_below(tris, x_ac, z_ac)
            if g is None:
                rep.err(f"{tag}: {name} is not above any physics mesh")
            elif not 0.0 < y_ac - g[1] < 2.0:
                rep.err(f"{tag}: {name} is {y_ac - g[1]:.2f} m above the ground")
            elif g[0] != "ACLPAD" and name.startswith(("AC_PIT", "AC_START", "AC_HOTLAP")):
                rep.warn(f"{tag}: {name} stands on {g[0]}")
            fwd = W[2, :3]
            if abs(fwd[1]) > 1e-6 or abs(np.linalg.norm(fwd) - 1) > 1e-6:
                rep.err(f"{tag}: {name} forward axis not horizontal")
        # winding
        flipped = sum(p["flipped"] for p in parsed)
        total = sum(p["tris"] for p in parsed)
        if flipped not in (0, total):
            rep.err(f"{tag}: mixed winding ({flipped} of {total} triangles against their normals)")
        else:
            rep.note(f"{tag}: winding {'counter-clockwise' if flipped == 0 else 'clockwise'} about the normals "
                     f"({total} triangles)")
        # map, ui
        map_ini = track_dir / layout / "data" / "map.ini"
        map_png = track_dir / layout / "map.png"
        if not map_ini.is_file() or not map_png.is_file():
            rep.err(f"{tag}: map.ini/map.png missing")
        else:
            mp = _ini(map_ini)["PARAMETERS"]
            size = _png_ok(map_png)
            if size is None or (int(float(mp["WIDTH"])), int(float(mp["HEIGHT"]))) != size:
                rep.err(f"{tag}: map.png size {size} != map.ini {mp['WIDTH']}x{mp['HEIGHT']}")
            # every dummy must land inside the minimap
            for name, W in world_dummies.items():
                px = (W[3, 0] + float(mp["X_OFFSET"])) / float(mp["SCALE_FACTOR"])
                pz = (W[3, 2] + float(mp["Z_OFFSET"])) / float(mp["SCALE_FACTOR"])
                if size and not (0 <= px < size[0] and 0 <= pz < size[1]):
                    rep.err(f"{tag}: {name} falls outside map.png")
        ui = track_dir / "ui" / layout
        try:
            uj = json.loads((ui / "ui_track.json").read_text(encoding="utf-8"))
            for k in ("name", "description", "length", "width", "pitboxes", "run"):
                if k not in uj:
                    rep.err(f"{tag}: ui_track.json lacks {k}")
            if int(uj.get("pitboxes", 0)) > len(pits) or int(uj.get("pitboxes", 0)) > len(starts):
                rep.err(f"{tag}: pitboxes {uj.get('pitboxes')} > AC_PIT/AC_START dummies")
            if re.search(r"fsk|formula student|fsae|fsg", json.dumps(uj), re.I):
                rep.err(f"{tag}: ui_track.json mentions an event brand")
        except (OSError, ValueError) as e:
            rep.err(f"{tag}: ui_track.json: {e}")
        for img in ("preview.png", "outline.png"):
            if not (ui / img).is_file() or _png_ok(ui / img) is None:
                rep.err(f"{tag}: ui/{layout}/{img} missing or not a PNG")
        # cones vs lab JSON
        if tracks_dir is not None:
            jp = Path(tracks_dir) / f"{lab_prefix or folder}-{layout}.json"
            if not jp.is_file():
                rep.err(f"{tag}: lab JSON {jp} missing")
            else:
                j = json.loads(jp.read_text(encoding="utf-8"))
                P = j["projection"]
                gt = np.array([[(c["lng"] - P["lng0"]) * P["mlng"], (c["lat"] - P["lat0"]) * P["mlat"]]
                               for c in j["cones"]]).reshape(-1, 2)
                vis = np.vstack([cone_clusters(p["kn5"]) for p in parsed if p]).reshape(-1, 2) if parsed else np.zeros((0, 2))
                if len(vis) != len(gt):
                    rep.err(f"{tag}: {len(vis)} visible cones vs {len(gt)} in {jp.name}")
                elif len(gt):
                    d = np.hypot(gt[:, None, 0] - vis[None, :, 0], gt[:, None, 1] - vis[None, :, 1]).min(axis=1)
                    if d.max() > 0.01:
                        rep.err(f"{tag}: visible cone up to {d.max():.3f} m from its JSON position")
                    else:
                        rep.note(f"{tag}: {len(gt)} cones match {jp.name} (max {d.max() * 1000:.1f} mm)")
                for c in j["cones"]:
                    if abs(c.get("x", 0) - (c["lng"] - P["lng0"]) * P["mlng"]) > 1e-3 or \
                            abs(c.get("y", 0) - (c["lat"] - P["lat0"]) * P["mlat"]) > 1e-3:
                        rep.err(f"{tag}: cone {c['id']} x/y disagree with lat/lng")
                        break
                if len(gt):
                    for x, y in gt:
                        g = ground_key_below(tris, x, -y)
                        if g is None or g[0] != "ACLPAD":
                            rep.err(f"{tag}: JSON cone at ({x:.1f}, {y:.1f}) not on the road surface")
                            break
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("track_dir", type=Path)
    ap.add_argument("--tracks-dir", type=Path, default=None,
                    help="folder with the lab JSONs (default: <track_dir>/../lab_json if present)")
    args = ap.parse_args(argv)
    tracks_dir = args.tracks_dir
    if tracks_dir is None and (args.track_dir.parent / "lab_json").is_dir():
        tracks_dir = args.track_dir.parent / "lab_json"
    rep = validate(args.track_dir, tracks_dir)
    for n in rep.notes:
        print(f"[ok]   {n}")
    for w in rep.warnings:
        print(f"[warn] {w}")
    for e in rep.errors:
        print(f"[ERR]  {e}")
    print(f"{len(rep.errors)} errors, {len(rep.warnings)} warnings")
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
