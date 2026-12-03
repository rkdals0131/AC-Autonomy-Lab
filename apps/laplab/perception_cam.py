"""Camera cone detector: a small single-stage (CenterNet-style) CNN trained on the auto labels, ONNX export with
contract metadata, per-distance evaluation, and LiDAR + camera fusion (position from the LiDAR, colour from the
camera).

  pixi run python apps/laplab/perception_cam.py build --bags <bag> ... --out <ds dir>        # frames + boxes
  pixi run python apps/laplab/perception_cam.py train --train <ds>/<bag>.npz ... --out <model dir> [--epochs 60]
  pixi run python apps/laplab/perception_cam.py eval  --model <model dir>/cone_cam.onnx --data <ds>/<bag>.npz ...
  pixi run python apps/laplab/perception_cam.py fuse  --model <onnx> --bags <bag> ... --out <eval dir>

Data (`build`): the C_FRONT RGB frames of a bag (perception_bench hoop sources: `<bag>_front`) halved to 640x360,
with one box per GT cone from perception_data.label_frame (visible fraction >= 0.3, inside the image, >= 3 px
high at the half resolution), its class (blue, yellow, orange, orange_large), range and visible fraction. The
datasets and models are game-derived: they stay under data/ (never in the repo).

Model: encoder (5 stride-2 stages) + decoder with skips to stride 4; heads: class heatmap (sigmoid, focal loss),
box size and sub-pixel offset (L1 at the centres). Input float32 NCHW [1, 3, 384, 640] in 0..1: the 1280x720
image averaged 2x2 to 640x360 and padded at the bottom to 384. Decoding (3x3 peak, score >= thr) is plain numpy
(`decode`), the same in training eval and in `CamDetector`.

Contract (ONNX metadata_props, all strings, checked by CamDetector): contract = "ac-cone-detector-cam",
contract_version = "1", classes = "blue,yellow,orange,orange_large", input = "image", input_hw = "384,640",
source_hw = "720,1280", resize = "area2_pad_bottom", stride = "4", outputs = "heat,wh,off", score_thr.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CLASSES = ("blue", "yellow", "orange", "orange_large")
CONTRACT = "ac-cone-detector-cam"
CONTRACT_VERSION = "1"
SRC_H, SRC_W = 720, 1280
IN_H, IN_W = 384, 640                 # divisible by 32 (5 stride-2 stages)
STRIDE = 4
OUT_H, OUT_W = IN_H // STRIDE, IN_W // STRIDE
RANGE_EDGES = (0, 4, 8, 12, 16, 20, 25, 30, 40)


def relay_to_class(colour: np.ndarray) -> np.ndarray:
    """relay Cone.color (1 blue, 2 yellow, 3 orange, 4 orange large) -> class index (-1 unknown)."""
    c = np.asarray(colour, int)
    return np.where((c >= 1) & (c <= 4), c - 1, -1)


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """(720, 1280, 3) uint8 -> (3, 384, 640) float32 in 0..1 (2x2 area average, bottom pad)."""
    a = rgb.transpose(2, 0, 1).astype(np.uint16)          # channels first, then 2x2 sums in integers (fast)
    h = a[:, 0::2, 0::2] + a[:, 1::2, 0::2] + a[:, 0::2, 1::2] + a[:, 1::2, 1::2]
    out = np.zeros((3, IN_H, IN_W), np.float32)
    np.multiply(h, np.float32(0.25 / 255.0), out=out[:, : SRC_H // 2], casting="unsafe")
    return out


def half_image(rgb: np.ndarray) -> np.ndarray:
    return rgb.reshape(SRC_H // 2, 2, SRC_W // 2, 2, 3).mean(axis=(1, 3)).astype(np.uint8)


# ----------------------------------------------------------------------------------------------- dataset
def build_dataset(bag: Path, out_dir: Path, every: int = 1, vis_min: float = 0.3, min_h: float = 3.0) -> Path:
    import perception_bench as PB
    import perception_data as D
    bf, cam, mount, _, _ = PB.source_setup(bag, "hoop_real")
    imgs, ts, rows = [], [], []
    for fr in bf.frames(every, 2, need=("rgb", "depth"), t_offset=bf.camera_stamp_offset):
        lab = D.label_frame(bf.st, fr, cam, mount)
        k = len(imgs)
        for i in range(len(lab["x"])):
            box = np.asarray(lab["box"][i], float) * 0.5
            cls = int(relay_to_class([lab["colour"][i]])[0])
            if cls < 0 or box[0] < 0 or not (lab["vis"][i] >= vis_min) or box[3] - box[1] < min_h:
                continue
            rows.append((k, cls, *box, lab["r"][i], lab["vis"][i]))
        imgs.append(half_image(fr.rgb))
        ts.append(fr.t)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / f"{bag.name}.npz"
    R = np.array(rows, np.float32).reshape(-1, 8)
    np.savez_compressed(f, imgs=np.stack(imgs), t=np.array(ts), frame=R[:, 0].astype(int), cls=R[:, 1].astype(int),
                        box=R[:, 2:6], range_m=R[:, 6], vis=R[:, 7])
    print(json.dumps({"bag": bag.name, "frames": len(imgs), "boxes": int(len(R)),
                      "per_class": np.bincount(R[:, 1].astype(int), minlength=4).tolist()}), flush=True)
    return f


def load_ds(files: list[Path]):
    """-> list of (img (360, 640, 3) uint8, boxes (M, 4) half-res, cls (M,), range (M,), vis (M,))."""
    out = []
    for f in files:
        with np.load(f) as z:                 # each z[key] decompresses the whole array: read every key once
            imgs, fr, box, cls, rng_m, vis = (z[k] for k in ("imgs", "frame", "box", "cls", "range_m", "vis"))
        for k in range(len(imgs)):
            m = fr == k
            out.append((imgs[k], box[m], cls[m], rng_m[m], vis[m]))
    return out


# ----------------------------------------------------------------------------------------------- model
def make_model(width: int = 1):
    import torch
    from torch import nn

    def block(ci, co, s):
        return nn.Sequential(nn.Conv2d(ci, co, 3, s, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                             nn.Conv2d(co, co, 3, 1, 1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True))

    class ConeNet(nn.Module):
        def __init__(self):
            super().__init__()
            c = [16, 32, 64, 96, 128]
            c = [x * width for x in c]
            self.e1, self.e2, self.e3 = block(3, c[0], 2), block(c[0], c[1], 2), block(c[1], c[2], 2)
            self.e4, self.e5 = block(c[2], c[3], 2), block(c[3], c[4], 2)
            self.d4, self.d3, self.d2 = block(c[4] + c[3], c[3], 1), block(c[3] + c[2], c[2], 1), block(c[2] + c[1], 64, 1)
            self.up = nn.Upsample(scale_factor=2, mode="nearest")
            self.heat = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(64, len(CLASSES), 1))
            self.wh = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(64, 2, 1))
            self.off = nn.Sequential(nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU(inplace=True), nn.Conv2d(64, 2, 1))
            self.heat[-1].bias.data.fill_(-2.19)

        def forward(self, x):
            x1 = self.e1(x)
            x2 = self.e2(x1)
            x3 = self.e3(x2)
            x4 = self.e4(x3)
            x5 = self.e5(x4)
            y = self.d4(torch.cat([self.up(x5), x4], 1))
            y = self.d3(torch.cat([self.up(y), x3], 1))
            y = self.d2(torch.cat([self.up(y), x2], 1))
            return torch.sigmoid(self.heat(y)), self.wh(y), self.off(y)

    return ConeNet()


def targets(boxes: np.ndarray, cls: np.ndarray, max_obj: int = 128):
    """Heatmap (C, OUT_H, OUT_W), and per object: flat index, wh (out px), offset, mask."""
    heat = np.zeros((len(CLASSES), OUT_H, OUT_W), np.float32)
    ind = np.zeros(max_obj, np.int64)
    wh = np.zeros((max_obj, 2), np.float32)
    off = np.zeros((max_obj, 2), np.float32)
    msk = np.zeros(max_obj, np.float32)
    yy, xx = np.mgrid[0:OUT_H, 0:OUT_W]
    for j, (b, c) in enumerate(zip(boxes[:max_obj], cls[:max_obj])):
        w, h = (b[2] - b[0]) / STRIDE, (b[3] - b[1]) / STRIDE
        if w <= 0 or h <= 0:
            continue
        cx, cy = 0.5 * (b[0] + b[2]) / STRIDE, 0.5 * (b[1] + b[3]) / STRIDE
        ix, iy = int(min(OUT_W - 1, max(0, cx))), int(min(OUT_H - 1, max(0, cy)))
        sig = max(0.6, min(w, h) / 3.0)
        g = np.exp(-((xx - ix) ** 2 + (yy - iy) ** 2) / (2 * sig * sig))
        heat[c] = np.maximum(heat[c], g)
        ind[j], wh[j], off[j], msk[j] = iy * OUT_W + ix, (w, h), (cx - ix, cy - iy), 1.0
    return heat, ind, wh, off, msk


def augment(img: np.ndarray, boxes: np.ndarray, rng: np.random.Generator):
    """Random zoom (0.8..1.4 about a random point), horizontal flip, brightness / contrast / gamma / colour
    gains. img (360, 640, 3) uint8 -> float32 0..1 (360, 640, 3), boxes in the same pixels."""
    h, w = img.shape[:2]
    x = img.astype(np.float32) / 255.0
    b = boxes.copy()
    s = rng.uniform(0.8, 1.4)
    if abs(s - 1) > 0.02:
        nh, nw = int(h * s), int(w * s)
        yi = np.clip((np.arange(nh) / s).astype(int), 0, h - 1)
        xi = np.clip((np.arange(nw) / s).astype(int), 0, w - 1)
        z = x[yi][:, xi]
        b = b * s
        if s > 1:
            oy, ox = rng.integers(0, nh - h + 1), rng.integers(0, nw - w + 1)
            x = z[oy:oy + h, ox:ox + w]
            b = b - [ox, oy, ox, oy]
        else:
            oy, ox = rng.integers(0, h - nh + 1), rng.integers(0, w - nw + 1)
            x = np.zeros_like(x) + z.mean()
            x[oy:oy + nh, ox:ox + nw] = z
            b = b + [ox, oy, ox, oy]
        b = np.column_stack([np.clip(b[:, 0], 0, w), np.clip(b[:, 1], 0, h), np.clip(b[:, 2], 0, w),
                             np.clip(b[:, 3], 0, h)])
    if rng.random() < 0.5:
        x = x[:, ::-1]
        b = np.column_stack([w - b[:, 2], b[:, 1], w - b[:, 0], b[:, 3]])
    gain = rng.uniform(0.6, 1.6) * rng.uniform(0.9, 1.1, 3)
    x = np.clip((x - 0.5) * rng.uniform(0.7, 1.3) + 0.5, 0, 1) * gain
    x = np.clip(x, 0, 1) ** rng.uniform(0.7, 1.4)
    x = x + rng.normal(0, rng.uniform(0, 0.02), x.shape)
    return np.clip(x, 0, 1).astype(np.float32), b


def focal(pred, gt):
    import torch
    pos = gt.eq(1).float()
    neg = 1 - pos
    pred = pred.clamp(1e-4, 1 - 1e-4)
    pl = torch.log(pred) * (1 - pred) ** 2 * pos
    nl = torch.log(1 - pred) * pred ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum()
    return -(pl.sum() + nl.sum()) / torch.clamp(n, min=1.0)


def train(train_files: list[Path], out_dir: Path, epochs: int = 60, batch: int = 8, lr: float = 2e-3,
          seed: int = 0, val_files: list[Path] | None = None, device: str | None = None) -> Path:
    import torch
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    data = [d for d in load_ds(train_files) if len(d[1])]
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(data) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")
    log = []
    t0 = time.time()
    lock = Path(__file__).resolve().parents[2] / "bridge" / "recordings" / ".game.lock"
    for ep in range(epochs):
        if dev == "cuda" and lock.exists():   # lab rule: no GPU training while someone drives the game
            print(json.dumps({"stopped": "game lock taken", "epoch": ep}), flush=True)
            break
        model.train()
        order = rng.permutation(len(data))
        tot = []
        for s in range(0, len(order), batch):
            X, HM, IND, WH, OFF, MSK = [], [], [], [], [], []
            for i in order[s:s + batch]:
                img, boxes, cls, _, _ = data[i]
                x, b = augment(img, boxes, rng)
                keep = ((b[:, 2] - b[:, 0]) > 1) & ((b[:, 3] - b[:, 1]) > 2)
                xin = np.zeros((IN_H, IN_W, 3), np.float32)
                xin[: x.shape[0]] = x
                hm, ind, wh, off, msk = targets(b[keep], cls[keep])
                X.append(xin.transpose(2, 0, 1)); HM.append(hm); IND.append(ind); WH.append(wh); OFF.append(off)
                MSK.append(msk)
            X, HM, IND, WH, OFF, MSK = (torch.from_numpy(np.stack(a)).to(dev) for a in (X, HM, IND, WH, OFF, MSK))
            with torch.autocast(device_type="cuda", enabled=dev == "cuda"):
                ph, pw, po = model(X)
            ph, pw, po = ph.float(), pw.float(), po.float()
            lh = focal(ph, HM)
            bsz = X.shape[0]
            pw_ = pw.view(bsz, 2, -1).gather(2, IND.unsqueeze(1).expand(-1, 2, -1)).transpose(1, 2)
            po_ = po.view(bsz, 2, -1).gather(2, IND.unsqueeze(1).expand(-1, 2, -1)).transpose(1, 2)
            m = MSK.unsqueeze(2)
            n = torch.clamp(MSK.sum(), min=1.0)
            lw = (torch.abs(pw_ - WH) * m).sum() / n
            lo = (torch.abs(po_ - OFF) * m).sum() / n
            loss = lh + 0.1 * lw + lo
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot.append(float(loss.detach()))
        log.append({"epoch": ep, "loss": round(float(np.mean(tot)), 4), "s": round(time.time() - t0, 1)})
        if ep % 10 == 0 or ep == epochs - 1:
            print(json.dumps(log[-1]), flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "cone_cam.pt")
    onnx_path = export_onnx(model.cpu().eval(), out_dir / "cone_cam.onnx",
                            {"train": ",".join(Path(f).stem for f in train_files), "epochs": str(epochs)})
    (out_dir / "train_log.json").write_text(json.dumps(log, indent=0))
    return onnx_path


def export_onnx(model, path: Path, extra: dict | None = None, score_thr: float = 0.3) -> Path:
    import onnx
    import torch
    x = torch.zeros(1, 3, IN_H, IN_W)
    torch.onnx.export(model, x, str(path), input_names=["image"], output_names=["heat", "wh", "off"], opset_version=17,
                      dynamic_axes={"image": {0: "n"}, "heat": {0: "n"}, "wh": {0: "n"}, "off": {0: "n"}}, dynamo=False)
    m = onnx.load(str(path))
    del m.metadata_props[:]
    for k, v in {**metadata(score_thr), **(extra or {})}.items():
        e = m.metadata_props.add()
        e.key, e.value = k, str(v)
    onnx.save(m, str(path))
    return path


def metadata(score_thr: float = 0.3) -> dict:
    return {"contract": CONTRACT, "contract_version": CONTRACT_VERSION, "classes": ",".join(CLASSES),
            "input": "image", "input_hw": f"{IN_H},{IN_W}", "source_hw": f"{SRC_H},{SRC_W}",
            "resize": "area2_pad_bottom", "stride": str(STRIDE), "outputs": "heat,wh,off", "score_thr": str(score_thr)}


class ContractError(ValueError):
    pass


def decode(heat: np.ndarray, wh: np.ndarray, off: np.ndarray, thr: float = 0.3, top_k: int = 100) -> np.ndarray:
    """One image: heat (C, H, W), wh / off (2, H, W) -> (K, 6) [u0, v0, u1, v1, score, cls] in SOURCE pixels
    (1280x720)."""
    C, H, W = heat.shape
    p = np.pad(heat, ((0, 0), (1, 1), (1, 1)), constant_values=0)
    mx = np.max(np.stack([p[:, dy:dy + H, dx:dx + W] for dy in range(3) for dx in range(3)]), axis=0)
    peak = (heat >= mx) & (heat >= thr)
    c, y, x = np.nonzero(peak)
    if len(c) == 0:
        return np.zeros((0, 6), np.float32)
    s = heat[c, y, x]
    o = np.argsort(-s)[:top_k]
    c, y, x, s = c[o], y[o], x[o], s[o]
    cx, cy = (x + off[0, y, x]) * STRIDE, (y + off[1, y, x]) * STRIDE
    w, h = np.maximum(wh[0, y, x], 0) * STRIDE, np.maximum(wh[1, y, x], 0) * STRIDE
    k = SRC_W / IN_W                                       # half resolution -> source pixels
    return np.column_stack([(cx - w / 2) * k, (cy - h / 2) * k, (cx + w / 2) * k, (cy + h / 2) * k, s,
                            c]).astype(np.float32)


class CamDetector:
    """ONNX runtime wrapper; refuses a model whose contract metadata differs."""

    def __init__(self, path, providers=None, score_thr: float | None = None):
        import onnx
        import onnxruntime as ort
        meta = {e.key: e.value for e in onnx.load(str(path)).metadata_props}
        want = metadata()
        bad = [f"{k}: {meta.get(k)!r} != {v!r}" for k, v in want.items() if k != "score_thr" and meta.get(k) != v]
        if bad:
            raise ContractError(f"{path}: " + "; ".join(bad))
        self.meta = meta
        self.thr = float(score_thr if score_thr is not None else meta.get("score_thr", 0.3))
        prov = providers or [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider")
                             if p in ort.get_available_providers()]
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(str(path), so, providers=prov)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        heat, wh, off = self.sess.run(None, {"image": preprocess(rgb)[None]})
        return decode(heat[0], wh[0], off[0], self.thr)


# ----------------------------------------------------------------------------------------------- evaluation
def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(N, 4) x (M, 4) -> (N, M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ab[None, :] - inter, 1e-9)


def match_boxes(pred: np.ndarray, gt: np.ndarray, thr: float = 0.3):
    """Greedy by score: pairs (i_pred, j_gt) with IoU >= thr."""
    M = iou(pred[:, :4], gt)
    pairs, used = [], set()
    for i in np.argsort(-pred[:, 4]) if len(pred) else []:
        if M.shape[1] == 0:
            break
        js = np.argsort(-M[i])
        for j in js:
            if M[i, j] < thr:
                break
            if j not in used:
                used.add(j)
                pairs.append((int(i), int(j)))
                break
    return pairs


def evaluate(det: CamDetector, files: list[Path], iou_thr: float = 0.3, vis_min: float = 0.5) -> dict:
    """Per range bin: recall of the GT boxes (visible >= vis_min), precision of the predictions (unmatched
    predictions binned by the range their box height implies), class accuracy of the matches; latency."""
    gt_rows, pr_rows, lat = [], [], []
    for img, boxes, cls, rng_m, vis in load_ds(files):
        rgb = np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)       # back to 1280x720 for the detector input
        t1 = time.perf_counter()
        p = det(rgb)
        lat.append(1e3 * (time.perf_counter() - t1))
        g = boxes * 2.0
        pairs = match_boxes(p, g, iou_thr)
        pm = {i: j for i, j in pairs}
        gm = {j: i for i, j in pairs}
        for j in range(len(g)):
            i = gm.get(j)
            gt_rows.append((rng_m[j], vis[j], i is not None, cls[j], int(p[i, 5]) if i is not None else -1))
        for i in range(len(p)):
            j = pm.get(i)
            h = max(1.0, float(p[i, 3] - p[i, 1]))
            r_est = rng_m[j] if j is not None else 0.39 * (SRC_H / 2) / math.tan(math.radians(35)) / h
            pr_rows.append((r_est, j is not None))
    G = np.array(gt_rows, float).reshape(-1, 5)
    Pr = np.array(pr_rows, float).reshape(-1, 2)
    bins = []
    for lo, hi in zip(RANGE_EDGES[:-1], RANGE_EDGES[1:]):
        g = G[(G[:, 0] >= lo) & (G[:, 0] < hi) & (G[:, 1] >= vis_min)]
        pp = Pr[(Pr[:, 0] >= lo) & (Pr[:, 0] < hi)]
        m = g[g[:, 2] == 1]
        bins.append({"r_lo": lo, "r_hi": hi, "n_gt": int(len(g)),
                     "recall": round(float(g[:, 2].mean()), 4) if len(g) else None,
                     "precision": round(float(pp[:, 1].mean()), 4) if len(pp) else None,
                     "class_acc": round(float((m[:, 3] == m[:, 4]).mean()), 4) if len(m) else None})
    gv = G[G[:, 1] >= vis_min]
    mm = gv[gv[:, 2] == 1]
    return {"frames": len(lat), "gt": int(len(gv)), "pred": int(len(Pr)),
            "recall": round(float(gv[:, 2].mean()), 4) if len(gv) else None,
            "precision": round(float(Pr[:, 1].mean()), 4) if len(Pr) else None,
            "class_acc": round(float((mm[:, 3] == mm[:, 4]).mean()), 4) if len(mm) else None,
            "latency_ms_p50": round(float(np.median(lat)), 2), "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
            "bins": bins}


# ----------------------------------------------------------------------------------------------- fusion
def fuse(lidar_xy: np.ndarray, lidar_h: np.ndarray, cam_dets: np.ndarray, cam, iou_thr: float = 0.25,
         reject_ghosts: bool = True):
    """LiDAR detections (base_link xy, top height) + camera boxes -> (class per LiDAR detection (-1 none),
    keep mask). Each camera box goes to the LiDAR detection whose projected cone box overlaps it most; with
    reject_ghosts a LiDAR detection that loses its box to another (nearer) one on the same ray is dropped:
    the camera sees one cone there, the second LiDAR cluster is a ghost behind / in front of it."""
    from perception_color import cone_box
    n = len(lidar_xy)
    cls = np.full(n, -1)
    keep = np.ones(n, bool)
    if n == 0:
        return cls, keep
    boxes = []
    for j in range(n):
        b = cone_box(cam, lidar_xy[j], float(lidar_h[j]))
        boxes.append(b if b is not None else (-1, -1, -1, -1))
    B = np.array(boxes, float)
    valid = B[:, 0] >= 0
    if len(cam_dets) == 0:
        return cls, keep
    M = iou(B, cam_dets[:, :4])
    M[~valid] = 0
    owner = np.full(len(cam_dets), -1)
    for k in range(len(cam_dets)):
        j = int(np.argmax(M[:, k]))
        if M[j, k] >= iou_thr:
            owner[k] = j
    for k, j in enumerate(owner):
        if j >= 0 and cls[j] < 0:
            cls[j] = int(cam_dets[k, 5])
    if reject_ghosts:
        rng_ = np.hypot(lidar_xy[:, 0], lidar_xy[:, 1])
        for j in range(n):
            if cls[j] >= 0 or not valid[j]:
                continue
            k = int(np.argmax(M[j])) if M.shape[1] else -1
            # overlaps a camera box that belongs to another LiDAR detection on (nearly) the same bearing
            if k >= 0 and M[j, k] >= 0.1 and owner[k] >= 0 and owner[k] != j:
                o = owner[k]
                db = abs(math.atan2(lidar_xy[j, 1], lidar_xy[j, 0]) - math.atan2(lidar_xy[o, 1], lidar_xy[o, 0]))
                if db < math.radians(1.5) and abs(rng_[j] - rng_[o]) > 0.3:
                    keep[j] = False
    return cls, keep


def fuse_run(bag: Path, model: Path, every: int = 1, seed: int = 0, reject_ghosts: bool = True, clf=None) -> dict:
    """perception_bench.run_bag for hoop_real with the colour from the camera net and the ghost rejection; with
    `clf` (perception_color.ColourClassifier) the patch classifier colours the LiDAR detections no camera box took."""
    import perception_color as C
    import perception_bench as PB
    import perception_data as D
    import perception_eval as E
    import perception_lidar as L
    bf, cam, mount, dcfg, need = PB.source_setup(bag, "hoop_real")
    det = L.LidarConeDetector(dcfg, mount, seed)
    cd = CamDetector(model)
    rng = np.random.default_rng(seed)
    ev = E.FrameEval(sensor_xy=tuple(mount.t[:2]), fov_deg=100.0, max_range=40.0)
    lat_l, lat_c = [], []
    rows = {"t": [], "pose": [], "speed": [], "det_xy": [], "det_col": [], "det_large": [], "lat_ms": []}
    for fr in bf.frames(every, 2, need=need, t_offset=bf.camera_stamp_offset):
        scan = PB.make_scan("hoop_real", fr, cam, rng)
        t1 = time.perf_counter()
        out = det.detect(scan, twist=PB.odom_twist(fr, cam, rng))
        t2 = time.perf_counter()
        cdet = cd(fr.rgb)
        cls, keep = fuse(out.xy, out.height, cdet, cam, reject_ghosts=reject_ghosts)
        t3 = time.perf_counter()
        lat_l.append(1e3 * (t2 - t1))
        lat_c.append(1e3 * (t3 - t2))
        col = np.where(cls == 3, 2, cls)                       # perception_color classes: orange large -> orange
        if clf is not None:
            for j in np.nonzero((col < 0) & keep)[0]:
                f = C.patch_features(fr.rgb, C.cone_box(cam, out.xy[j], out.height[j]))
                if f is not None:
                    k, _ = clf.predict(f[None], min_prob=0.6)
                    col[j] = int(k[0])
        col = col[keep]
        xy = out.xy[keep]
        large = (np.asarray(out.size) == "large")[keep] if len(out) else np.zeros(0, bool)
        lab = D.label_frame(bf.st, fr, cam, mount)
        ev.add(xy, np.column_stack([lab["x"], lab["y"]]) if len(lab["x"]) else np.zeros((0, 2)), gt_vis=lab["vis"],
               det_col=col, gt_col=PB.gt_class(lab["colour"]), gt_nl=lab["n_lidar"], latency_ms=lat_l[-1] + lat_c[-1],
               gt_id=lab["idx"], t=fr.t)
        rows["t"].append(fr.t)
        rows["pose"].append((fr.pose.p[0], fr.pose.p[1], fr.pose.yaw))
        rows["speed"].append(float(np.hypot(fr.pose.v[0], fr.pose.v[1])))
        rows["det_xy"].append(xy)
        rows["det_col"].append(np.where(large, 3, col))
        rows["det_large"].append(large)
        rows["lat_ms"].append(lat_l[-1] + lat_c[-1])
    G, Dd = ev.arrays()
    name = ("hoop_fused" if reject_ghosts else "hoop_fused_noreject") + ("_clf" if clf is not None else "")
    res = {"bag": bag.name, "source": name, "ev": ev, "G": G,
           "D": Dd, "rows": rows, "sensor_xy": tuple(mount.t[:2]), "totals": E.totals(ev), "summary": E.summary(ev)}
    res["latency"] = {"lidar_ms_p50": round(float(np.median(lat_l)), 2), "camera_fuse_ms_p50": round(float(np.median(lat_c)), 2),
                      "camera_fuse_ms_p95": round(float(np.percentile(lat_c, 95)), 2)}
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "train", "eval", "fuse"])
    ap.add_argument("--bags", nargs="*", default=[])
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--data", nargs="*", default=[])
    ap.add_argument("--model", default="")
    ap.add_argument("--out", default="data/recordings/perception/cam")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--no-reject", action="store_true")
    ap.add_argument("--clf", default="", help="perception_color classifier JSON: colour for detections without a camera box")
    a = ap.parse_args(argv)
    out = Path(a.out)
    if a.cmd == "build":
        for b in a.bags:
            build_dataset(Path(b), out, every=a.every)
    elif a.cmd == "train":
        p = train([Path(f) for f in a.train], out, epochs=a.epochs)
        print("->", p)
    elif a.cmd == "eval":
        r = evaluate(CamDetector(a.model), [Path(f) for f in a.data])
        print(json.dumps({k: v for k, v in r.items() if k != "bins"}))
        for b in r["bins"]:
            print(json.dumps(b))
    elif a.cmd == "fuse":
        import perception_bench as PB
        for b in a.bags:
            clf = None
            if a.clf:
                import perception_color as C
                clf = C.ColourClassifier.load(a.clf)
            res = fuse_run(Path(b), Path(a.model), every=a.every, reject_ghosts=not a.no_reject, clf=clf)
            print(json.dumps({"bag": res["bag"], "source": res["source"], **res["totals"], **res["latency"]}), flush=True)
            PB.save_run(res, out)
            (out / f"summary_{res['bag']}_{res['source']}.json").write_text(
                json.dumps({"totals": res["totals"], "bins": res["summary"], "latency": res["latency"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
