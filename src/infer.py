import argparse
import json
import os

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from common import (DATA, gray3, image_path, is_new_site_ir, key_parts, nonblack, order_quad, quad_from_mask,
                    split_stems, test_keys)


def items_for(part, mod):
    if part == "test":
        return [(k, os.path.join(DATA, k)) for k in test_keys() if key_parts(k)[1] == mod]
    _, val = split_stems("val")
    return [(f"train/{mod}/image/{s}.jpg", image_path("train", mod, s)) for s in val]


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def detections(res, flip, w, h):
    """-> (xyxy, conf, cls, masks) of one result, mapped back from a flipped input ('', 'h', 'v', 'hv')."""
    if res.masks is None or len(res.boxes) == 0:
        return None
    xyxy = res.boxes.xyxy.cpu().numpy().copy()
    masks = res.masks.data
    if "h" in flip:
        xyxy[:, [0, 2]] = w - xyxy[:, [2, 0]]
        masks = torch.flip(masks, dims=[2])
    if "v" in flip:
        xyxy[:, [1, 3]] = h - xyxy[:, [3, 1]]
        masks = torch.flip(masks, dims=[1])
    return xyxy, res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int), masks


def modules(det, img, nb):
    if det is None:
        return []
    xyxy, conf, cls, masks = det
    h, w = img.shape[:2]
    groups = []
    for i in np.argsort(-conf):
        hit = next((g for g in groups if box_iou(xyxy[i], xyxy[g["best"]]) >= 0.6), None)
        if hit is None:
            hit = {"best": int(i), "sc": [0.0, 0.0]}
            groups.append(hit)
        hit["sc"][cls[i]] = max(hit["sc"][cls[i]], float(conf[i]))
    out = []
    for g in groups:
        i = g["best"]
        x0, y0, x1, y1 = xyxy[i]
        x0, y0 = max(int(x0) - 6, 0), max(int(y0) - 6, 0)
        x1, y1 = min(int(np.ceil(x1)) + 6, w), min(int(np.ceil(y1)) + 6, h)
        mk = (masks[i, y0:y1, x0:x1] > 0.5).cpu().numpy()
        if mk.sum() < 12:
            continue
        mk_nb = mk & nb[y0:y1, x0:x1]
        rec = {"s": round(g["sc"][0], 4), "a": round(g["sc"][1], 4), "area": int(mk.sum()),
               "nbf": round(float(mk_nb.sum()) / float(mk.sum()), 4),
               "box": [round(float(v), 2) for v in xyxy[i]], "q": {}}
        for name, mm, meth in (("rect", mk_nb, "rect"), ("lines", mk_nb, "lines"),
                               ("rect_raw", mk, "rect"), ("lines_raw", mk, "lines")):
            q = quad_from_mask(mm, meth)
            if q is not None:
                rec["q"][name] = [[float(x) + x0, float(y) + y0] for x, y in q]
        if rec["q"]:
            out.append(rec)
    return out


def _align(q, ref):
    """Cyclic shift of clockwise corners q that best matches ref."""
    q = order_quad(q)
    return min((np.roll(q, s, axis=0) for s in range(4)), key=lambda c: float(np.abs(c - ref).sum()))


def merge_views(base, others, min_iou=0.7):
    for rec in base:
        matched = []
        for view in others:
            best = max(view, key=lambda r: box_iou(rec["box"], r["box"]), default=None)
            if best is not None and box_iou(rec["box"], best["box"]) >= min_iou:
                matched.append(best)
        rec["nv"] = 1 + len(matched)
        for name, q in rec["q"].items():
            ref = order_quad(np.asarray(q))
            qs = [ref] + [_align(np.asarray(m["q"][name]), ref) for m in matched if name in m["q"]]
            rec["q"][name] = np.mean(qs, axis=0).tolist()
    return base


def run_views(model, inp, img, flips, args):
    """Records for one model input (plus flips), outlines in the coordinates of `inp`/`img` (same size)."""
    h, w = img.shape[:2]
    views = [inp[:, ::-1] if f == "h" else inp[::-1] if f == "v" else inp[::-1, ::-1] if f == "hv" else inp
             for f in flips]
    res = model.predict([np.ascontiguousarray(v) for v in views], imgsz=args.imgsz, conf=args.conf, iou=0.6,
                        agnostic_nms=False, retina_masks=True, max_det=600, half=args.device != "cpu",
                        verbose=False, device=args.device)
    nb = nonblack(img)
    mods = [modules(detections(r, f, w, h), img, nb) for r, f in zip(res, flips)]
    return merge_views(mods[0], mods[1:]) if len(mods) > 1 else mods[0]


def zoom_pass(model, inp, img, flips, args, zmax):
    """Far views: the labelled modules fill only part of the frame (the rest is black). Crop that part and
    upscale it so the modules reach the size range the model was trained on; outlines are mapped back."""
    ys, xs = np.nonzero(nonblack(img))
    if len(xs) < 50:
        return None
    h, w = img.shape[:2]
    x0, y0 = max(int(xs.min()) - 8, 0), max(int(ys.min()) - 8, 0)
    x1, y1 = min(int(xs.max()) + 9, w), min(int(ys.max()) + 9, h)
    base = args.imgsz / max(w, h)
    z = min(args.imgsz / max(x1 - x0, y1 - y0), zmax)
    if z < 1.3 * base:
        return None
    up = lambda a: cv2.resize(np.ascontiguousarray(a[y0:y1, x0:x1]), None, fx=z, fy=z, interpolation=cv2.INTER_CUBIC)
    recs = run_views(model, up(inp), up(img), flips, args)
    for r in recs:
        r["q"] = {k: [[x / z + x0, y / z + y0] for x, y in v] for k, v in r["q"].items()}
        r["box"] = [r["box"][0] / z + x0, r["box"][1] / z + y0, r["box"][2] / z + x0, r["box"][3] / z + y0]
        r["area"] = int(round(r["area"] / (z * z)))
        r["zoom"] = round(z, 3)
    return recs


def round_rec(rec):
    rec["q"] = {k: [[round(x, 3), round(y, 3)] for x, y in v] for k, v in rec["q"].items()}
    return rec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mod", choices=["IR", "EO"], required=True)
    ap.add_argument("--part", choices=["val", "test"], required=True)
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tta", action="store_true", help="add h, v, hv flips and average the outlines")
    ap.add_argument("--zoom", type=float, default=0.0,
                    help="max zoom (x native) of the far-view pass on the non-black crop; 0 = off (IR 6, EO 3)")
    ap.add_argument("--limit", type=int, default=0, help="first N images only (smoke test)")
    ap.add_argument("--keys-file", help="only these image keys (one per line)")
    ap.add_argument("--device", default="0", help="GPU index or cpu")
    args = ap.parse_args()
    model = YOLO(args.weights)
    flips = ["", "h", "v", "hv"] if args.tta else [""]
    preds, sites, n_zoom = {}, {}, 0
    items = items_for(args.part, args.mod)
    if args.keys_file:
        wanted = set(open(args.keys_file).read().split())
        items = [it for it in items if it[0] in wanted]
    if args.limit:
        items = items[:args.limit]
    for n, (key, path) in enumerate(items):
        img = cv2.imread(path)
        if img is None:
            raise OSError(f"Cannot read test image: {path}")
        new = args.mod == "IR" and is_new_site_ir(img)
        if args.mod == "IR":
            sites[key_parts(key)[2]] = "new" if new else "old"
        inp = gray3(img) if new else img
        recs = run_views(model, inp, img, flips, args)
        if args.zoom:
            zr = zoom_pass(model, inp, img, flips, args, args.zoom)
            conf_n = lambda rs: sum(1 for r in rs if max(r["s"], r["a"]) >= 0.5)
            if zr is not None and conf_n(zr) >= conf_n(recs):
                recs = zr
                n_zoom += 1
        preds[key] = [round_rec(r) for r in recs]
        if n % 100 == 0:
            print(f"{n}/{len(items)} {key}: {len(preds[key])} modules", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"preds": preds, "sites": sites}, f)
    print("wrote", args.out, sum(len(v) for v in preds.values()), "modules;", n_zoom, "frames from the zoom pass")
