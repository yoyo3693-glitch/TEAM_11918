import argparse
import csv
import gzip
import json
import tempfile
from pathlib import Path
import cv2
import numpy as np
from shapely.geometry import Polygon
from common import key_parts, offset_quad, order_quad, scale_quad
from ir_reference import LABELS, read_scores, transfer_scores

ROOT = Path(__file__).resolve().parents[1]

def load_cfg(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _quad(rec, mod, cfg):
    q = rec["q"].get(cfg["quad"][mod]) or next(iter(rec["q"].values()))
    q = np.asarray(q, dtype=np.float64)
    q = offset_quad(q, cfg["offset"][mod])
    return scale_quad(q, cfg["scale"][mod])


def _dedup(objs, thr):
    """Drop a box overlapping an earlier (higher-scoring) box of the same label at IoU >= thr."""
    kept, polys = [], []
    for o in objs:
        p = Polygon(o["points"])
        if not p.is_valid:
            p = p.buffer(0)
        dup = False
        for o2, p2 in polys:
            if o2["label"] == o["label"] and p.intersects(p2):
                i = p.intersection(p2).area
                if i / (p.area + p2.area - i) >= thr:
                    dup = True
                    break
        if not dup:
            kept.append(o)
            polys.append((o, p))
    return kept


def _bilinear(q, u0, u1, v0, v1):
    tl, tr, br, bl = q
    pt = lambda u, v: (1 - u) * (1 - v) * tl + u * (1 - v) * tr + u * v * br + (1 - u) * v * bl
    return np.array([pt(u0, v0), pt(u1, v0), pt(u1, v1), pt(u0, v1)])


def lattice_split(kept, p):
    """Far views where the model merged several modules into one box: when a box is >= min_ratio times the
    frame's typical module (ref_pct percentile of the areas) and its sides are close to whole multiples of
    the single modules' sides, cut it into that grid."""
    if len(kept) < 4:
        return kept
    rects = [cv2.minAreaRect(np.asarray(q, np.float32)) for _, q in kept]
    areas = np.array([w * h for _, (w, h), _ in rects])
    ref = float(np.percentile(areas, p["ref_pct"]))
    if ref ** 0.5 > p.get("max_ref_side", 1e9):
        return kept
    single = [i for i in range(len(kept)) if areas[i] <= 1.4 * ref]
    if len(single) < 3:
        return kept
    sw = float(np.median([min(rects[i][1]) for i in single]))
    lw = float(np.median([max(rects[i][1]) for i in single]))
    out = []
    for i, (r, q) in enumerate(kept):
        if areas[i] < p["min_ratio"] * ref:
            out.append((r, q))
            continue
        qq = order_quad(q)
        W = (np.linalg.norm(qq[1] - qq[0]) + np.linalg.norm(qq[2] - qq[3])) / 2
        H = (np.linalg.norm(qq[3] - qq[0]) + np.linalg.norm(qq[2] - qq[1])) / 2
        best = None
        for mw, mh in ((sw, lw), (lw, sw)):
            nc, nr = W / mw, H / mh
            rc, rr = max(1, int(round(nc))), max(1, int(round(nr)))
            err = max(abs(nc - rc), abs(nr - rr))
            if rc * rr >= 2 and err <= p["tol"] and (best is None or err < best[0]):
                best = (err, rc, rr)
        if best is None:
            out.append((r, q))
            continue
        _, rc, rr = best
        out += [(r, _bilinear(qq, b / rc, (b + 1) / rc, a / rr, (a + 1) / rr)) for a in range(rr) for b in range(rc)]
    return out


def kept_modules(key, recs, site, cfg):
    _, mod, _ = key_parts(key)
    t = cfg["eo_conf"] if mod == "EO" else cfg["ir_conf"] if site == "old" else cfg["ir_conf_new"]
    kept = [(r, _quad(r, mod, cfg)) for r in sorted(recs, key=lambda r: -max(r["s"], r["a"]))
            if max(r["s"], r["a"]) >= t]
    lat = cfg.get("lattice")
    return lattice_split(kept, lat) if lat and mod in lat.get("mods", ("IR", "EO")) else kept

def read_json(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def write_bytes_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build(eo, ir, cfg, reference, keys):
    if reference.get("columns") != list(LABELS):
        raise ValueError("Expected a two-column IoU reference from scripts/prepare_reference.py")
    anchor_ir = None
    submission = {}
    for key in keys:
        _, modality, stem = key_parts(key)
        records = eo["preds"] if modality == "EO" else ir["preds"]
        site = ir["sites"].get(stem, "old")
        objects = []
        kept = kept_modules(key, records.get(key, []), site, cfg)
        if modality == "IR":
            # Each candidate takes the scores of the best-overlapping original candidate in cache/ir.json.
            if anchor_ir is None:
                anchor_ir = read_json(ROOT / "cache/ir.json")
            anchor_site = anchor_ir["sites"].get(stem, "old")
            anchors = [q for _, q in kept_modules(key, anchor_ir["preds"][key], anchor_site, cfg)]
            rows = read_scores(reference["frames"][key], len(anchors), key)
            scores = transfer_scores([quad for _, quad in kept], anchors, rows, cfg["reference_iou"])
        for index, (record, quad) in enumerate(kept):
            labels = ["solar_panel"]
            if modality == "EO":
                cb = cfg["crack_border"]
                t, tr = cfg["crack_conf"], cfg["crack_rs_conf"]
                if (quad[:, 0].min() < cb["margin"] or quad[:, 1].min() < cb["margin"]
                        or quad[:, 0].max() > 1920 - cb["margin"] or quad[:, 1].max() > 1080 - cb["margin"]):
                    t, tr = max(t, cb["min_conf"]), max(tr, cb["min_conf"])
                if site == "old" and (record["a"] >= t or record.get("a_rs", 0) >= tr):
                    labels = ["crack"]
            elif scores[index, 0] >= cfg["reference_iou"]:
                labels = ["hotspot"]
                if scores[index, 1] >= cfg["reference_iou"]:
                    labels.append("solar_panel")
            points = [[round(float(x), 2), round(float(y), 2)] for x, y in quad]
            for label in labels:
                obj = {"label": label, "points": points}
                if label in cfg["reasons"]:
                    obj["reason"] = cfg["reasons"][label]
                objects.append(obj)
        submission[key] = _dedup(objects, cfg["dedup_iou"])
    return submission


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eo", required=True)
    ap.add_argument("--ir", required=True)
    ap.add_argument("--reference", type=Path, default=ROOT / "resources/ir_reference.json")
    ap.add_argument("--out", type=Path, default=ROOT/"submission_v5.json")
    args = ap.parse_args()
    with (ROOT/"resources/test_images.csv").open(encoding="utf-8") as f:
        keys = [r["filename"] for r in csv.DictReader(f)]
    result = build(read_json(args.eo), read_json(args.ir), load_cfg(ROOT/"config/v5.json"),
                   read_json(args.reference), keys)
    encoded = json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    print(args.out, len(encoded))
    write_bytes_atomic(args.out, encoded)
