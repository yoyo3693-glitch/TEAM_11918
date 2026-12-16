import csv
import glob
import json
import os

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("SOLAR_DATA", os.path.join(ROOT, "data"))
WORK = os.path.join(ROOT, "work")

# Held-out groups for honest tuning: G01 (close-ups with cracks), G03 (hotspots), G09 (far views).
VAL_GROUPS = ("G01", "G03", "G09")
CLASSES = {"EO": ("solar_panel", "crack"), "IR": ("solar_panel", "hotspot")}


# ---------------------------------------------------------------- data
def load_groups():
    with open(os.path.join(DATA, "supplement", "train_groups.csv"), encoding="utf-8") as f:
        return {r["frame_id"]: r["group"] for r in csv.DictReader(f)}


def train_stems():
    return sorted(os.path.basename(p)[:-5] for p in glob.glob(os.path.join(DATA, "train", "EO", "label", "*.json")))


def split_stems(split):
    """'val': (stems outside VAL_GROUPS, stems in VAL_GROUPS); 'full': (all stems, stems in VAL_GROUPS)."""
    groups = load_groups()
    stems = train_stems()
    val = [s for s in stems if groups.get(s) in VAL_GROUPS]
    if split == "val":
        return [s for s in stems if groups.get(s) not in VAL_GROUPS], val
    if split == "full":
        return stems, val
    raise ValueError(split)


def load_label(mod, stem):
    with open(os.path.join(DATA, "train", mod, "label", stem + ".json"), encoding="utf-8") as f:
        d = json.load(f)
    shapes = [(s["label"], [[float(x), float(y)] for x, y in s["points"]], s.get("reason")) for s in d["shapes"]]
    return shapes, (int(d["imageHeight"]), int(d["imageWidth"]))


def image_path(part, mod, stem):
    return os.path.join(DATA, part, mod, "image", stem + ".jpg")


def test_keys():
    with open(os.path.join(ROOT, "resources", "test_images.csv"), encoding="utf-8-sig", newline="") as f:
        return [r["filename"] for r in csv.DictReader(f)]


def key_parts(key):
    """'test/IR/image/test_001.jpg' -> ('test', 'IR', 'test_001')."""
    part, mod, _, name = key.split("/")
    return part, mod, name[:-4]


# ---------------------------------------------------------------- images
def colourfulness(img_bgr):
    im = img_bgr.astype(np.int16)
    return float((np.abs(im[..., 2] - im[..., 1]) + np.abs(im[..., 1] - im[..., 0])).mean())


def is_new_site_ir(img_bgr, thr=3.0):
    """Training IR is grey; 200 test scenes come from a site whose IR is a colour palette."""
    return colourfulness(img_bgr) > thr


def gray3(img_bgr):
    g = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return cv2.merge([g, g, g])


def nonblack(img_bgr, thr=18):
    """Everything outside the annotated modules is painted black (dataset de-identification)."""
    return img_bgr.max(axis=2) > thr


# ---------------------------------------------------------------- geometry
def order_quad(q):
    """4 points clockwise on screen (y down), starting at the top-left-most corner."""
    q = np.asarray(q, dtype=np.float64)
    c = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


def poly_area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _intersect(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    a = np.array([d1, -d2]).T
    if abs(np.linalg.det(a)) < 1e-9:
        return None
    t = np.linalg.solve(a, p2 - p1)
    return p1 + t[0] * d1


def offset_quad(q, px):
    """Move every edge of a convex quad outward by px (negative: inward)."""
    if not px:
        return q
    q = order_quad(q)
    c = q.mean(0)
    lines = []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        d = (b - a) / (np.linalg.norm(b - a) + 1e-12)
        n = np.array([d[1], -d[0]])
        if np.dot(n, a - c) < 0:
            n = -n
        lines.append((a + n * px, d))
    out = [_intersect(lines[i - 1], lines[i]) for i in range(4)]
    return q if any(o is None for o in out) else np.array(out)


def scale_quad(q, f):
    if f == 1.0:
        return q
    c = q.mean(0)
    return c + (q - c) * f


def _seg_dist(p, a, b):
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def quad_from_mask(mask, method="lines", expand=0.5):
    """Instance mask -> 4 corners. 'rect': minimum-area rectangle; 'lines': a line fitted to each side
    (corners excluded), so perspective trapezoids keep their shape. Contours run through boundary-pixel
    centres, so the result is pushed out by `expand` px to reach the pixel edges."""
    m = mask.astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < 12:
        return None
    rect = cv2.minAreaRect(c)
    box = order_quad(cv2.boxPoints(rect))
    if method == "rect":
        return offset_quad(box, expand)
    pts = c[:, 0, :].astype(np.float64)
    segs = [(box[i], box[(i + 1) % 4]) for i in range(4)]
    side = np.argmin(np.stack([_seg_dist(pts, a, b) for a, b in segs], 1), 1)
    lines = []
    for i, (a, b) in enumerate(segs):
        p = pts[side == i]
        ab = b - a
        n2 = float(ab @ ab)
        if n2 < 9 or len(p) < 4:
            return offset_quad(box, expand)
        t = ((p - a) @ ab) / n2
        p = p[(t > 0.15) & (t < 0.85)]
        if len(p) < 3:
            return offset_quad(box, expand)
        vx, vy, x0, y0 = cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((np.array([x0, y0], dtype=np.float64), np.array([vx, vy], dtype=np.float64)))
    q = [_intersect(lines[i - 1], lines[i]) for i in range(4)]
    if any(x is None for x in q):
        return offset_quad(box, expand)
    q = np.array(q)
    if np.max(np.linalg.norm(q - box, axis=1)) > 0.25 * max(min(rect[1]), 4.0):
        return offset_quad(box, expand)
    qa = abs(poly_area(q))
    if not (0.8 * area < qa < 1.3 * area + 20):
        return offset_quad(box, expand)
    return offset_quad(order_quad(q), expand)
