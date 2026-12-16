import argparse
import json
import os
import sys
from collections import defaultdict
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np
from shapely.geometry import Polygon
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from build import kept_modules, load_cfg, read_json
from common import DATA, key_parts
SCALE = 0.5

def iou(a, b):
    a, b = (Polygon(a).buffer(0), Polygon(b).buffer(0))
    if not a.intersects(b):
        return 0.0
    i = a.intersection(b).area
    return i / (a.area + b.area - i)

def short_side(q):
    q = np.asarray(q, float)
    d = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
    return min((d[0] + d[2]) / 2, (d[1] + d[3]) / 2)

def orb_features(key):
    path = os.path.join(DATA, key)
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise OSError(f'Cannot read test image: {path}')
    g = cv2.resize(g, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    kp, des = cv2.ORB_create(nfeatures=3000).detectAndCompute(g, None)
    return (key, np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32), des)

def homography(fa, fb, min_inliers):
    (pa, da), (pb, db) = (fa, fb)
    if da is None or db is None or len(da) < 20 or (len(db) < 20):
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < min_inliers:
        return None
    H, inl = cv2.findHomography(pa[[g.queryIdx for g in good]], pb[[g.trainIdx for g in good]], cv2.RANSAC, 3.0)
    if H is None or int(inl.sum()) < min_inliers:
        return None
    S = np.diag([SCALE, SCALE, 1.0])
    H = np.linalg.inv(S) @ H @ S
    sx = np.sqrt(abs(np.linalg.det(H[:2, :2])))
    return H if 0.8 < sx < 1.25 else None
G = {}

def frame_votes(ka):
    """(ka, [(kb, module index)]) for every seed crack of frame ka projected into each near-duplicate frame kb."""
    cv2.setNumThreads(1)
    kept, panel, feats, args = (G['kept'], G['panel'], G['feats'], G['args'])
    out = []
    for kb in G['keys']:
        if kb == ka or not kept[kb] or abs(panel[kb] / max(panel[ka], 1e-06) - 1) > args.size_tol:
            continue
        H = homography(feats[ka], feats[kb], args.min_inliers)
        if H is None:
            continue
        for qa in G['seeds_by'][ka]:
            qb = cv2.perspectiveTransform(np.float32(qa)[None], H)[0]
            if abs(short_side(qb) / short_side(qa) - 1) > 0.15:
                continue
            ious = [iou(q, qb) for _, q in kept[kb]]
            best = int(np.argmax(ious))
            if ious[best] >= 0.5:
                out.append((kb, best))
    return (ka, out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--sites', required=True)
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cap', type=int, default=2)
    ap.add_argument('--min-votes', type=int, default=2)
    ap.add_argument('--min-inliers', type=int, default=40)
    ap.add_argument('--size-tol', type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--cls', required=True)
    ap.add_argument('--strong', type=float, default=0.9)
    ap.add_argument('--weak', type=float, default=0.5)
    args = ap.parse_args()
    d = read_json(args.pred)
    sites = read_json(args.sites)['sites']
    cfg = load_cfg(args.config)
    keys = sorted((k for k in d['preds'] if key_parts(k)[1] == 'EO' and sites.get(key_parts(k)[2]) == 'old'))
    kept = {k: kept_modules(k, d['preds'][k], 'old', cfg) for k in keys}
    P = read_json(args.cls)
    for k in keys:
        ps = P[k] if kept[k] else P.get(k, [])
        if len(ps) != len(kept[k]):
            raise ValueError(f'Classifier input order or module count differs for {k}')
        for (r, _), p in zip(kept[k], ps):
            r['a'], r['a_rs'], r['p_cls'] = (0.0, 0.0, p)
    seeds = [(k, q) for k in keys for r, q in kept[k] if r['p_cls'] >= args.weak]
    print(f'{len(keys)} old-site EO frames; {len(seeds)} seed cracks in {len({k for k, _ in seeds})} frames', flush=True)
    panel = {k: float(np.median([short_side(q) for _, q in kept[k]])) if kept[k] else 0.0 for k in keys}
    with ProcessPoolExecutor(args.workers) as ex:
        feats = {k: (p, des) for k, p, des in ex.map(orb_features, keys, chunksize=8)}
    seeds_by = defaultdict(list)
    for k, q in seeds:
        seeds_by[k].append(q)
    G.update(kept=kept, panel=panel, feats=feats, seeds_by=seeds_by, args=args, keys=keys)
    votes = defaultdict(set)
    with multiprocessing.get_context('fork').Pool(args.workers) as pool:
        for ka, out in pool.imap_unordered(frame_votes, sorted(seeds_by)):
            for kb, i in out:
                votes[kb, i].add(ka)
    added = strong = confirmed = 0
    for k in keys:
        cand = []
        for i, (r, _) in enumerate(kept[k]):
            n = len(votes.get((k, i), ()))
            if r['p_cls'] >= args.strong:
                cand.append((2, r['p_cls'], r, 'strong'))
            elif r['p_cls'] >= args.weak and n >= args.min_votes:
                cand.append((1, r['p_cls'], r, 'confirmed'))
            elif n >= args.min_votes + 1:
                cand.append((0, r['p_cls'], r, 'propagated'))
        for _, _, r, why in sorted(cand, key=lambda t: (-t[0], -t[1]))[:args.cap]:
            r['a'] = 1.0
            r['why'] = why
            strong += why == 'strong'
            confirmed += why == 'confirmed'
            added += why == 'propagated'
    print(f'cracks: {strong} strong (p>={args.strong}), {confirmed} weak confirmed by >= {args.min_votes} other views, {added} propagated (>= {args.min_votes + 1} views)', flush=True)
    json.dump(d, open(args.out, 'w'))
    print('wrote', args.out)
if __name__ == '__main__':
    main()
