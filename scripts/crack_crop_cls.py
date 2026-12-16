import argparse
import csv
import glob
import json
import os
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from build import kept_modules, load_cfg  # noqa: E402
from common import DATA, key_parts, test_keys  # noqa: E402


W, H = 96, 144
MEAN = np.float32([0.485, 0.456, 0.406]) * 255
STD = np.float32([0.229, 0.224, 0.225]) * 255


def _portrait(quad):
    """Corners tl, tr, br, bl of the module's min-area rectangle with the long side vertical."""
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(quad, np.float32)))
    s, d = box.sum(1), np.diff(box, axis=1).ravel()
    tl, br, tr, bl = box[np.argmin(s)], box[np.argmax(s)], box[np.argmin(d)], box[np.argmax(d)]
    src = np.array([tl, tr, br, bl], np.float32)
    if np.linalg.norm(tr - tl) > np.linalg.norm(bl - tl):
        src = np.array([tr, br, bl, tl], np.float32)
    return src


def quad4(points):
    p = np.float32(points)
    return p if len(p) == 4 else cv2.boxPoints(cv2.minAreaRect(p)).astype(np.float32)


def crop(img, quad):
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(_portrait(np.float32(quad)), dst), (W, H),
                               flags=cv2.INTER_AREA)


def to_tensor(crops):
    x = (np.stack(crops)[..., ::-1].astype(np.float32) - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2).copy())


def augment(c):
    if random.random() < 0.5: c = c[:, ::-1]
    if random.random() < 0.5: c = c[::-1, :]
    if random.random() < 0.7:                     # resolution jitter: the test panel is half the training scale
        f = random.uniform(0.35, 1.0)
        c = cv2.resize(cv2.resize(c, (max(8, int(W * f)), max(8, int(H * f))), interpolation=cv2.INTER_AREA),
                       (W, H), interpolation=cv2.INTER_LINEAR)
    c = c.astype(np.float32) * random.uniform(0.8, 1.2) + random.uniform(-20, 20)
    return np.clip(c, 0, 255).astype(np.uint8)


def train(args):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)

    groups = {r[0]: r[1] for r in csv.reader(open(os.path.join(DATA, "supplement", "train_groups.csv")))}
    X, y, g = [], [], []
    for p in sorted(glob.glob(os.path.join(DATA, "train", "EO", "label", "*.json"))):
        stem = os.path.basename(p)[:-5]
        sh = json.load(open(p))["shapes"]
        img = cv2.imread(os.path.join(DATA, "train", "EO", "image", stem + ".jpg"))
        pos = [quad4(s["points"]) for s in sh if s["label"] == "crack" and len(s["points"]) >= 4]
        neg = [quad4(s["points"]) for s in sh if s["label"] == "solar_panel" and len(s["points"]) >= 4]
        random.shuffle(neg)
        for q in pos:
            X.append(crop(img, q)); y.append(1); g.append(groups.get(stem, "?"))
        for q in neg[:args.neg_per_frame * (3 if pos else 1)]:   # more negatives from crack frames: same look
            X.append(crop(img, q)); y.append(0); g.append(groups.get(stem, "?"))
    y = np.array(y)
    print(f"training crops: {len(y)} ({int(y.sum())} crack; G01 {sum(1 for gi, yi in zip(g, y) if gi == 'G01' and yi)})",
          flush=True)

    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(512, 2)
    net = net.to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=args.epochs * ((len(y) + 63) // 64))
    lossf = nn.CrossEntropyLoss(weight=torch.tensor([1.0, float((len(y) - y.sum()) / y.sum())], dtype=torch.float32, device=args.device))
    idx = np.arange(len(y))
    for ep in range(args.epochs):
        net.train(); np.random.shuffle(idx); tot = 0.0
        for s in range(0, len(idx), 64):
            b = idx[s:s + 64]
            xb = to_tensor([augment(X[i]) for i in b]).to(args.device)
            loss = lossf(net(xb), torch.from_numpy(y[b]).to(args.device))
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += float(loss) * len(b)
        print(f"epoch {ep + 1}/{args.epochs} loss {tot / len(idx):.4f}", flush=True)

    torch.save(net.state_dict(), args.weights)


def predict(args):
    net = torchvision.models.resnet18(weights=None)
    net.fc = nn.Linear(512, 2)
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    net = net.to(args.device).eval()
    d = json.load(open(args.eo))
    sites = json.load(open(args.sites))["sites"]
    cfg = load_cfg(args.config)
    out = {}
    for key in test_keys():
        if key_parts(key)[1] != "EO" or sites.get(key_parts(key)[2]) != "old":
            continue
        kept = kept_modules(key, d["preds"].get(key, []), "old", cfg)
        if not kept:
            continue
        img = cv2.imread(os.path.join(DATA, key))
        with torch.no_grad():
            pr = torch.softmax(net(to_tensor([crop(img, q) for _, q in kept]).to(args.device)), 1)[:, 1]
        out[key] = [round(float(v), 4) for v in pr.cpu()]
    json.dump(out, open(args.out, "w"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train","predict"])
    ap.add_argument("--weights", default="weights/crack.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--neg-per-frame", type=int, default=10)
    ap.add_argument("--eo", default="work/eo.json")
    ap.add_argument("--sites", default="work/ir.json")
    ap.add_argument("--config", default="config/v5.json")
    ap.add_argument("--out", default="work/crack.json")
    args = ap.parse_args()
    if args.mode == "train":
        train(args)
    else:
        predict(args)
