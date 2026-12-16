import argparse
import os

import yaml

from common import CLASSES, WORK, image_path, load_label, split_stems


def write_dataset(mod, split):
    train, val = split_stems(split)
    base = os.path.join(WORK, "yolo", f"{mod}_{split}")
    names = CLASSES[mod]
    counts = {n: 0 for n in names}
    for part, stems in (("train", train), ("val", val)):
        idir = os.path.join(base, "images", part)
        ldir = os.path.join(base, "labels", part)
        os.makedirs(idir, exist_ok=True)
        os.makedirs(ldir, exist_ok=True)
        for s in stems:
            dst = os.path.join(idir, s + ".jpg")
            if not os.path.lexists(dst):
                os.symlink(image_path("train", mod, s), dst)
            shapes, (h, w) = load_label(mod, s)
            lines = []
            for lab, pts, _ in shapes:
                if lab not in names or len(pts) < 3:
                    continue
                xy = []
                for x, y in pts:
                    xy += [min(max(x / w, 0.0), 1.0), min(max(y / h, 0.0), 1.0)]
                lines.append(f"{names.index(lab)} " + " ".join(f"{v:.6f}" for v in xy))
                if part == "train":
                    counts[lab] += 1
            with open(os.path.join(ldir, s + ".txt"), "w") as f:
                f.write("\n".join(lines) + ("\n" if lines else ""))
    with open(os.path.join(base, "data.yaml"), "w") as f:
        yaml.safe_dump({"path": base, "train": "images/train", "val": "images/val",
                        "names": {i: n for i, n in enumerate(names)}}, f)
    print(f"{mod}_{split}: train {len(train)} frames {counts}, val {len(val)} frames -> {base}/data.yaml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "full"], required=True)
    args = ap.parse_args()
    for mod in ("IR", "EO"):
        write_dataset(mod, args.split)
