"""Measure every retained IR model candidate in cache/ir.json against an archived prediction."""
import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from build import kept_modules, load_cfg, read_json, write_bytes_atomic
from ir_reference import LABELS, historical_scores

HISTORY = {
    "file": "01_rerankA90fam.json",
    "date": "2026-12-03",
}


def prepare(source, ir, config):
    frames = {}
    keys = {key for key in source if "/IR/" in key}
    if keys != ir["preds"].keys():
        raise ValueError("The history and the IR model output cover different frames.")
    for key in sorted(keys):
        site = ir["sites"].get(Path(key).stem, "old")
        quads = [q for _, q in kept_modules(key, ir["preds"][key], site, config)]
        frames[key] = {"max_iou": historical_scores(quads, source[key]).tolist()}
    return {"history": HISTORY, "columns": list(LABELS), "frames": frames}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help=HISTORY["file"])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    result = prepare(json.loads(raw), read_json(ROOT / "cache/ir.json"), load_cfg(ROOT / "config/v5.json"))
    encoded = json.dumps(result, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if args.out.suffix == ".gz":
        encoded = gzip.compress(encoded, mtime=0)
    write_bytes_atomic(args.out, encoded)
