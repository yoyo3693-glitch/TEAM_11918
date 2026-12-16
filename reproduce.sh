#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-$PWD/work/ultralytics}"
export SOLAR_DATA="${SOLAR_DATA:-$PWD/data}"
gpu_py="${MODEL_PYTHON:-python3}"
cpu_py="${GEOMETRY_PYTHON:-python3}"
mode="${1:-images}"
if [[ "$mode" == train ]]; then
    output="${2:-work/retrained/submission.json}"
else
    output="${2:-submission_v5.json}"
fi
weights=weights
eo=work/eo.json
ir=work/ir.json
scores=resources/crack_scores.json
case "$mode" in
    cpu) eo=cache/eo.json; ir=cache/ir.json ;;
    images|models|finish|train) ;;
    *) echo 'Usage: bash reproduce.sh {images|cpu|models|finish|train} [output.json]' >&2; exit 2 ;;
esac
if [[ ! -d "$SOLAR_DATA/test/EO/image" ]]; then
    echo 'Set SOLAR_DATA to the official dataset root containing test/EO/image.' >&2
    exit 2
fi
mkdir -p work
if [[ "$mode" == train ]]; then
    "$gpu_py" src/prep_yolo.py --split val
    "$gpu_py" src/prep_yolo.py --split full
    "$gpu_py" src/train.py --mod IR --split full --imgsz 1280 --batch 8 --epochs 40 --val 0
    "$gpu_py" src/train.py --mod EO --split val --imgsz 1920 --batch 4 --epochs 40 --val 0
    "$gpu_py" src/train.py --mod EO --split full --imgsz 1920 --batch 4 --epochs 15 --close-mosaic 5 --stop-after 3 --val 0 --name EO_full_ep3 --model runs/EO_val_l1920/weights/last.pt
    "$gpu_py" src/train.py --mod EO --split full --imgsz 1920 --batch 4 --epochs 10 --close-mosaic 5 --val 0 --name EO_full_ep10 --model runs/EO_full_ep3/weights/last.pt
    weights=work/retrained
    mkdir -p "$weights"
    cp runs/IR_full_l1280/weights/last.pt "$weights/ir.pt"
    cp runs/EO_full_ep10/weights/last.pt "$weights/eo.pt"
    export TORCH_HOME="$PWD/work/torch"
    mkdir -p "$TORCH_HOME/hub/checkpoints"
    ln -sf "$PWD/weights/resnet18-f37072fd.pth" "$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth"
    "$gpu_py" scripts/crack_crop_cls.py train --weights "$weights/crack.pt"
    eo="$weights/eo.json"
    ir="$weights/ir.json"
    scores="$weights/crack_scores.json"
fi
if [[ "$mode" == images || "$mode" == models || "$mode" == train ]]; then
    "$gpu_py" src/infer.py --weights "$weights/ir.pt" --mod IR --part test --imgsz 1280 --tta --zoom 6 --out "$ir"
    "$gpu_py" src/infer.py --weights "$weights/eo.pt" --mod EO --part test --imgsz 1920 --out "$eo"
fi
if [[ "$mode" == models ]]; then exit 0; fi
if [[ "$mode" == train ]]; then
    "$gpu_py" scripts/crack_crop_cls.py predict --weights "$weights/crack.pt" --eo "$eo" --sites "$ir" --out "$scores"
fi
adjusted=work/eo_adjusted.json
if [[ "$mode" == train ]]; then adjusted="$weights/eo_adjusted.json"; fi
"$cpu_py" scripts/crack_propagate.py --pred "$eo" --sites "$ir" --cls "$scores" --config config/v5.json --out "$adjusted" --workers "${VOTE_WORKERS:-12}"
"$cpu_py" src/build.py --eo "$adjusted" --ir "$ir" --reference resources/ir_reference.json --out "$output"
