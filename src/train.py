import argparse
import os

from ultralytics import YOLO

from common import ROOT, WORK

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", choices=["IR", "EO"], required=True)
    ap.add_argument("--split", choices=["val", "full"], required=True)
    ap.add_argument("--model", default=os.path.join(ROOT, "weights", "yolo11l-seg.pt"))
    ap.add_argument("--imgsz", type=int, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--val", type=int, default=1, help="validate during training (0: only the final weights)")
    ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--name", help="run directory under runs/ (default MOD_SPLIT_lIMGSZ)")
    ap.add_argument("--stop-after", type=int, help="Retain the checkpoint at this epoch under the original full schedule")
    args = ap.parse_args()
    ir = args.mod == "IR"
    name = args.name or f"{args.mod}_{args.split}_l{args.imgsz}"
    model = YOLO(args.model)
    if args.stop_after:
        def stop_after_checkpoint(trainer):
            if trainer.epoch + 1 >= args.stop_after:
                trainer.stop = True
        model.add_callback("on_fit_epoch_end", stop_after_checkpoint)
    model.train(
        data=os.path.join(WORK, "yolo", f"{args.mod}_{args.split}", "data.yaml"),
        imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, workers=args.workers, device=0,
        project=os.path.join(ROOT, "runs"), name=name, exist_ok=True,
        cos_lr=True, close_mosaic=args.close_mosaic, mosaic=1.0, fliplr=0.5, flipud=0.5, degrees=0.0, translate=0.1, scale=0.5,
        hsv_h=0.0 if ir else 0.015, hsv_s=0.0 if ir else 0.5, hsv_v=0.3,
        overlap_mask=True, mask_ratio=4, max_det=500, seed=0, plots=False, amp=True, val=bool(args.val),
        patience=1000, cache=False,
    )
