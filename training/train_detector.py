"""Step 2 — fine-tune YOLO11s-seg on the polyp dataset.

The hyper-parameters below are the ones stored inside weights/polyp_yolo11s_seg.pt
(Ultralytics saves its `train_args` in the checkpoint), so re-running this script
reproduces the shipped model up to GPU non-determinism.

    python training/train_detector.py                 # YOLO11s-seg (shipped model)
    python training/train_detector.py --baseline      # YOLOv8s detect (boxes only)

Results land in runs/<name>/ : weights/best.pt, results.csv, PR curves, confusion matrix.
"""
import argparse

from ultralytics import YOLO

SEG_ARGS = dict(
    epochs=100, patience=20,          # early stopping: stop after 20 epochs w/o improvement
    imgsz=640, batch=4,
    optimizer="AdamW", lr0=0.001, lrf=0.01, weight_decay=0.0005,
    warmup_epochs=3, cos_lr=False,
    # augmentation (endoscopy: colour shifts, rotation, flips are realistic)
    hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    degrees=10.0, translate=0.1, scale=0.3, fliplr=0.5,
    mosaic=1.0, close_mosaic=10,
    cache="disk", seed=0, deterministic=True,
)

BASELINE_ARGS = dict(
    epochs=150, patience=30, imgsz=640, batch=32,
    optimizer="AdamW", lr0=0.001, lrf=0.01, cos_lr=True,
    hsv_s=0.7, degrees=0.0, translate=0.1, scale=0.3, fliplr=0.5,
    seed=0, deterministic=True,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="configs/polyp_seg.yaml")
    ap.add_argument("--baseline", action="store_true", help="train the YOLOv8s detect baseline")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    if args.baseline:
        model, name, hp = YOLO("yolov8s.pt"), "yolov8s_baseline", BASELINE_ARGS
    else:
        model, name, hp = YOLO("yolo11s-seg.pt"), "yolo11s_seg", SEG_ARGS

    model.train(data=args.data, project="runs", name=name, exist_ok=True,
                device=args.device, **hp)


if __name__ == "__main__":
    main()
