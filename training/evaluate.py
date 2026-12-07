"""Step 5 — score the detector on the held-out TEST split (never used in training).

Reports box and mask precision / recall / mAP50 / mAP50-95 and F1.

    python training/evaluate.py --weights weights/polyp_yolo11s_seg.pt
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights/polyp_yolo11s_seg.pt")
    ap.add_argument("--data", default="configs/polyp_seg.yaml")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    m = YOLO(args.weights).val(data=args.data, split=args.split, plots=True)
    rows = [("box", m.box)] + ([("mask", m.seg)] if hasattr(m, "seg") else [])
    print(f"\n{'':6}{'P':>8}{'R':>8}{'F1':>8}{'mAP50':>8}{'mAP50-95':>10}")
    for name, r in rows:
        p, rc = r.mp, r.mr
        f1 = 2 * p * rc / (p + rc) if p + rc else 0
        print(f"{name:6}{p:8.3f}{rc:8.3f}{f1:8.3f}{r.map50:8.3f}{r.map:10.3f}")


if __name__ == "__main__":
    main()
