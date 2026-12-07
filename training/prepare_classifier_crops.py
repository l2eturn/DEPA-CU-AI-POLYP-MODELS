"""Step 3 — cut each polyp out of its image to build the histology dataset.

The classifier never sees the whole frame: at inference time it receives the
detector's box crop, so it is trained on the same kind of input.

Input  : a CSV with columns  image,mask,label   (label = adenoma | hyperplastic)
         paths may be absolute or relative to the CSV's folder.
         Only WLI images carry histology labels in this project.
Output : data/cls_crops/{train,val}/{adenoma,hyperplastic}/*.jpg

The split is done per IMAGE before cropping, so crops of the same polyp can
never end up in both train and val (that would leak and inflate the score).

    python training/prepare_classifier_crops.py --csv data/raw/histology.csv
"""
import argparse
import csv
import random
from pathlib import Path

import cv2

PAD = 0.10   # enlarge each box by 10% per side: keeps a little surrounding mucosa
CLASSES = ("hyperplastic", "adenoma")


def crops_from_mask(img, mask):
    _, m = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    h, w = mask.shape
    for x, y, bw, bh, area in stats[1:]:           # row 0 is the background
        if area < 50:
            continue
        px, py = int(bw * PAD), int(bh * PAD)
        x1, y1 = max(0, x - px), max(0, y - py)
        x2, y2 = min(w, x + bw + px), min(h, y + bh + py)
        yield img[y1:y2, x1:x2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", default=Path("data/cls_crops"), type=Path)
    ap.add_argument("--val", default=0.2, type=float)
    ap.add_argument("--seed", default=0, type=int)
    args = ap.parse_args()

    base = args.csv.parent
    rows = list(csv.DictReader(args.csv.open()))
    rows = [r for r in rows if r["label"].strip().lower() in CLASSES]

    # stratified split by label
    rnd = random.Random(args.seed)
    split_of = {}
    for cls in CLASSES:
        group = [r for r in rows if r["label"].strip().lower() == cls]
        rnd.shuffle(group)
        n_val = round(len(group) * args.val)
        for i, r in enumerate(group):
            split_of[r["image"]] = "val" if i < n_val else "train"

    n = {s: {c: 0 for c in CLASSES} for s in ("train", "val")}
    for r in rows:
        cls = r["label"].strip().lower()
        img = cv2.imread(str(base / r["image"]))
        mask = cv2.imread(str(base / r["mask"]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            print("skip (unreadable):", r["image"])
            continue
        subset = split_of[r["image"]]
        out_dir = args.out / subset / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for k, crop in enumerate(crops_from_mask(img, mask)):
            cv2.imwrite(str(out_dir / f"{Path(r['image']).stem}_{k}.jpg"), crop)
            n[subset][cls] += 1

    for s in n:
        print(s, n[s])


if __name__ == "__main__":
    main()
