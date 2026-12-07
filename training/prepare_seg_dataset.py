"""Step 1 — turn image + binary-mask pairs into a YOLO segmentation dataset.

Input  : the PolypDB download from Kaggle (any folder layout that contains
         `.../images/<name>.<ext>` next to `.../masks/<name>.<ext>`).
         The imaging modality (BLI, FICE, LCI, NBI, WLI) is read from the path.
Output : data/yolo_seg/{images,labels}/{train,val,test}/  +  configs/polyp_seg.yaml

YOLO-seg label format, one line per object, coordinates normalised to [0, 1]:
    <class_id> x1 y1 x2 y2 ... xn yn        (polygon outline of the mask)

The split is stratified by modality so every split sees every light mode.

    python training/prepare_seg_dataset.py --src data/raw/PolypDB
"""
import argparse
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MODALITIES = ["BLI", "FICE", "LCI", "NBI", "WLI"]
MIN_AREA_PX = 50          # drop tiny mask specks (annotation noise)
POLY_EPS = 0.002          # polygon simplification, fraction of contour length


def find_pairs(src: Path):
    """Yield (image_path, mask_path, modality) for every image that has a mask."""
    for img in sorted(src.rglob("*")):
        if img.suffix.lower() not in IMG_EXT or img.parent.name.lower() != "images":
            continue
        mask_dir = img.parent.parent / "masks"
        masks = [p for p in mask_dir.glob(img.stem + ".*") if p.suffix.lower() in IMG_EXT]
        if not masks:
            continue
        parts = {p.upper() for p in img.parts}
        modality = next((m for m in MODALITIES if m in parts), "UNKNOWN")
        yield img, masks[0], modality


def mask_to_polygons(mask_path: Path):
    """Binary mask -> list of normalised polygons (one per connected polyp)."""
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return []
    h, w = m.shape
    _, m = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in contours:
        if cv2.contourArea(c) < MIN_AREA_PX:
            continue
        c = cv2.approxPolyDP(c, POLY_EPS * cv2.arcLength(c, True), True)
        if len(c) < 3:
            continue
        polys.append([(x / w, y / h) for x, y in c.reshape(-1, 2)])
    return polys


def split(items, val, test, seed):
    rnd = random.Random(seed)
    items = items[:]
    rnd.shuffle(items)
    n_test, n_val = round(len(items) * test), round(len(items) * val)
    return {"test": items[:n_test],
            "val": items[n_test:n_test + n_val],
            "train": items[n_test + n_val:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", default=Path("data/yolo_seg"), type=Path)
    ap.add_argument("--yaml", default=Path("configs/polyp_seg.yaml"), type=Path)
    ap.add_argument("--val", default=0.1, type=float)
    ap.add_argument("--test", default=0.1, type=float)
    ap.add_argument("--seed", default=0, type=int)
    args = ap.parse_args()

    by_mod = defaultdict(list)
    for img, mask, mod in find_pairs(args.src):
        by_mod[mod].append((img, mask))
    if not by_mod:
        raise SystemExit(f"no images/ + masks/ pairs found under {args.src}")

    counts = defaultdict(lambda: defaultdict(int))
    for mod, items in by_mod.items():
        for subset, chunk in split(items, args.val, args.test, args.seed).items():
            (args.out / "images" / subset).mkdir(parents=True, exist_ok=True)
            (args.out / "labels" / subset).mkdir(parents=True, exist_ok=True)
            for img, mask in chunk:
                polys = mask_to_polygons(mask)
                stem = f"{mod}_{img.stem}"          # prefix avoids name clashes
                shutil.copy2(img, args.out / "images" / subset / f"{stem}{img.suffix.lower()}")
                lines = ["0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p) for p in polys]
                (args.out / "labels" / subset / f"{stem}.txt").write_text("\n".join(lines))
                counts[mod][subset] += 1

    args.yaml.parent.mkdir(parents=True, exist_ok=True)
    args.yaml.write_text(
        f"path: {args.out.resolve()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: polyp\n")

    print(f"{'modality':<10}{'train':>7}{'val':>7}{'test':>7}")
    for mod in sorted(counts):
        c = counts[mod]
        print(f"{mod:<10}{c['train']:>7}{c['val']:>7}{c['test']:>7}")
    print(f"wrote {args.yaml}")


if __name__ == "__main__":
    main()
