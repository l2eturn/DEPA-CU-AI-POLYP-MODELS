# Polyp Detection & Histology Triage in Endoscopy Images

A two-stage computer-aided detection (CADe) system built as the final project of the
**CU × depa AI program**. It finds polyps in endoscopy images and video, outlines them pixel
by pixel, and, for white-light images, estimates whether each polyp is an **adenoma**
(pre-cancerous, should be removed) or **hyperplastic** (usually harmless).

![training curves](docs/assets/yolo11s_seg_curves.svg)

<!-- TODO(author): add a screenshot of the web demo here: docs/assets/demo.png -->

---

## 1. What it does

| Input | Output |
|---|---|
| An endoscopy image (`.jpg/.png`) or video (`.mp4/.avi/.mov`) + its light mode (WLI, NBI, BLI, LCI, FICE) | For every polyp: bounding box, segmentation mask, detection confidence, % of the frame it covers, and (WLI only) *Adenoma / Hyperplastic* with a suggested action |

For a video, the server samples about one frame per second and returns only the keyframes where a polyp was found.

## 2. How it works

```
             ┌──────────────────────────┐   box + mask    ┌──────────────────────────┐
  image ───► │ Stage 1  YOLO11s-seg     │ ──────────────► │ crop the box             │
             │ "where is the polyp?"    │                 │ (WLI images only)        │
             └──────────────────────────┘                 └────────────┬─────────────┘
                                                                       ▼
                                                          ┌──────────────────────────┐
                                                          │ Stage 2  EfficientNet-B0 │
                                                          │ "what kind of polyp?"    │
                                                          └──────────────────────────┘
```

**Why two stages instead of one multi-class detector?**
- Every polyp image has a mask, but only some WLI images have a histology label. Splitting the
  task lets the detector learn from **all** images and the classifier from the labelled subset.
- Histology depends on fine surface and vessel texture. The classifier looks at a
  high-resolution crop of the polyp instead of a downscaled 640 px frame.
- Each stage can be evaluated, replaced or retrained on its own.

**Why segmentation, not just boxes?** A mask gives the polyp's real size (its share of the
frame), and the UI can show exactly which tissue the model means. A YOLOv8s box-only
detector was trained first as a baseline. See [Results](#4-results).

**Why classify only WLI?** The histology labels exist only for white-light images. The other light
modes look very different, so a classifier trained on WLI would be guessing on them.

## 3. How it was built

### Data
[**PolypDB**](https://www.kaggle.com/) (Kaggle). <!-- TODO(author): paste exact Kaggle URL -->
It is a multi-centre collection of polyp images with pixel masks, in five light modes:
BLI, FICE, LCI, NBI and WLI (Jha et al., 2024). The data is **not** in this repo. Download it
to `data/raw/` yourself.

### Pipeline

| Step | Script | What happens |
|---|---|---|
| 1 | `training/prepare_seg_dataset.py` | Mask → polygon labels (YOLO-seg format); 80/10/10 split, stratified by light mode |
| 2 | `training/train_detector.py` | Fine-tune COCO-pretrained YOLO11s-seg (AdamW, lr 1e-3, 640 px, early stopping with patience 20) |
| 3 | `training/prepare_classifier_crops.py` | Cut each labelled WLI polyp out of its image (+10 % margin); split **by image** so no polyp is in both train and val |
| 4 | `training/train_classifier.py` | Transfer-learn ImageNet EfficientNet-B0; class-weighted loss; keep the epoch with the best **adenoma recall** |
| 5 | `training/evaluate.py` | Score on the held-out test split |

The detector hyper-parameters in step 2 are not guesses. Ultralytics stores its `train_args`
inside the checkpoint, and they were read back from `weights/polyp_yolo11s_seg.pt`.

Augmentation is chosen for endoscopy: hue, saturation and value jitter (light and white-balance
differ between scopes), ±10° rotation, flips, scaling and mosaic. Nothing changes the polyp's shape.

## 4. Results

Detector, measured on the **validation** split (the best of 86 epochs; early stopping triggered):

| Model | Task | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|
| YOLOv8s (baseline) | box | 0.955 | 0.870 | 0.911 | 0.929 | 0.763 |
| **YOLO11s-seg** (used) | box | 0.899 | 0.878 | 0.888 | **0.937** | **0.770** |
| **YOLO11s-seg** (used) | mask | 0.904 | 0.882 | 0.893 | 0.936 | 0.761 |

The two detectors score almost the same on boxes. The seg model was kept because it also gives
masks. With a similar mAP50-95, it trades a little precision for recall. In screening that
trade is the right one: a missed polyp costs more than a false alarm.

Classifier (Adenoma vs Hyperplastic): **adenoma recall 0.957** on the validation crops.
<!-- TODO(author): add precision / balanced accuracy / confusion matrix after re-running step 4 -->

Full per-epoch curves are in [`docs/assets/yolo11s_seg_results.csv`](docs/assets/yolo11s_seg_results.csv).

**Limitations.** The validation split was also used for early stopping and model selection,
so these numbers are optimistic. Step 5 (test split) gives the unbiased figure. The images
come from a public dataset, not from a clinical trial. This is a student project and **not a
medical device**.

## 5. How to run it

```bash
pip install -r requirements.txt
```

**Web demo** (uses the weights already in `weights/`, CPU is fine):
```bash
cd app
uvicorn main:app --port 8000
# open http://localhost:8000
```
API: `GET /api/health`, `POST /api/analyze` (multipart: `file`, `modality`).

**Retrain from scratch** (GPU recommended):
```bash
python training/prepare_seg_dataset.py --src data/raw/PolypDB
python training/train_detector.py                 # --baseline for YOLOv8s
python training/evaluate.py --weights runs/yolo11s_seg/weights/best.pt
python training/prepare_classifier_crops.py --csv data/raw/histology.csv
python training/train_classifier.py
```

**Cloud deployment** (Huawei ModelArts): `deploy/modelarts/` holds the custom inference
service and the `config.json` that ModelArts needs. The schema has fixed metric keys, so its `accuracy`
field contains the box mAP50.

## 6. Repository layout

```
app/                FastAPI server + single-page UI (inference.py = the 2-stage pipeline)
training/           data preparation, training and evaluation scripts (steps 1–5)
configs/            dataset YAML for Ultralytics
deploy/modelarts/   Huawei ModelArts inference service
weights/            polyp_yolo11s_seg.pt (used), baseline_yolov8s_det.pt, classifier_effnetb0.pth
docs/               training curves and notes
```

## 7. Tech stack

PyTorch · Ultralytics YOLO11 / YOLOv8 · torchvision EfficientNet · OpenCV · FastAPI · Huawei ModelArts
