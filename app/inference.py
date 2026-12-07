"""Two-stage inference pipeline.

Stage 1 (detector):   YOLO11s-seg  -> bounding box + segmentation mask per polyp
Stage 2 (classifier): EfficientNet-B0 on the box crop -> Adenoma / Hyperplastic

Both models are loaded ONCE (see main.py lifespan) and reused per request.
Keep CONF and the classifier preprocessing identical to training
(training/train_detector.py, training/train_classifier.py) and to
deploy/modelarts/customize_service.py so all three give the same results.
"""
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from ultralytics import YOLO

CONF = 0.25

# Class order MUST match Model 2 training: index 0 = Hyperplastic, 1 = Adenoma.
M2_CLASSES = ["Hyperplastic", "Adenoma"]
RECOMMENDATION = {
    "Adenoma": "ควรตัดออก",
    "Hyperplastic": "เก็บไว้ได้",
    None: "Polyp detected",
}

# Weights live in <repo>/weights/, overridable by env vars.
# The seg model is the default because the UI draws masks and reports mask area;
# the YOLOv8s detect baseline (weights/baseline_yolov8s_det.pt) gives boxes only.
_REPO_ROOT = Path(__file__).resolve().parent.parent
M1_PATH = os.environ.get("POLYP_M1_PATH",
                         str(_REPO_ROOT / "weights" / "polyp_yolo11s_seg.pt"))
M2_PATH = os.environ.get("POLYP_M2_PATH",
                         str(_REPO_ROOT / "weights" / "classifier_effnetb0.pth"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Must match the eval transform in training/train_classifier.py
_clf_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize(224), transforms.CenterCrop(224),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class PolypPipeline:
    """Holds both models. Build once at startup, then call analyze() per image."""

    def __init__(self, m1_path=M1_PATH, m2_path=M2_PATH):
        self.detector = YOLO(m1_path)
        self.classifier = None
        if m2_path and Path(m2_path).exists():
            self.classifier = self._load_classifier(m2_path)

    @staticmethod
    def _load_classifier(path):
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
        ckpt = torch.load(path, map_location=DEVICE)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        m.load_state_dict(state)
        return m.to(DEVICE).eval()

    @torch.no_grad()
    def _classify(self, crop_bgr):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        t = _clf_tf(rgb).unsqueeze(0).to(DEVICE)
        prob = F.softmax(self.classifier(t), dim=1)[0]
        idx = int(prob.argmax())
        return M2_CLASSES[idx], round(float(prob[idx]), 3)

    def analyze(self, img_bgr, conf=CONF, classify=True):
        """Detect polyps, classify each, return a result dict.

        `classify` gates Model 2 — the frontend/spec only classifies for WLI,
        so callers pass classify=(modality == "WLI"). When False, every polyp
        stays unclassified (classification=None -> shown as position only).

        Each polyp keeps an internal '_mask' (numpy polygon) for render.py;
        main.py strips '_'-prefixed keys before sending JSON.
        """
        h, w = img_bgr.shape[:2]
        res = self.detector.predict(img_bgr, conf=conf, verbose=False)[0]
        boxes = res.boxes
        masks = res.masks  # None if nothing detected

        polyps = []
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            box = [round(x1), round(y1), round(x2), round(y2)]

            area_pct, mask_poly = None, None
            if masks is not None:
                mask_poly = masks.xy[i].astype(np.int32)
                area_pct = round(cv2.contourArea(mask_poly) / (h * w) * 100, 2)

            classification, cls_conf = None, None
            if classify and self.classifier is not None:
                ix1, iy1, ix2, iy2 = box
                crop = img_bgr[max(0, iy1):max(0, iy2), max(0, ix1):max(0, ix2)]
                if crop.size:
                    classification, cls_conf = self._classify(crop)

            polyps.append({
                "box": box,
                "confidence": round(float(boxes.conf[i]), 3),
                "area_pct_of_frame": area_pct,
                "classification": classification,
                "class_confidence": cls_conf,
                "recommendation": RECOMMENDATION[classification],
                "_mask": mask_poly,
            })

        return {
            "total_polyps": len(polyps),
            "polyps": polyps,
            "model2_available": self.classifier is not None,
        }
