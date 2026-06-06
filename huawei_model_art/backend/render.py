"""Render helpers for the CADe results.

Two outputs are produced for the frontend (fix_frontend_1.md v2):
  - original image (jpeg)        : untouched frame
  - mask_overlay (transparent PNG): ONLY the colour-coded segmentation masks,
    on a transparent background. The frontend composites it over the original
    at the user's chosen opacity, and draws bbox + labels itself at full
    opacity (spec req #7 — bbox must not fade with the slider).

Colour code (mask fill), matching the frontend bbox colours:
  Adenoma       -> red   #EF4444
  Hyperplastic  -> green #22C55E
  not classified-> gray  #94A3B8 (non-WLI / position only)
"""
import cv2
import numpy as np

# BGR
COLORS = {
    "Adenoma": (0, 0, 255),       # red
    "Hyperplastic": (0, 180, 0),  # green
    None: (0, 215, 255),          # yellow
}
LABELS = {
    "Adenoma": "Adenoma - remove",
    "Hyperplastic": "Hyperplastic - keep",
    None: "Polyp detected",
}

# mask fill colours (BGR) — match frontend semantics; cv2 writes BGRA -> RGBA in PNG
MASK_BGR = {
    "Adenoma": (68, 68, 239),       # #EF4444
    "Hyperplastic": (94, 197, 34),  # #22C55E
    None: (184, 163, 148),          # #94A3B8 slate-400 (position only)
}


def mask_overlay_png(h, w, polyps):
    """Return PNG-encoded buffer (RGBA, transparent bg) with only colour masks."""
    rgba = np.zeros((h, w, 4), np.uint8)  # BGRA; cv2 emits correct RGBA PNG
    for p in polyps:
        mask = p.get("_mask")
        if mask is None:
            continue
        single = np.zeros((h, w), np.uint8)
        cv2.fillPoly(single, [mask], 255)
        sel = single > 0
        b, g, r = MASK_BGR.get(p["classification"], MASK_BGR[None])
        rgba[sel, 0] = b
        rgba[sel, 1] = g
        rgba[sel, 2] = r
        rgba[sel, 3] = 255
    ok, enc = cv2.imencode(".png", rgba)
    if not ok:
        raise RuntimeError("failed to encode mask overlay PNG")
    return enc


def draw(img_bgr, polyps, alpha=0.35):
    """Return a new annotated BGR image. Expects polyps to carry '_mask'."""
    base = img_bgr.copy()
    overlay = img_bgr.copy()

    # filled masks first (so boxes/labels stay crisp on top)
    for p in polyps:
        color = COLORS.get(p["classification"], COLORS[None])
        mask = p.get("_mask")
        if mask is not None:
            cv2.fillPoly(overlay, [mask], color)
    out = cv2.addWeighted(overlay, alpha, base, 1 - alpha, 0)

    for p in polyps:
        color = COLORS.get(p["classification"], COLORS[None])
        x1, y1, x2, y2 = p["box"]
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        label = LABELS.get(p["classification"], LABELS[None])
        if p.get("class_confidence") is not None:
            label = f"{label} {p['class_confidence']:.2f}"
        else:
            label = f"{label} {p['confidence']:.2f}"

        (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(y1, th + 6)
        cv2.rectangle(out, (x1, ty - th - 6), (x1 + tw + 4, ty + bl - 4), color, -1)
        cv2.putText(out, label, (x1 + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    return out
