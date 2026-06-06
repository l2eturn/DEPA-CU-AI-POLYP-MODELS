"""PolypDB CADe — FastAPI backend (local server, Track A).

Implements the API contract from frontend_spec.md and serves the SPA.

Run:
    cd backend
    uvicorn main:app --host 0.0.0.0 --port 8000
    # open http://localhost:8000

Endpoints (spec contract):
    GET  /api/health    -> {status, models_loaded}
    POST /api/analyze   -> multipart {file, modality} -> image | video result
    /                   -> static/index.html  (also /static/* assets)
"""
import base64
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

import render
from inference import PolypPipeline

STATIC = Path(__file__).resolve().parent / "static"

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
VIDEO_EXT = {".mp4", ".avi", ".mov"}

# video sampling for keyframe extraction
VIDEO_SAMPLE_SEC = 1.0   # run detection roughly once per second
VIDEO_MAX_KEYFRAMES = 24  # cap so a long clip stays demo-fast
VIDEO_MIN_GAP_SEC = 1.5   # don't emit two keyframes closer than this

state = {"pipeline": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["pipeline"] = PolypPipeline()  # load models once
    yield
    state["pipeline"] = None


app = FastAPI(title="PolypDB CADe", version="1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ---------------------------------------------------------------- helpers
def _b64_jpg(img_bgr) -> str:
    ok, enc = cv2.imencode(".jpg", img_bgr)
    if not ok:
        raise HTTPException(500, "failed to encode image")
    return base64.b64encode(enc).decode("ascii")


def _b64_mask_png(h, w, polyps) -> str:
    return base64.b64encode(render.mask_overlay_png(h, w, polyps)).decode("ascii")


def _polyps_to_spec(internal_polyps):
    """Map inference.py polyps -> fix_frontend_1.md polyp shape."""
    out = []
    for i, p in enumerate(internal_polyps):
        cls = None
        if p["classification"] is not None:
            cls = {"label": p["classification"], "confidence": p["class_confidence"]}
        out.append({
            "id": p.get("id", i + 1),
            "bbox": p["box"],
            "detection_confidence": p["confidence"],
            "classification": cls,
        })
    return out


# ---------------------------------------------------------------- API
@app.get("/api/health")
def health():
    p = state["pipeline"]
    return {"status": "ok" if p is not None else "loading",
            "models_loaded": bool(p is not None)}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), modality: str = Form(...)):
    p = state["pipeline"]
    if p is None:
        raise HTTPException(503, "models still loading, try again in a moment")

    raw = await file.read()
    ext = Path(file.filename or "").suffix.lower()
    classify = modality == "WLI"  # spec: classification only for WLI

    if ext in VIDEO_EXT:
        return analyze_video(p, raw, modality, classify)
    if ext in IMAGE_EXT or not ext:
        return analyze_image(p, raw, modality, classify)
    raise HTTPException(400, "รองรับเฉพาะไฟล์ .jpg, .png, .mp4, .avi, .mov")


def analyze_image(pipeline, raw, modality, classify):
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "uploaded file is not a valid image")
    h, w = img.shape[:2]
    result = pipeline.analyze(img, classify=classify)
    return {
        "type": "image",
        "modality": modality,
        "original_image": _b64_jpg(img),
        "mask_overlay": _b64_mask_png(h, w, result["polyps"]),
        "polyps": _polyps_to_spec(result["polyps"]),
    }


def analyze_video(pipeline, raw, modality, classify):
    # cv2.VideoCapture needs a file path → write upload to a temp file
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
        tmp.write(raw)
        tmp.flush()
        cap = cv2.VideoCapture(tmp.name)
        if not cap.isOpened():
            raise HTTPException(400, "uploaded file is not a valid video")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        duration = (total / fps) if fps else 0.0
        step = max(int(fps * VIDEO_SAMPLE_SEC), 1)

        keyframes = []
        last_t = -1e9
        idx = 0
        while len(keyframes) < VIDEO_MAX_KEYFRAMES:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                t = idx / fps if fps else 0.0
                if t - last_t >= VIDEO_MIN_GAP_SEC:
                    res = pipeline.analyze(frame, classify=classify)
                    if res["total_polyps"] > 0:
                        fh, fw = frame.shape[:2]
                        keyframes.append({
                            "timestamp": round(t, 1),
                            "original_frame": _b64_jpg(frame),
                            "mask_overlay": _b64_mask_png(fh, fw, res["polyps"]),
                            "polyps": _polyps_to_spec(res["polyps"]),
                        })
                        last_t = t
            idx += 1
        cap.release()

    return {
        "type": "video",
        "modality": modality,
        "duration_seconds": round(duration, 1),
        "keyframes": keyframes,
    }


# ---------------------------------------------------------------- static
# API routes are registered above, so they take precedence over these mounts.
# spec references both "/static/samples/..." and serving index at "/".
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static_assets")
app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static_root")
