"""
ModelArts inference code for PolypDB Model 1 (YOLO11s-seg).
File name MUST stay 'customize_service.py' (Huawei requirement).
Upload to the OBS folder named 'model/' together with config.json and the detector
weights renamed to best.pt (cp weights/polyp_yolo11s_seg.pt <obs>/model/best.pt).
"""
import cv2
import numpy as np
from model_service.pytorch_model_service import PTServingBaseService
from ultralytics import YOLO

CONF = 0.25


class PolypDetectionService(PTServingBaseService):
    def __init__(self, model_name, model_path):
        super().__init__(model_name, model_path)
        # self.model_path is the local path to best.pt provided by ModelArts
        self.model = YOLO(model_path)

    def _preprocess(self, data):
        # ModelArts passes uploaded files as {param: {filename: file_obj}}
        for _, files in data.items():
            for _, file_obj in files.items():
                buf = np.frombuffer(file_obj.read(), np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("uploaded file is not a valid image")
                return img
        raise ValueError("no image found in request")

    def _inference(self, img):
        res = self.model.predict(img, conf=CONF, verbose=False)[0]
        h, w = img.shape[:2]
        return res, h, w

    def _postprocess(self, data):
        res, h, w = data
        polyps = []
        boxes = res.boxes
        masks = res.masks
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].tolist()
            area_pct = None
            if masks is not None:
                poly = masks.xy[i].astype(np.int32)
                area_pct = round(cv2.contourArea(poly) / (h * w) * 100, 2)
            polyps.append({
                "box": [round(x1), round(y1), round(x2), round(y2)],
                "confidence": round(float(boxes.conf[i]), 3),
                "area_pct_of_frame": area_pct,
            })
        return {"total_polyps": len(polyps), "polyps": polyps}
