"""Category identification for the selected box: smart defaults the user
confirms or overrides. Unknown categories get NO default size — the user
must supply one; the tool never silently guesses."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CATEGORY_DEFAULTS: dict[str, tuple[str, float]] = {
    "person": ("height", 1.70),
    "car": ("height", 1.50),
    "truck": ("height", 2.50),
    "bus": ("height", 3.00),
    "motorcycle": ("height", 1.10),
    "bicycle": ("height", 1.05),
    "sports ball": ("diameter", 0.22),
}


@dataclass
class ObjectCategory:
    name: str
    dim_type: str
    default_size_m: float | None
    confidence: float


def _yolo_predict_fn():
    from ultralytics import YOLO
    model = YOLO("yolov8n.pt")

    def predict(crop: np.ndarray):
        res = model(crop, verbose=False)[0]
        if len(res.boxes) == 0:
            return ("unknown", 0.0)
        best = int(res.boxes.conf.argmax())
        return (res.names[int(res.boxes.cls[best])], float(res.boxes.conf[best]))

    return predict


def classify_box(frame: np.ndarray, box: tuple, predict_fn=None) -> ObjectCategory:
    if predict_fn is None:
        predict_fn = _yolo_predict_fn()
    x, y, w, h = box
    crop = frame[max(0, y):y + h, max(0, x):x + w]
    name, conf = predict_fn(crop)
    dim_type, default = CATEGORY_DEFAULTS.get(name, ("height", None))
    return ObjectCategory(name=name, dim_type=dim_type,
                          default_size_m=default, confidence=conf)
