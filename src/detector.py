"""Vision-based object detection over a captured PyBullet camera frame.

Uses a stock, COCO-pretrained YOLOv8n from ultralytics rather than a
custom-trained detector. That is a deliberate simplification: this project's
contribution is closing the loop between navigation, perception and
manipulation, not training a bespoke object detector. YOLOv8n reliably
recognizes generic COCO classes (we use "sports ball", standing in for a
warehouse bin item) even on simple, non-photorealistic PyBullet renders, so
it gives us a real, unmodified pretrained-model inference step instead of a
scripted stand-in. See README for the full rationale.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_MODEL = None
MODEL_DIR = Path(__file__).resolve().parent.parent / "data" / "models"
MODEL_PATH = MODEL_DIR / "yolov8n.pt"

# COCO class names that we accept as a match for the target warehouse item
# (a small scaled-down soccer ball standing in for a pickable bin item).
TARGET_CLASSES = {"sports ball"}
DEFAULT_CONF_THRESHOLD = 0.15


@dataclass
class Detection:
    class_name: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]


def _load_model():
    global _MODEL
    if _MODEL is None:
        from ultralytics import YOLO
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        weights = str(MODEL_PATH) if MODEL_PATH.exists() else "yolov8n.pt"
        _MODEL = YOLO(weights)
        # cache the downloaded weights inside the project's data/ dir
        try:
            downloaded = Path(_MODEL.ckpt_path) if hasattr(_MODEL, "ckpt_path") else None
        except Exception:
            downloaded = None
        if not MODEL_PATH.exists():
            for candidate in (Path("yolov8n.pt"), downloaded):
                if candidate and candidate.exists():
                    candidate.replace(MODEL_PATH)
                    break
    return _MODEL


def detect(frame_rgb: np.ndarray, conf: float = DEFAULT_CONF_THRESHOLD) -> list[Detection]:
    """Run YOLOv8n on an RGB frame, return all detections above `conf`."""
    model = _load_model()
    results = model.predict(source=frame_rgb, conf=conf, verbose=False)
    detections = []
    for result in results:
        names = result.names
        for box in result.boxes:
            cls_id = int(box.cls.item())
            detections.append(Detection(
                class_name=names[cls_id],
                confidence=float(box.conf.item()),
                box_xyxy=tuple(box.xyxy[0].tolist()),
            ))
    return detections


@dataclass
class DetectionResult:
    success: bool
    detections: list
    target_detection: Detection | None
    inference_time_s: float


def detect_target(frame_rgb: np.ndarray, conf: float = DEFAULT_CONF_THRESHOLD,
                   target_classes: set[str] = None) -> DetectionResult:
    """Run detection and report whether a target-class object was found."""
    target_classes = target_classes or TARGET_CLASSES
    t0 = time.perf_counter()
    detections = detect(frame_rgb, conf=conf)
    dt = time.perf_counter() - t0

    target = None
    for det in sorted(detections, key=lambda d: -d.confidence):
        if det.class_name in target_classes:
            target = det
            break

    return DetectionResult(success=target is not None, detections=detections,
                            target_detection=target, inference_time_s=dt)


def draw_boxes(frame_rgb: np.ndarray, detections: list[Detection],
               target: Detection | None = None) -> np.ndarray:
    """Return a copy of frame_rgb with bounding boxes drawn (for the UI)."""
    import cv2
    out = frame_rgb.copy()
    for det in detections:
        x0, y0, x1, y1 = [int(v) for v in det.box_xyxy]
        is_target = target is not None and det is target
        color = (255, 140, 0) if is_target else (120, 120, 120)
        thickness = 3 if is_target else 1
        cv2.rectangle(out, (x0, y0), (x1, y1), color, thickness)
        label = f"{det.class_name} {det.confidence:.2f}"
        cv2.putText(out, label, (x0, max(0, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)
    return out
