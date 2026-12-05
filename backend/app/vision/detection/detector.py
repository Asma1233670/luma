"""YOLO11-small object detection on ONNX Runtime (CPU, offline after first download).

The model is fetched once into backend/data/models/ and cached. Nothing here calls
a remote API at inference time. An `infer` hook lets tests exercise the whole
pre/post-processing path without downloading weights.
"""
from __future__ import annotations

import io
import logging
import os
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from PIL import Image, ImageOps

from backend.app.config import settings
from backend.app.vision.models import Box, DetectedObject

log = logging.getLogger(__name__)

COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


class Detector(Protocol):
    def detect(self, image: bytes) -> list[DetectedObject]: ...


def ensure_model(path: Path | None = None) -> Path:
    """Return a usable ONNX file, downloading it once if necessary."""
    target = Path(path or settings.detector_model)
    if target.is_file() and target.stat().st_size > 1024:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    log.info("Downloading detector model to %s", target)
    try:
        urllib.request.urlretrieve(settings.detector_url, partial)
        if partial.stat().st_size < 1024:
            raise RuntimeError("The downloaded model is too small to be valid.")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target


@lru_cache(maxsize=2)
def _session(model: str):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])


def letterbox(image: Image.Image, size: int | tuple[int, int]) -> tuple[np.ndarray, float, int, int]:
    """Resize with preserved aspect ratio and grey padding; return (tensor, scale, pad_x, pad_y).

    ``size`` may be square or ``(height, width)`` for exports such as YOLO11s,
    which are trained on 480x640 rather than 640x640.
    """
    target_h, target_w = (size, size) if isinstance(size, int) else size
    width, height = image.size
    scale = min(target_w / width, target_h / height)
    new_w, new_h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (target_w, target_h), (114, 114, 114))
    pad_x, pad_y = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    return array.transpose(2, 0, 1)[np.newaxis], scale, pad_x, pad_y


def _nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(scores)[::-1]
    kept: list[int] = []
    while order.size:
        i = int(order[0])
        kept.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        ix1 = np.maximum(x1[i], x1[rest])
        iy1 = np.maximum(y1[i], y1[rest])
        ix2 = np.minimum(x2[i], x2[rest])
        iy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        union = areas[i] + areas[rest] - inter
        iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
        order = rest[iou < threshold]
    return kept


class YoloDetector:
    def __init__(
        self,
        model: str | Path | None = None,
        *,
        confidence: float | None = None,
        iou: float | None = None,
        size: int | None = None,
        infer: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> None:
        self.model = Path(model) if model else Path(settings.detector_model)
        self.confidence = confidence if confidence is not None else settings.detector_confidence
        self.iou = iou if iou is not None else settings.detector_iou
        self.size = size or settings.detector_size
        self._infer = infer  # test seam; production uses the cached ONNX session

    def _input_shape(self) -> tuple[int, int]:
        """(height, width) expected by the model; square for tests and the nano export."""
        if self._infer is not None:
            return self.size, self.size
        shape = _session(str(ensure_model(self.model))).get_inputs()[0].shape
        if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
            return int(shape[2]), int(shape[3])
        return self.size, self.size

    def _run(self, tensor: np.ndarray) -> np.ndarray:
        if self._infer is not None:
            return self._infer(tensor)
        session = _session(str(ensure_model(self.model)))
        name = session.get_inputs()[0].name
        return np.asarray(session.run(None, {name: tensor})[0])

    def detect(self, image: bytes) -> list[DetectedObject]:
        with Image.open(io.BytesIO(image)) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
        width, height = source.size
        tensor, scale, pad_x, pad_y = letterbox(source, self._input_shape())
        raw = np.asarray(self._run(tensor))

        # Ultralytics exports either [1, 84, 8400] or [1, 8400, 84].
        if raw.ndim == 3 and raw.shape[0] == 1 and raw.shape[1] == 84:
            raw = np.transpose(raw, (0, 2, 1))
        elif raw.ndim == 3 and raw.shape[0] == 1 and raw.shape[2] == 84:
            pass
        else:
            raise RuntimeError(f"Unexpected detector output shape: {raw.shape}")
        predictions = raw[0]
        boxes_xywh = predictions[:, :4]
        class_scores = predictions[:, 4:]
        if class_scores.shape[1] != len(COCO_NAMES):
            raise RuntimeError(f"Unexpected number of classes: {class_scores.shape[1]}")

        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)
        candidates = np.flatnonzero(confidences >= self.confidence)
        if candidates.size == 0:
            return []

        cx, cy, bw, bh = (boxes_xywh[candidates, i] for i in range(4))
        letterboxed = np.column_stack((
            cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2,
        ))
        kept = _nms(letterboxed, confidences[candidates], self.iou)

        out: list[DetectedObject] = []
        for position in kept:
            index = candidates[position]
            x1, y1, x2, y2 = letterboxed[position]
            x1 = min(max((x1 - pad_x) / scale, 0.0), float(width))
            y1 = min(max((y1 - pad_y) / scale, 0.0), float(height))
            x2 = min(max((x2 - pad_x) / scale, 0.0), float(width))
            y2 = min(max((y2 - pad_y) / scale, 0.0), float(height))
            try:
                box = Box.from_list([x1 / width, y1 / height, (x2 - x1) / width, (y2 - y1) / height])
            except ValueError:  # degenerate box after clipping
                continue
            out.append(DetectedObject(
                label=COCO_NAMES[int(class_ids[index])],
                confidence=float(confidences[index]),
                box=box,
            ))
        return out
