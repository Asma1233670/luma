"""Lightweight local OCR using RapidOCR's ONNX runtime."""
from __future__ import annotations

import io
import logging
from functools import lru_cache

from PIL import Image, ImageOps

from backend.app.vision.models import Box, TextObservation

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _engine():
    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError as exc:  # pragma: no cover - exercised by runtime fallback
        raise RuntimeError(
            "rapidocr-onnxruntime is required for local OCR. "
            "Install requirements.txt or inject a fake TextReader in tests."
        ) from exc
    return RapidOCR()


def _box(points, width: int, height: int) -> Box | None:
    if points is None:
        return None
    xs, ys = [], []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            return None
        xs.append(float(point[0]) / width)
        ys.append(float(point[1]) / height)
    if not xs:
        return None
    x, y = min(xs), min(ys)
    w, h = max(xs) - x, max(ys) - y
    try:
        return Box.from_list([x, y, w, h])
    except ValueError:
        return None


def _reading_order(observations: list[TextObservation]) -> list[TextObservation]:
    """Group words into visual lines, then read each line left to right.

    OCR boxes on the same printed line often have slightly different y values.
    Sorting by y alone can move a word such as "81" ahead of "ASPIRIN", turning
    "ASPIRIN 81 MG" into "81 ASPIRIN MG". A small line tolerance fixes that.
    """
    if not observations:
        return observations
    heights = sorted(max(obs.box.h, 1e-6) for obs in observations)
    line_gap = max(0.015, heights[len(heights) // 2] * 0.6)
    lines: list[tuple[float, list[TextObservation]]] = []
    for obs in sorted(observations, key=lambda o: (o.box.y + o.box.h / 2, o.box.x, o.order)):
        center = obs.box.y + obs.box.h / 2
        if lines and abs(center - lines[-1][0]) <= line_gap:
            lines[-1][1].append(obs)
        else:
            lines.append((center, [obs]))
    ordered: list[TextObservation] = []
    for _, line in lines:
        ordered.extend(sorted(line, key=lambda o: (o.box.x, o.order)))
    return ordered


class RapidTextReader:
    """Deterministic local OCR; returns grounded text boxes."""

    def __init__(self, engine=None) -> None:
        self._engine = engine

    def _get_engine(self):
        return self._engine or _engine()

    def read(self, image: bytes) -> list[TextObservation]:
        with Image.open(io.BytesIO(image)) as opened:
            source = ImageOps.exif_transpose(opened).convert("RGB")
            width, height = source.size
            # RapidOCR accepts numpy arrays; keep conversion local to avoid hard dep at import.
            import numpy as np

            array = np.array(source)

        result, _ = self._get_engine()(array)
        observations: list[TextObservation] = []
        for order, item in enumerate(result or []):
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                continue
            points, text, score = item[0], item[1], item[2]
            text = " ".join(str(text).split())
            if not text:
                continue
            box = _box(points, width, height)
            if box is None:
                continue
            try:
                confidence = min(1.0, max(0.0, float(score)))
            except (TypeError, ValueError):
                confidence = 0.0
            observations.append(TextObservation(
                text=text, confidence=confidence, box=box, order=order,
            ))
        observations = _reading_order(observations)
        for index, obs in enumerate(observations):
            obs.order = index
        return observations
