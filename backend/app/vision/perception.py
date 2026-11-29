"""Deterministic perception pass: detect boxes, derive geometry, describe plainly.

Frame understanding can be injected for interpretation; the detection and graph
layers stay the same either way.
"""
from __future__ import annotations

import asyncio
import io
import logging
from typing import Protocol

from PIL import Image

from backend.app.vision.understanding import FrameUnderstanding
from backend.app.vision.detection.detector import Detector
from backend.app.vision.detection.geometry import relate
from backend.app.vision.models import (Frame, PerceptionResult, SceneAnalysis, SceneObject,
                                        TextObservation)

log = logging.getLogger(__name__)


class Perception(Protocol):
    async def perceive(self, frame: Frame, image: bytes,
                       text_observations: list[TextObservation] | None = None) -> PerceptionResult: ...


_IRREGULAR = {"person": "people", "child": "children", "mouse": "mice"}


def _article(label: str) -> str:
    return "an" if label[:1].lower() in "aeiou" else "a"


def _plural(label: str) -> str:
    return _IRREGULAR.get(label, label + ("es" if label.endswith(("s", "x", "ch")) else "s"))


def describe(detections) -> SceneAnalysis:
    """Plain spoken summary built only from deterministic detections."""
    ids = [d.id for d in detections]
    if not detections:
        return SceneAnalysis(
            description="I can't make out any objects clearly in this frame.",
            uncertainty="Nothing passed the object detector's confidence threshold.",
            evidence_ids=ids,
        )
    groups: dict[tuple[str, str | None], int] = {}
    for detection in detections:
        key = (detection.label, detection.relation)
        groups[key] = groups.get(key, 0) + 1

    parts = []
    for (label, relation), count in list(groups.items())[:5]:
        phrase = f"{count} {_plural(label)}" if count > 1 else f"{_article(label)} {label}"
        if relation:
            phrase += f" {relation}"
        parts.append(phrase)
    if len(parts) == 1:
        description = f"I can see {parts[0]}."
    else:
        description = "I can see " + ", ".join(parts[:-1]) + f" and {parts[-1]}."
    if len(groups) > 5:
        description += " There may be more."
    return SceneAnalysis(description=description, evidence_ids=ids)


class DeterministicPerception:
    def __init__(self, detector: Detector, understanding: FrameUnderstanding | None = None) -> None:
        self.detector = detector
        self.understanding = understanding

    async def perceive(self, frame: Frame, image: bytes,
                       text_observations: list[TextObservation] | None = None) -> PerceptionResult:
        detections = await asyncio.to_thread(self.detector.detect, image)
        relations = relate(detections)
        for relation in relations:
            detection = detections[relation.subject]
            if detection.relation is None:
                detection.relation = relation.phrase

        with Image.open(io.BytesIO(image)) as picture:
            frame.width, frame.height = picture.size

        text_observations = text_observations or []
        if self.understanding is None:
            analysis = describe(detections)
        else:
            try:
                analysis = await self.understanding.understand(frame, image, detections, text_observations)
                if not analysis.objects:
                    analysis.objects = [
                        SceneObject(
                            label=d.label,
                            where="to your left" if d.box.cx < 0.4 else "to your right" if d.box.cx > 0.6 else "ahead",
                            relation=d.relation,
                            confidence=d.confidence,
                        )
                        for d in detections
                    ]
                    analysis.evidence_ids = [d.id for d in detections]
                # When the model named objects, keep its grounded evidence only.
            except Exception as exc:  # model unavailable: never fail the camera call
                log.warning("Cloud vision failed, using local description: %s", exc)
                analysis = describe(detections)
                analysis.uncertainty = "I could only use basic object detection just now."
        if text_observations and not analysis.visible_text:
            analysis.visible_text = [obs.text for obs in text_observations if obs.text]
        return PerceptionResult(frame=frame, detections=detections, relations=relations, analysis=analysis)
