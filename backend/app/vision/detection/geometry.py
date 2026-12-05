"""Cheap geometry over normalised boxes: ON / INSIDE / LEFT_OF / NEAR.

This runs before any language model, so spatial claims have a deterministic
basis and can be stored as graph edges with confidence from the detector.
"""
from __future__ import annotations

from dataclasses import dataclass

from backend.app.vision.models import DetectedObject, SpatialRelation

# Things other objects are commonly resting on or next to.
SUPPORT_LABELS = frozenset({
    "dining table", "table", "chair", "couch", "sofa", "bed", "desk", "shelf",
    "counter", "floor", "ground", "refrigerator", "sink", "laptop", "tv",
    "microwave", "oven", "bench", "toilet",
})

_PRIORITY = {"ON": 0, "INSIDE": 1, "LEFT_OF": 2, "NEAR": 3}


@dataclass(frozen=True)
class _Candidate:
    anchor: int
    kind: str
    phrase: str
    flip: bool
    score: float


def _overlap(a, b, axis: str) -> float:
    a0, a1 = getattr(a, axis), getattr(a, axis) + getattr(a, "w" if axis == "x" else "h")
    b0, b1 = getattr(b, axis), getattr(b, axis) + getattr(b, "w" if axis == "x" else "h")
    return max(0.0, min(a1, b1) - max(a0, b0))


def _classify(subject: DetectedObject, anchor: DetectedObject, anchor_index: int) -> _Candidate | None:
    label = anchor.label
    overlap_x = _overlap(subject.box, anchor.box, "x")
    overlap_y = _overlap(subject.box, anchor.box, "y")
    subject_bottom = subject.box.y + subject.box.h

    if anchor.box.y > subject.box.y and abs(subject_bottom - anchor.box.y) < 0.12:
        if overlap_x > 0.35 * min(subject.box.w, anchor.box.w):
            return _Candidate(anchor_index, "ON", f"on the {label}", False, anchor.confidence)

    subject_center_x, subject_center_y = subject.box.cx, subject.box.y + subject.box.h / 2
    anchor_center_x, anchor_center_y = anchor.box.cx, anchor.box.y + anchor.box.h / 2
    if (anchor.box.x < subject_center_x < anchor.box.x + anchor.box.w
            and anchor.box.y < subject_center_y < anchor.box.y + anchor.box.h
            and subject.box.area < anchor.box.area * 0.7
            and overlap_x > 0.5 * subject.box.w and overlap_y > 0.5 * subject.box.h):
        return _Candidate(anchor_index, "INSIDE", f"inside the {label}", False, anchor.confidence)

    if overlap_y > 0.3 * min(subject.box.h, anchor.box.h):
        if subject_center_x < anchor_center_x - 0.12:
            return _Candidate(anchor_index, "LEFT_OF", f"to the left of the {label}", False, anchor.confidence)
        if subject_center_x > anchor_center_x + 0.12:
            return _Candidate(anchor_index, "LEFT_OF", f"to the right of the {label}", True, anchor.confidence)

    distance = ((subject_center_x - anchor_center_x) ** 2 + (subject_center_y - anchor_center_y) ** 2) ** 0.5
    if distance < 0.22:
        return _Candidate(anchor_index, "NEAR", f"near the {label}", False, anchor.confidence * 0.8)
    return None


def relate(detections: list[DetectedObject]) -> list[SpatialRelation]:
    """One best relation per detection, so the assistant never stacks phrases."""
    best: dict[int, _Candidate] = {}
    for i, subject in enumerate(detections):
        for j, anchor in enumerate(detections):
            if i == j or anchor.label not in SUPPORT_LABELS:
                continue
            if anchor.box.area < subject.box.area * 0.8:
                continue
            candidate = _classify(subject, anchor, j)
            if candidate is None:
                continue
            current = best.get(i)
            if current is None or (_PRIORITY[candidate.kind], -candidate.score) < (
                    _PRIORITY[current.kind], -current.score):
                best[i] = candidate
    return [
        SpatialRelation(subject=i, kind=c.kind, object=c.anchor, flip=c.flip, phrase=c.phrase)
        for i, c in sorted(best.items())
    ]
