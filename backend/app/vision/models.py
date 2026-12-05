"""Data contracts for the vision pipeline.

These are plain shapes: no camera or model calls happen here.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator

FRAME_LIMIT = 8 * 1024 * 1024  # max upload size, enforced by the API too


class Box(BaseModel):
    """Normalised frame box: x/y = top-left, w/h = size, all 0..1."""

    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0, le=1)
    h: float = Field(gt=0, le=1)

    @field_validator("x", "y", "w", "h")
    @classmethod
    def finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("box values must be finite numbers")
        return value

    @classmethod
    def from_list(cls, values) -> "Box":
        if not isinstance(values, (list, tuple)) or len(values) != 4:
            raise ValueError("box must be [x, y, w, h]")
        nums = []
        for value in values:
            if isinstance(value, bool):
                raise ValueError("box values must be finite numbers")
            try:  # accepts Python numbers and numpy scalars from ONNX output
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError("box values must be finite numbers") from None
            if not math.isfinite(number):
                raise ValueError("box values must be finite numbers")
            nums.append(number)
        x, y = min(max(nums[0], 0.0), 1.0), min(max(nums[1], 0.0), 1.0)
        w, h = min(nums[2], 1.0 - x), min(nums[3], 1.0 - y)
        if w <= 0.001 or h <= 0.001:
            raise ValueError("box has no area inside the frame")
        return cls(x=x, y=y, w=w, h=h)

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def area(self) -> float:
        return self.w * self.h

    def as_list(self) -> list[float]:
        return [round(self.x, 4), round(self.y, 4), round(self.w, 4), round(self.h, 4)]


class DetectedObject(BaseModel):
    id: str = Field(default_factory=lambda: f"det_{uuid4().hex[:12]}")
    label: str
    confidence: float = Field(ge=0, le=1)
    box: Box
    relation: str | None = None  # spoken phrase, e.g. "on the dining table"


class IdentityHint(BaseModel):
    """A saved-identity candidate for the vision prompt, never biometric data."""

    identity_id: str
    name: str
    kind: Literal["person", "pet"]
    confidence: float = Field(ge=0, le=1)
    certainty: Literal["certain", "fairly sure", "not sure"]
    species: str | None = None
    where: str | None = None   # coarse image position: left / right / ahead


class Frame(BaseModel):
    id: str
    uri: str
    captured_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    width: int | None = None
    height: int | None = None
    source: Literal["camera", "file", "demo"] = "camera"
    question: str | None = None
    # Grounded local matches for this frame only. Empty means "do not name anyone".
    identity_hints: list[IdentityHint] = Field(default_factory=list)


class SceneObject(BaseModel):
    label: str
    where: str | None = None       # spoken position: left / ahead / right
    relation: str | None = None    # "on the table" etc.
    confidence: float = Field(ge=0, le=1, default=0.0)


class MemoryCandidate(BaseModel):
    """A fact the model noticed, ready for confidence-gated verification and storage."""

    kind: Literal["sighting", "person", "pet", "place", "document", "reminder", "other"]
    text: str
    confidence: float = Field(ge=0, le=1)
    thing: str | None = None   # object/person/place name, extracted from the frame
    place: str | None = None   # where it was seen, if visible
    context: str | None = None # short supporting detail


class TextObservation(BaseModel):
    """One piece of text found by OCR, grounded to a frame box."""

    id: str = Field(default_factory=lambda: f"txt_{uuid4().hex[:12]}")
    text: str
    confidence: float = Field(ge=0, le=1)
    box: Box
    order: int = 0


class SceneAnalysis(BaseModel):
    """Structured, validated result returned by the multimodal model."""

    description: str
    objects: list[SceneObject] = Field(default_factory=list)
    visible_text: list[str] = Field(default_factory=list)  # OCR-backed evidence
    memories: list[MemoryCandidate] = Field(default_factory=list)
    uncertainty: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)


class SpatialRelation(BaseModel):
    """A geometry-derived edge between two detections, by their list positions."""

    subject: int
    kind: Literal["ON", "INSIDE", "NEAR", "LEFT_OF"]
    object: int
    flip: bool = False  # graph edge runs object -> subject (used for "right of")
    phrase: str         # what the assistant can say: "on the dining table"


class PerceptionResult(BaseModel):
    """Output of the deterministic pass, before any multimodal interpretation."""

    frame: Frame
    detections: list[DetectedObject]
    relations: list[SpatialRelation]
    analysis: SceneAnalysis


class LookResponse(BaseModel):
    """One frame and its interpretation, returned to the mobile client."""

    frame: Frame
    frame_uri: str
    analysis: SceneAnalysis
    detections: list[DetectedObject]
