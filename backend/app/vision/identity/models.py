"""Plain data shapes for saved visual identities.

Nothing here calls a model or touches the database. The reader returns
``IdentityObservation`` values; the matcher turns them plus enrolled samples into
``IdentityMatch`` values for the agent.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from backend.app.vision.models import Box

IdentityKind = Literal["person", "pet"]


@dataclass(frozen=True)
class IdentityObservation:
    """One face or pet crop found in the current frame, with its local embedding."""

    kind: IdentityKind
    embedding: tuple[float, ...]
    crop: bytes                    # small reference-sized JPEG/PNG for the sample
    box: Box                       # normalised position in the frame
    confidence: float              # detector/reader confidence, not identity confidence
    source_width: int              # original face/pet region, in pixels
    source_height: int
    crop_width: int
    crop_height: int
    species: str | None = None     # "cat" / "dog" for pets
    label: str | None = None       # detector label, e.g. "person", "cat"
    model: str = ""
    model_version: str = ""


@dataclass(frozen=True)
class IdentityMatch:
    """A saved identity that matched one observation above the same-subject floor."""

    identity_id: str
    name: str
    kind: IdentityKind
    confidence: float              # calibrated identity confidence, 0..0.99
    sample_id: str
    box: Box
    species: str | None = None


@dataclass(frozen=True)
class EnrolledSample:
    """One persisted reference embedding, already attached to an Entity."""

    entity_id: str
    name: str
    kind: IdentityKind
    sample_id: str
    embedding: tuple[float, ...]
    species: str | None = None
