"""The local identity boundary.

The rest of Luma depends on ``IdentityReader``. Production uses the local
OpenCV/ONNX engines; tests inject a fake so no models are downloaded or run.
"""
from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from backend.app.vision.identity.models import IdentityObservation
from backend.app.vision.identity.person import FaceEngine
from backend.app.vision.identity.pet import PetEngine
from backend.app.vision.models import DetectedObject


@runtime_checkable
class IdentityReader(Protocol):
    def read(self, image: bytes, detections: list[DetectedObject] | None = None, *,
             kind: Literal["person", "pet"] | None = None) -> list[IdentityObservation]:
        """Return faces and/or introduced-pet crops with local embeddings."""


class LocalIdentityReader:
    """People via YuNet/SFace; pets via CLIP reference-image embeddings."""

    def __init__(self, face: FaceEngine | None = None, pet: PetEngine | None = None) -> None:
        self._face = face
        self._pet = pet

    @property
    def face(self) -> FaceEngine:
        if self._face is None:
            self._face = FaceEngine()
        return self._face

    @property
    def pet(self) -> PetEngine:
        if self._pet is None:
            self._pet = PetEngine()
        return self._pet

    def read(self, image: bytes, detections: list[DetectedObject] | None = None, *,
             kind: Literal["person", "pet"] | None = None) -> list[IdentityObservation]:
        observations: list[IdentityObservation] = []
        if kind in (None, "person"):
            observations.extend(self.face.read(image))
        if kind in (None, "pet"):
            observations.extend(self.pet.read(image, detections))
        return observations
