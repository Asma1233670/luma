"""Local people embeddings: YuNet face detection + SFace recognition (OpenCV Zoo).

Both models are small ONNX files downloaded once into the detector cache. All
matching happens on the machine; no face image or embedding leaves it.
"""
from __future__ import annotations

import io
import logging

import numpy as np
from PIL import Image, ImageOps

from backend.app.config import settings
from backend.app.vision.identity.download import ensure_model
from backend.app.vision.identity.encoding import jpeg_from_bgr
from backend.app.vision.identity.models import IdentityObservation
from backend.app.vision.models import Box

log = logging.getLogger(__name__)

FACE_MODEL = "sface"
FACE_MODEL_VERSION = "2021dec"


class FaceEngine:
    def __init__(
        self,
        *,
        detector_model: str | None = None,
        detector_url: str | None = None,
        recognizer_model: str | None = None,
        recognizer_url: str | None = None,
        confidence: float | None = None,
    ) -> None:
        self.detector_model = detector_model or settings.face_detector_model
        self.detector_url = detector_url or settings.face_detector_url
        self.recognizer_model = recognizer_model or settings.face_recognizer_model
        self.recognizer_url = recognizer_url or settings.face_recognizer_url
        self.confidence = confidence if confidence is not None else settings.face_confidence
        self._detector = None
        self._recognizer = None

    def _load(self):
        if self._detector is not None and self._recognizer is not None:
            return self._detector, self._recognizer
        import cv2  # lazy: importing the app never loads OpenCV's model code

        detector_path = ensure_model(self.detector_model, self.detector_url)
        recognizer_path = ensure_model(self.recognizer_model, self.recognizer_url)
        self._detector = cv2.FaceDetectorYN.create(
            str(detector_path), "", (320, 320),
            score_threshold=float(self.confidence), nms_threshold=0.3, top_k=5000,
        )
        self._recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
        return self._detector, self._recognizer

    def read(self, image: bytes) -> list[IdentityObservation]:
        detector, recognizer = self._load()
        with Image.open(io.BytesIO(image)) as opened:
            rgb = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))

        import cv2  # local import matches the rest of this module

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        detector.setInputSize((width, height))
        _, faces = detector.detect(bgr)
        if faces is None:
            return []

        observations: list[IdentityObservation] = []
        for face in np.asarray(faces):
            score = float(face[-1])
            if score < self.confidence:
                continue
            x, y, face_w, face_h = (float(v) for v in face[:4])
            try:
                box = Box.from_list([x / width, y / height, face_w / width, face_h / height])
            except ValueError:
                continue
            try:
                aligned = recognizer.alignCrop(bgr, np.asarray(face, dtype=np.float32).reshape(1, -1))
                embedding = np.asarray(recognizer.feature(aligned)).reshape(-1).astype(float)
                crop = jpeg_from_bgr(aligned)
            except Exception as exc:  # a bad crop must not break the whole frame
                log.debug("Skipping unusable face crop: %s", exc)
                continue
            if embedding.size == 0:
                continue
            observations.append(IdentityObservation(
                kind="person",
                embedding=tuple(float(v) for v in embedding),
                crop=crop,
                box=box,
                confidence=score,
                source_width=max(1, round(face_w)),
                source_height=max(1, round(face_h)),
                crop_width=int(aligned.shape[1]),
                crop_height=int(aligned.shape[0]),
                label="person",
                model=FACE_MODEL,
                model_version=FACE_MODEL_VERSION,
            ))
        return observations
