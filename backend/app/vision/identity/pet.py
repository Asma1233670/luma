"""Local pet reference embeddings: CLIP vision matching for cats and dogs.

This is reference-image similarity, not true pet facial recognition. It compares
the current cat/dog crop with the photos the user introduced, so two or three
varied reference photos give the honest, useful result.
"""
from __future__ import annotations

import io
import logging

import numpy as np
from PIL import Image, ImageOps

from backend.app.config import settings
from backend.app.vision.identity.download import ensure_model
from backend.app.vision.identity.encoding import crop_box, jpeg_from_rgb
from backend.app.vision.identity.models import IdentityObservation
from backend.app.vision.models import DetectedObject

log = logging.getLogger(__name__)

PET_LABELS = frozenset({"cat", "dog"})
PET_MODEL = "clip-vit-base-patch32"
PET_MODEL_VERSION = "quantized"
_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def _clip_tensor(image: Image.Image) -> np.ndarray:
    """CLIP ViT-B/32 preprocessing: shortest side 224, centre crop, normalize."""
    image = image.convert("RGB")
    width, height = image.size
    scale = 224 / min(width, height)
    resized = image.resize((max(224, round(width * scale)), max(224, round(height * scale))),
                           Image.Resampling.BICUBIC)
    left = (resized.width - 224) // 2
    top = (resized.height - 224) // 2
    crop = resized.crop((left, top, left + 224, top + 224))
    array = np.asarray(crop, dtype=np.float32) / 255.0
    array = (array - _MEAN) / _STD
    return array.transpose(2, 0, 1)[np.newaxis]


class PetEngine:
    def __init__(
        self,
        *,
        model_path: str | None = None,
        model_url: str | None = None,
        min_pixels: int | None = None,
    ) -> None:
        self.model_path = model_path or settings.pet_embedder_model
        self.model_url = model_url or settings.pet_embedder_url
        self.min_pixels = min_pixels if min_pixels is not None else settings.identity_min_pet_px
        self._session = None
        self._input = None

    def _load(self):
        if self._session is not None:
            return self._session, self._input
        import onnxruntime as ort  # lazy, like the detector

        path = ensure_model(self.model_path, self.model_url, min_bytes=1024 * 1024)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(str(path), sess_options=options,
                                             providers=["CPUExecutionProvider"])
        self._input = self._session.get_inputs()[0].name
        return self._session, self._input

    def read(self, image: bytes, detections: list[DetectedObject] | None = None
             ) -> list[IdentityObservation]:
        pets = [d for d in (detections or []) if d.label in PET_LABELS]
        if not pets:
            return []
        session, input_name = self._load()
        with Image.open(io.BytesIO(image)) as opened:
            rgb = ImageOps.exif_transpose(opened).convert("RGB")

        width, height = rgb.size
        observations: list[IdentityObservation] = []
        for detection in pets:
            source_w = round(detection.box.w * width)
            source_h = round(detection.box.h * height)
            if source_w < self.min_pixels or source_h < self.min_pixels:
                continue
            crop = crop_box(rgb, detection.box)
            if min(crop.size) < self.min_pixels:
                continue
            try:
                tensor = _clip_tensor(crop)
                output = session.run(None, {input_name: tensor})[0]
                embedding = np.asarray(output).reshape(-1).astype(float)
                data = jpeg_from_rgb(crop)
            except Exception as exc:  # never fail the whole turn for one crop
                log.debug("Skipping unusable pet crop: %s", exc)
                continue
            if embedding.size == 0:
                continue
            observations.append(IdentityObservation(
                kind="pet",
                embedding=tuple(float(v) for v in embedding),
                crop=data,
                box=detection.box,
                confidence=detection.confidence,
                source_width=source_w,
                source_height=source_h,
                crop_width=crop.width,
                crop_height=crop.height,
                species=detection.label,
                label=detection.label,
                model=PET_MODEL,
                model_version=PET_MODEL_VERSION,
            ))
        return observations
