"""Small image helpers shared by the local identity engines. No model calls."""
from __future__ import annotations

import io

from PIL import Image

from backend.app.vision.models import Box


def jpeg_from_rgb(image: Image.Image, *, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def jpeg_from_bgr(array) -> bytes:
    import cv2
    import numpy as np

    rgb = cv2.cvtColor(np.asarray(array), cv2.COLOR_BGR2RGB)
    return jpeg_from_rgb(Image.fromarray(rgb))


def crop_box(image: Image.Image, box: Box, *, margin: float = 0.05) -> Image.Image:
    """Crop a normalised box with a little breathing room, clamped to the image."""
    width, height = image.size
    pad_x, pad_y = box.w * margin, box.h * margin
    left = max(0, round((box.x - pad_x) * width))
    top = max(0, round((box.y - pad_y) * height))
    right = min(width, round((box.x + box.w + pad_x) * width))
    bottom = min(height, round((box.y + box.h + pad_y) * height))
    if right <= left or bottom <= top:
        return image.crop((0, 0, 1, 1))
    return image.crop((left, top, right, bottom))
