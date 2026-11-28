"""Small image helpers shared by the camera upload paths."""
from __future__ import annotations

import io

from PIL import Image, ImageOps

from backend.app.vision.models import FRAME_LIMIT

ALLOWED_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
MAGIC = {
    "image/jpeg": lambda b: b.startswith(b"\xff\xd8\xff"),
    "image/png": lambda b: b.startswith(b"\x89PNG\r\n\x1a\n"),
    "image/webp": lambda b: b.startswith(b"RIFF") and b[8:12] == b"WEBP",
}


def suffix_for_image(data: bytes) -> str | None:
    """File suffix for raw frame bytes, or None if they are not a supported image."""
    for content_type, suffix in ALLOWED_TYPES.items():
        if MAGIC[content_type](data):
            return suffix
    return None


def normalize_image(data: bytes, suffix: str) -> bytes:
    """Apply EXIF rotation so detection boxes and phone preview coordinates agree.

    Phones often rotate JPEGs with metadata rather than pixels. The detector,
    frame understanding and box overlay all assume pixels are already upright.
    """
    if suffix != ".jpg" or len(data) > FRAME_LIMIT:
        return data
    try:
        with Image.open(io.BytesIO(data)) as picture:
            if picture.getexif().get(274, 1) in (1, None):
                return data
            upright = ImageOps.exif_transpose(picture).convert("RGB")
    except Exception:  # validation already checked the magic bytes
        return data
    buffer = io.BytesIO()
    upright.save(buffer, format="JPEG", quality=92)
    return buffer.getvalue()
