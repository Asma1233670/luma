"""Shared image upload validation and the vision health check."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, UploadFile
from starlette.status import HTTP_413_CONTENT_TOO_LARGE, HTTP_415_UNSUPPORTED_MEDIA_TYPE

from backend.app.vision.detection.images import ALLOWED_TYPES, MAGIC
from backend.app.vision.models import FRAME_LIMIT

router = APIRouter(prefix="/vision", tags=["vision"])


async def validate_image(image: UploadFile) -> tuple[bytes, str]:
    """Size, type and magic-byte check shared by /agent/frame and /agent/turn."""
    content_type = (image.content_type or "").split(";", 1)[0].strip().lower()
    if content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Send a JPEG, PNG or WebP image.",
        )

    data = await image.read(FRAME_LIMIT + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The image is empty.")
    if len(data) > FRAME_LIMIT:
        raise HTTPException(
            status_code=HTTP_413_CONTENT_TOO_LARGE,
            detail=f"Image exceeds the {FRAME_LIMIT // (1024 * 1024)} MB limit.",
        )
    if not MAGIC[content_type](data):
        raise HTTPException(
            status_code=HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail="Not a valid image."
        )
    return data, ALLOWED_TYPES[content_type]


@router.get("/health")
async def health() -> dict[str, str]:
    """Cheap connectivity check for the phone during development."""
    return {"status": "ok"}
