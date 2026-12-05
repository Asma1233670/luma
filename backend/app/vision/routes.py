"""HTTP entry point for a single camera frame."""
from __future__ import annotations

import asyncio
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from starlette.status import HTTP_413_CONTENT_TOO_LARGE, HTTP_415_UNSUPPORTED_MEDIA_TYPE

from backend.app.db.client import LumaDB
from backend.app.vision.deps import get_db, get_frame_store, get_perception, get_text_reader
from backend.app.vision.detection.images import ALLOWED_TYPES, MAGIC, normalize_image
from backend.app.vision.memory_service import FrameMemoryService, ObservedFrame
from backend.app.vision.models import FRAME_LIMIT, Frame, LookResponse
from backend.app.vision.ocr.reader import TextReader
from backend.app.vision.perception import Perception
from backend.app.vision.store import FrameStore

router = APIRouter(prefix="/vision", tags=["vision"])


async def validate_image(image: UploadFile) -> tuple[bytes, str]:
    """Size, type and magic-byte check shared by /vision/look and /agent/turn."""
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


@router.post("/look", response_model=LookResponse)
async def look(
    image: UploadFile = File(...),
    question: str | None = Form(default=None),
    remember: bool = Form(default=False),
    read_text: bool = Form(default=False),
    perception: Perception = Depends(get_perception),
    frames: FrameStore = Depends(get_frame_store),
    db: LumaDB = Depends(get_db),
    text_reader: TextReader = Depends(get_text_reader),
) -> LookResponse:
    """Answer about one frame. Set remember=true only for an explicit memory write."""
    data, suffix = await validate_image(image)
    data = normalize_image(data, suffix)

    frame_id = uuid4().hex
    frame = Frame(
        id=frame_id,
        uri=f"memory://frames/{frame_id}",  # replaced by the real URI from FrameStore
        question=question.strip() if question and question.strip() else None,
        source="camera",
    )
    text_observations = await asyncio.to_thread(text_reader.read, data) if read_text else []
    result = await perception.perceive(frame, data, text_observations=text_observations)
    frame_uri = result.frame.uri
    if remember:
        service = FrameMemoryService(db=db, frames=frames)
        observed = ObservedFrame(
            frame=result.frame,
            image=data,
            suffix=suffix,
            detections=result.detections,
            relations=result.relations,
            analysis=result.analysis,
            text_observations=text_observations,
        )
        frame_uri, memory = await asyncio.to_thread(service.remember, observed)
        if memory.questions:
            result.analysis.uncertainty = memory.questions[0]  # ask once, briefly
        elif memory.hedges and not result.analysis.uncertainty:
            result.analysis.uncertainty = memory.hedges[0]     # light hedge, never a score
    return LookResponse(
        frame=result.frame,
        frame_uri=frame_uri,
        analysis=result.analysis,
        detections=result.detections,
    )


@router.get("/health")
async def health() -> dict[str, str]:
    """Cheap connectivity check for the phone during development."""
    return {"status": "ok"}
