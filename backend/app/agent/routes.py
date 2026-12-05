"""One conversational turn: the agent decides whether to see, remember, or both."""
from __future__ import annotations

import asyncio
import io
from collections import OrderedDict
from datetime import datetime, timezone
from uuid import uuid4

from agents import Agent, Runner
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from backend.app.agent.context import CurrentFrame, LumaContext
from backend.app.agent.deps import get_agent
from backend.app.agent.stream import FrameStreamStore, get_frame_stream
from backend.app.db.client import LumaDB
from backend.app.vision.deps import (get_db, get_detector, get_frame_store, get_identity_reader,
                                     get_identity_store, get_text_reader, get_understanding)
from backend.app.vision.detection.detector import Detector
from backend.app.vision.detection.geometry import relate
from backend.app.vision.detection.images import normalize_image
from backend.app.vision.identity.reader import IdentityReader
from backend.app.vision.identity.store import IdentityStore
from backend.app.vision.memory_service import FrameMemoryService
from backend.app.vision.models import DetectedObject
from backend.app.vision.routes import validate_image
from backend.app.vision.ocr.reader import TextReader
from backend.app.vision.understanding import FrameUnderstanding
from backend.app.vision.store import FrameStore

router = APIRouter(prefix="/agent", tags=["agent"])

# Chat Completions is stateless, so the recent turns of each live session are
# resent as the conversation. They live in RAM only; a restart starts fresh.
# The least recently used session is dropped once _MAX_SESSIONS are live.
_HISTORIES: OrderedDict[str, list] = OrderedDict()
_MAX_HISTORY_ITEMS = 40
_MAX_SESSIONS = 32


def _is_user_turn(item: object) -> bool:
    return isinstance(item, dict) and item.get("role") == "user"


def _trim_history(items: list) -> list:
    """Keep whole turns, so the history never starts with an orphaned tool output."""
    if len(items) <= _MAX_HISTORY_ITEMS:
        return items
    start = len(items) - _MAX_HISTORY_ITEMS
    while start < len(items) and not _is_user_turn(items[start]):
        start += 1
    if start >= len(items):
        start = next((index for index in range(len(items) - 1, -1, -1)
                      if _is_user_turn(items[index])), 0)
    return items[start:]


class TurnResponse(BaseModel):
    answer: str
    detections: list[DetectedObject] = []
    evidence_ids: list[str] = []  # boxes the agent actually used
    actions: list[str] = []       # tool names used, e.g. observe / last_seen


@router.post("/frame")
async def upload_frame(
    session_id: str = Form(...),
    image: UploadFile = File(...),
    stream: FrameStreamStore = Depends(get_frame_stream),
) -> dict[str, bool]:
    """Accept one frame from the live camera stream; never detect, speak or persist."""
    session = session_id.strip()
    if not session or len(session) > 64:
        raise HTTPException(status_code=400, detail="Invalid session id.")
    data, suffix = await validate_image(image)
    await stream.put(session, normalize_image(data, suffix), suffix)
    return {"ok": True}


@router.post("/turn")
async def turn(
    message: str = Form(...),
    image: UploadFile | None = File(default=None),
    session_id: str | None = Form(default=None),
    agent: Agent[LumaContext] = Depends(get_agent),
    db: LumaDB = Depends(get_db),
    understanding: FrameUnderstanding = Depends(get_understanding),
    detector: Detector = Depends(get_detector),
    text_reader: TextReader = Depends(get_text_reader),
    identity_reader: IdentityReader = Depends(get_identity_reader),
    identity_store: IdentityStore = Depends(get_identity_store),
    frames: FrameStore = Depends(get_frame_store),
    stream: FrameStreamStore = Depends(get_frame_stream),
) -> TurnResponse:
    """Answer one message using the newest live frame, or an explicitly attached one.

    A session id keeps the recent turns of this chat; without one the turn is a
    one-shot. The frame stays in memory until observe() actually uses it, so a
    memory-only question leaves no Image node and no file on disk.
    """
    question = message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="The message is empty.")

    session_key = (session_id or "").strip()
    if len(session_key) > 64:
        raise HTTPException(status_code=400, detail="Invalid session id.")

    data: bytes | None = None
    suffix = ".jpg"
    captured_at = datetime.now(timezone.utc)
    if image is not None:
        data, suffix = await validate_image(image)
        data = normalize_image(data, suffix)
    elif session_key:
        streamed = await stream.get(session_key)
        if streamed is not None:
            data, suffix, captured_at = streamed.data, streamed.suffix, streamed.captured_at

    frame = None
    detections: list[DetectedObject] = []
    if data is not None:
        detections = await asyncio.to_thread(detector.detect, data)
        relations = relate(detections)
        for relation in relations:
            if relation.subject < len(detections) and detections[relation.subject].relation is None:
                detections[relation.subject].relation = relation.phrase
        try:
            with Image.open(io.BytesIO(data)) as picture:
                width, height = picture.size
        except Exception:  # magic bytes passed; decoding should not fail the turn
            width, height = None, None
        frame = CurrentFrame(
            id=uuid4().hex,
            image=data,
            question=question,
            detections=[d.model_dump() for d in detections],
            relations=[r.model_dump() for r in relations],
            width=width,
            height=height,
            suffix=suffix,
            source="camera",
            captured_at=captured_at,
        )

    context = LumaContext(
        db=db,
        frame=frame,
        understanding=understanding,
        text_reader=text_reader,
        identity_reader=identity_reader,
        identity_store=identity_store,
        service=FrameMemoryService(db=db, frames=frames),
    )
    history = _HISTORIES.get(session_key, []) if session_key else []
    result = await Runner.run(
        agent,
        history + [{"role": "user", "content": question}],
        context=context,
    )
    if session_key:
        _HISTORIES[session_key] = _trim_history(result.to_input_list())
        _HISTORIES.move_to_end(session_key)
        while len(_HISTORIES) > _MAX_SESSIONS:
            _HISTORIES.popitem(last=False)
    return TurnResponse(
        answer=str(result.final_output),
        detections=detections,
        evidence_ids=list(context.evidence_ids),
        actions=list(context.actions),
    )
