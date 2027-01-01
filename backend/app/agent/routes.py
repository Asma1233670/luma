"""One conversational turn: the agent decides whether to see, remember, or both."""
from __future__ import annotations

import asyncio
import base64
import io
import logging
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agents import Agent, ModelSettings, RunConfig, Runner
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from PIL import Image
from pydantic import BaseModel

from backend.app.agent.audio import MAX_AUDIO_BYTES, audio_format, has_speech, to_wav
from backend.app.agent.context import CurrentFrame, LumaContext
from backend.app.agent.deps import get_agent
from backend.app.agent.luma import FirstToolModel
from backend.app.agent.spoken import to_spoken_text
from backend.app.agent.tools.vision_tools import background_scene
from backend.app.agent.stream import FrameStreamStore, get_frame_stream
from backend.app.db.client import LumaDB
from backend.app.llm import model_extra_body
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
# Luma's last answer per session, kept outside the replayed history. A spoken
# turn uses it to reject a microphone that recorded Luma's own voice.
_LAST_ANSWERS: OrderedDict[str, str] = OrderedDict()
_MAX_HISTORY_ITEMS = 40
_MAX_SESSIONS = 32

log = logging.getLogger(__name__)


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


class VoiceTurnResponse(TurnResponse):
    transcript: str
    # True when the clip was silence (or Luma's own echo): the client should
    # simply listen again instead of speaking a "missed" answer.
    silent: bool = False


# A spoken clip is a few hundred kilobytes; the cap stops a stray upload from
# filling memory. The clip is never written to disk.
VOICE_MAX_BYTES = MAX_AUDIO_BYTES

# The audio itself is the user's message; this text only frames it for the model.
VOICE_PROMPT = "The user's message is the audio below. Listen to it, then handle the request."


def _history_for_session(items: list, transcript: str | None,
                         *, voice: bool = False) -> list:
    """Keep the words, not the audio, and drop the internal transcript tool.

    The SDK otherwise replays the full base64 clip on every following turn, which
    is large and slow. Reasoning items are also dropped: Chat Completions does
    not need them and they make the history grow.

    A spoken turn keeps only the user's words from *this* turn. Its assistant
    answer and tool outputs are not replayed, otherwise the model copies an old
    answer (or an old scene) instead of calling observe again for "right now".
    Earlier turns, including typed ones, are kept as they were.
    """
    start = 0
    for index, item in enumerate(items):
        if isinstance(item, dict) and item.get("role") == "user":
            start = index

    cleaned: list = []
    note_call_ids: set[str] = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            cleaned.append(item)
            continue
        current_voice_turn = voice and index >= start
        if current_voice_turn and item.get("role") != "user":
            continue
        item_type = item.get("type")
        if item_type == "reasoning":
            continue
        if item_type == "function_call" and item.get("name") == "note_utterance":
            call_id = item.get("call_id")
            if call_id:
                note_call_ids.add(call_id)
            continue
        if item_type == "function_call_output" and item.get("call_id") in note_call_ids:
            continue
        if item.get("role") == "user" and isinstance(item.get("content"), list):
            if current_voice_turn:
                # Keep the words alone: the "audio below" framing belongs to the
                # turn that had audio, not to a text-only replay.
                cleaned.append({**item, "content": [
                    {"type": "input_text", "text": transcript or "[voice message]"}
                ]})
                continue
            parts: list = []
            replaced = False
            for part in item["content"]:
                if isinstance(part, dict) and part.get("type") == "input_audio":
                    if not replaced:
                        parts.append({"type": "input_text",
                                      "text": transcript or "[voice message]"})
                        replaced = True
                    continue
                parts.append(part)
            item = {**item, "content": parts}
        cleaned.append(item)
    return cleaned


def _session_key(session_id: str | None) -> str:
    key = (session_id or "").strip()
    if len(key) > 64:
        raise HTTPException(status_code=400, detail="Invalid session id.")
    return key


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


async def _run_turn(
    *,
    question: str | None,
    session_key: str,
    image: UploadFile | None,
    audio: bytes | None = None,
    audio_format: str | None = None,
    agent: Agent[LumaContext],
    db: LumaDB,
    understanding: FrameUnderstanding,
    detector: Detector,
    text_reader: TextReader,
    identity_reader: IdentityReader,
    identity_store: IdentityStore,
    frames: FrameStore,
    stream: FrameStreamStore,
) -> tuple[TurnResponse, str]:
    """Build the context from the newest frame (or attached image) and run the agent.

    A spoken turn carries the WAV clip itself; a typed turn carries its words.
    The frame stays in memory until observe() actually uses it, so a memory-only
    question leaves no Image node and no file on disk.
    """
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
            question=question or "",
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
        last_answer=_LAST_ANSWERS.get(session_key) if session_key else None,
    )
    if frame is not None:
        # Vision is always part of Luma: a short background view is prepared
        # before the model runs. The model sees it on every camera turn but is
        # told not to describe it unless the user asks.
        try:
            text_observations = await asyncio.to_thread(text_reader.read, frame.image)
        except Exception:
            log.warning("background OCR failed", exc_info=True)
            text_observations = []
        context.scene_summary = await background_scene(
            frame, detections, understanding, text_observations)
    if audio is not None:
        if audio_format is None:
            raise HTTPException(status_code=415, detail="Unsupported audio format.")
        # Force only the transcript: it is infrastructure for showing what was heard
        # and for replaying text instead of audio. Every other tool is the model's
        # own choice, guided by the instructions and the camera status.
        agent = agent.clone(model=FirstToolModel(agent.model, "note_utterance"))
        content: list | str = [
            {"type": "input_text", "text": VOICE_PROMPT},
            {"type": "input_audio", "input_audio": {
                "data": base64.b64encode(audio).decode("ascii"),
                "format": audio_format,
            }},
        ]
    else:
        content = question or ""
        # Typed debug/script turns have no audio, so the transcript tool is not
        # available to them. The spoken product path keeps it.
        agent = agent.clone(tools=[tool for tool in agent.tools
                                   if getattr(tool, "name", "") != "note_utterance"])

    history = _HISTORIES.get(session_key, []) if session_key else []
    result = await Runner.run(
        agent,
        history + [{"role": "user", "content": content}],
        context=context,
        run_config=RunConfig(model_settings=ModelSettings(
            temperature=0.0 if audio is not None else 0.2,
            extra_body=model_extra_body(),
        )),
    )

    transcript = (context.spoken_transcript or "").strip()
    actions = [name for name in context.actions if name != "note_utterance"]
    if audio is not None:
        log.info("voice session=%s transcript=%r actions=%s echo=%s",
                 session_key, transcript, actions, context.echo_detected)

    # A spoken turn that heard only Luma's own previous answer is an echo: say
    # nothing and let the client listen again.
    if audio is not None and context.echo_detected:
        return (TurnResponse(answer="", detections=[], evidence_ids=[], actions=[]), "")
    # Audio with energy but no usable words: a short, honest miss. Never replay
    # the previous question's answer.
    if audio is not None and not transcript:
        return (TurnResponse(answer="I didn't catch that. Please try again.",
                             detections=[], evidence_ids=[], actions=[]), "")

    if session_key:
        stored = _history_for_session(result.to_input_list(), transcript,
                                      voice=audio is not None)
        _HISTORIES[session_key] = _trim_history(stored)
        _HISTORIES.move_to_end(session_key)
        _LAST_ANSWERS[session_key] = str(result.final_output)
        _LAST_ANSWERS.move_to_end(session_key)
        while len(_HISTORIES) > _MAX_SESSIONS:
            dropped, _ = _HISTORIES.popitem(last=False)
            _LAST_ANSWERS.pop(dropped, None)
    response = TurnResponse(
        answer=to_spoken_text(str(result.final_output)),
        detections=detections,
        evidence_ids=list(context.evidence_ids),
        actions=actions,
    )
    return response, transcript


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
    one-shot.
    """
    question = message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="The message is empty.")
    response, _ = await _run_turn(
        question=question,
        session_key=_session_key(session_id),
        image=image,
        agent=agent, db=db, understanding=understanding, detector=detector,
        text_reader=text_reader, identity_reader=identity_reader,
        identity_store=identity_store, frames=frames, stream=stream,
    )
    return response


@router.post("/voice")
async def voice_turn(
    audio: UploadFile = File(...),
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
) -> VoiceTurnResponse:
    """One spoken turn: the omni model hears the clip directly and answers it.

    The phone's m4a/WebM is converted to WAV in memory first. The audio is never
    written to disk or the graph; after the turn only its transcript joins the
    session history, so voice and typed turns share one conversation.
    """
    session_key = _session_key(session_id)

    data = await audio.read(VOICE_MAX_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The recording is empty.")
    if len(data) > VOICE_MAX_BYTES:
        raise HTTPException(status_code=413, detail="The recording is too large.")

    suffix = Path(audio.filename or "").suffix.lower()
    if audio_format(suffix) is None:
        raise HTTPException(status_code=415,
                            detail="Use an m4a, mp3, wav or webm recording.")

    try:
        wav = await to_wav(data, suffix)
    except Exception as error:
        raise HTTPException(status_code=502,
                            detail="Could not process the recording.") from error

    if not has_speech(wav):
        # Silence must never reach the model: forced to transcribe it, the model
        # can invent the previous question and answer that instead.
        log.info("voice session=%s silent clip", session_key)
        return VoiceTurnResponse(answer="", transcript="", silent=True)

    response, transcript = await _run_turn(
        question=None,
        session_key=session_key,
        image=None,
        audio=wav,
        audio_format="wav",
        agent=agent, db=db, understanding=understanding, detector=detector,
        text_reader=text_reader, identity_reader=identity_reader,
        identity_store=identity_store, frames=frames, stream=stream,
    )
    return VoiceTurnResponse(**response.model_dump(), transcript=transcript,
                             silent=not response.answer and not transcript)
