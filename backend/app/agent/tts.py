"""Local neural speech for Luma's spoken answers.

Piper runs on the CPU, needs no API key and works offline once its voice model
is downloaded. The model is loaded once and clips are kept in RAM for a few
minutes so the browser and the phone can both fetch the same WAV by URL.
Nothing is written to the graph or to disk.
"""
from __future__ import annotations

import asyncio
import io
import logging
import threading
import wave
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel

from backend.app.agent.spoken import to_spoken_text
from backend.app.config import settings

log = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["agent"])

MAX_TEXT = 4000


class SpeechClipCache:
    """A small in-memory shelf of generated clips, addressed by an opaque token."""

    def __init__(self, max_items: int = 64, ttl_seconds: float = 600.0) -> None:
        self.max_items = max_items
        self.ttl = timedelta(seconds=ttl_seconds)
        self._items: OrderedDict[str, tuple[bytes, datetime]] = OrderedDict()

    def put(self, wav: bytes) -> str:
        token = uuid4().hex
        self._items[token] = (wav, datetime.now(timezone.utc) + self.ttl)
        self._items.move_to_end(token)
        while len(self._items) > self.max_items:
            self._items.popitem(last=False)
        return token

    def get(self, token: str) -> bytes | None:
        item = self._items.get(token)
        if item is None:
            return None
        wav, expires = item
        if datetime.now(timezone.utc) > expires:
            self._items.pop(token, None)
            return None
        self._items.move_to_end(token)
        return wav

    def clear(self) -> None:
        self._items.clear()


_cache = SpeechClipCache()
_voice: Any = None
_voice_lock = threading.Lock()
_speech_lock = threading.Lock()
_load_failed = False


def voice_path() -> Path:
    return Path(settings.tts_dir) / f"{settings.tts_voice}.onnx"


def load_voice() -> Any:
    """Load the voice once; a missing or broken model disables speech quietly."""
    global _voice, _load_failed
    if _voice is not None or _load_failed:
        return _voice
    with _voice_lock:
        if _voice is not None or _load_failed:
            return _voice
        if not settings.tts_enabled:
            _load_failed = True
            return None
        path = voice_path()
        if not path.exists():
            log.warning("TTS voice model not found at %s; using system speech", path)
            _load_failed = True
            return None
        try:
            from piper_tts import PiperVoice  # optional at runtime: no model, no import
            _voice = PiperVoice.load(str(path))
        except Exception:
            log.warning("Could not load the TTS voice at %s", path, exc_info=True)
            _load_failed = True
            return None
        log.info("TTS voice ready: %s", settings.tts_voice)
        return _voice


def synthesize(text: str) -> bytes | None:
    """Return a 16-bit mono WAV, or None when local speech is unavailable."""
    voice = load_voice()
    if voice is None:
        return None
    from piper_tts import SynthesisConfig

    scale = min(2.0, max(0.5, settings.tts_length_scale))
    with _speech_lock:  # one synthesis at a time: Piper is not thread-safe
        buffer = io.BytesIO()
        try:
            with wave.open(buffer, "wb") as wav_file:
                voice.synthesize_wav(text, wav_file, SynthesisConfig(
                    length_scale=scale, sentence_silence=0.12))
        except Exception:
            log.warning("TTS synthesis failed", exc_info=True)
            return None
    return buffer.getvalue()


class TtsRequest(BaseModel):
    text: str


@router.post("/tts")
async def create_speech(request: TtsRequest) -> dict[str, str]:
    """Synthesize one answer and return a short-lived URL to the WAV."""
    if not settings.tts_enabled:
        raise HTTPException(status_code=503, detail="Server speech is disabled.")
    text = to_spoken_text(request.text).strip()
    if not text:
        raise HTTPException(status_code=400, detail="The text is empty.")
    if len(text) > MAX_TEXT:
        raise HTTPException(status_code=413, detail="The text is too long to speak.")
    wav = await asyncio.to_thread(synthesize, text)
    if wav is None:
        raise HTTPException(status_code=503, detail="Server speech is unavailable.")
    return {"url": f"/agent/tts/{_cache.put(wav)}.wav"}


@router.get("/tts/{token}.wav")
async def get_speech(token: str) -> Response:
    if len(token) != 32 or not token.isalnum():
        raise HTTPException(status_code=404, detail="Unknown speech clip.")
    wav = _cache.get(token)
    if wav is None:
        raise HTTPException(status_code=404, detail="That speech clip has expired.")
    return Response(content=wav, media_type="audio/wav",
                    headers={"Cache-Control": "no-store"})


async def warm_speech() -> None:
    """Load the voice in the background so the first answer is not delayed."""
    if not settings.tts_enabled or not voice_path().exists():
        return
    await asyncio.to_thread(load_voice)
