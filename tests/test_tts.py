"""Local neural speech: the API hands out short-lived WAV URLs."""
from __future__ import annotations

import io
import wave
from dataclasses import replace

from fastapi.testclient import TestClient

from backend.app.agent import tts
from backend.app.config import settings
from backend.app.main import app


def make_wav(seconds: float = 0.1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(b"\x00\x00" * int(22050 * seconds))
    return buffer.getvalue()


def test_speech_endpoint_returns_a_playable_wav(monkeypatch):
    heard: list[str] = []
    wav = make_wav()

    def fake_synthesize(text: str) -> bytes:
        heard.append(text)
        return wav

    monkeypatch.setattr(tts, "synthesize", fake_synthesize)
    client = TestClient(app)
    response = client.post("/agent/tts", json={"text": "**Hello** there. Ready?"})

    assert response.status_code == 200, response.text
    url = response.json()["url"]
    assert url.startswith("/agent/tts/") and url.endswith(".wav")
    assert heard == ["Hello there. Ready?"]  # markdown is never spoken

    audio = client.get(url)
    assert audio.status_code == 200
    assert audio.headers["content-type"] == "audio/wav"
    assert audio.content == wav


def test_speech_endpoint_rejects_empty_text():
    client = TestClient(app)
    response = client.post("/agent/tts", json={"text": "** **"})
    assert response.status_code == 400


def test_speech_endpoint_reports_when_disabled(monkeypatch):
    monkeypatch.setattr(tts, "settings", replace(settings, tts_enabled=False))
    client = TestClient(app)
    response = client.post("/agent/tts", json={"text": "Hello."})
    assert response.status_code == 503


def test_speech_endpoint_falls_back_when_the_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(tts, "settings", replace(
        settings, tts_enabled=True, tts_dir=str(tmp_path), tts_voice="en_US-missing"))
    monkeypatch.setattr(tts, "_voice", None)
    monkeypatch.setattr(tts, "_load_failed", False)
    client = TestClient(app)

    response = client.post("/agent/tts", json={"text": "Hello."})
    assert response.status_code == 503


def test_unknown_or_expired_clip_is_a_404():
    client = TestClient(app)
    assert client.get("/agent/tts/" + "0" * 32 + ".wav").status_code == 404
    assert client.get("/agent/tts/not-a-token.wav").status_code == 404


def test_clip_cache_expires_and_is_bounded():
    cache = tts.SpeechClipCache(max_items=2, ttl_seconds=60)
    first = cache.put(b"a")
    second = cache.put(b"b")
    third = cache.put(b"c")
    assert cache.get(first) is None  # evicted by the size cap
    assert cache.get(second) == b"b"
    assert cache.get(third) == b"c"

    expired = tts.SpeechClipCache(max_items=2, ttl_seconds=-1)
    token = expired.put(b"old")
    assert cache.get(token) is None
    assert expired.get(token) is None
