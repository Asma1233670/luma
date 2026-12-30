"""Spoken turns: the omni model hears the clip directly, then runs the agent."""
import asyncio
import base64
import io
import json
import wave

import pytest
from agents import ModelResponse, Usage
from agents.models.interface import Model
from fastapi.testclient import TestClient
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from backend.app.agent import audio as audio_module
from backend.app.agent import routes as agent_routes
from backend.app.agent.deps import get_agent
from backend.app.agent.luma import build_agent
from backend.app.agent.stream import FrameStreamStore, get_frame_stream
from backend.app.agent.tools import web_tools
from backend.app.main import app
from backend.app.vision.deps import (get_db, get_detector, get_frame_store, get_text_reader,
                                     get_understanding)
from backend.app.vision.models import Box, DetectedObject, SceneAnalysis


class ScriptedModel(Model):
    def __init__(self, *steps):
        self.steps, self.calls = list(steps), []

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                           handoffs, tracing, *, previous_response_id=None, conversation_id=None,
                           prompt=None):
        self.calls.append({"instructions": system_instructions, "input": input,
                           "model_settings": model_settings, "tools": tools})
        step = self.steps.pop(0)
        return ModelResponse(output=step, usage=Usage(), response_id=None)

    def stream_response(self, *a, **k):
        raise NotImplementedError


def tool_call(name, args, call_id):
    return ResponseFunctionToolCall(type="function_call", name=name, arguments=json.dumps(args),
                                    call_id=call_id, id=f"fc_{call_id}")


def message(text):
    return ResponseOutputMessage(
        id="msg_1", role="assistant", status="completed", type="message",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])])


class FakeDetector:
    def detect(self, image):
        return [DetectedObject(label="cup", confidence=0.9,
                               box=Box(x=0.3, y=0.4, w=0.1, h=0.1))]


class FakeUnderstanding:
    def __init__(self):
        self.calls = []

    async def understand(self, frame, image, detections=None, text_observations=None):
        self.calls.append((frame, image, detections, text_observations))
        return SceneAnalysis(description="I can see a cup.",
                             evidence_ids=[d.id for d in (detections or [])])


class MemoryFrameStore:
    def __init__(self):
        self.saved = []

    def save(self, data, suffix=".jpg"):
        self.saved.append((data, suffix))
        return "frames/test.jpg"


class FakeConverter:
    def __init__(self, wav=b"converted-wav"):
        self.wav, self.calls = wav, []

    async def __call__(self, data, suffix):
        self.calls.append((data, suffix))
        return self.wav


class FakeTextReader:
    def __init__(self, observations=None):
        self.observations = observations or []

    def read(self, image):
        return list(self.observations)


class FailingConverter:
    async def __call__(self, data, suffix):
        raise RuntimeError("provider rejected sk-test-secret")


def make_client(db, model, converter, monkeypatch):
    understanding = FakeUnderstanding()
    frames = MemoryFrameStore()
    # A generous TTL keeps the frame available even on a loaded test machine.
    stream = FrameStreamStore(ttl_seconds=60)
    agent_routes._HISTORIES.clear()
    agent_routes._LAST_ANSWERS.clear()
    monkeypatch.setattr(agent_routes, "to_wav", converter)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_detector] = lambda: FakeDetector()
    app.dependency_overrides[get_understanding] = lambda: understanding
    app.dependency_overrides[get_text_reader] = lambda: FakeTextReader()
    app.dependency_overrides[get_agent] = lambda: build_agent(model)
    app.dependency_overrides[get_frame_store] = lambda: frames
    app.dependency_overrides[get_frame_stream] = lambda: stream
    return TestClient(app), understanding, frames


def post_voice(client, data=b"fake-audio", suffix=".m4a", session_id=None):
    form = {"session_id": session_id} if session_id else {}
    return client.post("/agent/voice", data=form,
                       files={"audio": (f"clip{suffix}", data, "audio/mp4")})


def test_voice_turn_sends_audio_and_answers(db, sample_png, monkeypatch):
    from dataclasses import replace

    from backend.app import llm as llm_module

    # Pin the default regardless of a developer's local LUMA_ENABLE_THINKING in .env.
    monkeypatch.setattr(llm_module, "settings",
                        replace(llm_module.settings, enable_thinking=False))
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": "what do you see?"}, "n1")],
        [tool_call("observe", {"question": "what do you see?"}, "c1")],
        [message("I can see a cup.")],
    )
    converter = FakeConverter()
    client, understanding, frames = make_client(db, model, converter, monkeypatch)
    try:
        pushed = client.post("/agent/frame", data={"session_id": "voice-0"},
                             files={"image": ("frame.png", sample_png, "image/png")})
        assert pushed.status_code == 200, pushed.text
        response = post_voice(client, session_id="voice-0")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["transcript"] == "what do you see?"
    assert body["answer"] == "I can see a cup."
    assert [d["label"] for d in body["detections"]] == ["cup"]
    assert body["evidence_ids"] == [body["detections"][0]["id"]]
    assert body["actions"] == ["observe"]
    assert converter.calls == [(b"fake-audio", ".m4a")]
    assert "VOICE INPUT" in model.calls[0]["instructions"]
    settings = model.calls[0]["model_settings"]
    assert settings.extra_body["chat_template_kwargs"]["enable_thinking"] is False
    assert settings.temperature == 0.0  # deterministic tool choice on voice
    # The first call forces the transcript tool; the model chooses observe.
    assert settings.tool_choice == "note_utterance"
    assert model.calls[1]["model_settings"].tool_choice is None
    assert "BACKGROUND CAMERA VIEW" in model.calls[0]["instructions"]
    assert "I can see a cup." in model.calls[0]["instructions"]

    first = json.dumps(model.calls[0]["input"])
    assert "input_audio" in first
    assert base64.b64encode(b"converted-wav").decode() in first

    stored = json.dumps(agent_routes._HISTORIES["voice-0"])
    assert "input_audio" not in stored
    assert "what do you see?" in stored
    assert "note_utterance" not in stored
    assert "function_call" not in stored  # no stale visual evidence for "right now"
    assert "I can see a cup." not in stored  # the answer is not replayed next turn

    assert understanding.calls[0][2][0].label == "cup"
    assert frames.saved == []  # observing still never writes
    assert db.read("MATCH (i:Image) RETURN count(i) AS n")[0]["n"] == 0


def test_voice_turn_that_heard_nothing_does_not_replay_the_old_answer(db, monkeypatch):
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": ""}, "n1")],
        [message("an answer to the previous question")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        response = post_voice(client, session_id="silence")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["transcript"] == ""
    assert body["answer"] == "I didn't catch that. Please try again."
    assert body["actions"] == []
    assert agent_routes._HISTORIES.get("silence") is None


def test_voice_turn_rejects_lumas_own_answer_as_an_echo(db, monkeypatch):
    own_words = "Your keys were last seen on the kitchen table."
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": own_words}, "n1")],
        [message("an answer to the previous question")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    agent_routes._LAST_ANSWERS["echo"] = own_words
    try:
        response = post_voice(client, session_id="echo")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["transcript"] == ""
    assert body["answer"] == ""
    assert body["silent"] is True
    assert body["actions"] == []
    assert agent_routes._HISTORIES.get("echo") is None


def _silent_wav(seconds: float = 1.0) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\x00\x00" * int(16000 * seconds))
    return buffer.getvalue()


def test_silent_clip_is_not_sent_to_the_model(db, monkeypatch):
    model = ScriptedModel([message("the model must not be called")])
    converter = FakeConverter(wav=_silent_wav())
    client, _, _ = make_client(db, model, converter, monkeypatch)
    try:
        response = post_voice(client, session_id="quiet")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["silent"] is True
    assert body["transcript"] == ""
    assert body["answer"] == ""
    assert model.calls == []


def test_voice_turn_uses_the_newest_streamed_frame(db, sample_png, monkeypatch):
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": "what is this?"}, "n1")],
        [tool_call("observe", {"question": "what is this?"}, "c1")],
        [message("That is a cup.")],
    )
    client, understanding, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        pushed = client.post("/agent/frame", data={"session_id": "voice-1"},
                             files={"image": ("frame.png", sample_png, "image/png")})
        assert pushed.status_code == 200, pushed.text
        response = post_voice(client, session_id="voice-1")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert response.json()["actions"] == ["observe"]
    # One background view is prepared before the run, then the model observes.
    assert len(understanding.calls) == 2


def test_voice_and_text_share_one_conversation(db, monkeypatch):
    model = ScriptedModel(
        [message("first-answer-marker")],
        [tool_call("note_utterance", {"transcript": "second-question-marker"}, "n1")],
        [message("second answer")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        typed = client.post("/agent/turn", data={
            "message": "first-question-marker", "session_id": "shared"})
        spoken = post_voice(client, session_id="shared")
    finally:
        app.dependency_overrides.clear()

    assert typed.status_code == 200, typed.text
    assert spoken.status_code == 200, spoken.text
    assert model.calls[0]["model_settings"].tool_choice is None  # typed turns stay auto
    assert model.calls[1]["model_settings"].tool_choice == "note_utterance"
    # The spoken turn's own model calls carry the live audio; what is stored for
    # the next turn keeps the words only.
    replay = json.dumps(agent_routes._HISTORIES["shared"])
    assert "first-question-marker" in replay
    assert "first-answer-marker" in replay
    assert "second-question-marker" in replay
    assert "input_audio" not in replay
    assert "note_utterance" not in replay
    assert "second answer" not in replay  # the spoken answer is not copied next turn


def test_voice_follow_up_replays_only_the_prior_words(db, monkeypatch):
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": "first-question-marker"}, "n1")],
        [message("first-answer-marker")],
        [tool_call("note_utterance", {"transcript": "second-question-marker"}, "n2")],
        [message("second-answer-marker")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        first = post_voice(client, session_id="follow")
        second = post_voice(client, session_id="follow")
    finally:
        app.dependency_overrides.clear()

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    replay = json.dumps(model.calls[2]["input"])
    assert "first-question-marker" in replay
    assert "first-answer-marker" not in replay
    # Every voice turn gets a fresh forced note call, not just the first one.
    assert model.calls[2]["model_settings"].tool_choice == "note_utterance"


def test_voice_turn_rejects_an_unsupported_audio_format(db, monkeypatch):
    model = ScriptedModel([message("unused")])
    converter = FakeConverter()
    client, _, _ = make_client(db, model, converter, monkeypatch)
    try:
        response = post_voice(client, suffix=".ogg")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 415
    assert converter.calls == []


def test_voice_turn_rejects_an_empty_recording(db, monkeypatch):
    model = ScriptedModel([message("unused")])
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        response = post_voice(client, data=b"")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 400


def test_voice_turn_rejects_an_oversized_recording(db, monkeypatch):
    monkeypatch.setattr(agent_routes, "VOICE_MAX_BYTES", 8)
    model = ScriptedModel([message("unused")])
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        response = post_voice(client, data=b"0123456789")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 413


def test_voice_turn_rejects_an_oversized_session_id_before_converting(db, monkeypatch):
    model = ScriptedModel([message("unused")])
    converter = FakeConverter()
    client, _, _ = make_client(db, model, converter, monkeypatch)
    try:
        response = post_voice(client, session_id="x" * 65)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 400
    assert converter.calls == []


def test_voice_turn_reports_a_conversion_failure_without_leaking_details(db, monkeypatch):
    model = ScriptedModel([message("unused")])
    client, _, _ = make_client(db, model, FailingConverter(), monkeypatch)
    try:
        response = post_voice(client)
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 502
    assert response.json()["detail"] == "Could not process the recording."
    assert "sk-test-secret" not in response.text
    assert model.calls == []


def test_to_wav_marks_the_conversion_in_memory(monkeypatch):
    seen = {}

    def fake_convert(data):
        seen["data"] = data
        return b"RIFF-converted"

    monkeypatch.setattr(audio_module, "_convert", fake_convert)
    result = asyncio.run(audio_module.to_wav(b"audio-bytes", ".m4a"))

    assert result == b"RIFF-converted"
    assert seen["data"] == b"audio-bytes"


def test_to_wav_rejects_an_unsupported_format():
    with pytest.raises(ValueError):
        asyncio.run(audio_module.to_wav(b"audio", ".ogg"))


def test_to_wav_accepts_the_browser_webm_format(tmp_path):
    # Browser MediaRecorder sends WebM/Opus; the same in-memory path must decode it.
    import subprocess

    import imageio_ffmpeg

    target = tmp_path / "tone.webm"
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=0.5",
         "-c:a", "libopus", str(target)],
        check=True, capture_output=True,
    )
    wav = asyncio.run(audio_module.to_wav(target.read_bytes(), ".webm"))
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"
    assert len(wav) > 44


def test_fix_wav_sizes_repairs_a_streamed_header():
    # FFmpeg writes 0xFFFFFFFF sizes when stdout cannot seek.
    header = bytearray(b"RIFF" + b"\xff\xff\xff\xff" + b"WAVE"
                       + b"fmt " + (16).to_bytes(4, "little") + b"\x00" * 16
                       + b"data" + b"\xff\xff\xff\xff" + b"\x00" * 10)
    fixed = audio_module._fix_wav_sizes(bytes(header))

    assert int.from_bytes(fixed[4:8], "little") == len(fixed) - 8
    assert fixed[36:40] == b"data"
    assert int.from_bytes(fixed[40:44], "little") == 10


def _fake_web_results(payload):
    return {"results": [{
        "title": "Weather in Tunis", "url": "https://www.bbc.com/weather",
        "content": "Sunny and warm today.", "published_date": "Thu, 10 Dec 2026 08:00:00 GMT",
    }], "usage": {"credits": 1}}


def test_model_can_choose_web_search_on_a_typed_turn(db, monkeypatch):
    web_tools._cache.clear()
    monkeypatch.setattr(web_tools, "_post", _fake_web_results)
    model = ScriptedModel(
        [tool_call("web_search", {"query": "weather in Tunis today"}, "w1")],
        [message("It is sunny in Tunis today, according to the BBC.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        response = client.post("/agent/turn", data={
            "message": "Search the web for the weather in Tunis today.",
            "session_id": "web-typed"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[0]["model_settings"].tool_choice is None
    assert "web_search" in response.json()["actions"]


def test_model_can_choose_web_search_on_a_voice_turn(db, monkeypatch):
    web_tools._cache.clear()
    monkeypatch.setattr(web_tools, "_post", _fake_web_results)
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": "Search the web for the weather in Tunis today."}, "n1")],
        [tool_call("web_search", {"query": "weather in Tunis today"}, "w1")],
        [message("It is sunny in Tunis today, according to the BBC.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        response = post_voice(client, session_id="web-voice")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[0]["model_settings"].tool_choice == "note_utterance"
    assert model.calls[1]["model_settings"].tool_choice is None
    assert "web_search" in response.json()["actions"]


def test_a_memory_question_does_not_force_web_search(db, monkeypatch):
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": "Where are my keys?"}, "n1")],
        [message("I don't remember where your keys are right now.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        response = post_voice(client, session_id="no-web")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[1]["model_settings"].tool_choice is None
    assert "web_search" not in response.json()["actions"]


def test_model_can_choose_observe_on_a_typed_turn(db, monkeypatch):
    model = ScriptedModel(
        [tool_call("observe", {"question": "What is this?"}, "o1")],
        [message("I'm sorry, I can't see anything right now.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        response = client.post("/agent/turn", data={
            "message": "What is this?", "session_id": "visual-typed"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[0]["model_settings"].tool_choice is None
    assert "observe" in response.json()["actions"]


def test_model_can_choose_observe_on_a_voice_turn(db, monkeypatch):
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": "What is this?"}, "n1")],
        [tool_call("observe", {"question": "What is this?"}, "o1")],
        [message("I'm sorry, I can't see anything right now.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        response = post_voice(client, session_id="visual-voice")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[0]["model_settings"].tool_choice == "note_utterance"
    assert model.calls[1]["model_settings"].tool_choice is None
    assert "observe" in response.json()["actions"]


def test_book_lookup_reads_first_then_searches_on_a_typed_turn(db, sample_png, monkeypatch):
    web_tools._cache.clear()
    monkeypatch.setattr(web_tools, "_post", _fake_web_results)
    model = ScriptedModel(
        [tool_call("observe", {"question": "What is this book?", "read_text": True}, "o1")],
        [tool_call("web_search", {"query": "The Little Prince audiobook"}, "w1")],
        [message("I found an audiobook edition of that book.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        pushed = client.post("/agent/frame", data={"session_id": "book-typed"},
                             files={"image": ("frame.png", sample_png, "image/png")})
        assert pushed.status_code == 200, pushed.text
        response = client.post("/agent/turn", data={
            "message": "Find an audiobook version of this.", "session_id": "book-typed"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[0]["model_settings"].tool_choice is None
    assert model.calls[1]["model_settings"].tool_choice is None
    assert "observe" in response.json()["actions"]
    assert "web_search" in response.json()["actions"]


def test_book_lookup_reads_first_then_searches_on_a_voice_turn(db, sample_png, monkeypatch):
    web_tools._cache.clear()
    monkeypatch.setattr(web_tools, "_post", _fake_web_results)
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": "Find an audiobook version of this."}, "n1")],
        [tool_call("observe", {"question": "What is this book?", "read_text": True}, "o1")],
        [tool_call("web_search", {"query": "The Little Prince audiobook"}, "w1")],
        [message("I found an audiobook edition of that book.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        pushed = client.post("/agent/frame", data={"session_id": "book-voice"},
                             files={"image": ("frame.png", sample_png, "image/png")})
        assert pushed.status_code == 200, pushed.text
        response = post_voice(client, session_id="book-voice")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[0]["model_settings"].tool_choice == "note_utterance"
    assert model.calls[1]["model_settings"].tool_choice is None
    assert model.calls[2]["model_settings"].tool_choice is None
    assert "observe" in response.json()["actions"]
    assert "web_search" in response.json()["actions"]


def test_model_can_observe_and_remember_a_frame(db, sample_png, monkeypatch):
    model = ScriptedModel(
        [tool_call("observe", {"question": "Where are my keys?"}, "o1")],
        [tool_call("last_seen", {"thing": "keys"}, "l1")],
        [message("I don't remember where your keys are right now.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        pushed = client.post("/agent/frame", data={"session_id": "frame-memory"},
                             files={"image": ("frame.png", sample_png, "image/png")})
        assert pushed.status_code == 200, pushed.text
        response = client.post("/agent/turn", data={
            "message": "Where are my keys?", "session_id": "frame-memory"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[0]["model_settings"].tool_choice is None
    assert model.calls[1]["model_settings"].tool_choice is None
    assert "observe" in response.json()["actions"]
    assert "last_seen" in response.json()["actions"]


def test_model_can_observe_and_remember_a_frame_on_a_voice_turn(db, sample_png, monkeypatch):
    model = ScriptedModel(
        [tool_call("note_utterance", {"transcript": "Where are my keys?"}, "n1")],
        [tool_call("observe", {"question": "Where are my keys?"}, "o1")],
        [tool_call("last_seen", {"thing": "keys"}, "l1")],
        [message("I don't remember where your keys are right now.")],
    )
    client, _, _ = make_client(db, model, FakeConverter(), monkeypatch)
    try:
        pushed = client.post("/agent/frame", data={"session_id": "frame-memory-voice"},
                             files={"image": ("frame.png", sample_png, "image/png")})
        assert pushed.status_code == 200, pushed.text
        response = post_voice(client, session_id="frame-memory-voice")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert model.calls[0]["model_settings"].tool_choice == "note_utterance"
    assert model.calls[1]["model_settings"].tool_choice is None
    assert model.calls[2]["model_settings"].tool_choice is None
    assert "observe" in response.json()["actions"]
    assert "last_seen" in response.json()["actions"]
