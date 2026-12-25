"""Live frame stream: turns use the newest frame, and only observe persists it."""
import json

from agents import ModelResponse, Usage
from agents.models.interface import Model
from fastapi.testclient import TestClient
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from backend.app.agent import routes as agent_routes
from backend.app.agent.deps import get_agent
from backend.app.agent.luma import build_agent
from backend.app.agent.stream import FrameStreamStore, get_frame_stream
from backend.app.main import app
from backend.app.vision.deps import get_understanding, get_db, get_detector, get_frame_store
from backend.app.vision.models import Box, DetectedObject, SceneAnalysis
from conftest import make_png


class ScriptedModel(Model):
    def __init__(self, *steps):
        self.steps = list(steps)

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                           handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
        return ModelResponse(output=self.steps.pop(0), usage=Usage(), response_id=None)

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


def make_client(db, model, store):
    understanding = FakeUnderstanding()
    frames = MemoryFrameStore()
    agent_routes._HISTORIES.clear()
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_detector] = lambda: FakeDetector()
    app.dependency_overrides[get_understanding] = lambda: understanding
    app.dependency_overrides[get_agent] = lambda: build_agent(model)
    app.dependency_overrides[get_frame_store] = lambda: frames
    app.dependency_overrides[get_frame_stream] = lambda: store
    return TestClient(app), understanding, frames


def upload(test_client, data):
    return test_client.post("/agent/frame",
                            data={"session_id": "phone"},
                            files={"image": ("frame.png", data, "image/png")})


def test_turn_uses_the_newest_streamed_frame_and_persists_it(db):
    store = FrameStreamStore(ttl_seconds=30)
    model = ScriptedModel([tool_call("observe", {"question": "what is this?"}, "c1")],
                          [message("I can see a cup.")])
    client, understanding, frames = make_client(db, model, store)
    older = make_png(8, 8, (1, 2, 3))
    newest = make_png(8, 8, (9, 8, 7))
    try:
        assert upload(client, older).status_code == 200
        assert upload(client, newest).status_code == 200
        response = client.post("/agent/turn", data={"message": "what is this?",
                                                    "session_id": "phone"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "I can see a cup."
    assert body["actions"] == ["observe"]
    assert body["evidence_ids"] == [body["detections"][0]["id"]]
    assert understanding.calls[0][1] == newest  # not the older frame
    assert understanding.calls[0][3] == []
    assert frames.saved == []  # observing the newest frame still writes nothing
    assert db.read("MATCH (i:Image) RETURN count(i) AS n")[0]["n"] == 0


def test_memory_only_turn_ignores_a_live_stream(db):
    store = FrameStreamStore(ttl_seconds=30)
    model = ScriptedModel([tool_call("last_seen", {"thing": "keys"}, "c1")],
                          [message("They were on the hall table.")])
    client, understanding, frames = make_client(db, model, store)
    try:
        assert upload(client, make_png()).status_code == 200
        response = client.post("/agent/turn", data={"message": "where did I put my keys?",
                                                    "session_id": "phone"})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    assert response.json()["actions"] == ["last_seen"]
    assert frames.saved == [] and len(understanding.calls) == 1  # background view only
    assert db.read("MATCH (i:Image) RETURN count(i) AS n")[0]["n"] == 0


def test_expired_stream_frame_is_not_used(db):
    store = FrameStreamStore(ttl_seconds=0)  # every frame is already too old
    model = ScriptedModel([tool_call("observe", {}, "c1")],
                          [message("I can't see right now.")])
    client, understanding, frames = make_client(db, model, store)
    try:
        assert upload(client, make_png()).status_code == 200
        response = client.post("/agent/turn", data={"message": "what do you see?",
                                                    "session_id": "phone"})
    finally:
        app.dependency_overrides.clear()

    assert response.json()["answer"] == "I can't see right now."
    assert understanding.calls == [] and frames.saved == []


def test_frame_upload_rejects_bad_bytes(db):
    store = FrameStreamStore(ttl_seconds=30)
    model = ScriptedModel([message("unused")])
    client, _, _ = make_client(db, model, store)
    try:
        response = upload(client, b"not an image")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 415
