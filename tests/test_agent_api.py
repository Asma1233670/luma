"""HTTP turns: the agent decides whether to observe a frame, use memory, or both."""
import json

import pytest
from agents import ModelResponse, Usage
from agents.models.interface import Model
from fastapi.testclient import TestClient
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from backend.app.agent.deps import get_agent
from backend.app.agent.luma import build_agent
from backend.app.main import app
from backend.app.vision.deps import get_understanding, get_db, get_detector, get_frame_store
from backend.app.vision.models import Box, DetectedObject, MemoryCandidate, SceneAnalysis


class ScriptedModel(Model):
    def __init__(self, *steps):
        self.steps, self.calls = list(steps), []

    async def get_response(self, system_instructions, input, model_settings, tools, output_schema,
                           handoffs, tracing, *, previous_response_id=None, conversation_id=None, prompt=None):
        self.calls.append({"instructions": system_instructions, "input": input, "tools": tools})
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
    def __init__(self, memories=None):
        self.calls, self.memories = [], memories or []

    async def understand(self, frame, image, detections=None, text_observations=None):
        self.calls.append((frame, image, detections, text_observations))
        return SceneAnalysis(description="I can see a cup.", memories=self.memories,
                             evidence_ids=[d.id for d in (detections or [])])


class MemoryFrameStore:
    def __init__(self):
        self.saved = []

    def save(self, data, suffix=".jpg"):
        self.saved.append((data, suffix))
        return "frames/test.jpg"


def tool_outputs(call):
    return [item["output"] for item in call["input"]
            if isinstance(item, dict) and item.get("type") == "function_call_output"]


def make_client(db, model, memories=None):
    understanding = FakeUnderstanding(memories)
    frames = MemoryFrameStore()
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_detector] = lambda: FakeDetector()
    app.dependency_overrides[get_understanding] = lambda: understanding
    app.dependency_overrides[get_agent] = lambda: build_agent(model)
    app.dependency_overrides[get_frame_store] = lambda: frames
    return TestClient(app), understanding, frames


@pytest.mark.parametrize("endpoint", ["/agent/turn", "/agent/chat"])
def test_turn_with_frame_lets_the_agent_observe(db, sample_png, endpoint):
    memories = [MemoryCandidate(kind="sighting", text="cup on the table", thing="cup",
                                place="table", confidence=0.95)]
    model = ScriptedModel([tool_call("observe", {"question": "what do you see?"}, "c1")],
                          [message("I can see a cup.")])
    client, understanding, frames = make_client(db, model, memories)
    try:
        response = client.post(
            endpoint,
            data={"message": "what do you see?"},
            files={"image": ("frame.png", sample_png, "image/png")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "I can see a cup."
    assert [d["label"] for d in body["detections"]] == ["cup"]
    assert body["evidence_ids"] == [body["detections"][0]["id"]]
    assert body["actions"] == ["observe"]
    frame, image, detections, text_observations = understanding.calls[0]
    assert frame.question == "what do you see?" and image == sample_png
    assert [d.label for d in detections] == ["cup"]
    assert text_observations == []
    assert json.loads(tool_outputs(model.calls[1])[-1])["description"] == "I can see a cup."
    assert frames.saved == []  # observing answers only; even a confident guess is not saved
    assert db.read("MATCH (i:Image) RETURN count(i) AS n")[0]["n"] == 0
    assert db.read("MATCH (s:Sighting) RETURN count(s) AS n")[0]["n"] == 0


def test_memory_only_turn_never_stores_the_attached_frame(db, sample_png):
    model = ScriptedModel([tool_call("last_seen", {"thing": "keys"}, "c1")],
                          [message("They were on the hall table.")])
    client, understanding, frames = make_client(db, model)
    try:
        response = client.post(
            "/agent/turn",
            data={"message": "where did I put my keys?"},
            files={"image": ("frame.png", sample_png, "image/png")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "They were on the hall table."
    assert body["evidence_ids"] == []  # no boxes were used
    assert body["actions"] == ["last_seen"]
    assert frames.saved == []  # frame stayed in memory only
    assert db.read("MATCH (i:Image) RETURN count(i) AS n")[0]["n"] == 0
    assert understanding.calls == []  # no model call for a memory question


def test_turn_can_observe_and_remember_in_one_visit(db, sample_png):
    memories = [MemoryCandidate(kind="sighting", text="mug on the table", thing="mug",
                                place="table", confidence=0.91)]
    model = ScriptedModel(
        [tool_call("observe", {"question": "what is this?"}, "c1")],
        [tool_call("remember_observation", {"thing": "keys", "place": "hall",
                                            "context": "on the hall table"}, "c2")],
        [message("That is a cup. I'll remember the keys in the hall.")],
    )
    client, _, frames = make_client(db, model, memories)
    try:
        response = client.post(
            "/agent/turn",
            data={"message": "what is this? also remember my keys are in the hall"},
            files={"image": ("frame.png", sample_png, "image/png")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body["actions"]) == {"observe", "remember_observation"}
    assert len(frames.saved) == 1
    assert db.read("MATCH (s:Sighting)-[:EVIDENCE]->(:Image) RETURN count(s) AS n")[0]["n"] == 1
    assert db.read("MATCH (:Sighting)-[:OF]->(:Entity:Object {name:'keys'}) "
                   "RETURN count(*) AS n")[0]["n"] == 1


def test_turn_without_frame_tells_the_agent_there_is_no_camera(db):
    model = ScriptedModel([tool_call("observe", {}, "c1")],
                          [message("I can't see right now.")])
    client, understanding, frames = make_client(db, model)
    try:
        response = client.post("/agent/turn", data={"message": "what do you see?"})
    finally:
        app.dependency_overrides.clear()

    assert response.json() == {"answer": "I can't see right now.", "detections": [],
                               "evidence_ids": [], "actions": ["observe"]}
    assert "no camera frame" in json.loads(tool_outputs(model.calls[1])[-1])["error"]
    assert understanding.calls == [] and frames.saved == []


def test_turn_rejects_an_invalid_image(db):
    model = ScriptedModel([message("unused")])
    client, _, _ = make_client(db, model)
    try:
        response = client.post(
            "/agent/turn",
            data={"message": "what do you see?"},
            files={"image": ("bad.png", b"not an image", "image/png")},
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 415


def test_turn_rejects_an_empty_message(db):
    model = ScriptedModel([message("unused")])
    client, _, _ = make_client(db, model)
    try:
        assert client.post("/agent/turn", data={"message": "  "}).status_code == 400
    finally:
        app.dependency_overrides.clear()
