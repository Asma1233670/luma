"""OCR is on-demand, grounded, and only persisted with remembered frames."""
import asyncio
import json
from datetime import datetime, timezone

from agents.tool_context import ToolContext
from fastapi.testclient import TestClient

from backend.app.agent.context import CurrentFrame, LumaContext
from backend.app.agent.tools import vision_tools
from backend.app.agent.tools.base import collect_tools
from backend.app.main import app
from backend.app.vision.consolidate import Consolidation
from backend.app.vision.deps import get_db, get_frame_store, get_perception, get_text_reader
from backend.app.vision.memory_service import FrameMemoryService, ObservedFrame
from backend.app.vision.models import (Box, Frame, MemoryCandidate, PerceptionResult,
                                       SceneAnalysis, TextObservation)

TOOLS = {t.name: t for t in collect_tools(vision_tools)}


class FakeTextReader:
    def __init__(self, observations=None, error=None):
        self.observations = observations or []
        self.error = error
        self.calls = []

    def read(self, image):
        self.calls.append(image)
        if self.error:
            raise self.error
        return list(self.observations)


class FakeUnderstanding:
    def __init__(self, analysis=None):
        self.analysis = analysis or SceneAnalysis(description="It says hello.")
        self.calls = []

    async def understand(self, frame, image, detections=None, text_observations=None):
        self.calls.append((frame, detections, text_observations))
        analysis = self.analysis.model_copy(deep=True)
        analysis.evidence_ids = [d.id for d in (detections or [])]
        if text_observations and not analysis.visible_text:
            analysis.visible_text = [o.text for o in text_observations]
        return analysis


class FakeService:
    def __init__(self, memory=None):
        self.calls = []
        self.memory = memory or Consolidation(stored=[{"id": "s1", "thing": "label"}])

    def remember(self, observed, *, candidates=None):
        self.calls.append((observed, candidates))
        observed.frame.uri = "frames/test.jpg"
        return observed.frame.uri, self.memory


class FakePerception:
    def __init__(self):
        self.calls = []

    async def perceive(self, frame, image, text_observations=None):
        self.calls.append((frame, image, text_observations))
        frame.width, frame.height = 8, 8
        analysis = SceneAnalysis(description="I can see a label.", evidence_ids=[])
        if text_observations:
            analysis.visible_text = [o.text for o in text_observations]
        return PerceptionResult(frame=frame, detections=[], relations=[], analysis=analysis)


class MemoryFrameStore:
    def __init__(self):
        self.saved = []

    def save(self, data, suffix=".jpg"):
        self.saved.append((data, suffix))
        return "frames/2026/11/28/fake.jpg"


def run(tool, context, /, **args):
    payload = json.dumps(args)
    wrapper = ToolContext(context=context, tool_name=tool, tool_call_id="call_test",
                          tool_arguments=payload)
    raw = asyncio.run(TOOLS[tool].on_invoke_tool(wrapper, payload))
    return json.loads(raw)


def test_observe_read_text_uses_ocr_without_writing():
    ocr = FakeTextReader([TextObservation(text="Hello", confidence=0.99,
                                          box=Box(x=0.1, y=0.1, w=0.2, h=0.1))])
    understanding = FakeUnderstanding(SceneAnalysis(description="It says hello."))
    frame = CurrentFrame(id="f1", image=b"img", detections=[])
    service = FakeService()
    context = LumaContext(db=None, frame=frame, understanding=understanding,
                          text_reader=ocr, service=service)

    result = run("observe", context, question="read this", read_text=True)

    assert ocr.calls == [b"img"]
    assert understanding.calls[0][2][0].text == "Hello"
    assert result["visible_text"] == ["Hello"]
    assert service.calls == []


def test_look_read_text_passes_ocr_to_perception(db, sample_png):
    perception = FakePerception()
    reader = FakeTextReader([TextObservation(text="EXIT", confidence=0.95,
                                             box=Box(x=0.1, y=0.1, w=0.2, h=0.1))])
    frames = MemoryFrameStore()
    app.dependency_overrides[get_perception] = lambda: perception
    app.dependency_overrides[get_frame_store] = lambda: frames
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_text_reader] = lambda: reader
    try:
        with TestClient(app) as client:
            response = client.post("/vision/look", data={"read_text": "true"},
                                   files={"image": ("f.png", sample_png, "image/png")})
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200, response.text
    body = response.json()
    assert reader.calls == [sample_png]
    assert perception.calls[0][2][0].text == "EXIT"
    assert body["analysis"]["visible_text"] == ["EXIT"]
    assert frames.saved == []


def test_remembered_observation_persists_textblocks(db, sample_png):
    service = FrameMemoryService(db=db, frames=MemoryFrameStore())
    observed = ObservedFrame(
        frame=Frame(id="f1", uri="memory://frames/f1", captured_at=datetime.now(timezone.utc),
                    question="read this"),
        image=sample_png, suffix=".png",
        detections=[], relations=[],
        analysis=SceneAnalysis(description="Aspirin.", memories=[
            MemoryCandidate(kind="document", text="Aspirin", thing="aspirin", confidence=0.95)]),
        text_observations=[TextObservation(text="Aspirin", confidence=0.98,
                                           box=Box(x=0.1, y=0.1, w=0.2, h=0.1))],
    )
    _, result = service.remember(observed)
    assert result.stored
    rows = db.read("MATCH (i:Image)-[:HAS_TEXT]->(t:TextBlock) RETURN t.text AS text, t.origin AS origin")
    assert rows == [{"text": "Aspirin", "origin": "ocr"}]


def test_answer_only_read_does_not_persist_textblocks(db, sample_png):
    service = FrameMemoryService(db=db, frames=MemoryFrameStore())
    observed = ObservedFrame(
        frame=Frame(id="f1", uri="memory://frames/f1", captured_at=datetime.now(timezone.utc)),
        image=sample_png, suffix=".png",
        detections=[], relations=[],
        analysis=SceneAnalysis(description="It says Aspirin.", visible_text=["Aspirin"]),
        text_observations=[TextObservation(text="Aspirin", confidence=0.98,
                                           box=Box(x=0.1, y=0.1, w=0.2, h=0.1))],
    )
    uri, _ = service.remember(observed)
    assert uri.startswith("memory://")
    assert db.read("MATCH (t:TextBlock) RETURN count(t) AS n")[0]["n"] == 0
    assert db.read("MATCH (i:Image) RETURN count(i) AS n")[0]["n"] == 0


def test_reading_order_groups_words_into_lines_before_sorting_left_to_right():
    from backend.app.vision.ocr.rapid import _reading_order

    def word(text, x, y, order, h=0.14):
        return TextObservation(text=text, confidence=0.99,
                               box=Box(x=x, y=y, w=0.08, h=h), order=order)

    # The y values on one printed line differ slightly, as real OCR boxes do.
    observations = [
        word("81", 0.38, 0.270, 0),
        word("ASPIRIN", 0.05, 0.273, 1, 0.137),
        word("MG", 0.50, 0.273, 2, 0.137),
        word("daily", 0.65, 0.503, 3, 0.22),
        word("Take", 0.05, 0.533, 4, 0.15),
        word("tablet", 0.40, 0.537, 5),
        word("one", 0.24, 0.563, 6, 0.113),
    ]

    ordered = _reading_order(observations)
    assert [obs.text for obs in ordered] == [
        "ASPIRIN", "81", "MG", "Take", "one", "tablet", "daily",
    ]
