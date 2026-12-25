"""Agent vision tools: quiet, grounded in the current frame, and honest when unsure."""
import asyncio
import json

import pytest
from agents.tool_context import ToolContext

from backend.app.agent.context import CurrentFrame, LumaContext
from backend.app.agent.tools import vision_tools
from backend.app.agent.tools.base import collect_tools
from backend.app.vision.consolidate import Consolidation
from backend.app.vision.models import Box, DetectedObject, SceneAnalysis

TOOLS = {t.name: t for t in collect_tools(vision_tools)}


class FakeUnderstanding:
    def __init__(self, analysis=None, error=None):
        self.analysis = analysis or SceneAnalysis(description="A cup on the table.")
        self.error = error
        self.calls = []

    async def understand(self, frame, image, detections=None, text_observations=None):
        self.calls.append((frame, detections, text_observations))
        if self.error:
            raise self.error
        return self.analysis


def det(label, confidence=0.9, x=0.5):
    return DetectedObject(label=label, confidence=confidence,
                          box=Box(x=x, y=0.4, w=0.1, h=0.1))


def ctx(understanding, detections=None, with_frame=True, service=None):
    frame = None
    if with_frame:
        frame = CurrentFrame(id="f1", image=b"fake-jpeg", question=None,
                             detections=[d.model_dump() for d in (detections or [det("cup")])])
    return LumaContext(db=None, frame=frame, understanding=understanding, service=service)


class FakeService:
    def __init__(self, memory=None):
        self.calls = []
        self.memory = memory or Consolidation(stored=[{"id": "s1", "thing": "vase"}])

    def remember(self, observed, *, candidates=None):
        self.calls.append(observed)
        observed.frame.uri = "frames/test.jpg"
        return observed.frame.uri, self.memory


def run(tool, context, /, **args):
    payload = json.dumps(args)
    wrapper = ToolContext(context=context, tool_name=tool, tool_call_id="call_test",
                          tool_arguments=payload)
    raw = asyncio.run(TOOLS[tool].on_invoke_tool(wrapper, payload))
    return json.loads(raw)


def test_tools_are_documented_and_registered():
    assert set(TOOLS) == {"observe", "remember_observation", "enroll_identity", "forget_identity",
                          "look", "find_object", "describe_view"}
    for tool in TOOLS.values():
        assert tool.description and "ctx" not in tool.params_json_schema["properties"]


def test_observe_answers_without_persisting_anything():
    service = FakeService(Consolidation(stored=[{"id": "s1"}]))
    understanding = FakeUnderstanding(
        SceneAnalysis(description="I think I see a vase.", uncertainty="I think so."))
    context = ctx(understanding, [det("cup")], service=service)

    result = run("observe", context, question="what is this?", focus="vase")

    assert context.last_observation.frame.question == "what is this? Focus on vase."
    assert service.calls == []  # even a confident-looking answer writes nothing
    assert result["description"] == "I think I see a vase."
    assert result["uncertainty"] == "I think so."
    assert result["remembered"] == 0
    assert context.actions == ["observe"]


def test_remember_observation_persists_once_and_reuses_the_observation():
    service = FakeService(Consolidation(stored=[{"id": "s1", "thing": "vase"}],
                                        hedges=["I think that's a vase."]))
    understanding = FakeUnderstanding(SceneAnalysis(description="A vase on the table."))
    context = ctx(understanding, [det("cup")], service=service)

    run("observe", context, question="what is this?", focus="vase")
    result = run("remember_observation", context, thing="vase", place="table", confidence=0.8)

    assert len(service.calls) == 1
    observed = service.calls[0]
    assert observed.frame.question == "what is this? Focus on vase."
    assert observed.frame.uri == "frames/test.jpg"  # the service replaces the placeholder
    assert len(understanding.calls) == 1  # the second tool did not look at the frame twice
    assert result["remembered"] == 1
    assert result["uncertainty"] == "I think that's a vase."
    assert context.actions == ["observe", "remember_observation"]


def test_look_asks_the_understanding_and_keeps_real_evidence_ids():
    cup = det("cup")
    understanding = FakeUnderstanding()

    result = run("look", ctx(understanding, [cup]), question="what is on the table?")

    frame, detections, text_observations = understanding.calls[0]
    assert frame.question == "what is on the table?"
    assert [d.id for d in detections] == [cup.id]
    assert text_observations == []
    assert result["description"] == "A cup on the table."
    assert result["evidence_ids"] == []  # understanding returned no ids; never invent any


def test_find_object_answers_from_a_local_box_without_a_model_call():
    understanding = FakeUnderstanding()
    glasses = det("glasses", confidence=0.8, x=0.8)

    result = run("find_object", ctx(understanding, [glasses]), thing="my glasses")

    assert result["found"] is True
    assert result["label"] == "glasses" and result["where"] == "to your right"
    assert result["confidence"] == 0.8 and result["certainty"] == "fairly sure"
    assert result["evidence_ids"] == [glasses.id]  # the local box is real evidence
    assert understanding.calls == []


def test_find_object_falls_back_to_the_understanding_for_unknown_labels():
    understanding = FakeUnderstanding(SceneAnalysis(description="I think I see a vase."))

    result = run("find_object", ctx(understanding), thing="the vase")

    assert result["found"] is None and "check before relying on it" in result["hint"]
    assert "vase" in understanding.calls[0][0].question
    assert understanding.calls[0][2] == []


def test_describe_view_passes_the_requested_focus():
    understanding = FakeUnderstanding()
    run("describe_view", ctx(understanding), style="painting")
    assert "painting" in understanding.calls[0][0].question
    assert understanding.calls[0][2] == []


def test_no_frame_reports_a_plain_error():
    result = run("look", ctx(FakeUnderstanding(), with_frame=False))
    assert result == {"error": "There is no camera frame available right now."}


def test_model_failure_falls_back_to_detector_words():
    cup = det("cup", x=0.2)
    understanding = FakeUnderstanding(error=RuntimeError("offline"))

    result = run("look", ctx(understanding, [cup]))

    assert result["description"] == "I can see a cup."
    assert "basic object detection" in result["uncertainty"]


def test_observe_runs_ocr_for_a_book_or_version_request(monkeypatch):
    seen = {}

    def fake_read_text(ctx, frame, read_text):
        seen["read_text"] = read_text
        return []

    monkeypatch.setattr(vision_tools, "_read_text", fake_read_text)
    frame = CurrentFrame(id="f1", image=b"fake-jpeg", question=None, detections=[])
    context = LumaContext(db=None, frame=frame, understanding=FakeUnderstanding(),
                          text_reader=object(),
                          spoken_transcript="Find an audiobook version of this.")

    run("observe", context, question="What is this book?")

    assert seen["read_text"] is True


def test_observe_always_runs_ocr_even_for_a_generic_view(monkeypatch):
    seen = {}

    def fake_read_text(ctx, frame, read_text):
        seen["read_text"] = read_text
        return []

    monkeypatch.setattr(vision_tools, "_read_text", fake_read_text)
    frame = CurrentFrame(id="f1", image=b"fake-jpeg", question=None, detections=[])
    context = LumaContext(db=None, frame=frame, understanding=FakeUnderstanding(),
                          text_reader=object(), spoken_transcript="What do you see?")

    run("observe", context, question="What do you see?")

    assert seen["read_text"] is True
