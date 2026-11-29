"""The deterministic pass speaks only from detections, unless frame understanding is injected."""
import asyncio
from datetime import datetime, timezone

from backend.app.vision.models import Box, DetectedObject, Frame, SceneAnalysis, SceneObject
from backend.app.vision.perception import DeterministicPerception
from conftest import make_png


class FakeDetector:
    def __init__(self, detections):
        self.detections = detections

    def detect(self, image):
        return list(self.detections)


class FakeUnderstanding:
    def __init__(self, analysis=None):
        self.analysis = analysis or SceneAnalysis(description="A friendly scene.")
        self.calls = []

    async def understand(self, frame, image, detections=None, text_observations=None):
        self.calls.append((frame, image, detections, text_observations))
        return self.analysis


def frame():
    return Frame(id="f1", uri="memory://frames/f1", captured_at=datetime.now(timezone.utc))


def test_description_uses_detected_labels_only():
    detections = [DetectedObject(label="cup", confidence=0.9, box=Box(x=0.3, y=0.4, w=0.1, h=0.1))]
    detections[0].relation = "on the dining table"
    perception = DeterministicPerception(FakeDetector(detections))

    result = asyncio.run(perception.perceive(frame(), make_png()))

    assert result.analysis.description == "I can see a cup on the dining table."
    assert result.analysis.evidence_ids == [detections[0].id]
    assert result.frame.width == 8 and result.frame.height == 8


def test_repeated_detections_are_grouped_for_speech():
    detections = [
        DetectedObject(label="person", confidence=0.9, box=Box(x=0.1, y=0.1, w=0.1, h=0.2)),
        DetectedObject(label="person", confidence=0.8, box=Box(x=0.7, y=0.1, w=0.1, h=0.2)),
        DetectedObject(label="bus", confidence=0.95, box=Box(x=0.2, y=0.4, w=0.6, h=0.3)),
    ]
    perception = DeterministicPerception(FakeDetector(detections))
    result = asyncio.run(perception.perceive(frame(), make_png()))
    assert result.analysis.description == "I can see 2 people and a bus."


def test_no_detections_says_so_plainly():
    perception = DeterministicPerception(FakeDetector([]))
    result = asyncio.run(perception.perceive(frame(), make_png()))
    assert "can't make out" in result.analysis.description
    assert result.analysis.uncertainty


def test_injected_understanding_keeps_detections_as_evidence():
    detections = [DetectedObject(label="apple", confidence=0.8, box=Box(x=0.6, y=0.2, w=0.1, h=0.1))]
    perception = DeterministicPerception(FakeDetector(detections), FakeUnderstanding())

    result = asyncio.run(perception.perceive(frame(), make_png()))

    assert result.analysis.description == "A friendly scene."
    assert result.analysis.objects[0].label == "apple"
    assert result.analysis.objects[0].where == "to your right"
    assert result.analysis.evidence_ids == [detections[0].id]


def test_grounded_understanding_evidence_is_not_overwritten():
    detections = [
        DetectedObject(label="apple", confidence=0.9, box=Box(x=0.6, y=0.2, w=0.1, h=0.1)),
        DetectedObject(label="tie", confidence=0.6, box=Box(x=0.3, y=0.2, w=0.1, h=0.1)),
    ]
    analysis = SceneAnalysis(
        description="An apple on the desk.",
        objects=[SceneObject(label="apple", confidence=0.9)],
        evidence_ids=[detections[0].id],
    )
    perception = DeterministicPerception(FakeDetector(detections), FakeUnderstanding(analysis))

    result = asyncio.run(perception.perceive(frame(), make_png()))

    assert result.analysis.evidence_ids == [detections[0].id]
