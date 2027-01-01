"""describe() speaks plainly from local detections when model understanding fails."""
from backend.app.vision.models import Box, DetectedObject
from backend.app.vision.perception import describe


def test_description_uses_detected_labels_only():
    detections = [DetectedObject(label="cup", confidence=0.9, box=Box(x=0.3, y=0.4, w=0.1, h=0.1))]
    detections[0].relation = "on the dining table"

    result = describe(detections)

    assert result.description == "I can see a cup on the dining table."
    assert result.evidence_ids == [detections[0].id]


def test_repeated_detections_are_grouped_for_speech():
    detections = [
        DetectedObject(label="person", confidence=0.9, box=Box(x=0.1, y=0.1, w=0.1, h=0.2)),
        DetectedObject(label="person", confidence=0.8, box=Box(x=0.7, y=0.1, w=0.1, h=0.2)),
        DetectedObject(label="bus", confidence=0.95, box=Box(x=0.2, y=0.4, w=0.6, h=0.3)),
    ]
    assert describe(detections).description == "I can see 2 people and a bus."


def test_no_detections_says_so_plainly():
    result = describe([])
    assert "can't make out" in result.description
    assert result.uncertainty
