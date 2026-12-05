"""Contracts must reject malformed model output before it reaches the graph."""
import math

import pytest
from pydantic import ValidationError

from backend.app.vision.models import Box, LookResponse, SceneAnalysis, SceneObject


def test_box_from_list_normalises_out_of_range_values():
    box = Box.from_list([-0.2, 0.4, 5, 0.25])
    assert box.x == 0.0 and box.y == 0.4
    assert box.w == 1.0 and box.h == 0.25
    assert box.as_list() == [0.0, 0.4, 1.0, 0.25]


def test_box_helpers():
    box = Box(x=0.1, y=0.2, w=0.4, h=0.2)
    assert box.cx == pytest.approx(0.3)
    assert box.area == pytest.approx(0.08)
    assert box.as_list() == [0.1, 0.2, 0.4, 0.2]


@pytest.mark.parametrize("values", [
    [0, 0, 0], [0, 0, 1], [0, 0, 0.5, 0.5, 1],  # wrong shape
    [float("nan"), 0, 0.5, 0.5], [0, 0, 0, 0.5],  # invalid / zero area
])
def test_box_rejects_bad_values(values):
    with pytest.raises(ValueError):
        Box.from_list(values)


def test_scene_analysis_rejects_out_of_range_confidence():
    with pytest.raises(ValidationError):
        SceneObject(label="mug", confidence=1.4)


def test_scene_analysis_defaults():
    scene = SceneAnalysis(description="A room.")
    assert scene.objects == [] and scene.memories == [] and scene.evidence_ids == []


def test_look_response_round_trip(sample_png):
    frame = {"id": "f1", "uri": "memory://frames/f1", "question": "what is this?"}
    analysis = {"description": "A mug.", "objects": [{"label": "cup", "confidence": 0.9}]}
    response = LookResponse.model_validate({
        "frame": frame, "frame_uri": "frames/x.jpg", "analysis": analysis, "detections": [],
    })
    assert response.frame.id == "f1"
    assert response.analysis.objects[0].label == "cup"


def test_box_finite_validator_rejects_infinity():
    with pytest.raises(ValidationError):
        Box(x=math.inf, y=0, w=0.5, h=0.5)
