"""Spatial phrases must follow from box geometry, not from a language model."""
from backend.app.vision.detection.geometry import relate
from backend.app.vision.models import Box, DetectedObject


def obj(label, x, y, w, h):
    return DetectedObject(label=label, confidence=0.9, box=Box(x=x, y=y, w=w, h=h))


def test_cup_on_table():
    detections = [obj("cup", 0.3, 0.4, 0.1, 0.1), obj("dining table", 0.1, 0.5, 0.7, 0.3)]
    relations = relate(detections)
    assert [(r.kind, r.phrase) for r in relations] == [("ON", "on the dining table")]


def test_cup_left_of_table():
    detections = [obj("cup", 0.05, 0.45, 0.1, 0.1), obj("dining table", 0.4, 0.45, 0.5, 0.15)]
    relations = relate(detections)
    assert [(r.kind, r.phrase) for r in relations] == [("LEFT_OF", "to the left of the dining table")]


def test_right_of_flips_the_graph_edge():
    detections = [obj("cup", 0.8, 0.45, 0.1, 0.1), obj("dining table", 0.1, 0.45, 0.5, 0.15)]
    relations = relate(detections)
    assert relations[0].flip is True and "right of" in relations[0].phrase


def test_no_anchor_means_no_relation():
    assert relate([obj("cup", 0.3, 0.4, 0.1, 0.1)]) == []


def test_an_item_inside_a_box():
    detections = [obj("cup", 0.3, 0.55, 0.08, 0.08), obj("sink", 0.1, 0.5, 0.6, 0.3)]
    relations = relate(detections)
    assert relations[0].kind == "INSIDE" and "inside the sink" in relations[0].phrase
