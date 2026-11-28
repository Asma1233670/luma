"""Detector pre/post-processing with a fake ONNX output: no weights needed."""
import numpy as np
from PIL import Image

from backend.app.vision.detection.detector import OnnxDetector, letterbox
from conftest import make_png


def outputs(boxes, classes, confidences, classes_total=80):
    array = np.zeros((1, 4 + classes_total, len(boxes)), dtype=np.float32)
    for column, (box, class_id, confidence) in enumerate(zip(boxes, classes, confidences)):
        array[0, :4, column] = box
        array[0, 4 + class_id, column] = confidence
    return array


def test_letterbox_honours_rectangular_model_input():
    tensor, scale, pad_x, pad_y = letterbox(Image.new("RGB", (100, 50)), (480, 640))

    assert tensor.shape == (1, 3, 480, 640)
    assert scale == 6.4 and pad_x == 0 and pad_y == 80


def test_detector_maps_letterboxed_box_back_to_normalised_coordinates():
    # 100x50 image -> 640x320 after letterboxing, padded 160px top and bottom.
    # A 100x100 letterboxed box centred at (320,320) lands mid-frame.
    raw = outputs([(320, 320, 100, 100)], [41], [0.95])  # 41 = cup
    detector = OnnxDetector(size=640, confidence=0.35, infer=lambda tensor: raw)

    found = detector.detect(make_png(100, 50))

    assert len(found) == 1
    assert found[0].label == "cup"
    assert found[0].confidence == np.float32(0.95)
    assert found[0].box.x == np.float32(0.421875)
    assert found[0].box.y == np.float32(0.34375)
    assert found[0].box.w == np.float32(0.15625)
    assert found[0].box.h == np.float32(0.3125)


def test_detector_drops_low_confidence_predictions():
    raw = outputs([(320, 320, 100, 100)], [41], [0.1])
    detector = OnnxDetector(confidence=0.5, infer=lambda tensor: raw)
    assert detector.detect(make_png(100, 50)) == []


def test_detector_suppresses_overlapping_duplicates():
    raw = outputs(
        [(320, 320, 100, 100), (325, 320, 100, 100)],
        [41, 41],
        [0.95, 0.9],
    )
    detector = OnnxDetector(iou=0.5, infer=lambda tensor: raw)
    assert len(detector.detect(make_png(100, 50))) == 1


def test_detector_accepts_transposed_output_shape():
    raw = np.transpose(outputs([(320, 320, 100, 100)], [41], [0.95]), (0, 2, 1))
    detector = OnnxDetector(infer=lambda tensor: raw)
    assert detector.detect(make_png(100, 50))[0].label == "cup"
