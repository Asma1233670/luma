"""Local, deterministic detection stage.

Everything in this package runs on-device with no network call at inference time:

- ``detector`` — YOLO11s object detection via ONNX Runtime, letterboxing, NMS and normalized boxes.
  Weights are downloaded once to ``backend/data/models/yolo11s.onnx`` (override
  with ``LUMA_DETECTOR_MODEL`` / ``LUMA_DETECTOR_URL``).
- ``geometry`` — deterministic spatial relations (ON, INSIDE, LEFT_OF, NEAR)
  derived from those boxes.
- ``images`` — supported formats, magic-byte checks and EXIF rotation
  normalization so boxes line up with an upright frame.

Data contracts live in ``backend.app.vision.models``; interpretation happens in
frame understanding and perception modules at the ``vision`` root.
"""
