"""Persist one frame and its detections: raw file on disk, facts in the graph."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol
from uuid import uuid4

from backend.app.db.client import LumaDB
from backend.app.vision.models import DetectedObject, Frame, SpatialRelation, TextObservation

_ALLOWED_EDGES = frozenset({"ON", "INSIDE", "NEAR", "LEFT_OF"})


class FrameStore(Protocol):
    def save(self, data: bytes, suffix: str = ".jpg") -> str:
        """Store the bytes and return a URI relative to the media root."""


class DiskFrameStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def save(self, data: bytes, suffix: str = ".jpg") -> str:
        now = datetime.now(timezone.utc)
        relative = Path(f"{now:%Y/%m/%d}") / f"{uuid4().hex}{suffix}"
        target = self.root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return f"frames/{relative.as_posix()}"


def persist(
    db: LumaDB,
    frame: Frame,
    frame_uri: str,
    detections: list[DetectedObject],
    relations: list[SpatialRelation],
    text_observations: list[TextObservation] | None = None,
) -> dict:
    """Write Image -> Detection/TextBlock nodes and geometry edges in one transaction."""
    now = datetime.now(timezone.utc)
    with db.transaction():
        db.write(
            "CREATE (i:Image {id:$id, uri:$uri, captured_at:$captured, created_at:$now, "
            "source:$source, width:$width, height:$height, question:$question})",
            {"id": frame.id, "uri": frame_uri, "captured": frame.captured_at, "now": now,
             "source": frame.source, "width": frame.width, "height": frame.height,
             "question": frame.question},
        )
        for d in detections:
            db.write(
                "MATCH (i:Image {id:$image_id}) "
                "CREATE (d:Detection {id:$id, label:$label, bbox:$bbox, confidence:$confidence, "
                "relation:$relation, frame_id:$image_id, created_at:$now}) "
                "CREATE (i)-[:CONTAINS]->(d)",
                {"image_id": frame.id, "id": d.id, "label": d.label, "bbox": d.box.as_list(),
                 "confidence": d.confidence, "relation": d.relation, "now": now},
            )
        for obs in text_observations or []:
            db.write(
                "MATCH (i:Image {id:$image_id}) "
                "CREATE (t:TextBlock {id:$id, text:$text, confidence:$confidence, bbox:$bbox, "
                "origin:'ocr', frame_id:$image_id, captured_at:$captured, created_at:$now}) "
                "CREATE (i)-[:HAS_TEXT]->(t)",
                {"image_id": frame.id, "id": obs.id, "text": obs.text,
                 "confidence": obs.confidence, "bbox": obs.box.as_list(),
                 "captured": frame.captured_at, "now": now},
            )
        for relation in relations:
            if relation.kind not in _ALLOWED_EDGES:
                raise ValueError(f"Unsupported spatial relation: {relation.kind}")
            subject = detections[relation.subject].id
            anchor = detections[relation.object].id
            if relation.flip:  # "to the right of" is LEFT_OF seen from the anchor
                subject, anchor = anchor, subject
            db.write(
                f"MATCH (a:Detection {{id:$a}}), (b:Detection {{id:$b}}) "
                f"CREATE (a)-[:{relation.kind}]->(b)",
                {"a": subject, "b": anchor},
            )
    return {"image_id": frame.id, "detection_ids": [d.id for d in detections],
            "text_ids": [t.id for t in (text_observations or [])]}
