"""Frame files and graph evidence are written together."""
from datetime import datetime, timezone

import pytest

from backend.app.vision.models import Box, DetectedObject, Frame, SpatialRelation
from backend.app.vision.store import DiskFrameStore, persist


def frame():
    return Frame(id="img1", uri="memory://frames/img1", captured_at=datetime.now(timezone.utc),
                 width=640, height=480)


def detections():
    return [
        DetectedObject(id="det_a", label="cup", confidence=0.9, box=Box(x=0.7, y=0.4, w=0.1, h=0.1)),
        DetectedObject(id="det_b", label="dining table", confidence=0.8,
                       box=Box(x=0.1, y=0.5, w=0.5, h=0.2)),
    ]


def test_disk_frame_store_returns_a_relative_uri(tmp_path):
    store = DiskFrameStore(tmp_path)
    uri = store.save(b"image bytes", ".png")
    assert uri.startswith("frames/") and uri.endswith(".png")
    assert (tmp_path / uri.replace("frames/", "", 1)).read_bytes() == b"image bytes"


def test_persist_writes_evidence_and_flipped_relation(db):
    relation = SpatialRelation(subject=0, kind="LEFT_OF", object=1, flip=True, phrase="to the right")
    persist(db, frame(), "frames/x.jpg", detections(), [relation])

    assert db.read("MATCH (i:Image {id:'img1'}) RETURN i.uri AS uri")[0]["uri"] == "frames/x.jpg"
    assert db.read("MATCH (d:Detection) RETURN count(d) AS n")[0]["n"] == 2
    # The cup is right of the table, so the graph stores table -[:LEFT_OF]-> cup.
    assert db.read("MATCH (:Detection {id:'det_b'})-[:LEFT_OF]->(:Detection {id:'det_a'}) "
                   "RETURN count(*) AS n")[0]["n"] == 1


def test_persist_rejects_unknown_edge_types(db):
    relation = SpatialRelation.model_construct(subject=0, kind="BOGUS", object=1)
    with pytest.raises(ValueError):
        persist(db, frame(), "frames/x.jpg", detections(), [relation])
