"""Expiry removes evidence, never the durable fact it supported."""
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.app.vision.retention import prune

NOW = datetime(2026, 11, 28, 12, 0, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=10)
RECENT = NOW - timedelta(hours=1)


def make_files(root: Path, *uris):
    for uri in uris:
        path = root / uri.removeprefix("frames/")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"jpeg")


def seed(db):
    db.write("CREATE (i:Image {id:'old', uri:'frames/2026/11/18/old.jpg', captured_at:$at}) "
             "CREATE (d:Detection {id:'old_det', created_at:$at}) "
             "CREATE (i)-[:CONTAINS]->(d)", {"at": OLD})
    db.write("CREATE (i:Image {id:'new', uri:'frames/2026/11/28/new.jpg', captured_at:$at}) "
             "CREATE (d:Detection {id:'new_det', created_at:$at}) "
             "CREATE (i)-[:CONTAINS]->(d)", {"at": RECENT})
    db.write("CREATE (e:Entity:Object {id:'mug', name:'mug'}) "
             "CREATE (s:Sighting {id:'s1', at:$at, confidence:0.9}) "
             "CREATE (s)-[:OF]->(e) "
             "MATCH (i:Image {id:'old'}) CREATE (s)-[:EVIDENCE]->(i)", {"at": OLD})
    db.write("CREATE (t:TextBlock {id:'loose', text:'old text', created_at:$at}) "
             "CREATE (a:TextBlock {id:'attached', text:'document text', created_at:$at}) "
             "CREATE (doc:Document {id:'doc'}) CREATE (doc)-[:HAS_TEXT]->(a)", {"at": OLD})
    db.write("CREATE (r:TextBlock {id:'fresh', text:'new text', created_at:$at})", {"at": RECENT})


def count(db, query):
    return db.read(query)[0]["n"]


def test_prune_expires_bytes_then_evidence_but_keeps_the_sighting(db, tmp_path):
    frames = tmp_path / "frames"
    make_files(frames, "frames/2026/11/18/old.jpg", "frames/2026/11/28/new.jpg")
    seed(db)

    result = prune(db, frames, now=NOW)

    assert result.raw_files == 1 and result.images == 1
    assert result.detections == 1 and result.evidence_edges == 1
    assert not (frames / "2026/11/18/old.jpg").exists()
    assert (frames / "2026/11/28/new.jpg").exists()
    assert count(db, "MATCH (i:Image) RETURN count(i) AS n") == 1
    assert count(db, "MATCH (d:Detection) RETURN count(d) AS n") == 1
    assert count(db, "MATCH (s:Sighting) RETURN count(s) AS n") == 1
    assert count(db, "MATCH (:Sighting)-[:EVIDENCE]->(:Image) RETURN count(*) AS n") == 0
    assert count(db, "MATCH (:Sighting)-[:OF]->(:Entity {name:'mug'}) RETURN count(*) AS n") == 1


def test_prune_keeps_document_text_longer(db, tmp_path):
    seed(db)

    result = prune(db, tmp_path / "frames", now=NOW)

    assert result.text_blocks == 1
    assert count(db, "MATCH (t:TextBlock) RETURN count(t) AS n") == 2
    assert count(db, "MATCH (t:TextBlock {id:'attached'}) RETURN count(t) AS n") == 1


def test_prune_is_idempotent(db, tmp_path):
    seed(db)
    prune(db, tmp_path / "frames", now=NOW)
    second = prune(db, tmp_path / "frames", now=NOW)

    assert second.raw_files == 0 and second.images == 0 and second.text_blocks == 0
