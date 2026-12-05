"""Retention: raw frames expire quickly; extracted knowledge does not.

Raw JPEGs are prunable after 48h. Image/Detection nodes go after 7 days. When an
Image goes, its EVIDENCE edges go with it, but the Sighting nodes (and the
Person/Place/Object nodes they point to) stay. Text follows a similar rule:
7 days, or 30 when attached to a Document.

``IdentitySample`` reference crops are deliberately outside every TTL here. They
live under the identities directory (never ``frames/``) and are removed only by
``forget_identity``, when the user explicitly asks.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from backend.app.db.client import LumaDB


@dataclass(frozen=True)
class RetentionPolicy:
    raw_frame: timedelta = timedelta(hours=48)
    media_node: timedelta = timedelta(days=7)
    text_block: timedelta = timedelta(days=7)
    document_text_block: timedelta = timedelta(days=30)


@dataclass
class PruneResult:
    raw_files: int = 0
    images: int = 0
    detections: int = 0
    evidence_edges: int = 0
    text_blocks: int = 0


def _frame_path(root: str | Path, uri: str | None) -> Path | None:
    """Resolve a stored frame URI, refusing anything outside the frames root."""
    if not uri or not uri.startswith("frames/"):
        return None
    base = Path(root).resolve()
    path = (base / uri[len("frames/"):]).resolve()
    return path if path.is_relative_to(base) else None


def prune(db: LumaDB, frames_root: str | Path, *, now: datetime | None = None,
          policy: RetentionPolicy = RetentionPolicy()) -> PruneResult:
    """Delete expired raw files and perception nodes, keeping durable facts."""
    now = now or datetime.now(timezone.utc)
    result = PruneResult()
    raw_cutoff = now - policy.raw_frame
    node_cutoff = now - policy.media_node

    # 1. Raw bytes go first; the Image node remains until the longer TTL.
    old_frames = db.read(
        "MATCH (i:Image) WHERE i.captured_at < $cutoff AND i.uri IS NOT NULL "
        "RETURN i.id AS id, i.uri AS uri",
        {"cutoff": raw_cutoff},
    )
    for row in old_frames:
        path = _frame_path(frames_root, row["uri"])
        if path is not None and path.is_file():
            path.unlink()
            result.raw_files += 1
        db.write(
            "MATCH (i:Image {id:$id}) SET i.uri = null, i.raw_expired_at = $now",
            {"id": row["id"], "now": now},
        )

    # 2. Expired Image/Detection nodes. EVIDENCE is counted for reporting; DETACH
    #    removes it while leaving the Sighting and its OF/IN edges untouched.
    old_images = db.read(
        "MATCH (i:Image) WHERE i.captured_at < $cutoff RETURN i.id AS id",
        {"cutoff": node_cutoff},
    )
    evidence_counts = {
        row["id"]: db.read(
            "MATCH (:Sighting)-[r:EVIDENCE]->(:Image {id:$id}) RETURN count(r) AS n",
            {"id": row["id"]},
        )[0]["n"]
        for row in old_images
    }
    old_detections = db.read(
        "MATCH (d:Detection) WHERE d.created_at < $cutoff RETURN d.id AS id",
        {"cutoff": node_cutoff},
    )

    with db.transaction():
        for row in old_images:
            result.evidence_edges += evidence_counts[row["id"]]
            db.write("MATCH (i:Image {id:$id}) DETACH DELETE i", {"id": row["id"]})
            result.images += 1
        for row in old_detections:
            db.write("MATCH (d:Detection {id:$id}) DETACH DELETE d", {"id": row["id"]})
            result.detections += 1

    # 3. Text nodes: longer life when a Document owns them.
    texts = db.read(
        "MATCH (t:TextBlock) OPTIONAL MATCH (t)<-[:HAS_TEXT]-(d:Document) "
        "RETURN t.id AS id, t.created_at AS created, count(d) AS documents"
    )
    with db.transaction():
        for row in texts:
            ttl = policy.document_text_block if row["documents"] else policy.text_block
            if row["created"] < now - ttl:
                db.write("MATCH (t:TextBlock {id:$id}) DETACH DELETE t", {"id": row["id"]})
                result.text_blocks += 1

    return result
