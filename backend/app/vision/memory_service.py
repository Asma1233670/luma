"""Shared write path for frames Luma decides are worth remembering.

``observe`` answers from a frame without touching disk or the graph. Only an
explicit remember step goes through this service: it writes the raw still and
Image/Detection nodes *only if* at least one durable fact survives selection,
then writes the Sighting facts with EVIDENCE back to that image.
"""
from __future__ import annotations

from dataclasses import dataclass

from backend.app.db.client import LumaDB
from backend.app.vision.consolidate import Consolidation, select_memories, write_memories
from backend.app.vision.models import (DetectedObject, Frame, MemoryCandidate, SceneAnalysis,
                                        SpatialRelation, TextObservation)
from backend.app.vision.store import FrameStore, persist


@dataclass
class ObservedFrame:
    """Everything needed to remember one frame after it has been interpreted."""

    frame: Frame
    image: bytes
    suffix: str
    detections: list[DetectedObject]
    relations: list[SpatialRelation]
    analysis: SceneAnalysis
    text_observations: list[TextObservation] | None = None


class FrameMemoryService:
    def __init__(self, db: LumaDB, frames: FrameStore) -> None:
        self.db = db
        self.frames = frames

    def remember(self, observed: ObservedFrame, *, candidates: list[MemoryCandidate] | None = None
                 ) -> tuple[str, Consolidation]:
        """Persist only if there is something durable. Return URI plus what to say."""
        items, result = select_memories(observed.analysis, candidates=candidates)
        if not items:
            # Answer-only observation: no JPEG, no Image, no Detection nodes.
            return observed.frame.uri, result

        uri = self.frames.save(observed.image, observed.suffix)
        observed.frame.uri = uri
        persist(self.db, observed.frame, uri, observed.detections, observed.relations,
                observed.text_observations)
        # EVIDENCE points at the Image *node id*, not the relative file path.
        result.stored = write_memories(self.db, items, observed.frame,
                                       evidence_image_id=observed.frame.id)
        return uri, result
