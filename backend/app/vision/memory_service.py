"""Shared write path for frames that Luma actually uses.

Both ``/vision/look`` and the agent's ``observe`` tool go through this service:
the raw still goes to disk, Image/Detection nodes go to the graph, and confident
facts become Sightings. A frame that the agent never observes is never written.
"""
from __future__ import annotations

from dataclasses import dataclass

from backend.app.db.client import LumaDB
from backend.app.vision.consolidate import Consolidation, consolidate
from backend.app.vision.models import DetectedObject, Frame, SceneAnalysis, SpatialRelation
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


class FrameMemoryService:
    def __init__(self, db: LumaDB, frames: FrameStore) -> None:
        self.db = db
        self.frames = frames

    def remember(self, observed: ObservedFrame) -> tuple[str, Consolidation]:
        """Persist the still and return its URI plus what consolidation decided to say."""
        uri = self.frames.save(observed.image, observed.suffix)
        observed.frame.uri = uri
        persist(self.db, observed.frame, uri, observed.detections, observed.relations)
        memory = consolidate(self.db, observed.analysis, observed.frame,
                             evidence_image_id=observed.frame.id)
        return uri, memory
