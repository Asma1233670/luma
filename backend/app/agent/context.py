"""Per-run context handed to every tool via the Agents SDK (`ctx.context`)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from backend.app.db.client import LumaDB
from backend.app.vision.ocr.reader import TextReader
from backend.app.vision.understanding import FrameUnderstanding

if TYPE_CHECKING:  # avoids a cycle: memory_service -> consolidate -> memory_tools
    from backend.app.vision.identity.reader import IdentityReader
    from backend.app.vision.identity.store import IdentityStore
    from backend.app.vision.memory_service import FrameMemoryService, ObservedFrame


@dataclass
class CurrentFrame:
    """A single camera frame made available to the agent's vision tools.

    It lives in memory until a tool actually observes it; only then is it saved.
    """

    image: bytes
    id: str
    question: str | None = None
    detections: list[dict] = field(default_factory=list)
    relations: list[dict] = field(default_factory=list)
    width: int | None = None
    height: int | None = None
    suffix: str = ".jpg"
    source: str = "camera"
    captured_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class LumaContext:
    db: LumaDB
    frame: CurrentFrame | None = None
    understanding: FrameUnderstanding | None = None
    text_reader: TextReader | None = None
    identity_reader: IdentityReader | None = None
    identity_store: IdentityStore | None = None
    service: FrameMemoryService | None = None
    # Cached from the last observe() in this turn, so remembering needs no second model call.
    last_observation: ObservedFrame | None = None
    # Detection ids the agent actually used, so the UI can draw confirmed boxes only.
    evidence_ids: list[str] = field(default_factory=list)
    # Tool names used in this turn, so the client can see observe/memory/both.
    actions: list[str] = field(default_factory=list)
    # Exact words from the latest spoken turn, captured by note_utterance.
    # The audio itself is never kept in conversation history.
    spoken_transcript: str | None = None
    # A short description of the live camera view, prepared before the model runs.
    # It is background context: the model sees it every turn but does not describe
    # it unless the user asks about something visible.
    scene_summary: str | None = None
    # Luma's previous answer, so a microphone that picked up Luma's own voice
    # is recognised as an echo instead of a new request.
    last_answer: str | None = None
    echo_detected: bool = False
