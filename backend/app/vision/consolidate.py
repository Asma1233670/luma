"""Turn a scene analysis into durable memory, with confidence-based restraint.

A detected box is working memory. A *fact* ("my mug was on the kitchen table")
is written as a Sighting backed by the Image, using the same write path as the
agent's record_sighting tool. Low-confidence guesses are never stored: they
become one short natural question instead.

The selection and the write are separate steps. That lets the memory service
decide whether a frame is worth persisting at all: answer-only observations
leave no Image, Detection or Sighting nodes behind.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from backend.app.agent.tools.memory_tools import record_sighting_data
from backend.app.db.client import LumaDB
from backend.app.vision.models import Frame, MemoryCandidate

log = logging.getLogger(__name__)

STORE_CONFIDENCE = 0.85   # at or above: remember silently
HEDGE_CONFIDENCE = 0.75   # at or above: remember, but speak with a light hedge

# Entity label each MemoryCandidate kind becomes (reminders/appointments have their own tools).
_KIND_LABELS = {"sighting": "Object", "person": "Person", "pet": "Pet",
                "place": "Place", "document": "Document"}


@dataclass
class Consolidation:
    stored: list[dict] = field(default_factory=list)
    hedges: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)


@dataclass
class MemoryItem:
    candidate: MemoryCandidate
    thing: str
    label: str


def _thing(candidate: MemoryCandidate) -> str | None:
    value = (candidate.thing or candidate.text).strip().rstrip(".")
    return value[:80] or None


def _question(candidate: MemoryCandidate, thing: str | None) -> str:
    if not candidate.thing:
        return "Was I right about that?"
    place = (candidate.place or "").strip()
    for article in ("the ", "a ", "an "):
        if place.lower().startswith(article):
            place = place[len(article):]
            break
    suffix = f" in the {place}" if place else ""
    return f"Was that {thing}{suffix}?"


def select_memories(candidates: list[MemoryCandidate]) -> tuple[list[MemoryItem], Consolidation]:
    """Decide which explicit candidates are durable. Pure: no database writes, no frame I/O."""
    result = Consolidation()
    items: list[MemoryItem] = []
    for candidate in candidates:
        thing = _thing(candidate)
        if not thing:
            continue
        if candidate.confidence < HEDGE_CONFIDENCE:
            result.questions.append(_question(candidate, thing))
            continue
        items.append(MemoryItem(candidate, thing, _KIND_LABELS[candidate.kind]))
        if candidate.confidence < STORE_CONFIDENCE:
            result.hedges.append(f"I think that's {thing}.")
    return items, result


def write_memories(db: LumaDB, items: list[MemoryItem], frame: Frame,
                   *, evidence_image_id: str | None = None) -> list[dict]:
    """Write already-selected facts. Caller has decided the frame is worth keeping."""
    stored: list[dict] = []
    for item in items:
        candidate = item.candidate
        try:
            written = record_sighting_data(
                db,
                thing=item.thing,
                place=candidate.place,
                context=candidate.context or candidate.text,
                at=frame.captured_at,
                thing_label=item.label,
                confidence=candidate.confidence,
                evidence_image_id=evidence_image_id or frame.id,
            )
        except Exception as exc:  # a bad model candidate must not fail the camera call
            log.warning("Could not store memory candidate %r: %s", candidate.text, exc)
            continue
        stored.append({"id": written["sighting"]["id"], "thing": item.thing,
                       "confidence": candidate.confidence})
    return stored
