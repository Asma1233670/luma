"""Turn a scene analysis into durable memory, with confidence-based restraint.

A detected box is working memory. A *fact* ("my mug was on the kitchen table")
is written as a Sighting backed by the Image, using the same write path as the
agent's record_sighting tool. Low-confidence guesses are never stored: they
become one short natural question instead.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

from backend.app.agent.tools.memory_tools import record_sighting_data
from backend.app.db.client import LumaDB
from backend.app.vision.models import Frame, MemoryCandidate, SceneAnalysis

log = logging.getLogger(__name__)

STORE_CONFIDENCE = 0.85   # at or above: remember silently
HEDGE_CONFIDENCE = 0.75   # at or above: remember, but speak with a light hedge

# Only these candidates become Sightings. Reminders and uncategorised notes need
# their own tools; storing them as generic objects would invent a fact.
_KIND_LABELS = {"sighting": "Object", "person": "Person", "place": "Place", "document": "Document"}


@dataclass
class Consolidation:
    stored: list[dict] = field(default_factory=list)
    hedges: list[str] = field(default_factory=list)
    questions: list[str] = field(default_factory=list)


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


def consolidate(db: LumaDB, analysis: SceneAnalysis, frame: Frame,
                *, evidence_image_id: str | None = None) -> Consolidation:
    """Write confident candidates to the graph; return what the assistant should say."""
    result = Consolidation()
    for candidate in analysis.memories:
        thing = _thing(candidate)
        if not thing:
            continue
        if candidate.kind not in _KIND_LABELS:
            log.debug("Skipping unsupported memory kind %r: %r", candidate.kind, candidate.text)
            continue
        if candidate.confidence < HEDGE_CONFIDENCE:
            result.questions.append(_question(candidate, thing))
            continue
        try:
            written = record_sighting_data(
                db,
                thing=thing,
                place=candidate.place,
                context=candidate.context or candidate.text,
                at=frame.captured_at,
                thing_label=_KIND_LABELS.get(candidate.kind, "Object"),
                confidence=candidate.confidence,
                evidence_image_id=evidence_image_id or frame.id,
            )
        except Exception as exc:  # a bad model candidate must not fail the camera call
            log.warning("Could not store memory candidate %r: %s", candidate.text, exc)
            continue
        result.stored.append({"id": written["sighting"]["id"], "thing": thing,
                              "confidence": candidate.confidence})
        if candidate.confidence < STORE_CONFIDENCE:
            result.hedges.append(f"I think that's {thing}.")
    return result
