"""Agent-facing tools for the current camera frame.

``observe`` answers about what is in front of the user and never writes. The
agent can then call ``remember_observation`` when the question or the facts make
it worth keeping; only that tool persists a frame and builds graph evidence.
Older look/find_object/describe_view names remain as answer-only aliases.
"""
from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from agents import RunContextWrapper

from backend.app.agent.context import CurrentFrame, LumaContext
from backend.app.agent.tools.base import ToolError, luma_tool, new_id, utcnow
from backend.app.agent.tools.graph_tools import ensure_entity, find_by_name, link_known
from backend.app.agent.tools.memory_tools import SELF_ID, ensure_self, upsert_person
from backend.app.config import settings
from backend.app.vision.deps import get_identity_reader as default_identity_reader
from backend.app.vision.deps import get_identity_store as default_identity_store
from backend.app.vision.deps import get_text_reader as default_text_reader
from backend.app.vision.deps import get_understanding as default_understanding
from backend.app.vision.identity import (EnrolledSample, IdentityMatch, IdentityObservation,
                                          IdentityReader, IdentityStore, certainty_for,
                                          match_identities)
from backend.app.vision.memory_service import ObservedFrame
from backend.app.vision.models import (DetectedObject, Frame, IdentityHint, MemoryCandidate,
                                       SceneAnalysis, SceneObject, SpatialRelation, TextObservation)
from backend.app.vision.perception import describe
from backend.app.vision.understanding import FrameUnderstanding

log = logging.getLogger(__name__)

_DEFAULT_QUESTION = "Describe what you can see in one or two short spoken sentences."


def _run(coroutine):
    """Tools run in SDK worker threads; also tolerate being called inside a loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coroutine)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coroutine).result()


def _detections(ctx: RunContextWrapper[LumaContext]):
    frame = ctx.context.frame
    if frame is None:
        return None, []
    objects = [d if isinstance(d, DetectedObject) else DetectedObject(**d)
               for d in frame.detections]
    return frame, objects


def _remember_evidence(ctx: RunContextWrapper[LumaContext], ids: list[str]) -> None:
    for item in ids:
        if item not in ctx.context.evidence_ids:
            ctx.context.evidence_ids.append(item)


def _certainty(confidence: float) -> str:
    """A word the model can use instead of a number; see the agent instructions."""
    if confidence >= 0.85:
        return "certain"
    if confidence >= 0.75:
        return "fairly sure"
    return "not sure"


def _observations(value) -> list[IdentityObservation]:
    return [item if isinstance(item, IdentityObservation) else IdentityObservation(**item)
            for item in (value or [])]


def _read_identities(ctx: RunContextWrapper[LumaContext], frame: CurrentFrame,
                     detections: list[DetectedObject], *,
                     kind: Literal["person", "pet"] | None = None
                     ) -> tuple[list[IdentityObservation], bool]:
    """Run the local identity reader once. A model failure is never fatal to a turn."""
    reader: IdentityReader = ctx.context.identity_reader or default_identity_reader()
    try:
        return _observations(reader.read(frame.image, detections, kind=kind)), True
    except Exception as exc:
        log.warning("Local identity reader failed: %s", exc)
        return [], False


def _enrolled_samples(ctx: RunContextWrapper[LumaContext]) -> list[EnrolledSample]:
    db = ctx.context.db
    if db is None:
        return []
    rows = db.read(
        "MATCH (e:Entity)-[:HAS_REFERENCE]->(s:IdentitySample) "
        "RETURN e.id AS entity_id, e.name AS name, s.id AS sample_id, s.kind AS kind, "
        "s.species AS species, s.embedding AS embedding",
    )
    samples: list[EnrolledSample] = []
    for row in rows:
        embedding = row.get("embedding") or []
        kind = row.get("kind")
        if kind not in ("person", "pet") or not embedding:
            continue
        try:
            samples.append(EnrolledSample(
                entity_id=row["entity_id"], name=row["name"] or "someone", kind=kind,
                sample_id=row["sample_id"], species=row.get("species"),
                embedding=tuple(float(v) for v in embedding),
            ))
        except (TypeError, ValueError):
            continue
    return samples


def _recognize(ctx: RunContextWrapper[LumaContext], frame: CurrentFrame,
               detections: list[DetectedObject]) -> tuple[list[IdentityMatch], bool]:
    observations, checked = _read_identities(ctx, frame, detections)
    if not checked:
        return [], False
    return match_identities(observations, _enrolled_samples(ctx)), True


def _where(box) -> str:
    """Coarse position for spoken answers, matching find_object's wording."""
    return "left" if box.cx < 0.4 else "right" if box.cx > 0.6 else "ahead"


def _hint(match: IdentityMatch) -> IdentityHint:
    return IdentityHint(
        identity_id=match.identity_id, name=match.name, kind=match.kind,
        confidence=match.confidence, certainty=certainty_for(match.confidence),  # type: ignore[arg-type]
        species=match.species, where=_where(match.box),
    )


def _match_public(match: IdentityMatch) -> dict:
    return {
        "identity_id": match.identity_id,
        "name": match.name,
        "kind": match.kind,
        "species": match.species,
        "where": _where(match.box),
        "confidence": round(match.confidence, 2),
        "certainty": certainty_for(match.confidence),
    }



def _frame_model(frame: CurrentFrame, question: str,
                 identity_hints: list[IdentityHint] | None = None) -> Frame:
    return Frame(
        id=frame.id,
        uri=f"memory://frames/{frame.id}",  # replaced by the real URI only when remembered
        question=question,
        width=frame.width,
        height=frame.height,
        source=frame.source,  # type: ignore[arg-type]
        captured_at=frame.captured_at,
        identity_hints=identity_hints or [],
    )


def _observed(frame: CurrentFrame, detections: list[DetectedObject], analysis: SceneAnalysis,
               text_observations: list[TextObservation] | None = None) -> ObservedFrame:
    return ObservedFrame(
        frame=_frame_model(frame, frame.question or _DEFAULT_QUESTION),
        image=frame.image,
        suffix=frame.suffix,
        detections=detections,
        relations=[r if isinstance(r, SpatialRelation) else SpatialRelation(**r)
                   for r in frame.relations],
        analysis=analysis,
        text_observations=text_observations or [],
    )


async def background_scene(frame: CurrentFrame, detections: list[DetectedObject],
                           understanding: FrameUnderstanding,
                           text_observations: list[TextObservation] | None = None) -> str:
    """A short scene description prepared before the model runs.

    The model gets this on every camera turn, so it always has a view without
    being forced to call a tool. It is background context: the instructions tell
    the model not to describe it unless the user asks.
    """
    description = ""
    visible: list[str] = []
    try:
        request = _frame_model(frame, frame.question or _DEFAULT_QUESTION)
        analysis = await understanding.understand(request, frame.image, detections,
                                                  text_observations)
        description = (getattr(analysis, "description", "") or "").strip()
        visible = [str(item) for item in (getattr(analysis, "visible_text", None) or [])]
    except Exception:
        log.warning("background scene description failed", exc_info=True)
    if not visible and text_observations:
        visible = [item.text for item in text_observations if getattr(item, "text", None)]
    parts: list[str] = []
    if description:
        parts.append(description)
    if visible:
        parts.append("Visible text: " + " ".join(visible))
    labels: list[str] = []
    for detection in detections:
        label = getattr(detection, "label", None)
        if label and label not in labels:
            labels.append(label)
    if labels:
        parts.append("Objects: " + ", ".join(labels))
    return " ".join(parts)[:1200]


def _finish(ctx: RunContextWrapper[LumaContext], frame: CurrentFrame,
            detections: list[DetectedObject], analysis: SceneAnalysis,
            *, remember: bool = False, candidates: list[MemoryCandidate] | None = None,
            text_observations: list[TextObservation] | None = None,
            identity_matches: list[IdentityMatch] | None = None,
            identity_checked: bool = False) -> dict:
    """Answer from the frame; write only when the agent asked to remember."""
    observed = _observed(frame, detections, analysis, text_observations)
    ctx.context.last_observation = observed  # reuse on a later remember in this turn

    remembered = 0
    if remember and ctx.context.service is not None:
        _, memory = ctx.context.service.remember(observed, candidates=candidates)
        remembered = len(memory.stored)
        if memory.questions:
            analysis.uncertainty = memory.questions[0]  # ask once, briefly
        elif memory.hedges and not analysis.uncertainty:
            analysis.uncertainty = memory.hedges[0]     # light hedge, never a score

    _remember_evidence(ctx, analysis.evidence_ids)
    result = {
        "description": analysis.description,
        "visible_text": analysis.visible_text,
        "objects": [o.model_dump() for o in analysis.objects],
        "uncertainty": analysis.uncertainty,
        "evidence_ids": analysis.evidence_ids,
        "remembered": remembered,
    }
    if identity_matches is not None:
        result["identity_matches"] = [_match_public(match) for match in identity_matches]
        result["identity_checked"] = identity_checked
    return result


def _question(question: str | None, focus: str | None) -> str:
    if question and focus:
        return f"{question.strip().rstrip('.')} Focus on {focus}."
    if question:
        return question.strip()
    if focus:
        return f"Describe what you can see, focusing on {focus}."
    return _DEFAULT_QUESTION


def _read_text(ctx: RunContextWrapper[LumaContext], frame: CurrentFrame,
                *, read_text: bool) -> list[TextObservation]:
    if not read_text:
        return []
    reader = ctx.context.text_reader or default_text_reader()
    try:
        observations = reader.read(frame.image)
        return [o if isinstance(o, TextObservation) else TextObservation(**o) for o in observations]
    except Exception:
        return []


def _understanding(ctx: RunContextWrapper[LumaContext], frame: CurrentFrame,
                   detections: list[DetectedObject], prompt: str,
                   text_observations: list[TextObservation] | None = None,
                   identity_hints: list[IdentityHint] | None = None) -> SceneAnalysis:
    understanding: FrameUnderstanding = ctx.context.understanding or default_understanding()
    request = _frame_model(frame, prompt, identity_hints)
    text_observations = text_observations or []
    try:
        return _run(understanding.understand(request, frame.image, detections, text_observations))
    except Exception:
        analysis = describe(detections)
        if text_observations and not analysis.visible_text:
            analysis.visible_text = [obs.text for obs in text_observations if obs.text]
        analysis.uncertainty = "I could only use basic object detection just now."
        return analysis


def _observe(ctx: RunContextWrapper[LumaContext], question: str | None = None,
             focus: str | None = None, *, remember: bool = False,
             candidates: list[MemoryCandidate] | None = None,
             read_text: bool = False, recognize_identity: bool = False) -> dict:
    frame, detections = _detections(ctx)
    if frame is None:
        return {"error": "There is no camera frame available right now."}

    prompt = _question(question, focus)
    frame.question = prompt
    # OCR is local and fast. Every observed frame is grounded in its visible
    # text so labels, covers and screens are readable without a keyword.
    text_observations = _read_text(ctx, frame, read_text=True)
    matches: list[IdentityMatch] | None = None
    checked = False
    if recognize_identity:
        matches, checked = _recognize(ctx, frame, detections)
    hints = [_hint(match) for match in (matches or [])]
    analysis = _understanding(ctx, frame, detections, prompt, text_observations, hints)
    return _finish(ctx, frame, detections, analysis, remember=remember,
                   candidates=candidates, text_observations=text_observations,
                   identity_matches=matches, identity_checked=checked)


@luma_tool
def observe(ctx: RunContextWrapper[LumaContext], question: str | None = None,
            focus: str | None = None, read_text: bool = False,
            recognize_identity: bool = False) -> dict:
    """Look at the current frame and answer the user's question. This NEVER saves anything.

    Use this for 'what is this?', 'describe this', 'read this', 'what do you see?'
    and every other question that only needs an answer. Set read_text=True when the
    user is asking about visible words, labels, signs, screens, documents or medicine.
    Set recognize_identity=True only when the user asks who someone/something is, whether
    it is a saved person/pet, or asks about a person/pet Luma may already know. It checks
    only the identities the user explicitly introduced earlier; it never names a stranger.
    When the user also wants to keep a fact, call remember_observation after this.

    Args:
        question: The user's exact question, e.g. 'what is on the table?'.
        focus: The named thing to look for, e.g. 'the mug', when there is one.
        read_text: Kept for compatibility. OCR always runs when a frame is observed,
            so visible text is available for labels, covers and screens.
        recognize_identity: Whether to compare the frame with saved local identities.
    """
    return _observe(ctx, question, focus, read_text=read_text,
                    recognize_identity=recognize_identity)


@luma_tool
def remember_observation(
    ctx: RunContextWrapper[LumaContext],
    thing: str,
    place: str | None = None,
    context: str | None = None,
    kind: Literal["sighting", "person", "pet", "place", "document"] = "sighting",
    confidence: float = 0.9,
    question: str | None = None,
    focus: str | None = None,
    read_text: bool = False,
) -> dict:
    """Save a durable fact from the current frame, with the frame as evidence.

    Call this only when the user asked to remember/note/save something, or when
    the answer identifies where one of their personal things is. Do not call it
    for 'what book is this?', 'what do you see?' or 'read this'. It reuses the
    last observe() in this turn, so it does not look at the frame twice.

    Args:
        thing: The person, place or thing to keep, e.g. 'keys' or 'Sara'.
        place: Where it was seen, if known.
        context: Short supporting detail, e.g. 'on the hall table'.
        kind: One of sighting, person, pet, place, document.
        confidence: 0 to 1. Below 0.75 nothing is stored and one short question is returned.
        question: Only needed if observe() has not already run in this turn.
        focus: Only needed if observe() has not already run in this turn.
        read_text: Whether to run local OCR so readable text can ground the memory.
    """
    frame, detections = _detections(ctx)
    if frame is None:
        return {"error": "There is no camera frame available right now."}

    cached = ctx.context.last_observation
    text_observations = list(cached.text_observations) if cached and cached.frame.id == frame.id else None
    if cached and cached.frame.id == frame.id:
        analysis = cached.analysis
        if question:
            frame.question = _question(question, focus)
        if read_text and not text_observations:
            text_observations = _read_text(ctx, frame, read_text=True)
            analysis = _understanding(ctx, frame, detections, frame.question or _DEFAULT_QUESTION,
                                      text_observations)
    else:
        prompt = _question(question or f"Where is {thing}?", focus or thing)
        frame.question = prompt
        text_observations = _read_text(ctx, frame, read_text=read_text)
        analysis = _understanding(ctx, frame, detections, prompt, text_observations)

    candidate = MemoryCandidate(
        kind=kind,
        text=context or thing,
        thing=thing,
        place=place,
        context=context,
        confidence=confidence,
    )
    return _finish(ctx, frame, detections, analysis, remember=True, candidates=[candidate],
                   text_observations=text_observations)


@luma_tool
def enroll_identity(
    ctx: RunContextWrapper[LumaContext],
    name: str,
    kind: Literal["person", "pet"] = "person",
    relationship: str | None = None,
    species: str | None = None,
) -> dict:
    """Save a local reference for a person or pet the user explicitly introduced.

    Use this directly when the user says who a clearly visible person or pet is.
    This includes the user introducing themselves: "I'm Asma", "my name is Asma"
    or "call me Asma". For other people use "this is my sister Sarah" or "this is
    my friend Sam"; for pets use "this is my cat Miso". It reads the current
    camera frame itself, so call it without observing first. The name must come
    from the user. If they only give a relationship ('my sister', 'my cat'), ask
    once what to call them and call this only after they answer. Never enrol a
    stranger, a generic 'man', 'woman', 'cat' or 'dog', or a guess. It saves a
    small local reference crop, not the full camera frame.

    Args:
        name: The stable name the user gave, e.g. 'Asma', 'Sarah' or 'Miso'.
        kind: 'person' or 'pet'.
        relationship: Who they are to the user, e.g. 'sister', 'friend'. For the
            user themselves use 'self'. Not their name.
        species: For pets only, 'cat' or 'dog' when known.
    """
    if kind not in ("person", "pet"):
        raise ToolError("kind must be 'person' or 'pet'.")
    name = (name or "").strip().rstrip(".")
    generic = {"friend", "sister", "brother", "mother", "mom", "father", "dad", "wife",
               "husband", "partner", "son", "daughter", "cousin", "aunt", "uncle",
               "grandma", "grandpa", "neighbor", "neighbour", "cat", "dog", "pet",
               "man", "woman", "boy", "girl", "person", "people", "child", "baby",
               "guy", "lady", "stranger", "someone", "somebody", "unknown"}
    if not name or name.lower() in generic or name.lower().startswith("my "):
        return {"saved": False, "question": "What should I call them?"}

    frame, detections = _detections(ctx)
    if frame is None:
        return {"saved": False, "reason": "no_frame",
                "hint": f"I need the camera to see {name} before I can save a reference."}
    db = ctx.context.db
    if db is None:
        raise ToolError("The graph database is not available.")

    observations, checked = _read_identities(ctx, frame, detections, kind=kind)
    if not checked:
        return {"saved": False, "hint": "I couldn't check the picture just now. Try again in a moment."}
    observations = [o for o in observations if o.kind == kind]
    if kind == "pet" and species:
        observations = [o for o in observations if o.species in (None, species)]
    if not observations:
        log.info("Identity enrolment for %s (%s): no usable crop in this frame", name, kind)
        return {"saved": False,
                "question": f"I can't see {name} clearly yet. Move a little closer and try again."}
    if len(observations) > 1:
        log.info("Identity enrolment for %s (%s): %d candidates, asking which one",
                 name, kind, len(observations))
        noun = "person" if kind == "person" else "pet"
        return {"saved": False, "question": f"I can see more than one {noun}. Which one is {name}?"}

    observation = observations[0]
    minimum = settings.identity_min_face_px if kind == "person" else settings.identity_min_pet_px
    if (observation.source_width < minimum or observation.source_height < minimum
            or not observation.embedding or not observation.crop):
        log.info("Identity enrolment for %s (%s): crop too small (%dx%d, minimum %d)",
                 name, kind, observation.source_width, observation.source_height, minimum)
        return {"saved": False, "question": f"I need a closer, clearer view of {name}."}

    self_relationship = {"self", "me", "myself", "user", "the user"}
    if kind == "person" and (relationship or "").strip().lower() in self_relationship:
        # The user is the existing fixed "self" Person, not a second Person node.
        ensure_self(db)
        existing = db.read("MATCH (n:Entity:Person {id:$id}) RETURN n", {"id": SELF_ID})[0]["n"]
        aliases = sorted(set(existing.get("aliases") or [])
                         | ({existing["name"]} if existing.get("name")
                            and existing["name"] != name else set()))
        entity = db.write(
            "MATCH (n:Entity:Person {id:$id}) "
            "SET n.name=$name, n.aliases=$aliases, n.updated_at=$now RETURN n",
            {"id": SELF_ID, "name": name, "aliases": aliases, "now": utcnow()},
        )[0]["n"]
    elif kind == "person":
        entity = upsert_person(db, name, relationship=relationship)["person"]
    else:
        ensure_self(db)
        entity = ensure_entity(db, "Pet", name, {"species": species or observation.species})
        link_known(db, entity["id"], "Entity", "OWNED_BY", "self", "Entity")

    store: IdentityStore = ctx.context.identity_store or default_identity_store()
    sample_id = new_id("idsample")
    uri = store.save(observation.crop, entity["id"], sample_id)
    try:
        db.write(
            "MATCH (e:Entity {id:$entity_id}) "
            "CREATE (s:IdentitySample {id:$id, entity_id:$entity_id, kind:$kind, "
            "species:$species, uri:$uri, embedding:$embedding, model:$model, "
            "model_version:$model_version, confidence:$confidence, protected:true, "
            "label:'reference photo', created_at:$now}) "
            "CREATE (e)-[:HAS_REFERENCE]->(s) "
            "RETURN s.id AS id",
            {"entity_id": entity["id"], "id": sample_id, "kind": kind,
             "species": species or observation.species, "uri": uri,
             "embedding": list(observation.embedding), "model": observation.model,
             "model_version": observation.model_version, "confidence": observation.confidence,
             "now": utcnow()},
        )
    except Exception:
        store.delete(uri)  # a failed graph write must not leave an orphan crop
        raise

    samples = db.read(
        "MATCH (:Entity {id:$id})-[:HAS_REFERENCE]->(s:IdentitySample) "
        "RETURN count(s) AS n", {"id": entity["id"]},
    )[0]["n"]
    log.info("Saved local identity reference for %s (%s); %d sample(s)", name, kind, samples)
    return {"saved": True, "name": entity["name"], "kind": kind,
            "relationship": relationship, "samples": samples}


@luma_tool
def forget_identity(ctx: RunContextWrapper[LumaContext], name: str,
                    kind: Literal["person", "pet"] = "person") -> dict:
    """Forget the saved reference photos for a person or pet.

    Use when the user asks to forget someone's face or delete a pet's reference
    photos. The name and relationship stay in memory; only the local biometric
    samples and their crop files are removed.

    Args:
        name: The name the identity was saved under.
        kind: 'person' or 'pet'.
    """
    if kind not in ("person", "pet"):
        raise ToolError("kind must be 'person' or 'pet'.")
    db = ctx.context.db
    if db is None:
        raise ToolError("The graph database is not available.")
    label = "Person" if kind == "person" else "Pet"
    entity = find_by_name(db, label, (name or "").strip())
    if entity is None:
        return {"forgotten": False, "name": name, "kind": kind,
                "hint": f"I don't have a saved {kind} called {name}."}

    rows = db.read(
        "MATCH (:Entity {id:$id})-[:HAS_REFERENCE]->(s:IdentitySample) "
        "RETURN s.id AS id, s.uri AS uri", {"id": entity["id"]},
    )
    store: IdentityStore = ctx.context.identity_store or default_identity_store()
    for row in rows:
        store.delete(row.get("uri"))
    if rows:
        with db.transaction():
            for row in rows:
                db.write("MATCH (s:IdentitySample {id:$id}) DETACH DELETE s", {"id": row["id"]})
    return {"forgotten": True, "name": entity["name"], "kind": kind,
            "samples_removed": len(rows)}


@luma_tool
def look(ctx: RunContextWrapper[LumaContext], question: str | None = None) -> dict:
    """Compatibility alias for observe(). Answer-only; prefer observe() in new calls.

    Args:
        question: What the user wants to know. Omit for a description.
    """
    return _observe(ctx, question)


@luma_tool
def find_object(ctx: RunContextWrapper[LumaContext], thing: str) -> dict:
    """Compatibility alias for observing a named thing. Answer-only.

    Args:
        thing: What to look for, e.g. 'my glasses' or 'the mug'.
    """
    frame, detections = _detections(ctx)
    if frame is None:
        return {"error": "There is no camera frame available right now."}
    needle = thing.strip().lower().replace("my ", "").replace("the ", "")
    matches = [d for d in detections
               if needle in d.label.lower() or d.label.lower() in needle]
    if matches:
        match = max(matches, key=lambda d: d.confidence)
        where = ("to your left" if match.box.cx < 0.4 else
                 "to your right" if match.box.cx > 0.6 else "ahead")
        frame.question = f"Where is {thing}?"
        analysis = SceneAnalysis(
            description=f"{match.label} {where}.",
            objects=[SceneObject(label=match.label, where=where, relation=match.relation,
                                 confidence=match.confidence)],
            evidence_ids=[match.id],
        )
        result = _finish(ctx, frame, detections, analysis)
        return {"found": True, "label": match.label, "where": where,
                "relation": match.relation, "confidence": round(match.confidence, 2),
                "certainty": _certainty(match.confidence), **result}

    question = f"Where is {thing}? If you see it, say exactly where it is."
    result = _observe(ctx, question, focus=thing)
    return {"found": None, **result,
            "hint": "I could not match that to a detected box, so check before relying on it."}


@luma_tool
def describe_view(ctx: RunContextWrapper[LumaContext], style: str | None = None) -> dict:
    """Compatibility alias for observe(). Answer-only.

    Args:
        style: Optional focus, e.g. 'landscape', 'painting', 'face', 'room'.
    """
    question = (f"Describe what you can see, focusing on {style}."
                if style else _DEFAULT_QUESTION)
    return _observe(ctx, question, focus=style)
