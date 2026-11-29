"""Agent-facing tools for the current camera frame.

``observe`` answers about what is in front of the user and never writes. The
agent can then call ``remember_observation`` when the question or the facts make
it worth keeping; only that tool persists a frame and builds graph evidence.
Older look/find_object/describe_view names remain as answer-only aliases.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from agents import RunContextWrapper

from backend.app.agent.context import CurrentFrame, LumaContext
from backend.app.agent.tools.base import luma_tool
from backend.app.vision.deps import get_text_reader as default_text_reader
from backend.app.vision.deps import get_understanding as default_understanding
from backend.app.vision.memory_service import ObservedFrame
from backend.app.vision.models import (DetectedObject, Frame, MemoryCandidate, SceneAnalysis,
                                       SceneObject, SpatialRelation, TextObservation)
from backend.app.vision.perception import describe
from backend.app.vision.understanding import FrameUnderstanding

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


def _frame_model(frame: CurrentFrame, question: str) -> Frame:
    return Frame(
        id=frame.id,
        uri=f"memory://frames/{frame.id}",  # replaced by the real URI only when remembered
        question=question,
        width=frame.width,
        height=frame.height,
        source=frame.source,  # type: ignore[arg-type]
        captured_at=frame.captured_at,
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


def _finish(ctx: RunContextWrapper[LumaContext], frame: CurrentFrame,
            detections: list[DetectedObject], analysis: SceneAnalysis,
            *, remember: bool = False, candidates: list[MemoryCandidate] | None = None,
            text_observations: list[TextObservation] | None = None) -> dict:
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
    return {
        "description": analysis.description,
        "visible_text": analysis.visible_text,
        "objects": [o.model_dump() for o in analysis.objects],
        "uncertainty": analysis.uncertainty,
        "evidence_ids": analysis.evidence_ids,
        "remembered": remembered,
    }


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
                   text_observations: list[TextObservation] | None = None) -> SceneAnalysis:
    understanding: FrameUnderstanding = ctx.context.understanding or default_understanding()
    request = _frame_model(frame, prompt)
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
             read_text: bool = False) -> dict:
    frame, detections = _detections(ctx)
    if frame is None:
        return {"error": "There is no camera frame available right now."}

    prompt = _question(question, focus)
    frame.question = prompt
    text_observations = _read_text(ctx, frame, read_text=read_text)
    analysis = _understanding(ctx, frame, detections, prompt, text_observations)
    return _finish(ctx, frame, detections, analysis, remember=remember,
                   candidates=candidates, text_observations=text_observations)


@luma_tool
def observe(ctx: RunContextWrapper[LumaContext], question: str | None = None,
            focus: str | None = None, read_text: bool = False) -> dict:
    """Look at the current frame and answer the user's question. This NEVER saves anything.

    Use this for 'what is this?', 'describe this', 'read this', 'what do you see?'
    and every other question that only needs an answer. Set read_text=True when the
    user is asking about visible words, labels, signs, screens, documents or medicine.
    When the user also wants to keep a fact, call remember_observation after this.

    Args:
        question: The user's exact question, e.g. 'what is on the table?'.
        focus: The named thing to look for, e.g. 'the mug', when there is one.
        read_text: Whether to run local OCR and ground the answer in readable text.
    """
    return _observe(ctx, question, focus, read_text=read_text)


@luma_tool
def remember_observation(
    ctx: RunContextWrapper[LumaContext],
    thing: str,
    place: str | None = None,
    context: str | None = None,
    kind: Literal["sighting", "person", "place", "document"] = "sighting",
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
        kind: One of sighting, person, place, document.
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
