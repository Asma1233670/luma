"""Agent-facing tools for the current camera frame.

``observe`` is the one tool the agent needs for anything in front of the user.
The older look/find_object/describe_view names remain as thin compatibility
wrappers. All of them stay quiet: no "opening the camera" narration. The app
supplies one still frame; it is written to memory only when a tool observes it.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor

from agents import RunContextWrapper

from backend.app.agent.context import CurrentFrame, LumaContext
from backend.app.agent.tools.base import luma_tool
from backend.app.vision.deps import get_understanding as default_understanding
from backend.app.vision.memory_service import ObservedFrame
from backend.app.vision.models import (DetectedObject, Frame, SceneAnalysis, SceneObject,
                                       SpatialRelation)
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
        uri=f"memory://frames/{frame.id}",  # replaced by the real URI when persisted
        question=question,
        width=frame.width,
        height=frame.height,
        source=frame.source,  # type: ignore[arg-type]
        captured_at=frame.captured_at,
    )


def _finish(ctx: RunContextWrapper[LumaContext], frame: CurrentFrame,
            detections: list[DetectedObject], analysis: SceneAnalysis) -> dict:
    """Persist only after a real observation, then hand the result back to the agent."""
    request = _frame_model(frame, frame.question or _DEFAULT_QUESTION)
    remembered = 0
    if ctx.context.service is not None:
        observed = ObservedFrame(
            frame=request,
            image=frame.image,
            suffix=frame.suffix,
            detections=detections,
            relations=[r if isinstance(r, SpatialRelation) else SpatialRelation(**r)
                       for r in frame.relations],
            analysis=analysis,
        )
        _, memory = ctx.context.service.remember(observed)
        remembered = len(memory.stored)
        if memory.questions:
            analysis.uncertainty = memory.questions[0]  # ask once, briefly
        elif memory.hedges and not analysis.uncertainty:
            analysis.uncertainty = memory.hedges[0]     # light hedge, never a score

    _remember_evidence(ctx, analysis.evidence_ids)
    return {
        "description": analysis.description,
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


def _observe(ctx: RunContextWrapper[LumaContext], question: str | None = None,
             focus: str | None = None) -> dict:
    frame, detections = _detections(ctx)
    if frame is None:
        return {"error": "There is no camera frame available right now."}

    prompt = _question(question, focus)
    frame.question = prompt
    understanding: FrameUnderstanding = ctx.context.understanding or default_understanding()
    request = _frame_model(frame, prompt)
    try:
        analysis = _run(understanding.understand(request, frame.image, detections))
    except Exception:
        analysis = describe(detections)
        analysis.uncertainty = "I could only use basic object detection just now."
    return _finish(ctx, frame, detections, analysis)


@luma_tool
def observe(ctx: RunContextWrapper[LumaContext], question: str | None = None,
            focus: str | None = None) -> dict:
    """Look at the current frame and answer the user's question about it.

    Use this for 'what is this?', 'describe this', 'read this', 'where is my mug?',
    or anything else about what is in front of the user.

    Args:
        question: The user's exact question, e.g. 'what is on the table?'.
        focus: The named thing to look for, e.g. 'the mug', when there is one.
    """
    return _observe(ctx, question, focus)


@luma_tool
def look(ctx: RunContextWrapper[LumaContext], question: str | None = None) -> dict:
    """Compatibility alias for observe(). Prefer observe() in new calls.

    Args:
        question: What the user wants to know. Omit for a description.
    """
    return _observe(ctx, question)


@luma_tool
def find_object(ctx: RunContextWrapper[LumaContext], thing: str) -> dict:
    """Compatibility alias for observing a named thing. Prefer observe().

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
    """Compatibility alias for observe(). Prefer observe() in new calls.

    Args:
        style: Optional focus, e.g. 'landscape', 'painting', 'face', 'room'.
    """
    question = (f"Describe what you can see, focusing on {style}."
                if style else _DEFAULT_QUESTION)
    return _observe(ctx, question, focus=style)
