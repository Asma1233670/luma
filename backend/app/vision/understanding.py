"""Frame understanding: interpret a camera frame with the shared model.

The API depends on the FrameUnderstanding boundary, not on a concrete model.
Perception supplies deterministic boxes; ModelUnderstanding interprets the
frame with the same model used for text turns. Either can be injected through
FastAPI dependency overrides. If the model cannot accept images, callers fall
back to the deterministic detector description.
"""
from __future__ import annotations

import base64
import io
import json
import logging
import re
from typing import Protocol, runtime_checkable

from openai import AsyncOpenAI
from PIL import Image

from backend.app.config import settings
from backend.app.llm import model_client, model_extra_body
from backend.app.vision.models import DetectedObject, Frame, SceneAnalysis, TextObservation

log = logging.getLogger(__name__)


@runtime_checkable
class FrameUnderstanding(Protocol):
    async def understand(self, frame: Frame, image: bytes,
                         detections: list[DetectedObject] | None = None,
                         text_observations: list[TextObservation] | None = None) -> SceneAnalysis:
        """Interpret one frame and return a validated scene reading."""


class StubUnderstanding:
    """Fallback for when no model is configured.

    It deliberately says it is not connected rather than inventing a scene.
    Tests and development tools can inject their own FrameUnderstanding through
    FastAPI dependency overrides.
    """

    def __init__(self, analysis: SceneAnalysis | None = None) -> None:
        self._analysis = analysis

    async def understand(self, frame: Frame, image: bytes,
                         detections: list[DetectedObject] | None = None,
                         text_observations: list[TextObservation] | None = None) -> SceneAnalysis:
        if self._analysis is not None:
            analysis = self._analysis.model_copy(update={"evidence_ids": [frame.id]})
        else:
            analysis = SceneAnalysis(
                description="I received the picture, but image understanding is not connected yet.",
                uncertainty="Model is not configured in this build.",
                evidence_ids=[frame.id],
            )
        if text_observations:
            analysis.visible_text = [obs.text for obs in text_observations if obs.text]
        return analysis


# A 64x64 PNG. Some proxies reject 1x1 images as invalid vision input, so the
# capability probe uses a normal-sized image rather than a minimal PNG header.
def _probe_png() -> str:
    """A 64x64 PNG: some proxies reject 1x1 images as invalid vision input."""
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (200, 30, 30)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


_PROBE_PNG = _probe_png()


class UnderstandingUnavailable(Exception):
    """No usable image-capable model; the caller should use local perception."""


async def _close_client(client: AsyncOpenAI) -> None:
    """Release a per-operation client before its worker event loop disappears.

    The model client exposes ``close()`` (it wraps the HTTP client's ``aclose()``).
    Looking only for ``aclose`` silently left every per-call client open, and
    its garbage collector then tried to close it on a loop that was already gone.
    """
    closer = getattr(client, "close", None) or getattr(client, "aclose", None)
    if closer is None:
        return
    try:
        await closer()
    except Exception:  # a dead loop during shutdown is not worth failing a turn
        pass


def _mime(image: bytes) -> str:
    if image.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _image_part(image: bytes) -> dict:
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{_mime(image)};base64,{base64.b64encode(image).decode()}",
                      "detail": "low"},
    }


def _prompt(frame: Frame, detections: list[DetectedObject],
             text_observations: list[TextObservation]) -> str:
    hints = ", ".join(f"{d.label} ({d.confidence:.2f}){f' {d.relation}' if d.relation else ''}"
                      for d in detections[:12]) or "none"
    ocr = ", ".join(f"{obs.text!r} ({obs.confidence:.2f})" for obs in text_observations[:20]) or "none"
    identities = "; ".join(
        f"{hint.name} ({hint.kind}"
        f"{', at ' + hint.where if hint.where else ''}, {hint.certainty}"
        f"{', ' + hint.species if hint.species else ''})"
        for hint in (frame.identity_hints or [])[:5]
    ) or "none"
    question = frame.question or "Describe the scene briefly."
    return (
        "You are Luma's eyes, helping a visually impaired person. Look at the image and answer "
        "the question in spoken sentences: plain words, no markdown, no lists.\n"
        f"Question: {question}\n"
        f"A local detector found these objects (use them as hints, never invent objects that are "
        f"not visible): {hints}\n"
        f"Local OCR found this text (grounded evidence; never invent words not present here): {ocr}\n"
        f"Saved identity candidates for this frame (local biometric matches, not certainty): "
        f"{identities}\n"
        "Report only what you can see. Never mention confidence numbers: state clear things "
        "plainly, hedge with 'I think' when only fairly sure, and say you are not sure (or ask one "
        "short question) when unsure. Put that uncertainty in 'uncertainty'. "
        "Use a saved identity name only when it is listed above, and only for the person or pet "
        "at the stated position (left, right or ahead). If the user is asking about someone else, "
        "say you do not recognise them. If the candidate is 'certain', "
        "say the name plainly; if 'fairly sure', hedge naturally; if 'not sure', ask one short "
        "question and do not state the name. If the candidate list says none, never guess or "
        "invent a name for a person, cat or dog, even if it looks familiar. "
        "In 'objects', list every clearly visible object, not just the subject of the sentence; "
        "use the detector's label when it matches what you see. The 'description' itself stays short. "
        "If OCR text is present, include the readable words in visible_text and use them in the answer "
        "when relevant. If the user asked to read text and OCR is empty or unclear, say you cannot "
        "read it clearly and do not guess. "
        "Return ONLY a JSON object with these keys: description (string), objects (array of "
        "{label, where, relation, confidence}), visible_text (array of strings), "
        "memories (array of {kind, text, thing, place, context, confidence}, where thing is the "
        "object/person/place name and place is where it was seen — use null when unknown; "
        "kind one of sighting/person/pet/place/document/reminder/other), uncertainty (string or null), "
        "evidence_ids (array of strings). Leave memories empty for answer-only questions such as "
        "'what is this?', 'what do you see?' or 'read this'. Only include a durable fact when the "
        "user explicitly asks to remember or locate one of their personal things; never include "
        "a guess."
    )


def _extract(content: object) -> dict:
    text = content if isinstance(content, str) else ""
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Model did not return a JSON object")
    return data


_CONFIDENCE_WORDS = {
    "certain": 0.95, "high": 0.9, "fairly sure": 0.8, "medium": 0.75,
    "low": 0.6, "not sure": 0.5, "unsure": 0.5,
}


def _confidence(value: object) -> float:
    """Models often say 'high' where the contract asks for a number."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
    elif isinstance(value, str):
        word = value.strip().lower()
        if word in _CONFIDENCE_WORDS:
            number = _CONFIDENCE_WORDS[word]
        else:
            try:
                number = float(word)
            except ValueError:
                number = 0.5
    else:
        number = 0.5
    return min(1.0, max(0.0, number))


def _normalise(data: dict) -> dict:
    for key in ("objects", "memories"):
        for item in data.get(key) or []:
            if isinstance(item, dict) and "confidence" in item:
                item["confidence"] = _confidence(item["confidence"])
    return data


# Small spelling bridges between how people talk and COCO class names.
_ALIASES = {
    "people": "person", "person": "person", "mug": "cup", "mugs": "cup",
    "cups": "cup", "glasses": "eyeglasses", "cellphone": "phone", "sofa": "couch",
}


def _words(label: str) -> set[str]:
    words = set(re.findall(r"[a-z]+", label.lower()))
    return {_ALIASES.get(word, word) for word in words}


def _same_object(spoken: str, detected: str) -> bool:
    """Only ground a box when the model and detector agree on the object."""
    left, right = _words(spoken), _words(detected)
    return bool(left & right)


def _evidence_ids(analysis: SceneAnalysis, detections: list[DetectedObject]) -> list[str]:
    """Keep only detector boxes the model actually spoke about."""
    if not analysis.objects:
        return [d.id for d in detections]  # perception will fill in detector wording
    grounded: list[str] = []
    for spoken in analysis.objects:
        for detection in detections:
            if detection.id not in grounded and _same_object(spoken.label, detection.label):
                grounded.append(detection.id)
    return grounded


class ModelUnderstanding:
    """FrameUnderstanding backed by the shared NVIDIA model."""

    def __init__(self, client: AsyncOpenAI | None = None, model: str | None = None) -> None:
        self._client = client  # injected fakes are shared; real clients are per call
        self.model = model or settings.model
        self._supported: bool | None = None

    def _get_client(self) -> AsyncOpenAI:
        """A client bound to the loop this operation is running in."""
        return self._client or model_client()

    async def _capable(self) -> bool:
        if self._supported is not None:
            return self._supported
        if not self.model:
            return False
        client = self._get_client()
        try:
            await client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": "Reply with OK."},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,{_PROBE_PNG}", "detail": "low"}},
                ]}],
                extra_body=model_extra_body(),
            )
            self._supported = True
        except Exception as exc:  # proxy/model without image support, bad key, offline, ...
            detail = getattr(exc, "body", None) or getattr(exc, "message", None) or exc
            log.warning("Model %s cannot accept images: %s", self.model, detail)
            return False  # do not cache a transient failure: a later turn can retry
        finally:
            await _close_client(client)
        return self._supported

    async def understand(self, frame: Frame, image: bytes,
                         detections: list[DetectedObject] | None = None,
                         text_observations: list[TextObservation] | None = None) -> SceneAnalysis:
        if not await self._capable():
            raise UnderstandingUnavailable(f"{self.model or 'No model'} cannot accept images")
        detections = detections or []
        text_observations = text_observations or []
        messages = [{"role": "user", "content": [
            {"type": "text", "text": _prompt(frame, detections, text_observations)},
            _image_part(image),
        ]}]
        client = self._get_client()
        try:
            response = await client.chat.completions.create(
                model=self.model, messages=messages, response_format={"type": "json_object"},
                extra_body=model_extra_body(),
            )
        except Exception:  # some proxies reject response_format
            response = await client.chat.completions.create(
                model=self.model, messages=messages, extra_body=model_extra_body(),
            )
        finally:
            await _close_client(client)
        analysis = SceneAnalysis.model_validate(_normalise(_extract(response.choices[0].message.content)))
        # ids belong to real detections in the graph, and only to ones the model saw
        analysis.evidence_ids = _evidence_ids(analysis, detections)
        if text_observations:
            # OCR is the grounded evidence; keep model wording in description, not fabricated text.
            grounded = [obs.text for obs in text_observations if obs.text]
            if not analysis.visible_text:
                analysis.visible_text = grounded
        return analysis
