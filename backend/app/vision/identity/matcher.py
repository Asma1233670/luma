"""Calibrated matching of local embeddings against enrolled identity samples.

Face SFace cosine similarities and CLIP pet similarities live on different
scales. Both are mapped to the same three spoken certainty bands the agent
already follows: certain (>=0.85), fairly sure (0.75-0.85), not sure (<0.75).
Above the same-subject floor only; below it, Luma says nothing rather than
turning a stranger into a guess.
"""
from __future__ import annotations

import math

from backend.app.vision.identity.models import (EnrolledSample, IdentityMatch,
                                               IdentityObservation)

# (same-subject floor, confidently-same similarity). Tuned conservatively.
_CONFIDENCE_RANGE = {
    "person": (0.36, 0.72),   # OpenCV SFace's documented cosine threshold is 0.363
    "pet": (0.62, 0.86),      # CLIP reference-image similarity is weaker than a face model
}


def certainty_for(confidence: float) -> str:
    if confidence >= 0.85:
        return "certain"
    if confidence >= 0.75:
        return "fairly sure"
    return "not sure"


def _unit(vector: tuple[float, ...]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return [v / norm for v in vector] if norm else []


def _cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    a, b = _unit(left), _unit(right)
    return sum(x * y for x, y in zip(a, b))


def confidence_for(kind: str, similarity: float) -> float:
    """Map raw similarity to the agent's 0..0.99 identity confidence."""
    floor, ceiling = _CONFIDENCE_RANGE.get(kind, (0.36, 0.72))
    if similarity < floor or ceiling <= floor:
        return 0.0
    ratio = min(1.0, (similarity - floor) / (ceiling - floor))
    return round(min(0.99, 0.5 + 0.5 * ratio), 4)


def match_identities(observations: list[IdentityObservation],
                     samples: list[EnrolledSample], *, limit: int = 3) -> list[IdentityMatch]:
    """Best match per enrolled identity, strongest first. Pure; writes nothing."""
    best: dict[str, IdentityMatch] = {}
    for observation in observations:
        for sample in samples:
            if observation.kind != sample.kind:
                continue
            if (observation.kind == "pet" and observation.species and sample.species
                    and observation.species != sample.species):
                continue
            confidence = confidence_for(observation.kind, _cosine(observation.embedding,
                                                                   sample.embedding))
            if confidence <= 0:
                continue
            current = best.get(sample.entity_id)
            if current is None or confidence > current.confidence:
                best[sample.entity_id] = IdentityMatch(
                    identity_id=sample.entity_id,
                    name=sample.name,
                    kind=sample.kind,
                    confidence=confidence,
                    sample_id=sample.sample_id,
                    box=observation.box,
                    species=sample.species or observation.species,
                )
    return sorted(best.values(), key=lambda match: -match.confidence)[:max(1, limit)]
