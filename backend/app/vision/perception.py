"""Plain spoken fallback summary built only from local object detections."""
from __future__ import annotations

from backend.app.vision.models import SceneAnalysis

_IRREGULAR = {"person": "people", "child": "children", "mouse": "mice"}


def _article(label: str) -> str:
    return "an" if label[:1].lower() in "aeiou" else "a"


def _plural(label: str) -> str:
    return _IRREGULAR.get(label, label + ("es" if label.endswith(("s", "x", "ch")) else "s"))


def describe(detections) -> SceneAnalysis:
    """Plain spoken summary built only from deterministic detections."""
    ids = [d.id for d in detections]
    if not detections:
        return SceneAnalysis(
            description="I can't make out any objects clearly in this frame.",
            uncertainty="Nothing passed the object detector's confidence threshold.",
            evidence_ids=ids,
        )
    groups: dict[tuple[str, str | None], int] = {}
    for detection in detections:
        key = (detection.label, detection.relation)
        groups[key] = groups.get(key, 0) + 1

    parts = []
    for (label, relation), count in list(groups.items())[:5]:
        phrase = f"{count} {_plural(label)}" if count > 1 else f"{_article(label)} {label}"
        if relation:
            phrase += f" {relation}"
        parts.append(phrase)
    if len(parts) == 1:
        description = f"I can see {parts[0]}."
    else:
        description = "I can see " + ", ".join(parts[:-1]) + f" and {parts[-1]}."
    if len(groups) > 5:
        description += " There may be more."
    return SceneAnalysis(description=description, evidence_ids=ids)
