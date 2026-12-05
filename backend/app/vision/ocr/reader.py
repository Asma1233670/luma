"""Text reading boundary. The perception/agent code depends on this protocol."""
from __future__ import annotations

from typing import Protocol

from backend.app.vision.models import TextObservation


class TextReader(Protocol):
    def read(self, image: bytes) -> list[TextObservation]:
        """Return OCR observations in reading order, with normalized boxes."""
