"""Make a model reply safe for text-to-speech.

The prompt asks for plain spoken sentences, but models sometimes emit markdown
anyway. A text-to-speech engine then reads asterisks, hashes and dashes aloud.
This is a deterministic backstop, not a second model call.
"""
from __future__ import annotations

import re

_EMOJI = re.compile(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")
_CODE_FENCE = re.compile(r"```.*?```", re.S)
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s*", re.MULTILINE)
_QUOTE = re.compile(r"^\s{0,3}>\s?", re.MULTILINE)
_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
_EMPHASIS = re.compile(r"(\*\*|__|~~)(.*?)\1", re.S)
_BULLET = re.compile(r"^\s*(?:[-*•–—]+|\d+[.)])\s+", re.MULTILINE)


def to_spoken_text(text: str) -> str:
    """Strip markdown, list markers and emoji, and join the lines into speech."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n")
    text = _CODE_FENCE.sub(" ", text)
    text = _HEADING.sub("", text)
    text = _QUOTE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _URL.sub(" ", text)
    text = _EMPHASIS.sub(r"\2", text)
    text = text.replace("*", "").replace("`", "").replace("|", " ")
    text = _BULLET.sub("", text)
    text = _EMOJI.sub("", text)
    text = re.sub(r"\s*\n+\s*", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()
