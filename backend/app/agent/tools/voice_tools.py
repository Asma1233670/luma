"""Tools that only exist on spoken turns.

The omni model hears the phone's audio directly. This tool captures the exact
words so the client can show "You said: ..." and so the next turn can replay
text instead of the (large) audio clip.
"""
from __future__ import annotations

from agents import RunContextWrapper

from backend.app.agent.context import LumaContext
from backend.app.agent.tools.base import luma_tool

_MISSED = ("I didn't catch that. Please try again.")


def _normalise(text: str) -> str:
    return " ".join((text or "").casefold().split())


@luma_tool
def note_utterance(ctx: RunContextWrapper[LumaContext], transcript: str) -> dict:
    """Record the exact words the user spoke. Call this first on every audio turn.

    Args:
        transcript: Exactly what the user said, in English, verbatim. Never translate.
    """
    text = (transcript or "").strip()
    if not text:
        # Silence or an unintelligible clip. Tell the model to stop here rather
        # than answer the previous question from the conversation history.
        ctx.context.spoken_transcript = ""
        return {
            "ok": False,
            "instruction": "The audio was empty or unintelligible. Do not call another "
                           "tool and do not answer an earlier question. Reply only with: "
                           + _MISSED,
        }

    # The microphone can pick up Luma's own previous answer, especially on
    # laptop speakers. That is an echo, not a new request: refuse it before the
    # model treats its own words as something the user just said.
    previous = _normalise(ctx.context.last_answer or "")
    heard = _normalise(text)
    if previous and len(heard) >= 12 and (heard in previous or previous in heard):
        ctx.context.echo_detected = True
        ctx.context.spoken_transcript = ""
        return {
            "ok": False,
            "instruction": "That audio is Luma's own previous answer picked up by the "
                           "microphone, not a new question. Do not call another tool. "
                           "Reply only with: " + _MISSED,
        }

    ctx.context.spoken_transcript = text
    return {"ok": True}
