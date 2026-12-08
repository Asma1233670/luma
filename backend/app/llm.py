"""Shared model configuration for Luma's NVIDIA endpoint.

`AsyncOpenAI` is used only as the HTTP client required by the Agents SDK. It
is pointed at NVIDIA's `BASE_URL` and authenticates with `NVIDIA_API_KEY`.
Client *instances* are created per use: the SDK keeps loop-bound async
primitives, so one client cannot safely move between the agent's event loop and
the separate loops used by tool workers.
"""
from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI

from backend.app.config import settings


def model_client() -> AsyncOpenAI:
    """A client for this operation, configured exactly like the agent's."""
    return AsyncOpenAI(
        api_key=settings.api_key or "not-set",
        base_url=settings.base_url,
        timeout=80.0,
        max_retries=1,
    )


def model_extra_body(enable_thinking: bool | None = None) -> dict[str, Any]:
    """Provider switches shared by every call to the omni model.

    The hosted Nemotron omni model puts `chat_template_kwargs` at the top level
    of the request body. Thinking is disabled by default: it is several times
    faster and chooses tools more reliably for short spoken turns.
    """
    thinking = settings.enable_thinking if enable_thinking is None else enable_thinking
    return {"chat_template_kwargs": {"enable_thinking": thinking}}
