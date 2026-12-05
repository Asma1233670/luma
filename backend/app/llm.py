"""Shared OpenAI-compatible model configuration for Luma.

Conversation turns and image analysis use the same endpoint, key and model.
Client *instances* are created per use: the SDK keeps loop-bound async
primitives, so one client cannot safely move between the agent's event loop and
the separate loops used by tool workers.
"""
from __future__ import annotations

from openai import AsyncOpenAI

from backend.app.config import settings


def model_client() -> AsyncOpenAI:
    """A client for this operation, configured exactly like the agent's."""
    return AsyncOpenAI(
        api_key=settings.api_key or "not-set",
        base_url=settings.base_url,
        timeout=30.0,
        max_retries=1,
    )
