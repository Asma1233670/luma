"""Dependency seam for the agent used by the HTTP API."""
from __future__ import annotations

from functools import lru_cache

from agents import Agent

from backend.app.agent.context import LumaContext
from backend.app.agent.luma import build_agent


@lru_cache(maxsize=1)
def get_agent() -> Agent[LumaContext]:
    return build_agent()
