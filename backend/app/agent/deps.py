"""Dependency seam for the agent used by the HTTP API."""
from __future__ import annotations

from functools import lru_cache

from agents import Agent

from backend.app.agent.context import LumaContext
from backend.app.agent.luma import build_agent


@lru_cache(maxsize=1)
def get_agent() -> Agent[LumaContext]:
    """One agent for both typed debug turns and spoken product turns."""
    return build_agent()


async def close_agents() -> None:
    """Close the cached agent's model client before the event loop disappears.

    An open model client schedules its own ``aclose`` during garbage
    collection; if the loop is already gone that logs a RuntimeError. Closing
    it explicitly at shutdown keeps the log clean.
    """
    if not get_agent.cache_info().currsize:
        return
    client = getattr(getattr(get_agent(), "model", None), "_client", None)
    if client is not None:
        try:
            await client.close()
        except Exception:
            pass
    get_agent.cache_clear()
