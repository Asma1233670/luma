"""In-memory stream of the latest camera frames, keyed by client session.

Frames live only here until an agent turn observes one. They are never written to
disk or the graph by the upload endpoint, and they expire quickly so a stale
view cannot be mistaken for what is in front of the user now.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from functools import lru_cache

from backend.app.config import settings


@dataclass
class StreamFrame:
    data: bytes
    suffix: str
    captured_at: datetime


class FrameStreamStore:
    def __init__(self, ttl_seconds: float | None = None) -> None:
        self.ttl = timedelta(seconds=(ttl_seconds if ttl_seconds is not None
                                      else settings.stream_frame_ttl))
        self._frames: dict[str, StreamFrame] = {}
        self._lock = asyncio.Lock()

    async def put(self, session_id: str, data: bytes, suffix: str) -> None:
        async with self._lock:
            self._frames[session_id] = StreamFrame(
                data=data, suffix=suffix, captured_at=datetime.now(timezone.utc))

    async def get(self, session_id: str) -> StreamFrame | None:
        async with self._lock:
            frame = self._frames.get(session_id)
            if frame is None:
                return None
            if datetime.now(timezone.utc) - frame.captured_at > self.ttl:
                self._frames.pop(session_id, None)
                return None
            return frame

    async def clear(self, session_id: str) -> None:
        async with self._lock:
            self._frames.pop(session_id, None)


@lru_cache(maxsize=1)
def get_frame_stream() -> FrameStreamStore:
    return FrameStreamStore()
