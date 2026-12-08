"""Terminal chat with Luma. Run: python -m backend.app.cli"""
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from agents import Runner

from backend.app.agent.context import LumaContext
from backend.app.agent.luma import build_agent
from backend.app.agent.tools.memory_tools import ensure_self
from backend.app.config import settings
from backend.app.db.bootstrap import bootstrap
from backend.app.db.client import LumaDB
from backend.app.vision.retention import prune

load_dotenv()

async def chat(agent, ctx: LumaContext, read=input, write=print) -> None:
    history: list = []
    while True:
        try:
            text = (await asyncio.to_thread(read, "you> ")).strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in {"exit", "quit"}:
            break
        if not text:
            continue
        result = await Runner.run(agent, history + [{"role": "user", "content": text}], context=ctx)
        write(f"luma> {result.final_output}")
        history = result.to_input_list()


def prune_command() -> None:
    """Expired frames and perception nodes go; durable sightings stay."""
    db = LumaDB(settings.db_path)
    try:
        bootstrap(db, settings.embed_dims)
        result = prune(db, Path(settings.frames_dir))
        print(f"Pruned: {result.raw_files} raw files, {result.images} images, "
              f"{result.detections} detections, {result.evidence_edges} evidence links, "
              f"{result.text_blocks} text blocks.")
    finally:
        db.close()


def main() -> None:
    if sys.argv[1:] == ["prune"]:
        prune_command()
        return
    if not (os.getenv("NVIDIA_API_KEY")):
        sys.exit("Set NVIDIA_API_KEY first (e.g. export NVIDIA_API_KEY=...) or put it in .env.")
    db = LumaDB(settings.db_path)
    try:
        bootstrap(db, settings.embed_dims)
        ensure_self(db)
        asyncio.run(chat(build_agent(), LumaContext(db=db)))
    finally:
        db.close()


if __name__ == "__main__":
    main()