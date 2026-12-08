"""Luma HTTP service.

Run from the repo root:
    uvicorn backend.app.main:app --reload --host 0.0.0.0
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.agent.deps import close_agents
from backend.app.agent.routes import router as agent_router
from backend.app.vision.dev_page import home_router
from backend.app.vision.dev_page import router as dev_router
from backend.app.vision.routes import router as vision_router
from viz.server import mount_viz


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    await close_agents()


app = FastAPI(title="Luma", lifespan=lifespan)
app.include_router(home_router)  # /: the live voice + camera page
app.include_router(vision_router)
app.include_router(agent_router)
app.include_router(dev_router)  # /vision/dev: kept as an alias for the same page
mount_viz(app)  # the same single viewer, on the same port
