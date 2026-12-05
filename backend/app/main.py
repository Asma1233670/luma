"""Luma HTTP service.

Run from the repo root:
    uvicorn backend.app.main:app --reload --host 0.0.0.0
"""
from fastapi import FastAPI

from backend.app.agent.routes import router as agent_router
from backend.app.vision.dev_page import router as dev_router
from backend.app.vision.routes import router as vision_router
from viz.server import mount_viz

app = FastAPI(title="Luma")
app.include_router(vision_router)
app.include_router(agent_router)
app.include_router(dev_router)  # /vision/dev: laptop-webcam test harness
mount_viz(app)  # the same single viewer, on the same port
