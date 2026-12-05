"""Small graph-only surface for the single Luma WebAssembly viewer.

``mount_viz(app)`` adds exactly two things to any FastAPI app:

- ``/viz/`` — the plain static viewer in ``viz/www``;
- ``/viz/graph.json`` — a read-only snapshot of the real ``LUMA_DB_PATH``.

It deliberately does not import the agent, camera, detector or LLM. Both the
graph-only launcher and the full app mount this same module, so there is only
one viewer implementation.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.app.config import settings
from viz.graph import read_graph

WWW = Path(__file__).resolve().parent / "www"


def mount_viz(app: FastAPI) -> None:
    """Attach the one live viewer and its snapshot endpoint to ``app``."""

    @app.get("/viz/graph.json")
    def graph_json(max_nodes: int = 3000) -> dict:
        """Live, read-only snapshot of the real ``data/luma.relate``."""
        return read_graph(settings.db_path, max(1, min(max_nodes, 3000)))

    app.mount("/viz", StaticFiles(directory=WWW, html=True), name="viz")


app = FastAPI(title="Luma graph viewer")
mount_viz(app)
