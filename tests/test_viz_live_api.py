"""The one viewer is served by both the graph-only app and the full app."""
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from backend.app.agent.tools.graph_tools import ensure_entity
from backend.app.agent.tools.memory_tools import upsert_person
from backend.app.main import app as full_app
from viz import server


def client(db, monkeypatch):
    monkeypatch.setattr(server, "settings", SimpleNamespace(db_path=db.path))
    return TestClient(server.app)


def test_static_explorer_is_served_from_the_graph_only_server(db, monkeypatch):
    with client(db, monkeypatch) as api:
        response = api.get("/viz/")
        assert response.status_code == 200, response.text
        assert "Luma memory graph" in response.text
        assert "vis-network.min.js" in response.text
        assert "relate_bg.wasm" not in response.text  # loaded by the module, not inlined


def test_graph_json_is_live_and_read_only(db, monkeypatch):
    upsert_person(db, "Sara")["person"]
    ensure_entity(db, "Object", "glasses")
    with client(db, monkeypatch) as api:
        response = api.get("/viz/graph.json")
        assert response.status_code == 200, response.text
        graph = response.json()
        names = {n["name"] for n in graph["nodes"]}
        assert {"Sara", "glasses"} <= names
        assert all("embedding" not in n["props"] for n in graph["nodes"])


def test_full_app_serves_the_same_single_viz(db, monkeypatch):
    """Running the full app must also show the viewer, without a second copy."""
    monkeypatch.setattr(server, "settings", SimpleNamespace(db_path=db.path))
    with TestClient(full_app) as api:
        page = api.get("/viz/")
        assert page.status_code == 200, page.text
        assert "Luma memory graph" in page.text
        assert api.get("/viz/graph.json").status_code == 200
        paths = {getattr(route, "path", None) for route in full_app.routes}
        assert "/viz/graph.json" in paths


def test_no_full_app_and_no_query_api(db, monkeypatch):
    source = Path(server.__file__).read_text(encoding="utf-8")
    assert "import backend.app.main" not in source
    assert "from backend.app.main" not in source
    with client(db, monkeypatch) as api:
        assert api.get("/").status_code == 404
        # The static mount answers 405; either way there is no Cypher write/API path.
        assert api.post("/viz/query", json={"cypher": "MATCH (n) RETURN n"}).status_code in {404, 405}
