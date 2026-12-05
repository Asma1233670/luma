"""There is exactly one viewer: top-level viz/www, served by the graph-only app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WWW = ROOT / "viz" / "www"


def test_one_command_launcher_starts_only_the_graph_viewer():
    launcher = ROOT / "view_graph.sh"
    assert launcher.is_file()
    assert launcher.stat().st_mode & 0o111, "view_graph.sh must be executable"
    text = launcher.read_text(encoding="utf-8")
    assert "viz.server:app" in text
    assert "http://127.0.0.1:8000/viz/" in text
    assert "graph.json" in text
    assert "backend.app.main" not in text
    assert "8765" not in text
    assert "seed" not in text.lower()
    assert "./view_graph.sh" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_there_is_only_one_viewer_home():
    for name in ("www/index.html", "www/app.js", "www/style.css", "www/relate.js",
                 "www/relate_bg.wasm", "www/trap.js", "www/vis-network.min.js",
                 "www/snippets/relate-wasm-99c3792ca9f5496c/js/opfs.js"):
        assert (ROOT / "viz" / name).is_file(), f"missing single-viewer file: {name}"
    for old in ("backend/app/viz", "web/relate-view", "docs/relate-view", "run_luma.sh"):
        assert not (ROOT / old).exists(), f"old viewer surface still present: {old}"
    main = (ROOT / "backend/app/main.py").read_text(encoding="utf-8")
    assert "from viz.server import mount_viz" in main
    assert "mount_viz(app)" in main


def test_viewer_is_plain_live_webassembly_only():
    app = (WWW / "app.js").read_text(encoding="utf-8")
    html = (WWW / "index.html").read_text(encoding="utf-8")
    assert 'import { isWasmTrap } from "./trap.js"' in app
    assert 'import("./relate.js")' in app
    assert '"./relate_bg.wasm"' in app
    assert 'apiUrl("graph.json")' in app
    assert "Live Relate · WebAssembly" in app
    assert "seedLive(" in app
    assert "vis.Network" in app
    assert '<link rel="stylesheet" href="./style.css">' in html
    assert '<script type="module" src="./app.js"></script>' in html
    for gone in ("detectLive", "demo seed", "Simulate prune", "seedCypher", 'apiUrl("query")'):
        assert gone not in app, f"old viewer path still present: {gone}"
