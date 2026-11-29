# Luma graph viewer

This is the **only** graph visualization in Luma. It is a small graph-only
service, not `backend.app.main`: no camera, detector, agent, LLM or mobile API.

```bash
./view_graph.sh
```

That starts `viz.server`, reads the real `data/luma.relate`, and opens:

```text
http://127.0.0.1:8000/viz/
```

The page mirrors the read-only `/viz/graph.json` snapshot into Relate
WebAssembly in the tab. vis-network draws that WASM graph, and the Cypher panel
queries the same in-browser database. No seeded demo, no second port, no build
step.

## Files

- `server.py` — FastAPI app with exactly two surfaces: `/viz/` and
  `/viz/graph.json`.
- `graph.py` — read-only Relate snapshot used by the endpoint.
- `www/` — the actual viewer: HTML, CSS, JS, Relate WASM glue/binary, snippet,
  `trap.js`, and vis-network. These are plain static files; there is no Vite/npm
  source-and-build copy.

Stop the viewer with `Ctrl+C`. The full Luma API also uses port 8000 by default,
so run one at a time unless you change a port.

## Third-party components

- `@relate/relate-wasm` — Apache-2.0. `www/relate.js`, `www/relate_bg.wasm`,
  `www/trap.js` and `www/snippets/` are copied from the npm package.
- `vis-network` — MIT. `www/vis-network.min.js`; licence in
  `www/vis-network.LICENSE.txt`.
