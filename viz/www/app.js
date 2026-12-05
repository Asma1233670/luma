import { isWasmTrap } from "./trap.js";

const MAX_ROWS = 25;
const POLL_MS = 3000;
const BASE_LABELS = new Set(["Entity", "Event"]);
const MEDIA_LABELS = new Set(["Session", "Image", "AudioClip", "TextBlock"]);
const PERCEPTION_LABELS = new Set(["Detection", "Utterance"]);
const KIND_COLORS = {
  Person: "#4f8cff", Object: "#f5a524", Place: "#2fb67c", Document: "#a1887f",
  Medication: "#e84393", Sighting: "#a66cff", Memory: "#7f8fa6",
  Appointment: "#ff6b6b", Reminder: "#ff9f43", Image: "#26c6da",
  AudioClip: "#26a69a", TextBlock: "#9ccc65", Session: "#90a4ae",
  Detection: "#e6c619", Utterance: "#ffb74d", EntityType: "#b0bec5",
};
const LAYER_TITLES = {
  entity: "Things", event: "Events", other: "Other",
  perception: "Perception (short-lived)", media: "Media (short-lived)", registry: "Type registry",
};
const LAYER_ORDER = ["entity", "event", "other", "perception", "media", "registry"];
const HIDDEN_BY_DEFAULT = new Set(["perception", "media", "registry"]);

// These presets work on the live user graph, not on a seeded demo copy.
const PRESETS = [
  {
    title: "Last seen",
    cypher: `MATCH (s:Sighting)-[:OF]->(e:Entity)
OPTIONAL MATCH (s)-[:IN]->(p:Place)
RETURN coalesce(s.last_seen, s.at) AS at, e.name AS thing, p.name AS place, s.context AS context
ORDER BY at DESC`,
  },
  {
    title: "Evidence",
    cypher: `MATCH (s:Sighting)-[:EVIDENCE]->(i:Image)-[:CONTAINS]->(d:Detection)
RETURN s.id AS sighting, d.label AS label, d.confidence AS confidence,
       coalesce(i.uri, i.path, i.id) AS image
ORDER BY sighting DESC`,
  },
  {
    title: "Connections",
    cypher: `MATCH (e:Entity)-[r]-(m)
RETURN type(r) AS rel, labels(m) AS labels, coalesce(m.name, m.title, m.label, m.id) AS name
ORDER BY rel, name`,
  },
  {
    title: "Durable facts",
    cypher: `MATCH (s:Sighting)-[:OF]->(e:Entity)
OPTIONAL MATCH (s)-[:IN]->(p:Place)
RETURN s.id AS sighting, e.name AS thing, p.name AS place, coalesce(s.last_seen, s.at) AS at
ORDER BY at DESC`,
  },
  {
    title: "Raw frames",
    cypher: `MATCH (i:Image)-[:CONTAINS]->(d:Detection)
RETURN i.id AS image, d.label AS label, d.confidence AS confidence,
       coalesce(i.uri, i.path) AS file`,
  },
];

const $ = (id) => document.getElementById(id);
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const apiUrl = (name) => new URL(name, window.location.href);

let dbPromise = null;
let tail = Promise.resolve();
let crashed = null;
let model = { nodes: [], edges: [], stats: {} };
let byId = new Map(), degree = new Map(), kindInfo = new Map();
const hiddenKinds = new Set();
let started = false, selectedId = null, matchIndex = -1, lastSig = "", showEdgeLabels = false;
let queryToken = 0;

// ---- Relate WebAssembly: one engine, one query at a time --------------------
function getDb() {
  if (!dbPromise) {
    dbPromise = import("./relate.js").then(async (mod) => {
      await mod.default({ module_or_path: "./relate_bg.wasm" });
      return new mod.RelateDb();
    });
  }
  return dbPromise;
}

function enqueue(task) {
  const run = tail.then(task);
  tail = run.catch(() => {}); // one failed call must not block the queue
  return run;
}

function envelope(raw) {
  const result = JSON.parse(raw);
  if (result.error) throw new Error(result.error);
  return result;
}

function rememberTrap(err) {
  if (isWasmTrap(err)) {
    crashed = new Error(`Relate WASM trapped and cannot be reused: ${err.message}. Reload the page.`);
    return crashed;
  }
  return null;
}

function query(cypher, params = null) {
  return enqueue(async () => {
    if (crashed) throw crashed;
    const db = await getDb();
    try {
      return envelope(db.execute(cypher, params ? JSON.stringify(params) : null));
    } catch (err) {
      throw rememberTrap(err) || err;
    }
  });
}

function safeName(value, fallback = "Node") {
  const text = String(value ?? "").replace(/[^A-Za-z0-9_]/g, "_").replace(/^_+|_+$/g, "");
  return text ? (/^[0-9]/.test(text) ? `n_${text}` : text) : fallback;
}

function literal(value) {
  if (value === null || value === undefined) return "null";
  if (typeof value === "number") return Number.isFinite(value) ? String(value) : "null";
  if (typeof value === "boolean") return String(value);
  if (Array.isArray(value)) return `[${value.map(literal).join(", ")}]`;
  if (typeof value === "object") return JSON.stringify(JSON.stringify(value));
  return JSON.stringify(String(value));
}

function labelClause(labels) {
  const names = [...new Set((labels || []).map((l) => safeName(l)))];
  return names.length ? names.map((n) => `:${n}`).join("") : ":Node";
}

function propsClause(props, graphId) {
  const pairs = [];
  if (graphId !== undefined && graphId !== null) pairs.push(`luma_id: ${literal(graphId)}`);
  for (const [key, value] of Object.entries(props || {})) {
    if (key === "embedding") continue;
    const name = safeName(key, "");
    if (!name) continue;
    pairs.push(`${name}: ${literal(value)}`);
  }
  return `{${pairs.join(", ")}}`;
}

function seedScript(snapshot) {
  const lines = [];
  for (const node of snapshot.nodes) {
    lines.push(`CREATE (n${labelClause(node.labels)} ${propsClause(node.props, node.id)})`);
  }
  for (const edge of snapshot.edges) {
    const rel = safeName(edge.type, "RELATED").toUpperCase();
    lines.push(
      `MATCH (a {luma_id: ${literal(edge.from)}}), (b {luma_id: ${literal(edge.to)}}) `
      + `CREATE (a)-[:${rel} ${propsClause(edge.props)}]->(b)`,
    );
  }
  return lines.join(";\n");
}

// The live graph is mirrored into the browser's Relate WASM database on every
// change, so the same engine renders the graph and answers Cypher questions.
async function seedLive(snapshot) {
  await enqueue(async () => {
    if (crashed) throw crashed;
    const db = await getDb();
    try {
      db.reset();
      const script = seedScript(snapshot);
      if (script) for (const raw of db.executeScript(script)) envelope(raw);
    } catch (err) {
      throw rememberTrap(err) || err;
    }
  });
}

async function fetchSnapshot() {
  const response = await fetch(apiUrl("graph.json"), { cache: "no-store" });
  if (!response.ok) throw new Error(`Luma backend returned HTTP ${response.status}`);
  const snapshot = await response.json();
  if (!Array.isArray(snapshot.nodes) || !Array.isArray(snapshot.edges)) {
    throw new Error("Start the Luma backend: no live graph at /viz/graph.json.");
  }
  return snapshot;
}

// ---- Graph shape ------------------------------------------------------------
function classify(labels) {
  const names = new Set(labels);
  if (names.has("EntityType")) return "registry";
  if ([...names].some((l) => MEDIA_LABELS.has(l))) return "media";
  if ([...names].some((l) => PERCEPTION_LABELS.has(l))) return "perception";
  if (names.has("Event")) return "event";
  if (names.has("Entity")) return "entity";
  return "other";
}

function kindOf(labels) {
  return labels.find((l) => !BASE_LABELS.has(l)) || labels[0] || "Unlabeled";
}

function displayName(kind, props) {
  for (const key of ["name", "title", "label", "text", "key", "id"]) {
    if (props?.[key]) return String(props[key]);
  }
  return kind;
}

function normalise(graph) {
  const nodes = (graph.nodes || []).map((n) => {
    const labels = n.labels || [];
    const props = n.props || {};
    const kind = n.kind || kindOf(labels);
    return {
      id: n.id,
      labels,
      kind,
      layer: n.layer || classify(labels),
      name: n.name || displayName(kind, props),
      props,
    };
  });
  const keep = new Set(nodes.map((n) => n.id));
  const edges = (graph.edges || []).filter((e) => keep.has(e.from) && keep.has(e.to));
  return { nodes, edges, stats: graph.stats || {} };
}

async function loadGraph() {
  const snapshot = await fetchSnapshot();
  await seedLive(snapshot);
  const nodeRows = (await query(
    "MATCH (n) RETURN id(n) AS nid, labels(n) AS labels, properties(n) AS props",
  )).rows;
  const edgeRows = (await query(
    "MATCH (a)-[r]->(b) RETURN id(r) AS eid, id(a) AS s, id(b) AS t, type(r) AS type, properties(r) AS props",
  )).rows;
  return {
    graph: normalise({
      nodes: nodeRows.map((r) => ({ id: r.nid, labels: r.labels, props: r.props })),
      edges: edgeRows.map((r) => ({ id: r.eid, from: r.s, to: r.t, type: r.type, props: r.props })),
      stats: snapshot.stats,
    }),
    signature: JSON.stringify([snapshot.nodes, snapshot.edges]),
  };
}

// ---- vis-network rendering (the original Luma look) -------------------------
function hslToHex(h, s, l) {
  s /= 100; l /= 100;
  const k = (n) => (n + h / 30) % 12, a = s * Math.min(l, 1 - l);
  const f = (n) => Math.round(255 * (l - a * Math.max(-1, Math.min(k(n) - 3, Math.min(9 - k(n), 1)))));
  return "#" + [f(0), f(8), f(4)].map((x) => x.toString(16).padStart(2, "0")).join("");
}

function colorFor(kind) {
  if (KIND_COLORS[kind]) return KIND_COLORS[kind];
  let h = 0;
  for (const c of kind) h = (h * 31 + c.charCodeAt(0)) % 360;
  return hslToHex(h, 60, 55);
}

const shapeFor = (layer) => layer === "entity" ? "dot" : layer === "event" ? "diamond" : "square";
const isSelf = (n) => n.props && n.props.id === "self";

const nodes = new vis.DataSet(), edges = new vis.DataSet();
const network = new vis.Network($("net"), { nodes, edges }, {
  physics: {
    solver: "forceAtlas2Based",
    forceAtlas2Based: { gravitationalConstant: -60, springLength: 110, springConstant: 0.06 },
    stabilization: { iterations: 150 },
  },
  interaction: { hover: true, tooltipDelay: 200, multiselect: false },
  nodes: { borderWidth: 1.5, font: { size: 13 } },
  edges: { arrows: "to", width: 1, smooth: { type: "continuous" }, font: { size: 10, align: "middle" } },
});

function applyTheme() {
  network.setOptions({
    nodes: { font: { color: css("--fg") } },
    edges: {
      color: { color: css("--edge"), highlight: css("--accent"), hover: css("--accent") },
      font: { color: css("--muted"), strokeWidth: 3, strokeColor: css("--bg") },
    },
  });
}

function toVisNode(n) {
  const c = colorFor(n.kind), deg = degree.get(n.id) || 0;
  return {
    id: n.id, label: n.name, shape: shapeFor(n.layer),
    size: (isSelf(n) ? 26 : 11) + 4.5 * Math.sqrt(deg),
    borderWidth: isSelf(n) ? 4 : 1.5,
    hidden: hiddenKinds.has(n.kind),
    color: {
      background: c, border: c,
      highlight: { background: c, border: css("--fg") },
      hover: { background: c, border: css("--accent") },
    },
    title: n.kind + (n.name !== n.kind ? ": " + n.name : ""),
  };
}

function toVisEdge(e) {
  return { id: e.id, from: e.from, to: e.to, label: showEdgeLabels ? e.type : undefined, title: e.type };
}

function renderStats() {
  const s = model.stats || {};
  const shown = model.nodes.filter((n) => !hiddenKinds.has(n.kind)).length;
  let text = `${shown} of ${model.nodes.length} nodes shown · ${model.edges.length} links`;
  if (s.truncated) text += ` · showing the ${s.nodes} most relevant of ${s.total_nodes} nodes`;
  text += " · live WebAssembly mirror";
  if (s.generated_at) text += " · " + new Date(s.generated_at).toLocaleTimeString();
  $("stats").textContent = text;
  $("stats").title = `Mirrored from LUMA_DB_PATH at ${s.generated_at || "just now"}`;
}

function renderLegend() {
  const box = $("legend");
  box.replaceChildren();
  for (const layer of LAYER_ORDER) {
    const kinds = [...kindInfo].filter(([, i]) => i.layer === layer && i.count > 0)
      .sort((a, b) => a[0].localeCompare(b[0]));
    if (!kinds.length) continue;
    const h = document.createElement("h2");
    h.textContent = LAYER_TITLES[layer] || layer;
    box.append(h);
    for (const [kind, info] of kinds) {
      const row = document.createElement("label");
      row.className = "kind";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.checked = !hiddenKinds.has(kind);
      cb.addEventListener("change", () => toggleKind(kind, cb.checked));
      const chip = document.createElement("span");
      chip.className = "chip " + shapeFor(layer).replace("dot", "");
      chip.style.background = colorFor(kind);
      const name = document.createElement("span");
      name.textContent = kind;
      const count = document.createElement("span");
      count.className = "count";
      count.textContent = info.count;
      row.append(cb, chip, name, count);
      box.append(row);
    }
  }
}

function toggleKind(kind, visible) {
  visible ? hiddenKinds.delete(kind) : hiddenKinds.add(kind);
  nodes.update(model.nodes.filter((n) => n.kind === kind).map((n) => ({ id: n.id, hidden: !visible })));
  renderStats();
}

function applyGraph(g) {
  model = g;
  byId = new Map(g.nodes.map((n) => [n.id, n]));
  degree = new Map();
  for (const e of g.edges) for (const id of [e.from, e.to]) degree.set(id, (degree.get(id) || 0) + 1);

  const everythingWouldHide = !g.nodes.some((n) => !HIDDEN_BY_DEFAULT.has(n.layer));
  for (const n of g.nodes) {
    if (!kindInfo.has(n.kind)) {
      kindInfo.set(n.kind, { layer: n.layer, count: 0 });
      if (!started && HIDDEN_BY_DEFAULT.has(n.layer) && !everythingWouldHide) hiddenKinds.add(n.kind);
    }
  }
  for (const info of kindInfo.values()) info.count = 0;
  for (const n of g.nodes) kindInfo.get(n.kind).count++;
  started = true;

  const nodeIds = new Set(g.nodes.map((n) => n.id));
  nodes.update(g.nodes.map(toVisNode));
  nodes.remove(nodes.getIds().filter((id) => !nodeIds.has(id)));
  const edgeIds = new Set(g.edges.map((e) => e.id));
  edges.update(g.edges.map(toVisEdge));
  edges.remove(edges.getIds().filter((id) => !edgeIds.has(id)));

  for (const n of g.nodes) delete n._hay;
  renderLegend();
  renderStats();
  $("empty").hidden = g.nodes.length > 0;
  if (selectedId !== null) {
    byId.has(selectedId) ? showDetails(selectedId) : closeDetails();
  }
}

// ---- Details and search -----------------------------------------------------
function el(tag, text, cls) {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
}

function propsTable(props) {
  const t = el("table");
  for (const [k, v] of Object.entries(props || {})) {
    if (k === "embedding" || k === "luma_id") continue;
    const tr = el("tr");
    tr.append(el("td", k), el("td", Array.isArray(v) ? v.join(", ") : String(v)));
    t.append(tr);
  }
  return t;
}

function connButton(arrow, other, label) {
  const b = el("button", `${arrow} ${label}${other ? " " + other.name : ""}`, "conn");
  b.type = "button";
  if (other) b.addEventListener("click", () => select(other.id));
  return b;
}

function showDetails(id) {
  const n = byId.get(id);
  if (!n) return;
  selectedId = id;
  const box = $("details");
  box.replaceChildren();
  const close = el("button", "Close", "close");
  close.type = "button";
  close.addEventListener("click", closeDetails);
  box.append(close, el("h3", n.name), el("div", `${n.kind} · ${n.layer}`, "sub"), propsTable(n.props));
  const out = model.edges.filter((e) => e.from === id), inc = model.edges.filter((e) => e.to === id);
  if (out.length || inc.length) box.append(el("h2", "Connections"));
  for (const e of out) box.append(connButton("→", byId.get(e.to), e.type));
  for (const e of inc) box.append(connButton("←", byId.get(e.from), e.type));
  $("main").classList.add("with-details");
  window.dispatchEvent(new Event("resize"));
}

function showEdge(eid) {
  const e = model.edges.find((x) => x.id === eid);
  if (!e) return;
  selectedId = null;
  const box = $("details");
  box.replaceChildren();
  const close = el("button", "Close", "close");
  close.type = "button";
  close.addEventListener("click", closeDetails);
  box.append(close, el("h3", e.type), el("div", "link", "sub"));
  box.append(connButton("from", byId.get(e.from), ""), connButton("to", byId.get(e.to), ""));
  if (Object.keys(e.props || {}).length) box.append(propsTable(e.props));
  $("main").classList.add("with-details");
}

function closeDetails() {
  selectedId = null;
  $("main").classList.remove("with-details");
  network.unselectAll();
  window.dispatchEvent(new Event("resize"));
}

function select(id) {
  network.selectNodes([id]);
  showDetails(id);
  network.focus(id, { scale: 1.1, animation: { duration: 350 } });
}

network.on("click", (p) => {
  if (p.nodes.length) showDetails(p.nodes[0]);
  else if (p.edges.length) showEdge(p.edges[0]);
  else closeDetails();
});

const haystack = (n) => n._hay || (n._hay = [n.name, n.kind,
  ...Object.entries(n.props || {}).filter(([k]) => k !== "embedding").map(([, v]) => String(v))]
  .join(" ").toLowerCase());

function runSearch(next) {
  const q = $("search").value.trim().toLowerCase();
  if (!q) {
    $("matches").textContent = "";
    return;
  }
  let matches = model.nodes.filter((n) => !hiddenKinds.has(n.kind) && haystack(n).includes(q));
  if (!matches.length) {
    $("matches").textContent = "no matches";
    return;
  }
  matchIndex = next ? (matchIndex + 1) % matches.length : 0;
  $("matches").textContent = `${matchIndex + 1} of ${matches.length}`;
  select(matches[matchIndex].id);
}

// ---- Cypher panel (always the browser's Relate WASM) ------------------------
function renderResult(result) {
  const rows = result.rows || [];
  $("result").textContent = JSON.stringify({
    mode: "live WebAssembly mirror",
    columns: result.columns || Object.keys(rows[0] || {}),
    row_count: rows.length,
    total: result.total ?? rows.length,
    truncated: result.truncated ?? rows.length > MAX_ROWS,
    rows: rows.slice(0, MAX_ROWS),
    ...(result.stats ? { stats: result.stats } : {}),
    error: null,
  }, null, 2);
}

async function runQuery() {
  const cypher = $("cypher").value.trim();
  if (!cypher) return;
  const token = ++queryToken;
  $("result").textContent = "Running…";
  try {
    const result = await query(cypher);
    if (token === queryToken) renderResult(result);
  } catch (err) {
    if (token === queryToken) {
      $("result").textContent = JSON.stringify({ error: err.message }, null, 2);
    }
  }
}

function renderPresets() {
  const wrap = $("presets");
  for (const preset of PRESETS) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = preset.title;
    button.addEventListener("click", () => {
      $("cypher").value = preset.cypher;
      runQuery();
    });
    wrap.append(button);
  }
  $("cypher").value = PRESETS[0].cypher;
}

// ---- One mode: live from LUMA_DB_PATH, rendered by WebAssembly ---------------
function banner(message) {
  $("banner").textContent = message || "";
}

function applyMode() {
  const badge = $("engine-state");
  badge.classList.remove("error");
  badge.classList.add("ready");
  badge.textContent = "Live Relate · WebAssembly";
  $("query-note").textContent = "Read-only Cypher inside this tab's WebAssembly mirror of LUMA_DB_PATH.";
}

async function refresh() {
  const { graph, signature } = await loadGraph();
  applyGraph(graph);
  lastSig = signature;
  closeDetails();
  $("matches").textContent = "";
  $("search").value = "";
}

async function poll() {
  try {
    const snapshot = await fetchSnapshot();
    const signature = JSON.stringify([snapshot.nodes, snapshot.edges]);
    if (signature !== lastSig) await refresh();
  } catch {
    banner("Connection to Luma lost, retrying…");
  }
  setTimeout(poll, POLL_MS);
}

$("search").addEventListener("input", () => runSearch(false));
$("search").addEventListener("keydown", (e) => { if (e.key === "Enter") runSearch(true); });
$("fit").addEventListener("click", () => network.fit({ animation: { duration: 400 } }));
$("physics").addEventListener("change", (e) => network.setOptions({ physics: { enabled: e.target.checked } }));
$("edgeLabels").addEventListener("change", (e) => {
  showEdgeLabels = e.target.checked;
  edges.update(model.edges.map(toVisEdge));
});
$("cypher-toggle").addEventListener("click", () => { $("cypher-panel").hidden = !$("cypher-panel").hidden; });
$("cypher-close").addEventListener("click", () => { $("cypher-panel").hidden = true; });
$("run").addEventListener("click", runQuery);
$("refresh").addEventListener("click", async () => {
  try {
    await refresh();
    banner("Live graph refreshed from LUMA_DB_PATH.");
  } catch (err) {
    banner(err.message);
  }
});
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme);

renderPresets();
applyTheme();

(async () => {
  if (typeof vis === "undefined") {
    $("engine-state").textContent = "Graph library failed to load";
    $("engine-state").classList.add("error");
    banner("The graph library failed to load.");
    return;
  }
  applyMode();
  try {
    await refresh();
    setTimeout(poll, POLL_MS);
  } catch (err) {
    $("engine-state").textContent = "Live graph unavailable";
    $("engine-state").classList.remove("ready");
    $("engine-state").classList.add("error");
    banner(`Start the Luma backend, then reload: ${err.message}`);
  }
})();

window.lumaGraph = {
  network, nodes, edges, select, showDetails, showEdge, applyGraph, hiddenKinds, runSearch,
  refresh, fetchSnapshot, getModel: () => model,
};
