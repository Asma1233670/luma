#!/usr/bin/env bash
# One command: start ONLY the graph viewer, wait for the real graph, open /viz/.
set -euo pipefail

cd "$(dirname "$0")"

URL="http://127.0.0.1:8000/viz/"
GRAPH_JSON="${URL%/*}/graph.json"

if [[ -x .venv/bin/python ]]; then
  PY=".venv/bin/python"
elif [[ -x .venv/Scripts/python.exe ]]; then
  PY=".venv/Scripts/python.exe"
else
  echo "Missing .venv. Run: python -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

LOG="${LUMA_LOG:-${TMPDIR:-/tmp}/luma-viz.log}"

luma_ready() {
  "$PY" - "$GRAPH_JSON" <<'PY' >/dev/null 2>&1
import json
import sys
import urllib.request

try:
    with urllib.request.urlopen(sys.argv[1], timeout=1) as response:
        graph = json.load(response)
except Exception:
    sys.exit(1)
sys.exit(0 if isinstance(graph, dict)
         and isinstance(graph.get("nodes"), list)
         and isinstance(graph.get("edges"), list) else 1)
PY
}

port_busy() {
  "$PY" - <<'PY' >/dev/null 2>&1
import socket
import sys

with socket.socket() as sock:
    sock.settimeout(0.3)
    sys.exit(0 if sock.connect_ex(("127.0.0.1", 8000)) == 0 else 1)
PY
}

open_browser() {
  [[ "${LUMA_BROWSER:-}" == "none" ]] && return 0
  if command -v cmd.exe >/dev/null 2>&1; then
    if cmd.exe /c start "" "$URL" >/dev/null 2>&1; then return 0; fi
  fi
  if command -v wslview >/dev/null 2>&1; then
    if wslview "$URL" >/dev/null 2>&1; then return 0; fi
  fi
  if command -v xdg-open >/dev/null 2>&1; then
    if xdg-open "$URL" >/dev/null 2>&1; then return 0; fi
  fi
  "$PY" -m webbrowser -t "$URL" >/dev/null 2>&1 || true
}

if luma_ready; then
  open_browser
  exit 0
fi

if port_busy; then
  echo "Port 8000 is already in use by something that is not Luma." >&2
  exit 1
fi

: > "$LOG"
"$PY" -m uvicorn viz.server:app --host 127.0.0.1 --port 8000 >"$LOG" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true' EXIT INT TERM

ready=0
for _ in $(seq 1 150); do
  if luma_ready; then
    ready=1
    break
  fi
  if ! kill -0 "$pid" 2>/dev/null; then
    echo "Graph viewer could not start. See $LOG" >&2
    cat "$LOG" >&2
    exit 1
  fi
  sleep 0.2
done

if [[ "$ready" -ne 1 ]]; then
  echo "Graph viewer did not become ready. See $LOG" >&2
  tail -40 "$LOG" >&2
  exit 1
fi

open_browser
wait "$pid"
