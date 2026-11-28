# Luma

A personal assistant for blind and low-vision users. Audio-first, with live
visual understanding.

## Current state

- **Memory / agent**: terminal chat, graph memory in Relate, tools for people,
  sightings, appointments, reminders and fuzzy read-only lookup.
- **Visual perception**: a one-frame HTTP API, YOLO11-small object detection
  with normalized boxes, simple spatial relations, raw frame storage and graph
  evidence. An Expo mobile client captures and uploads frames.
- **Visual analysis**: the shared model probes whether it accepts images, then
  answers about the frame in plain spoken sentences. The agent has one `observe`
  tool (older `look`/`find_object`/`describe_view` names still work) via
  `POST /agent/turn`; if the model is unavailable, answers fall back to the
  detector's words.
- **Live frame stream + one conversational turn**: the client keeps the camera
  live and pushes frames to `/agent/frame` (~2 fps). A message goes to
  `/agent/turn` with a session id, and Luma uses the newest frame only if it
  decides to observe. Memory-only turns leave no frame or image node behind;
  `/agent/chat` remains as a compatibility alias and still accepts an uploaded
  image.
- **Vision memory**: confident facts noticed in a frame become
  `Sighting` nodes with places, times and `EVIDENCE` links back to the image.
  Uncertain guesses become one short spoken question instead of being stored.
  A retention job expires raw frames and perception nodes without deleting
  durable facts.
- **Not yet**: OCR, face recognition, audio input, weather/calendar/web tools.

## Run the backend

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in OPENAI_API_KEY
uvicorn backend.app.main:app --reload --host 0.0.0.0
```

Check it: `curl http://localhost:8000/vision/health`

Open `http://localhost:8000/vision/dev` to test with your laptop webcam. The
camera stays live and pushes frames in the background; type a message and press
**Send** to let the agent decide whether to see or remember. Only boxes the
vision model confirmed are drawn; unconfirmed detector guesses stay hidden and
boxes fade after a few seconds on the moving scene.

Push a frame into a session stream:

```bash
curl -F 'session_id=demo' -F 'image=@photo.jpg' \
  http://localhost:8000/agent/frame
```

The first call downloads `yolo11s.onnx` (~38 MB) into `backend/data/models/`.
It uses a 480x640 input (handled by the letterbox helper). After that, detection
is fully offline on CPU.

### Cloud vision

Frames are analyzed with the same `BASE_URL`, `OPENAI_API_KEY` and `MODEL` as
text turns — there is no separate vision model. Check whether your model accepts
images with:

```bash
.venv/bin/python -c "import asyncio; from backend.app.vision.understanding import ModelUnderstanding; print(asyncio.run(ModelUnderstanding()._capable()))"
```

The probe sends a 64x64 PNG; a 1x1 image is rejected by some providers even
though real frames work fine. If it prints `False`, switch `MODEL` to one that
accepts images. Until then, Luma still answers from YOLO boxes — it never claims
to have seen what it could not detect.

### Memory and retention

Facts worth keeping are stored silently at confidence 0.85 or above. Between
0.75 and 0.85 they are stored with a light hedge like “I think”. Below 0.75
Luma asks one short question and stores nothing. Reminders and uncategorised
notes are not invented from a single frame.

Raw JPEGs expire after 48 hours; `Image`/`Detection` nodes after 7 days. When an
image expires, its `EVIDENCE` edges go with it but the `Sighting` and the
person/place/thing it points to remain. Text blocks last 7 days, or 30 when a
`Document` owns them. Prune expired data with:

```bash
.venv/bin/python -m backend.app.cli prune
```

Send a turn using the newest frame from that session:

```bash
curl -F 'session_id=demo' -F 'message=what is this?' \
  http://localhost:8000/agent/turn
```

You can still attach an `image` directly instead of using a session; the frame
is stored only if the agent observes it. The response contains `answer`,
`detections`, `evidence_ids` (the boxes the agent actually used) and `actions`
(which tools it chose). Frames older than `LUMA_STREAM_TTL_SECONDS` (default 3)
are treated as "I can't see right now".

## Run the mobile app

See [`mobile/README.md`](mobile/README.md).

## Tests

```bash
.venv/bin/python -m pytest -q
```

Tests use fake frames, fake detector outputs and fake frame understanding — no camera,
model download or API key is needed in CI.

## Layout

```
backend/app/agent/     agent instructions and graph tools
backend/app/db/        Relate client, schema, type registry
backend/app/vision/    contracts, detector, perception, consolidation, retention, API
mobile/                Expo/TypeScript camera client
tests/                 pytest suite
```
