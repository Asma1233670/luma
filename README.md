# Luma

A personal assistant for visually impaired users. Audio-first, with live
visual understanding.

## Current state

- **Memory / agent**: terminal chat, graph memory in Relate, tools for people,
  sightings, appointments, reminders and fuzzy read-only lookup. One agent and
  one complete instruction set handle every turn. Luma speaks like a warm
  companion — expressive, natural and conversational — while staying precise
  and honest about what it sees and remembers.
- **Visual perception**: a one-frame HTTP API, YOLO11-small object detection
  with normalized boxes, simple spatial relations, raw frame storage and graph
  evidence. An Expo mobile client captures and uploads frames. The camera is
  optional: voice and memory work without it, and a visual question without a
  frame is answered honestly with “I can't see right now.”
- **Visual analysis**: the shared model probes whether it accepts images, then
  answers about the frame in plain spoken sentences. The agent chooses between
  answer-only `observe` (older `look`/`find_object`/`describe_view` names still
  work) and `remember_observation` via `POST /agent/turn`; if the model is
  unavailable, answers fall back to the detector's words.
- **Live frame stream + conversational turns**: the client keeps the camera
  live and pushes frames to `/agent/frame` (~2 fps). A spoken turn goes to
  `/agent/voice` with a session id, and Luma uses the newest frame only if it
  decides to observe. Observing never writes: a plain "what is this?" leaves no
  frame, image or memory behind. `/agent/turn` still accepts typed text and an
  explicitly uploaded image for the browser dev page and scripts.
- **Spoken turns are the mobile input**: the **Talk** button records one short
  clip and posts it to `/agent/voice`. The omni model hears the audio directly —
  there is no separate speech-to-text model. It first calls `note_utterance` to
  capture the exact words, then answers normally. The phone's m4a/WebM is
  converted to 16 kHz mono WAV in memory with FFmpeg. The clip stays in RAM and
  is never written to disk or the graph; only the transcript joins the session
  history. The previous voice answer is not replayed on the next turn, so a live
  question always calls `observe` again instead of copying a stale answer.
  Replies are plain spoken text: a sanitizer strips any markdown the model emits
  before text-to-speech, so asterisks and bullets are never read aloud.
  Silence never reaches the model (it would invent the previous question), and
  a microphone echo of Luma's own answer is ignored rather than answered.
  Expo Go is enough: no native dev build and no extra key.
- **Luma's voice**: by default, answers use the device's best system voice so
  speech starts immediately. A **Warm voice** toggle in the browser and on the
  phone switches to the local Piper model (`data/tts/en_US-lessac-high.onnx`),
  served from `/agent/tts`; it sounds richer but adds a short delay because the
  whole answer is synthesized first. It runs on the CPU, needs no API key and
  works offline. Set `LUMA_TTS_VOICE=en_US-lessac-medium` for a faster warm
  voice, or `LUMA_TTS_ENABLED=0` to disable the server voice entirely; the
  clients fall back to the system voice when it is unavailable. Run
  `scripts/download_tts_voice.sh` once to fetch the model into `data/tts`.
- **Web search**: with a free Tavily key (`TAVILY_API_KEY`, no card), Luma can
  call `web_search` for current facts such as news, weather, prices and scores.
  The tool is only added when a key is present; without one Luma still says web
  search is unavailable. Results are cached for 10 minutes, queries never include
  personal context, and the answer names its source without reading a URL aloud.
  `LUMA_WEB_SEARCH_COUNTRY` overrides the automatic country boost, which is
  derived from the detected timezone; leave it unset to use the timezone.
- **Vision memory**: when the agent decides a fact is worth keeping,
  `remember_observation` writes a `Sighting` with place, time and `EVIDENCE`
  back to the image. Uncertain guesses become one short spoken question instead
  of being stored. A repeat in the same place within 24 hours updates
  `last_seen` instead of making another event. A retention job expires raw
  frames and perception nodes without deleting durable facts.
- **Graph explorer**: one live view at `/viz/`. It reads the running backend's
  `LUMA_DB_PATH`, mirrors that snapshot into Relate WebAssembly in the browser,
  and renders it with the original force-directed vis-network look. The Cypher
  panel queries the browser's read-only WASM mirror; there is no second viewer
  or seeded demo copy.
- **On-demand OCR**: local RapidOCR extracts grounded text when a turn needs to read words or save a text-based fact. Answer-only reads leave no graph writes.
- **Saved identities (people and pets)**: the agent enrols a person or pet only when the user explicitly introduces one with a name, e.g. “this is my sister Sarah” or “this is my cat Miso”. Matching is local — OpenCV YuNet/SFace for faces and CLIP reference-image similarity for cats and dogs — with no cloud face API. A saved name is spoken plainly at 0.85 or above, hedged between 0.75 and 0.85, and below 0.75 the agent asks one short question. Strangers are never named.
- **Not yet**: wake word and calendar tools.

## Run the graph viewer

One command starts **only** the graph viewer — no camera, detector, agent, LLM or
mobile API:

```bash
./view_graph.sh
```

It reads the real `data/luma.relate` through a tiny graph-only server and opens
`http://127.0.0.1:8000/viz/`. It prints nothing on success; stop it with
`Ctrl+C`. No `:8765`, no demo graph, no second port.

The viewer fetches `GET /viz/graph.json` — a read-only snapshot of
`LUMA_DB_PATH` — and loads it into Relate WebAssembly in the tab. vis-network
renders that WASM graph, and the Cypher panel queries the same in-browser
database. Click nodes to inspect properties and relationships, search, hide
short-lived layers, run Cypher presets, and press **Refresh** after a new memory
is written. Nothing can modify the graph. If the viewer is stopped, the page says
so instead of showing a demo graph.

The single viewer lives in [`viz/www/`](viz/www/), its graph-only server in
[`viz/server.py`](viz/server.py), and the details in [`viz/README.md`](viz/README.md).
Relate WASM is Apache-2.0 licensed.

## Run the full backend

For the camera, agent and mobile API:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # then add NVIDIA_API_KEY
uvicorn backend.app.main:app --reload --host 0.0.0.0
```

Check it: `curl http://localhost:8000/vision/health`

Open `http://localhost:8000/` to use the whole experience on a computer
(`/vision/dev` still works as an alias). The camera stays live and pushes frames in the background; the same
**Talk** flow as the phone records one question, posts it to `/agent/voice`, and
speaks the answer. It then listens again automatically, and only boxes the
vision model confirmed are drawn; unconfirmed detector guesses stay hidden and
boxes fade after a few seconds on the moving scene. A small **Type instead
(debug)** section keeps `/agent/turn` available for scripts.

The same page is the desktop reviewers' path: camera and microphone work on
`localhost` because browsers require a secure context.

The full app serves the same single viewer at `/viz/` on the same port 8000.
`view_graph.sh` is still there when you only want the graph.

Push a frame into a session stream:

```bash
curl -F 'session_id=demo' -F 'image=@photo.jpg' \
  http://localhost:8000/agent/frame
```

The first call downloads `yolo11s.onnx` (~38 MB) into `backend/data/models/`.
It uses a 480x640 input (handled by the letterbox helper). After that, detection
is fully offline on CPU.

### Cloud vision

Frames are analyzed with the same `BASE_URL`, `NVIDIA_API_KEY` and `MODEL` as
spoken turns — there is no separate vision model. Check whether your model accepts
images with:

```bash
.venv/bin/python -c "import asyncio; from backend.app.vision.understanding import ModelUnderstanding; print(asyncio.run(ModelUnderstanding()._capable()))"
```

The probe sends a 64x64 PNG; a 1x1 image is rejected by some providers even
though real frames work fine. If it prints `False`, switch `MODEL` to one that
accepts images. Until then, Luma still answers from YOLO boxes — it never claims
to have seen what it could not detect.

### Memory and retention

The agent decides whether a turn is answer-only or worth keeping. A plain
“what is this?” or “what do you see?” writes nothing; `remember_observation`
writes only when the user asks to keep something or the answer locates one of
their things. Repeated sightings in the same place within 24 hours update
`last_seen` instead of creating another event. For facts worth keeping,
confidence 0.85 or above is stored silently. Between 0.75 and 0.85 it is stored
with a light hedge like “I think”. Below 0.75 Luma asks one short question and
stores nothing. Reminders and uncategorised notes are not invented from a single
frame.

Raw JPEGs expire after 48 hours; `Image`/`Detection` nodes after 7 days. When an
image expires, its `EVIDENCE` edges go with it but the `Sighting` and the
person/place/thing it points to remain. Text blocks last 7 days, or 30 when a
`Document` owns them. Identity reference crops are different: they stay until the
user explicitly asks Luma to forget that person or pet. Prune expired data with:

```bash
.venv/bin/python -m backend.app.cli prune
```

### Saved identities

There is no “recognition mode” switch. The agent decides when to enrol, and it
does so only after the user introduces a clearly visible person or pet with a
stable name:

- “This is my sister Sarah.” → one local face reference for Sarah, plus the
  relationship.
- “I'm Asma.” or “My name is Asma.” → one local face reference for the user,
  saving the name on the existing self record instead of creating a second person.
- “This is my cat Miso.” → one local reference image for Miso.
- “This is my sister.” → Luma asks once what to call her and saves nothing yet.
- A stranger, a generic “man/woman/cat/dog”, several visible candidates, or a
  face too small to be useful is never saved.

The first identity call downloads small local models into `backend/data/models/`:
YuNet (~232 KB), SFace (~37 MB) and a quantized CLIP vision model (~85 MB). After
that, detection, matching and reference-crop storage all run on the machine. No
face image, pet crop or embedding is sent to the shared vision model or any cloud
face service; embeddings live in the local graph and crops under
`data/identities/`. Model locations can be overridden with the `LUMA_FACE_*` and
`LUMA_PET_*` variables in `.env.example`.

Only enrolled identities can match. When the user asks “who is this?” or “is this
Miso?”, the agent calls `observe(recognize_identity=True)`. Saved names are
spoken plainly at 0.85 confidence or above, hedged with “I think” between 0.75
and 0.85, and below 0.75 Luma asks one short question. With no match it says it
does not recognise them instead of guessing. Passive `/agent/frame` stream frames
never trigger identity work.

To remove the local references, the user can say “forget Sarah's face” or “delete
Miso's photos”. The name and relationship stay in memory; only the biometric
samples and their crop files are deleted.

Send a turn using the newest frame from that session:

```bash
curl -F 'session_id=demo' -F 'message=what is this?' \
  http://localhost:8000/agent/turn
```

You can still attach an `image` directly instead of using a session; observing
answers only, and the frame is stored only if the agent decides to keep a fact
from it. The response contains `answer`,
`detections`, `evidence_ids` (the boxes the agent actually used) and `actions`
(which tools it chose). Frames older than `LUMA_STREAM_TTL_SECONDS` (default 8)
are treated as "I can't see right now".

Send a spoken turn instead of typed text:

```bash
curl -F 'session_id=demo' -F 'audio=@question.m4a' \
  http://localhost:8000/agent/voice
```

Any `.m4a`, `.mp3`, `.wav` or `.webm` clip up to 6 MB is accepted. The model
hears the clip directly, so there is no transcription step or transcription
model. It calls `note_utterance` to capture the exact words and the response
adds `transcript` to the usual turn fields. Transcription is English-only for
now. The clip is held in memory, never written to `data/`, and only the
transcript enters the session history. Audio is converted to WAV with the
FFmpeg binary bundled by `imageio-ffmpeg`; nothing needs to be installed
system-wide.

## Run it on a computer

Open `http://localhost:8000/`. It uses the laptop camera and
microphone through the same `/agent/frame` + `/agent/voice` path as the phone,
speaks answers, and listens again automatically. This is the quickest way to try
the whole experience and the path reviewers can use locally.

## Run the mobile app

See [`mobile/README.md`](mobile/README.md) for Expo Go setup, the LAN URL, and
the one-time Windows/WSL port-forward commands needed to reach the backend from
a phone.

## Disclosure

Product capabilities: spoken questions and spoken answers about a live camera
view, read-only graph memory lookup, explicit fact capture with evidence,
agent-decided local recognition of people and pets the user introduced, and a
browser graph explorer.

Third-party tools and assets: Relate and Relate WASM (Apache-2.0), vis-network
(MIT), YOLO11-small via ONNX Runtime, OpenCV Zoo YuNet/SFace and a quantized CLIP
vision model, Expo/React Native, FastAPI, Vite and the OpenAI Agents SDK (agent
runtime only; the model provider is NVIDIA). The
bundled `yolo11s.onnx` is downloaded at runtime from Ultralytics' published
release by the detector helper, not committed here. Identity models are also
downloaded at runtime into `backend/data/models/`, not committed.

AI use: a single configurable chat/completions-compatible omni model handles
spoken turns and image understanding through the same `BASE_URL`,
`NVIDIA_API_KEY` and `MODEL`. The model hears each spoken
clip directly; there is no separate speech-to-text step. The clip is held in RAM
and discarded, and only its transcript is kept. The model chooses tools, phrases
short answers and supplies confidence; Luma enforces the confidence thresholds
and all graph writes in Python. Face and pet matching is deterministic and
local: the shared model receives only saved-name candidates for a frame, never
biometric vectors or reference crops. No API keys are committed — judges supply
their own.

Privacy: face embeddings, pet reference embeddings and reference crops stay on
the device. Raw camera frames expire; saved identity references remain until the
user explicitly forgets them. The backend has no public tunnel or authentication
in this build, so expose it only on a trusted network.

## Tests

```bash
.venv/bin/python -m pytest -q
```

Tests use fake frames, fake detector outputs, fake identity readers and fake frame
understanding — no camera, model download or API key is needed in CI.

## Layout

```
backend/app/agent/     agent instructions and graph tools
backend/app/db/        Relate client, schema, type registry
backend/app/vision/    contracts, detector, perception, OCR, identity, memory, retention, API
viz/                   the only viewer: graph-only server, reader and static WASM page
view_graph.sh          one-command launcher for /viz/
mobile/                Expo/TypeScript camera client
tests/                 pytest suite
```
