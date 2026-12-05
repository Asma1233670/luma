# Luma mobile client

Expo app with a live camera, one **Send** button, and a spoken answer. The camera
preview keeps running; frames are pushed to the backend in the background so a
message can use what is currently in front of the user without taking a new
picture at send time. Speech input can later call the same `send()` path.

## Setup

```bash
cd mobile
npm install
npx expo start
```

Start the backend from the repo root:

```bash
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

The phone must reach that address. On the same Wi-Fi, set the URL field in the app
to your machine's LAN IP, e.g. `http://192.168.1.10:8000`. You can also set it before
launching:

```bash
EXPO_PUBLIC_LUMA_URL=http://192.168.1.10:8000 npx expo start
```

For testing away from home, use a tunnel (cloudflared/ngrok) and paste its HTTPS URL
into the app. The backend currently has no authentication, so do not expose it
publicly without adding it first.

## What works now

- Camera permission flow and a live preview that never freezes
- Every ~500 ms one JPEG is posted to `POST /agent/frame` under a random session id
- **Send** posts only the words plus that session id to `POST /agent/turn`; Luma
  uses the newest streamed frame, or no frame at all for a memory-only question
- Frames stay in backend memory and expire after `LUMA_STREAM_TTL_SECONDS`
  (default 3 s). They are written to disk/the graph only if the agent observes them.
- Boxes appear over the live preview and fade after a few seconds. The camera uses
  `resizeMode="contain"` so normalized boxes line up with the whole frame instead
  of a cropped preview.
- The answer is shown and spoken with `expo-speech`; if Luma is unsure about a
  memory, that short question is spoken too

## Not yet implemented

- Audio input / wake word (it will call the same turn endpoint)
- Encoded video / native frame processors (this stream is ~2 JPEG frames per second)
- Cloud multimodal description is available only if your vision endpoint accepts images (see root README)
- A dedicated recognition UI: identity enrolment and recall are agent-decided, so the
  mobile client only needs the normal message turn
- Native audio capture / wake word
