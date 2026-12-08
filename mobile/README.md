# Luma mobile client

Expo app with a live camera, a large **Talk** button, and spoken answers. Every
question is audio: there is no text box. The camera preview keeps running; frames
are pushed to the backend in the background so a question can use what is
currently in front of the user without taking a new picture at send time.

## Setup

```bash
cd mobile
npm install
npx expo start
```

Voice works in **Expo Go** on SDK 53: `expo-audio` is bundled, so no native dev
build is needed. The first tap asks for microphone permission.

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

### Windows + WSL: reach the phone over Wi-Fi

When the backend and Expo run inside WSL, Windows needs a port forward from the
Wi-Fi IP into WSL, plus a firewall allow rule. In an **Administrator PowerShell**
on Windows (one time, and again after a WSL restart because the WSL IP changes):

```powershell
$wslIp = (wsl -e hostname -I).Trim().Split(' ')[0]
$lanIp = (Get-NetIPAddress -AddressFamily IPv4 |
          Where-Object { $_.InterfaceAlias -like 'Wi-Fi*' }).IPAddress
foreach ($port in 8000, 8081) {
    netsh interface portproxy delete v4tov4 listenaddress=$lanIp listenport=$port 2>$null
    netsh interface portproxy add v4tov4 listenaddress=$lanIp listenport=$port connectaddress=$wslIp connectport=$port
}
New-NetFirewallRule -DisplayName 'Luma backend 8000' -Direction Inbound -Protocol TCP -LocalPort 8000 -Action Allow -Profile Any -ErrorAction SilentlyContinue
New-NetFirewallRule -DisplayName 'Luma Metro 8081' -Direction Inbound -Protocol TCP -LocalPort 8081 -Action Allow -Profile Any -ErrorAction SilentlyContinue
netsh interface portproxy show v4tov4
```

Then start Expo in WSL with the Windows LAN IP as the advertised host, e.g.
`192.168.100.133` (use the `$lanIp` printed above):

```bash
REACT_NATIVE_PACKAGER_HOSTNAME=192.168.100.133 npx expo start --lan
```

Install **Expo Go 2.33.22** (the SDK 53 build) on the phone, scan the QR code,
and set the app's URL field to `http://192.168.100.133:8000`. The phone must be
on the same Wi-Fi. The laptop can use the browser page below at the same time.

**Computer only:** open `http://localhost:8000/` for the same live
camera + **Talk** loop with no phone or port forwarding (`/vision/dev` also
works).

## What works now

- Camera permission flow and a live preview that never freezes. The camera is
  optional: voice and memory work without it, and **Enable camera** appears in
  the preview area.
- Every ~500 ms one JPEG is posted to `POST /agent/frame` under a random session id
  (only when the camera is on)
- **Talk** records one short clip, posts it to `POST /agent/voice`, and the
  omni model hears it directly (no separate transcription step). It first notes
  the exact words, then answers the request. The clip stops by itself after
  ~1.2 s of silence, or after 15 s; tapping again finishes it early. Once the
  answer is spoken, Luma listens again automatically until you tap to stop. Two
  failed recordings in a row stop the loop instead of retrying forever.
- Silence is ignored: a clip with no speech never reaches the model, so Luma
  cannot invent the previous question. It simply listens again; two silent
  clips in a row stop the loop. A microphone echo of Luma's own answer is
  ignored the same way.
- Voice turns share one conversation with typed turns through the same
  `session_id`. Only the user's words are kept for a spoken turn: its answer and
  tool output are not replayed, so the next live question observes again instead
  of copying a stale answer.
- Luma uses the newest streamed frame, or no frame at all for a memory-only
  question.
- Frames stay in backend memory and expire after `LUMA_STREAM_TTL_SECONDS`
  (default 3 s). They are written to disk/the graph only if the agent observes them.
- Boxes appear over the live preview and fade after a few seconds. The camera uses
  `resizeMode="contain"` so normalized boxes line up with the whole frame instead
  of a cropped preview.
- The answer is shown and spoken with `expo-speech`; if Luma is unsure about a
  memory, that short question is spoken too

## Voice privacy and limits

- A recording goes phone → Luma backend → the omni model. The backend converts
  m4a/WebM to WAV in memory with the bundled FFmpeg binary, then discards the
  audio: it is never written to `data/` or the graph. Only the transcript is
  kept, as conversation history.
- Camera frames still go only to Luma (and to the shared vision model only when
  the agent observes them).
- Transcription is **English** for now. Silence detection is approximate: in a
  noisy room the 15 s cap or a tap ends the clip.
- No new API key is needed. Voice uses the same `NVIDIA_API_KEY`, `BASE_URL`
  and `MODEL` as the rest of Luma.

## Not yet implemented

- Wake word / always-listening in the background
- Encoded video / native frame processors (this stream is ~2 JPEG frames per second)
- Cloud multimodal description is available only if your vision endpoint accepts images (see root README)
- A dedicated recognition UI: identity enrolment and recall are agent-decided, so the
  mobile client only needs the normal message turn
