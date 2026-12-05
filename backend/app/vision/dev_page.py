"""Browser test harness: a 'virtual phone' using the laptop webcam.

Served at /vision/dev. While the camera is live it pushes frames to /agent/frame.
One Send button posts the message to /agent/turn; Luma uses the newest streamed
frame only if the agent decides to observe it.
"""
from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(prefix="/vision", tags=["vision-dev"])

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Luma camera test</title>
<style>
  body { font-family: system-ui, sans-serif; max-width: 720px; margin: 2rem auto; padding: 0 1rem; }
  #stage { position: relative; width: 100%; max-width: 480px; }
  video, #boxes { width: 100%; display: block; border-radius: 12px; }
  video { background: #111; object-fit: contain; }
  #boxes { position: absolute; inset: 0; pointer-events: none; border-radius: 0; }
  button { font-size: 1.1rem; padding: .6rem 1.2rem; }
  input { font-size: 1rem; padding: .5rem; width: 60%; }
  #answer { font-size: 1.3rem; margin-top: 1rem; min-height: 2rem; }
  #status { color: #666; }
  li { margin: .2rem 0; }
</style>
</head>
<body>
<h1>Luma camera test</h1>
<p>Works on <code>localhost</code> (browsers require a secure context for camera access).</p>
<div id="stage">
  <video id="cam" autoplay playsinline muted></video>
  <canvas id="boxes"></canvas>
</div>
<canvas id="shot" hidden></canvas>
<p><label>Message <input id="q" placeholder="what do you see?"></label></p>
<p>
  <button id="send" disabled>Send</button>
  <span id="status">Starting camera…</span>
</p>
<div id="answer" aria-live="polite"></div>
<ul id="detections"></ul>
<script>
const cam = document.getElementById('cam');
const stage = document.getElementById('stage');
const shot = document.getElementById('shot');
const boxes = document.getElementById('boxes');
const status = document.getElementById('status');
const answer = document.getElementById('answer');
const detections = document.getElementById('detections');
const sendButton = document.getElementById('send');
const question = () => document.getElementById('q').value.trim();
const sessionId = 'dev-' + Date.now() + '-' + Math.random().toString(36).slice(2);
let shotSize = null;
let cameraReady = false;
let uploading = false;

navigator.mediaDevices.getUserMedia({
  video: { facingMode: { ideal: 'environment' } }, audio: false
}).then(stream => {
  cam.srcObject = stream;
  return cam.play();
}).then(() => {
  cameraReady = true;
  status.textContent = 'Live — Luma is watching.';
  sendButton.disabled = false;
  setInterval(uploadFrame, 500);
}).catch(err => {
  status.textContent = 'Camera unavailable: ' + err.message;
});

function speak(text) {
  if ('speechSynthesis' in window) {
    speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  }
}

async function capture() {
  const width = cam.videoWidth, height = cam.videoHeight;
  if (!width || !height) throw new Error('camera is not ready');
  const scale = Math.min(1, 1280 / width);
  shot.width = Math.round(width * scale);
  shot.height = Math.round(height * scale);
  shot.getContext('2d').drawImage(cam, 0, 0, shot.width, shot.height);
  shotSize = { width: shot.width, height: shot.height };
  const blob = await new Promise(resolve => shot.toBlob(resolve, 'image/jpeg', 0.85));
  if (!blob) throw new Error('could not capture a frame');
  return blob;
}

async function uploadFrame() {
  if (!cameraReady || uploading) return;
  uploading = true;
  try {
    const form = new FormData();
    form.append('session_id', sessionId);
    form.append('image', await capture(), 'frame.jpg');
    const response = await fetch('/agent/frame', { method: 'POST', body: form });
    if (!response.ok) throw new Error(response.status + ' ' + await response.text());
  } catch (err) {
    status.textContent = 'Stream issue: ' + err.message;
  } finally {
    uploading = false;
  }
}

function confirmed(items, ids) {
  // An empty evidence list means the vision model saw none of these boxes: draw nothing.
  if (!Array.isArray(ids)) return items;
  return (items || []).filter(item => ids.includes(item.id));
}

function drawBoxes(items) {
  const w = stage.clientWidth, h = stage.clientHeight;
  const ratio = window.devicePixelRatio || 1;
  boxes.width = Math.round(w * ratio);
  boxes.height = Math.round(h * ratio);
  boxes.style.width = w + 'px';
  boxes.style.height = h + 'px';
  const ctx = boxes.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.lineWidth = 2;
  ctx.font = '14px system-ui, sans-serif';

  // Boxes are normalised to the streamed frame, which may be letterboxed on screen.
  let drawW = w, drawH = h, offX = 0, offY = 0;
  if (shotSize) {
    const scale = Math.min(w / shotSize.width, h / shotSize.height);
    drawW = shotSize.width * scale;
    drawH = shotSize.height * scale;
    offX = (w - drawW) / 2;
    offY = (h - drawH) / 2;
  }
  for (const item of items) {
    const x = offX + item.box.x * drawW, y = offY + item.box.y * drawH;
    const bw = item.box.w * drawW, bh = item.box.h * drawH;
    ctx.strokeStyle = '#00e5ff';
    ctx.strokeRect(x, y, bw, bh);
    const label = item.label + ' ' + Math.round(item.confidence * 100) + '%';
    const tw = ctx.measureText(label).width;
    const ly = Math.max(0, y - 20);
    ctx.fillStyle = 'rgba(0, 229, 255, 0.9)';
    ctx.fillRect(x, ly, tw + 10, 20);
    ctx.fillStyle = '#001018';
    ctx.fillText(label, x + 5, ly + 15);
  }
}

async function post(endpoint, fields) {
  const form = new FormData();
  for (const [key, value] of Object.entries(fields)) form.append(key, value);
  const response = await fetch(endpoint, { method: 'POST', body: form });
  if (!response.ok) throw new Error(response.status + ' ' + await response.text());
  return response.json();
}

sendButton.addEventListener('click', async () => {
  sendButton.disabled = true;
  status.textContent = 'Thinking…';
  answer.textContent = '';
  detections.replaceChildren();
  try {
    const data = await post('/agent/turn', {
      message: question() || 'what do you see?',
      session_id: sessionId,
    });
    answer.textContent = data.answer;
    drawBoxes(confirmed(data.detections || [], data.evidence_ids));
    speak(data.answer);
    status.textContent = data.actions && data.actions.length
      ? 'Used ' + data.actions.join(', ') : 'Done.';
    setTimeout(() => drawBoxes([]), 5000);  // boxes fade on a moving scene
  } catch (err) {
    status.textContent = 'Failed: ' + err.message;
  } finally {
    sendButton.disabled = false;
  }
});
</script>
</body>
</html>"""


@router.get("/dev", response_class=HTMLResponse)
async def dev_page() -> str:
    return _PAGE
