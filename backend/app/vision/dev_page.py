"""Browser test harness: the same live voice + camera loop as the phone.

The page is served at the site root, so opening the backend is all it takes.
/vision/dev is kept as an alias for old links and the API tests. While the
camera is live it pushes frames to /agent/frame. Tapping Talk records one
question and posts it to /agent/voice, so the browser and the phone use the
exact same audio path. Luma answers out loud and listens again automatically.
A small typed fallback stays for debugging and scripts.
"""
from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(prefix="/vision", tags=["vision-dev"])
home_router = APIRouter()

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Luma live</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Atkinson+Hyperlegible:wght@400;700&family=Manrope:wght@400;600;700;800&display=swap" rel="stylesheet">
<style>
  :root {
    color-scheme: dark;
    --bg: #0b0d10;
    --surface: #14181f;
    --text: #f7f3ea;
    --muted: #9aa4b2;
    --amber: #ffb45c;
    --coral: #ff6b6b;
    --line: #262c36;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: "Atkinson Hyperlegible", "Segoe UI", system-ui, sans-serif;
    line-height: 1.5;
  }
  .wrap { max-width: 760px; margin: 0 auto; padding: 22px 20px 60px; }
  .brand {
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding-bottom: 16px; border-bottom: 1px solid var(--line); margin-bottom: 18px;
    flex-wrap: wrap;
  }
  .brand-lockup { display: flex; align-items: center; gap: 12px; }
  .brand svg { width: 46px; height: 46px; flex: none; }
  .wordmark {
    font-family: "Manrope", "Segoe UI", system-ui, sans-serif;
    font-size: 1.65rem; font-weight: 800; letter-spacing: -0.035em; line-height: 1;
    margin: 0;
  }
  .tagline {
    color: var(--muted); font-size: 0.7rem; font-weight: 600;
    letter-spacing: 0.16em; text-transform: uppercase; margin-top: 4px;
  }
  .voice-picker { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: 0.78rem; }
  .voice-picker select {
    font-family: inherit; font-size: 0.78rem; background: var(--surface); color: var(--text);
    border: 1px solid var(--line); border-radius: 8px; padding: 4px 6px; cursor: pointer;
  }
  .intro { color: var(--muted); max-width: 640px; margin: 0 0 18px; font-size: 0.95rem; }
  .intro code { color: var(--text); background: var(--surface); padding: 2px 5px; border-radius: 5px; }
  #stage {
    position: relative; width: 100%; max-width: 520px;
    border: 1px solid var(--line); border-radius: 24px; overflow: hidden;
    background: #05070a; box-shadow: 0 20px 60px rgba(0, 0, 0, .35);
  }
  video, #boxes { width: 100%; display: block; }
  video { background: #05070a; object-fit: contain; }
  #boxes { position: absolute; inset: 0; pointer-events: none; }
  #talk {
    font-family: "Manrope", "Segoe UI", system-ui, sans-serif;
    font-size: 1.2rem; font-weight: 800; letter-spacing: 0.01em;
    padding: 1rem 2rem; width: 100%; max-width: 520px; margin: 16px 0 8px;
    border: 0; border-radius: 999px; background: var(--amber); color: #24140a;
    cursor: pointer; box-shadow: 0 10px 30px rgba(255, 180, 92, .22);
  }
  #talk:hover { filter: brightness(1.04); }
  #talk.live { background: var(--coral); animation: pulse 1.2s ease-in-out infinite;
               box-shadow: 0 10px 30px rgba(255, 107, 107, .25); }
  #talk:disabled { background: #2a3038; color: var(--muted); cursor: default; box-shadow: none; }
  @keyframes pulse { 50% { opacity: .68; } }
  #status { color: var(--muted); min-height: 1.4rem; font-size: 0.92rem; }
  #heard {
    color: var(--text); background: var(--surface); border-left: 3px solid var(--amber);
    border-radius: 14px; padding: 12px 14px; margin-top: 14px; min-height: 1.4rem;
  }
  #answer {
    font-size: 1.35rem; line-height: 1.5; margin-top: 12px; min-height: 2rem;
    background: var(--surface); border: 1px solid var(--line); border-radius: 18px;
    padding: 16px;
  }
  #answer:empty { display: none; }
  #heard:empty { display: none; }
  #detections { color: var(--muted); margin-top: 10px; }
  details {
    margin-top: 18px; color: var(--muted); background: var(--surface);
    border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px;
  }
  summary { cursor: pointer; color: var(--text); font-weight: 600; }
  input {
    font-family: inherit; font-size: 1rem; padding: .65rem .75rem; width: 60%;
    background: var(--bg); color: var(--text); border: 1px solid var(--line); border-radius: 10px;
  }
  #send {
    font-family: inherit; font-size: 1rem; font-weight: 700; padding: .65rem 1.1rem;
    border: 0; border-radius: 10px; background: var(--amber); color: #24140a; cursor: pointer;
  }
  ul { color: var(--muted); }
  a { color: var(--amber); }
  :focus-visible { outline: 3px solid var(--amber); outline-offset: 3px; }
  @media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
</style>
</head>
<body>
<main class="wrap">
  <header class="brand">
    <div class="brand-lockup">
      <svg viewBox="0 0 512 512" aria-hidden="true">
        <defs>
          <radialGradient id="luma-orb" cx="36%" cy="30%" r="78%">
            <stop offset="0%" stop-color="#FFE0B0"/>
            <stop offset="38%" stop-color="#FFB45C"/>
            <stop offset="100%" stop-color="#F07A4B"/>
          </radialGradient>
        </defs>
        <circle cx="256" cy="300" r="92" fill="url(#luma-orb)"/>
        <circle cx="222" cy="268" r="18" fill="#FFF3DC" opacity="0.55"/>
        <g fill="none" stroke="#F7F3EA" stroke-width="10" stroke-linecap="round">
          <path d="M135.7 256.2 A128 128 0 0 1 376.3 256.2"/>
          <path d="M96.2 241.9 A170 170 0 0 1 415.8 241.9" opacity="0.72"/>
          <path d="M56.8 227.5 A212 212 0 0 1 455.2 227.5" opacity="0.45"/>
        </g>
      </svg>
      <div>
        <h1 class="wordmark">Luma</h1>
        <div class="tagline">Seeing with you</div>
      </div>
    </div>
    <label class="voice-picker">Voice
      <select id="voiceMode" aria-label="Voice mode" title="Warm voice sounds richer but adds a short delay">
        <option value="fast">Fast (device)</option>
        <option value="warm">Warm (server)</option>
      </select>
    </label>
  </header>
  <p class="intro">Live camera and voice, the same path the phone uses. The camera is optional:
  without it Luma still answers from memory, and says plainly when it cannot see.
  Works on <code>localhost</code> because browsers require a secure context for
  camera and microphone access.</p>
  <div id="stage">
    <video id="cam" autoplay playsinline muted></video>
    <canvas id="boxes"></canvas>
  </div>
  <canvas id="shot" hidden></canvas>
<p>
  <button id="talk" type="button" aria-pressed="false">Talk</button>
</p>
<p id="status" role="status">Starting camera…</p>
<div id="heard" aria-live="polite"></div>
<div id="answer" aria-live="polite"></div>
<ul id="detections"></ul>
<details>
  <summary>Type instead (debug)</summary>
  <p><label>Message <input id="q" placeholder="what do you see?"></label></p>
  <p><button id="send" type="button">Send</button></p>
</details>
</main>
<script>
const cam = document.getElementById('cam');
const stage = document.getElementById('stage');
const shot = document.getElementById('shot');
const boxes = document.getElementById('boxes');
const status = document.getElementById('status');
const heard = document.getElementById('heard');
const answer = document.getElementById('answer');
const detections = document.getElementById('detections');
const talk = document.getElementById('talk');
const sendButton = document.getElementById('send');
const question = () => document.getElementById('q').value.trim();
const sessionId = 'dev-' + Date.now() + '-' + Math.random().toString(36).slice(2);

// Fast device speech starts immediately; the warm server voice is opt-in because
// synthesizing a whole answer first adds a noticeable pause.
let voiceMode = 'fast';
try { voiceMode = localStorage.getItem('luma-voice') || 'fast'; } catch (err) { /* private mode */ }
const voiceSelect = document.getElementById('voiceMode');
if (voiceSelect) {
  voiceSelect.value = voiceMode;
  voiceSelect.addEventListener('change', () => {
    voiceMode = voiceSelect.value;
    try { localStorage.setItem('luma-voice', voiceMode); } catch (err) { /* private mode */ }
  });
}

const FRAME_INTERVAL_MS = 500;
const SILENCE_DB = -40;
const SILENCE_MS = 1200;
const MIN_SPEECH_MS = 700;
const MAX_RECORDING_MS = 15000;
const NO_SPEECH_MS = 7000;
const RELISTEN_DELAY_MS = 700;

let shotSize = null;
let cameraReady = false;
let uploading = false;

// Voice loop state: idle, listening or thinking.
let mode = 'idle';
let micStream = null;
let audioCtx = null;
let analyser = null;
let samples = null;
let recorder = null;
let chunks = [];
let misses = 0;
let speechHeard = false;
let listenStart = 0;
let lastVoiceAt = 0;
let monitorFrame = 0;
let maxTimer = null;
let silenceTimer = null;
let finishSpeak = null;
let stopAfterSpeech = false;
let audioEl = null;
let systemVoice = null;
let speakEpoch = 0;

navigator.mediaDevices.getUserMedia({
  video: { facingMode: { ideal: 'environment' } }, audio: false
}).then(stream => {
  cam.srcObject = stream;
  return cam.play();
}).then(() => {
  cameraReady = true;
  status.textContent = 'Live — Luma is watching. Tap Talk to ask.';
  setInterval(uploadFrame, FRAME_INTERVAL_MS);
}).catch(err => {
  status.textContent = 'Camera unavailable — voice still works. ' + err.message;
});

function setTalk(label, live, disabled) {
  talk.textContent = label;
  talk.classList.toggle('live', live);
  talk.setAttribute('aria-pressed', live ? 'true' : 'false');
  talk.disabled = disabled;
}

// The system voice is only the fallback now, but it should still be the best
// one the browser has. Chrome fills the voice list asynchronously, so listen for
// changes as well as reading it once.
function pickSystemVoice() {
  if (!('speechSynthesis' in window)) return null;
  const voices = speechSynthesis.getVoices() || [];
  const preferred = [
    /Microsoft (Aria|Jenny|Guy|Sonia|Libby)[^)]*Natural/i,
    /Google US English/i,
    /Google UK English Female/i,
    /Samantha/i,
  ];
  for (const pattern of preferred) {
    const found = voices.find(voice => pattern.test(voice.name || ''));
    if (found) return found;
  }
  return voices.find(voice => /^en/i.test(voice.lang || '')) || null;
}

function stopAudio() {
  if (!audioEl) return;
  const el = audioEl;
  audioEl = null;
  el.onended = null;
  el.onerror = null;
  try { el.pause(); el.currentTime = 0; } catch (err) { /* not playing */ }
  el.removeAttribute('src');
  try { el.load(); } catch (err) { /* old browser */ }
}

function stopSpeech() {
  speakEpoch += 1;
  if ('speechSynthesis' in window) speechSynthesis.cancel();
  stopAudio();
}

function playAudio(url, done) {
  return new Promise((resolve, reject) => {
    const el = new Audio(url);
    audioEl = el;
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      if (audioEl === el) audioEl = null;
      if (done) done();
      resolve();
    };
    el.onended = () => setTimeout(finish, 250);
    el.onerror = () => {
      if (settled) return;
      settled = true;
      if (audioEl === el) audioEl = null;
      reject(new Error('could not play the answer'));
    };
    el.play().catch(err => {
      if (settled) return;
      settled = true;
      if (audioEl === el) audioEl = null;
      reject(err);
    });
  });
}

if ('speechSynthesis' in window) {
  systemVoice = pickSystemVoice();
  speechSynthesis.onvoiceschanged = () => { systemVoice = pickSystemVoice(); };
}

async function ensureMic() {
  const live = micStream && micStream.getAudioTracks()
    .some(track => track.readyState === 'live');
  if (live) {
    if (audioCtx && audioCtx.state === 'suspended') await audioCtx.resume();
    return micStream;
  }
  if (micStream) micStream.getTracks().forEach(track => track.stop());
  // Echo cancellation matters: Luma's own spoken answer must not come back
  // through the microphone as a new "user" message.
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: {
      echoCancellation: true,
      noiseSuppression: true,
      autoGainControl: true,
    },
  });
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  await audioCtx.resume();
  const source = audioCtx.createMediaStreamSource(micStream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;
  source.connect(analyser);
  samples = new Float32Array(analyser.fftSize);
  return micStream;
}

function levelDb() {
  analyser.getFloatTimeDomainData(samples);
  let sum = 0;
  for (let i = 0; i < samples.length; i += 1) sum += samples[i] * samples[i];
  const rms = Math.sqrt(sum / samples.length);
  return 20 * Math.log10(rms || 1e-8);
}

function pickMime() {
  const options = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/mpeg'];
  for (const option of options) {
    if (window.MediaRecorder && MediaRecorder.isTypeSupported(option)) return option;
  }
  return '';
}

function extensionFor(mime) {
  if (mime.indexOf('webm') !== -1) return 'webm';
  if (mime.indexOf('mp4') !== -1) return 'm4a';
  if (mime.indexOf('mpeg') !== -1) return 'mp3';
  return 'webm';
}

async function startListening() {
  if (mode !== 'idle') return;
  stopSpeech();
  stopAfterSpeech = false;
  try {
    await ensureMic();
  } catch (err) {
    status.textContent = 'Microphone unavailable: ' + err.message;
    return;
  }
  const mime = pickMime();
  recorder = mime ? new MediaRecorder(micStream, { mimeType: mime })
                  : new MediaRecorder(micStream);
  chunks = [];
  recorder.ondataavailable = event => {
    if (event.data && event.data.size) chunks.push(event.data);
  };
  recorder.onerror = event => {
    if (mode !== 'listening') return;
    mode = 'idle';
    setTalk('Talk', false, false);
    status.textContent = 'Recorder error: ' + (event.error || 'unknown') + '. Tap Talk to try again.';
  };
  recorder.onstop = () => finishRecording(recorder.mimeType || mime);
  recorder.start();

  mode = 'listening';
  speechHeard = false;
  listenStart = Date.now();
  lastVoiceAt = listenStart;
  setTalk('Stop', true, false);
  status.textContent = 'Listening… pause to send, or tap Stop.';
  monitorFrame = requestAnimationFrame(watchSilence);
  silenceTimer = setTimeout(() => {
    if (!speechHeard && mode === 'listening') stopListening();
  }, NO_SPEECH_MS);
  maxTimer = setTimeout(() => {
    if (mode === 'listening') stopListening();
  }, MAX_RECORDING_MS);
}

function watchSilence() {
  if (mode !== 'listening') return;
  const now = Date.now();
  if (levelDb() > SILENCE_DB) {
    speechHeard = true;
    lastVoiceAt = now;
  } else if (speechHeard && now - lastVoiceAt > SILENCE_MS
             && now - listenStart > MIN_SPEECH_MS) {
    stopListening();
    return;
  }
  monitorFrame = requestAnimationFrame(watchSilence);
}

function stopListening() {
  if (mode !== 'listening') return;
  clearTimeout(maxTimer);
  clearTimeout(silenceTimer);
  cancelAnimationFrame(monitorFrame);
  mode = 'thinking';
  setTalk('…', false, true);
  status.textContent = 'Thinking…';
  if (recorder && recorder.state !== 'inactive') recorder.stop();
}

async function finishRecording(mime) {
  const heardSpeech = speechHeard;
  const blob = new Blob(chunks, { type: mime });
  chunks = [];
  if (!heardSpeech || blob.size < 1200) {
    misses += 1;
    if (misses >= 2) {
      misses = 0;
      mode = 'idle';
      setTalk('Talk', false, false);
      status.textContent = 'I did not catch that. Tap Talk to try again.';
      return;
    }
    mode = 'idle';
    setTalk('Talk', false, false);
    status.textContent = 'I did not hear anything. Listening again…';
    setTimeout(startListening, RELISTEN_DELAY_MS);
    return;
  }
  await sendClip(blob, mime);
}

async function sendClip(blob, mime) {
  mode = 'thinking';
  setTalk('…', false, true);
  heard.textContent = '';
  answer.textContent = '';
  detections.replaceChildren();
  const form = new FormData();
  form.append('session_id', sessionId);
  form.append('audio', blob, 'question.' + extensionFor(mime));
  try {
    const response = await fetch('/agent/voice', { method: 'POST', body: form });
    if (!response.ok) throw new Error(response.status + ' ' + await response.text());
    const data = await response.json();
    const transcript = (data.transcript || '').trim();
    if (data.silent) {
      // Silence or Luma's own echo: do not answer, just listen again. After
      // two silent clips, stop and wait for a tap instead of speaking into
      // an empty room.
      misses += 1;
      heard.textContent = '';
      answer.textContent = '';
      detections.replaceChildren();
      if (misses >= 2) {
        misses = 0;
        mode = 'idle';
        setTalk('Talk', false, false);
        status.textContent = 'I did not hear anything. Tap Talk when you are ready.';
        return;
      }
      mode = 'idle';
      setTalk('Talk', false, false);
      status.textContent = 'Listening…';
      setTimeout(() => {
        if (mode === 'idle') startListening();
      }, RELISTEN_DELAY_MS);
      return;
    }
    if (transcript) {
      misses = 0;
      heard.textContent = 'You said: ' + transcript;
    } else {
      misses += 1;
    }
    answer.textContent = data.answer;
    drawBoxes(confirmed(data.detections || [], data.evidence_ids));
    setTimeout(() => drawBoxes([]), 5000);

    mode = 'speaking';
    setTalk('Stop speaking', false, false);
    status.textContent = 'Speaking… tap Stop speaking to interrupt.';
    speak(data.answer, () => {
      if (stopAfterSpeech) {
        stopAfterSpeech = false;
        mode = 'idle';
        setTalk('Talk', false, false);
        status.textContent = 'Stopped. Tap Talk to ask.';
        return;
      }
      if (!transcript && misses >= 2) {
        misses = 0;
        mode = 'idle';
        setTalk('Talk', false, false);
        status.textContent = 'I did not catch that. Tap Talk to try again.';
        return;
      }
      mode = 'idle';
      setTalk('Talk', false, false);
      setTimeout(() => {
        if (mode === 'idle') startListening();
      }, RELISTEN_DELAY_MS + 400);
    });
  } catch (err) {
    mode = 'idle';
    setTalk('Talk', false, false);
    status.textContent = 'Failed: ' + err.message;
  }
}

// Server speech is the warm, consistent voice. The browser's system voice is
// the fallback when the local model is missing or a clip cannot be played.
async function speak(text, done) {
  if (!text || !text.trim()) {
    if (done) done();
    return;
  }
  if (voiceMode !== 'warm') {
    speakSystem(text, done);
    return;
  }
  const myEpoch = speakEpoch;
  try {
    const response = await fetch('/agent/tts', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text }),
    });
    if (!response.ok) throw new Error('speech ' + response.status);
    const data = await response.json();
    if (!data.url) throw new Error('no speech url');
    if (myEpoch !== speakEpoch) return;  // stopped while the clip was loading
    await playAudio(data.url, done);
  } catch (err) {
    if (myEpoch !== speakEpoch) return;
    speakSystem(text, done);
  }
}

function speakSystem(text, done) {
  if (!('speechSynthesis' in window) || !text.trim()) {
    if (done) done();
    return;
  }
  speechSynthesis.cancel();
  const utterance = new SpeechSynthesisUtterance(text);
  const voice = systemVoice || pickSystemVoice();
  if (voice) {
    utterance.voice = voice;
    utterance.lang = voice.lang || 'en-US';
  } else {
    utterance.lang = 'en-US';
  }
  utterance.rate = 0.98;
  utterance.pitch = 1.02;
  let settled = false;
  const myEpoch = speakEpoch;
  const startedAt = Date.now();
  const finish = () => {
    if (settled) return;
    if (myEpoch !== speakEpoch) return;  // a newer turn owns the interface
    settled = true;
    finishSpeak = null;
    if (done) done();
  };
  finishSpeak = finish;
  // Chrome sometimes fires onend before the speaker has finished draining its
  // buffer, and sometimes never fires it at all. A short settle delay plus a
  // speaking/pending poll covers both without a long frozen button.
  utterance.onend = () => setTimeout(finish, 250);
  utterance.onerror = () => setTimeout(finish, 250);
  speechSynthesis.speak(utterance);
  const poll = () => {
    if (settled) return;
    const busy = speechSynthesis.speaking || speechSynthesis.pending;
    if (!busy && Date.now() - startedAt > 600) {
      setTimeout(finish, 250);
      return;
    }
    if (Date.now() - startedAt > 45000) {
      finish();
      return;
    }
    setTimeout(poll, 200);
  };
  setTimeout(poll, 300);
}

talk.addEventListener('click', () => {
  if (mode === 'listening') {
    stopListening();
    return;
  }
  if (mode === 'speaking') {
    stopAfterSpeech = true;
    stopSpeech();
    mode = 'idle';
    setTalk('Talk', false, false);
    status.textContent = 'Stopped. Tap Talk to ask.';
    return;
  }
  if (mode === 'thinking') return;
  misses = 0;
  stopAfterSpeech = false;
  stopSpeech();
  startListening();
});

document.addEventListener('visibilitychange', () => {
  if (document.hidden && mode === 'listening') stopListening();
});

window.addEventListener('pagehide', () => {
  if (micStream) micStream.getTracks().forEach(track => track.stop());
  stopSpeech();
});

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
  heard.textContent = '';
  detections.replaceChildren();
  try {
    const data = await post('/agent/turn', {
      message: question() || 'what do you see?',
      session_id: sessionId,
    });
    heard.textContent = 'You typed: ' + (question() || 'what do you see?');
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


@home_router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def home_page() -> str:
    return _PAGE


@router.get("/dev", response_class=HTMLResponse)
async def dev_page() -> str:
    return _PAGE
