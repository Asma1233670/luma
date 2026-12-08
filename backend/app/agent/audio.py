"""Convert a phone recording to WAV for the omni model, in memory.

The omni model accepts WAV/MP3 audio directly, but Android records m4a/AAC (or
WebM/Opus), which it rejects. FFmpeg decodes the clip and writes 16 kHz mono
PCM WAV. This is only a format conversion: no speech-to-text model is involved.

`imageio-ffmpeg` bundles a prebuilt FFmpeg binary, so there is nothing to
install system-wide. The clip is passed through stdin/stdout and never written
to disk.
"""
from __future__ import annotations

import asyncio
import io
import math
import subprocess
import wave
from array import array

import imageio_ffmpeg

MAX_AUDIO_BYTES = 6 * 1024 * 1024

# Phone recorders default to m4a (AAC); the others keep browser clients and
# older clips working. Every accepted clip becomes WAV before it reaches the model.
SUPPORTED_FORMATS = {
    ".m4a": "m4a",
    ".mp3": "mp3",
    ".wav": "wav",
    ".webm": "webm",
}

_FFMPEG_ARGS = [
    "-hide_banner", "-loglevel", "error",
    "-i", "pipe:0",
    "-vn",                 # ignore any video stream
    "-ac", "1",            # mono is enough for speech
    "-ar", "16000",        # 16 kHz keeps the upload small
    "-f", "wav",
    "pipe:1",
]


def audio_format(suffix: str) -> str | None:
    """The upload suffix, or None when the format is not supported."""
    return SUPPORTED_FORMATS.get((suffix or "").lower())


def has_speech(wav: bytes, *, frame_ms: int = 20, threshold: float = 0.008,
               min_voiced_ms: int = 120) -> bool:
    """Whether a converted clip contains enough energy to be speech.

    A silent clip must never reach the omni model: forced to transcribe silence,
    it can invent the previous question and answer that. This is a cheap energy
    gate on the 16 kHz mono WAV we just produced, not speech recognition: at
    least ``min_voiced_ms`` of 20 ms frames must clear the threshold.
    """
    try:
        with wave.open(io.BytesIO(wav), "rb") as audio:
            frames = audio.readframes(audio.getnframes())
            rate = audio.getframerate()
            width = audio.getsampwidth()
    except Exception:
        return True  # never reject a clip we cannot inspect

    if not frames:
        return False
    if width != 2:
        return True  # our converter writes 16-bit PCM; anything else passes through

    samples = array("h")
    samples.frombytes(frames[:len(frames) - len(frames) % 2])
    frame = max(1, int(rate * frame_ms / 1000))
    voiced_frames = 0
    for start in range(0, len(samples), frame):
        chunk = samples[start:start + frame]
        if not chunk:
            break
        rms = math.sqrt(sum(sample * sample for sample in chunk) / len(chunk)) / 32768.0
        if rms >= threshold:
            voiced_frames += 1
    return voiced_frames * frame_ms >= min_voiced_ms


def _fix_wav_sizes(wav: bytes) -> bytes:
    """Fill in correct RIFF/data sizes when FFmpeg writes to a non-seekable pipe.

    FFmpeg cannot seek back on stdout, so it leaves the RIFF and data chunk sizes
    at 0xFFFFFFFF. Some decoders reject that; patch the two size fields.
    """
    if len(wav) < 12 or wav[:4] != b"RIFF" or wav[8:12] != b"WAVE":
        return wav
    position = 12
    while position + 8 <= len(wav):
        chunk = wav[position:position + 4]
        size = int.from_bytes(wav[position + 4:position + 8], "little")
        if chunk == b"data":
            data_size = len(wav) - (position + 8)
            fixed = bytearray(wav)
            fixed[4:8] = (len(fixed) - 8).to_bytes(4, "little")
            fixed[position + 4:position + 8] = data_size.to_bytes(4, "little")
            return bytes(fixed)
        position += 8 + size + (size & 1)
    return wav


def _convert(data: bytes) -> bytes:
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run(
        [executable, *_FFMPEG_ARGS],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=30,
        check=False,
    )
    if result.returncode != 0 or not result.stdout:
        detail = result.stderr.decode("utf-8", "replace").strip()[:300]
        raise RuntimeError(f"Audio conversion failed: {detail or 'no output'}")
    return _fix_wav_sizes(result.stdout)


async def to_wav(data: bytes, suffix: str) -> bytes:
    """Turn one short recording into 16 kHz mono WAV, without touching disk."""
    if audio_format(suffix) is None:
        raise ValueError(f"Unsupported audio format: {suffix}")
    if not data:
        raise ValueError("The recording is empty.")
    return await asyncio.to_thread(_convert, data)
