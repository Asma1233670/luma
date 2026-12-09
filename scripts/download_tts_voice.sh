#!/usr/bin/env bash
# Download the local Piper voice used by /agent/tts.
# Usage: scripts/download_tts_voice.sh [en_US-lessac-medium|en_US-lessac-high]
set -euo pipefail

voice="${1:-${LUMA_TTS_VOICE:-en_US-lessac-medium}}"
case "$voice" in
  en_US-lessac-medium) path="en/en_US/lessac/medium" ;;
  en_US-lessac-high) path="en/en_US/lessac/high" ;;
  *)
    echo "Unknown voice: $voice. Add its path to this script first." >&2
    exit 1
    ;;
esac

base="https://huggingface.co/rhasspy/piper-voices/resolve/main/$path"
mkdir -p data/tts
curl -L --retry 3 -o "data/tts/$voice.onnx" "$base/$voice.onnx"
curl -L --retry 3 -o "data/tts/$voice.onnx.json" "$base/$voice.onnx.json"
echo "Voice ready: data/tts/$voice.onnx"
