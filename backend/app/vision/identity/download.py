"""Fetch a local ONNX model once, into the same cache directory as the detector.

Inference itself is fully offline; only the first use needs the network.
"""
from __future__ import annotations

import logging
import os
import urllib.request
from pathlib import Path

log = logging.getLogger(__name__)


def ensure_model(path: str | Path, url: str, *, min_bytes: int = 1024) -> Path:
    target = Path(path)
    if target.is_file() and target.stat().st_size > min_bytes:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    log.info("Downloading local identity model to %s", target)
    try:
        urllib.request.urlretrieve(url, partial)
        if partial.stat().st_size < min_bytes:
            raise RuntimeError("The downloaded model is too small to be valid.")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
    return target
