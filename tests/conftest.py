import struct
import zlib

import pytest

from app.db.bootstrap import bootstrap
from app.db.client import LumaDB

DIM = 4


def make_png(width: int = 8, height: int = 8, rgb: tuple[int, int, int] = (40, 90, 160)) -> bytes:
    """A tiny valid PNG: a stand-in for the phone camera, no image library needed."""

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + bytes(rgb) * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


@pytest.fixture
def sample_png() -> bytes:
    return make_png()


'''@pytest.fixture(autouse=True)
def never_call_the_real_openai_api(monkeypatch):
    """Tests use fakes. If one accidentally reaches the real API (a wrong model wiring, say), it
    must fail fast and free instead of quietly spending money and passing or failing at random."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9")  # nothing listens here'''


@pytest.fixture
def db(tmp_path):
    d = LumaDB(str(tmp_path / "luma.relate"))
    bootstrap(d, embed_dim=DIM)
    yield d
    d.close()