"""HTTP contract: health check, root browser harness, and shared image validation."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from backend.app.agent.stream import FrameStreamStore, get_frame_stream
from backend.app.main import app


@pytest.fixture
def client():
    stream = FrameStreamStore()
    app.dependency_overrides[get_frame_stream] = lambda: stream
    try:
        with TestClient(app) as test_client:
            yield test_client, stream
    finally:
        app.dependency_overrides.clear()


def post_frame(client, data: bytes, *, session_id: str = "s1", content_type: str = "image/png"):
    return client.post(
        "/agent/frame",
        data={"session_id": session_id},
        files={"image": ("frame.png", data, content_type)},
    )


def test_health(client):
    test_client, _ = client
    assert test_client.get("/vision/health").json() == {"status": "ok"}


def test_harness_is_served_at_root(client):
    test_client, _ = client
    response = test_client.get("/")
    assert response.status_code == 200
    assert "getUserMedia" in response.text and "drawBoxes" in response.text
    assert "confirmed(" in response.text  # only model-grounded boxes are drawn
    assert "/agent/frame" in response.text and "/agent/turn" in response.text
    assert "/agent/voice" in response.text  # the browser uses the same audio path
    assert "MediaRecorder" in response.text and "startListening" in response.text
    assert 'id="talk"' in response.text and 'id="send"' in response.text
    assert 'id="look"' not in response.text


def test_retired_routes_are_gone(client, sample_png):
    test_client, _ = client
    assert test_client.get("/vision/dev").status_code == 404
    assert post_frame(test_client, sample_png).status_code == 200  # sanity: client works
    response = test_client.post(
        "/vision/look", files={"image": ("frame.png", sample_png, "image/png")}
    )
    assert response.status_code == 404


def test_frame_stream_stores_latest_valid_image_in_memory(client, sample_png):
    test_client, stream = client
    response = post_frame(test_client, sample_png)
    assert response.status_code == 200 and response.json() == {"ok": True}

    stored = asyncio.run(stream.get("s1"))
    assert stored is not None
    assert stored.data == sample_png and stored.suffix == ".png"


@pytest.mark.parametrize(
    "data, content_type, expected",
    [
        (b"not an image", "image/png", 415),
        (b"\xff\xd8\xffnot really a jpeg", "image/gif", 415),
        (b"", "image/png", 400),
    ],
)
def test_rejects_bad_uploads(client, data, content_type, expected):
    test_client, _ = client
    assert post_frame(test_client, data, content_type=content_type).status_code == expected


def test_rejects_oversized_frame(client, sample_png, monkeypatch):
    test_client, _ = client
    monkeypatch.setattr("backend.app.vision.routes.FRAME_LIMIT", 4)
    assert post_frame(test_client, sample_png).status_code == 413
