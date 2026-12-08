"""HTTP contract: one frame in, detections and graph evidence out."""
import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.vision.deps import get_db, get_frame_store, get_perception
from backend.app.vision.models import (Box, DetectedObject, MemoryCandidate, PerceptionResult,
                                       SceneAnalysis, SpatialRelation)


class FakePerception:
    """Deterministic stand-in for YOLO + geometry + description."""

    def __init__(self, detections=None, relations=None, memories=None):
        self.detections = detections if detections is not None else [
            DetectedObject(label="cup", confidence=0.91, box=Box(x=0.3, y=0.4, w=0.1, h=0.12)),
            DetectedObject(label="dining table", confidence=0.88, box=Box(x=0.1, y=0.5, w=0.7, h=0.3)),
        ]
        self.relations = relations if relations is not None else [
            SpatialRelation(subject=0, kind="ON", object=1, phrase="on the dining table")
        ]
        self.memories = memories if memories is not None else []
        self.calls = []

    async def perceive(self, frame, image, text_observations=None):
        self.calls.append((frame, image, text_observations))
        frame.width, frame.height = 640, 480
        for relation in self.relations:
            if relation.subject < len(self.detections):
                self.detections[relation.subject].relation = relation.phrase
        analysis = SceneAnalysis(description="A cup on the dining table.",
                                 memories=self.memories,
                                 evidence_ids=[d.id for d in self.detections])
        if text_observations:
            analysis.visible_text = [o.text for o in text_observations]
        return PerceptionResult(
            frame=frame,
            detections=self.detections,
            relations=self.relations,
            analysis=analysis,
        )


class MemoryFrameStore:
    def __init__(self):
        self.saved = []

    def save(self, data, suffix=".jpg"):
        self.saved.append((data, suffix))
        return "frames/2026/11/28/fake.jpg"


@pytest.fixture
def client(db):
    perception = FakePerception()
    frames = MemoryFrameStore()
    app.dependency_overrides[get_perception] = lambda: perception
    app.dependency_overrides[get_frame_store] = lambda: frames
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as test_client:
        yield test_client, perception, frames
    app.dependency_overrides.clear()


def post_png(client, data: bytes, question: str | None = None, *, remember: bool = False,
             content_type: str = "image/png"):
    form = {} if question is None else {"question": question}
    if remember:
        form["remember"] = "true"
    return client.post(
        "/vision/look",
        files={"image": ("frame.png", data, content_type)},
        data=form,
    )


def test_health(client):
    test_client, _, _ = client
    assert test_client.get("/vision/health").json() == {"status": "ok"}


def test_dev_harness_is_served(client):
    test_client, _, _ = client
    response = test_client.get("/vision/dev")
    assert response.status_code == 200
    assert "getUserMedia" in response.text and "drawBoxes" in response.text
    assert "confirmed(" in response.text  # only model-grounded boxes are drawn
    assert "/agent/frame" in response.text and "/agent/turn" in response.text
    assert "/agent/voice" in response.text  # the browser uses the same audio path
    assert "MediaRecorder" in response.text and "startListening" in response.text
    assert 'id="talk"' in response.text and 'id="send"' in response.text
    assert 'id="look"' not in response.text

    home = test_client.get("/")
    assert home.status_code == 200
    assert home.text == response.text  # the app lives at the site root


def test_look_returns_detections_and_evidence(client, sample_png):
    test_client, perception, frames = client
    response = post_png(test_client, sample_png, question="what do you see?")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["analysis"]["description"] == "A cup on the dining table."
    assert body["frame"]["question"] == "what do you see?"
    assert body["frame"]["width"] == 640
    assert body["detections"][0]["label"] == "cup"
    assert body["detections"][0]["relation"] == "on the dining table"
    assert body["frame_uri"].startswith("memory://frames/")  # answer-only: no saved frame
    assert len(perception.calls) == 1
    assert frames.saved == []


def test_graph_gets_image_detection_and_relation_edges(client, db, sample_png):
    test_client, _, frames = client
    app.dependency_overrides[get_perception] = lambda: FakePerception(memories=[
        MemoryCandidate(kind="sighting", text="cup on the table", thing="cup",
                        place="table", confidence=0.9),
    ])
    assert post_png(test_client, sample_png, remember=True).status_code == 200
    assert frames.saved[0][1] == ".png"

    images = db.read("MATCH (i:Image) RETURN i.id AS id, i.uri AS uri, i.source AS source")
    assert len(images) == 1 and images[0]["uri"] == "frames/2026/11/28/fake.jpg"
    detections = db.read("MATCH (d:Detection) RETURN d.label AS label ORDER BY d.label")
    assert [d["label"] for d in detections] == ["cup", "dining table"]
    assert db.read("MATCH ()-[:CONTAINS]->(d:Detection) RETURN count(d) AS n")[0]["n"] == 2
    assert db.read("MATCH (:Detection)-[:ON]->(:Detection) RETURN count(*) AS n")[0]["n"] == 1


def test_look_stores_confident_memory_and_asks_about_a_guess(client, db, sample_png):
    test_client, _, _ = client
    app.dependency_overrides[get_perception] = lambda: FakePerception(memories=[
        MemoryCandidate(kind="sighting", text="My mug is on the kitchen table", thing="mug",
                        place="kitchen table", context="on the table", confidence=0.91),
        MemoryCandidate(kind="sighting", text="glasses in the kitchen", thing="glasses",
                        place="the kitchen", confidence=0.6),
    ])

    response = post_png(test_client, sample_png, remember=True)

    assert response.status_code == 200, response.text
    assert response.json()["analysis"]["uncertainty"] == "Was that glasses in the kitchen?"
    assert db.read("MATCH (s:Sighting)-[:OF]->(:Entity:Object {name:'mug'}) "
                   "MATCH (s)-[:EVIDENCE]->(:Image) RETURN count(s) AS n")[0]["n"] == 1
    assert db.read("MATCH (:Sighting)-[:OF]->(:Entity:Object {name:'glasses'}) "
                   "RETURN count(*) AS n")[0]["n"] == 0


def test_fake_camera_bytes_reach_perception_unchanged(client, sample_png):
    test_client, perception, _ = client
    assert post_png(test_client, sample_png).status_code == 200
    _, image, text_observations = perception.calls[0]
    assert text_observations == []
    assert image == sample_png


@pytest.mark.parametrize(
    "data, content_type, expected",
    [
        (b"not an image", "image/png", 415),
        (b"\xff\xd8\xffnot really a jpeg", "image/gif", 415),
        (b"", "image/png", 400),
    ],
)
def test_rejects_bad_uploads(client, data, content_type, expected):
    test_client, _, _ = client
    assert post_png(test_client, data, content_type=content_type).status_code == expected


def test_rejects_oversized_frame(client, sample_png, monkeypatch):
    test_client, _, _ = client
    monkeypatch.setattr("backend.app.vision.routes.FRAME_LIMIT", 4)
    assert post_png(test_client, sample_png).status_code == 413
