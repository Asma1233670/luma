"""Frame understanding with a fake OpenAI-compatible client: no API key needed."""
import asyncio
import base64
import io
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.app.vision.understanding import ModelUnderstanding, UnderstandingUnavailable, _PROBE_PNG
from backend.app.vision.models import Box, DetectedObject, Frame


class FakeCompletions:
    def __init__(self, *responses, reject_response_format=False):
        self.responses = list(responses)
        self.calls = []
        self.reject_response_format = reject_response_format

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.reject_response_format and "response_format" in kwargs:
            raise ValueError("response_format is not supported")
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=item))])


def client(*responses, reject_response_format=False):
    completions = FakeCompletions(*responses, reject_response_format=reject_response_format)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


def frame():
    return Frame(id="f1", uri="memory://frames/f1", question="what do you see?")


def detections():
    return [DetectedObject(label="cup", confidence=0.9,
                           box=Box(x=0.3, y=0.4, w=0.1, h=0.12))]


def reply(**overrides):
    data = {
        "description": "A cup on the table.",
        "objects": [{"label": "cup", "where": "ahead", "confidence": 0.9}],
        "visible_text": [],
        "memories": [],
        "uncertainty": None,
        "evidence_ids": ["made-up-id"],
    }
    data.update(overrides)
    return json.dumps(data)


def understand(fake_client, dets=None):
    dets = dets if dets is not None else detections()
    result = asyncio.run(ModelUnderstanding(client=fake_client, model="vision-test")
                         .understand(frame(), b"\x89PNG\r\n\x1a\nfake", dets))
    return result, dets


def test_capability_probe_uses_an_image_big_enough_for_proxies():
    with Image.open(io.BytesIO(base64.b64decode(_PROBE_PNG))) as probe:
        assert min(probe.size) >= 32


def test_probe_runs_once_then_analysis_uses_image_and_real_evidence_ids():
    fake, completions = client("OK", "```json\n" + reply() + "\n```")

    analysis, dets = understand(fake)

    assert analysis.description == "A cup on the table."
    assert analysis.objects[0].label == "cup"
    assert analysis.evidence_ids == [dets[0].id]  # model's invented id was replaced
    assert len(completions.calls) == 2
    assert "image_url" in completions.calls[0]["messages"][0]["content"][1]
    assert "what do you see?" in completions.calls[1]["messages"][0]["content"][0]["text"]
    assert completions.calls[1]["response_format"] == {"type": "json_object"}


def test_capability_probe_failure_disables_model_vision():
    fake, completions = client(RuntimeError("model has no vision"))

    with pytest.raises(UnderstandingUnavailable):
        understand(fake)
    assert len(completions.calls) == 1  # never attempted a real analysis


def test_retries_without_response_format_when_proxy_rejects_it():
    fake, completions = client("OK", reply(), reject_response_format=True)

    analysis, _ = understand(fake)

    assert analysis.description == "A cup on the table."
    assert len(completions.calls) == 3
    assert "response_format" not in completions.calls[2]


def test_evidence_ids_drop_detector_guesses_the_model_did_not_mention():
    dets = detections() + [DetectedObject(label="tie", confidence=0.6,
                                          box=Box(x=0.4, y=0.2, w=0.1, h=0.2))]
    fake, _ = client("OK", reply())

    analysis, _ = understand(fake, dets)

    assert analysis.evidence_ids == [dets[0].id]


def test_worded_confidence_is_normalised_instead_of_failing_validation():
    fake, _ = client("OK", reply(objects=[{"label": "bus", "confidence": "high"}]))

    analysis, _ = understand(fake)

    assert analysis.objects[0].confidence == 0.9


def test_malformed_model_output_fails_closed():
    fake, _ = client("OK", "I think it is a cup.")

    with pytest.raises(ValueError):
        understand(fake)


def test_defaults_use_the_shared_client_and_model(monkeypatch):
    sentinel = object()
    monkeypatch.setattr("backend.app.vision.understanding.model_client", lambda: sentinel)
    monkeypatch.setattr("backend.app.vision.understanding.settings", SimpleNamespace(model="shared-model"))

    understanding = ModelUnderstanding()

    assert understanding.model == "shared-model"
    assert understanding._get_client() is sentinel


def test_real_clients_are_created_per_operation_not_shared_across_event_loops(monkeypatch):
    created = []
    monkeypatch.setattr("backend.app.vision.understanding.model_client",
                        lambda: created.append(object()) or created[-1])

    understanding = ModelUnderstanding()

    assert created == []  # nothing bound to a loop at construction time
    assert understanding._get_client() is not understanding._get_client()
