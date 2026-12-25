"""Saved identities are agent-decided, local, and never guess a stranger.

The fake reader keeps the suite offline: no model download, no OpenCV call and no
camera. Real engines are exercised separately when the models are present.
"""
import asyncio
import json
from datetime import datetime, timedelta, timezone

import pytest
from agents.tool_context import ToolContext

from backend.app.agent.context import CurrentFrame, LumaContext
from backend.app.agent.tools import vision_tools
from backend.app.agent.tools.base import collect_tools
from backend.app.vision.identity import (DiskIdentityStore, EnrolledSample, IdentityObservation,
                                         certainty_for, confidence_for, match_identities)
from backend.app.vision.models import Box, Frame, IdentityHint, SceneAnalysis
from backend.app.vision.retention import prune
from backend.app.vision.understanding import _prompt
from viz.graph import _identity_safe, clean_props

TOOLS = {t.name: t for t in collect_tools(vision_tools)}
NOW = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=30)


def observation(kind="person", embedding=(1.0, 0.0), *, crop=b"face-crop", species=None,
                box=None, confidence=0.95):
    return IdentityObservation(
        kind=kind, embedding=embedding, crop=crop,
        box=box or Box(x=0.4, y=0.3, w=0.2, h=0.3), confidence=confidence,
        source_width=200, source_height=200, crop_width=112, crop_height=112,
        species=species, label=kind,
        model="sface" if kind == "person" else "clip-vit-base-patch32",
        model_version="test",
    )


def sample(entity_id="person_sarah", name="Sarah", kind="person", embedding=(1.0, 0.0),
           species=None):
    return EnrolledSample(entity_id=entity_id, name=name, kind=kind,
                          sample_id=f"sample_{entity_id}", embedding=embedding, species=species)


class FakeIdentityReader:
    def __init__(self, people=None, pets=None, error=None):
        self.people = list(people or [])
        self.pets = list(pets or [])
        self.error = error
        self.calls = []

    def read(self, image, detections=None, *, kind=None):
        self.calls.append(kind)
        if self.error:
            raise self.error
        if kind == "person":
            return list(self.people)
        if kind == "pet":
            return list(self.pets)
        return self.people + self.pets


class FakeUnderstanding:
    def __init__(self, analysis=None):
        self.analysis = analysis or SceneAnalysis(description="A person is here.")
        self.calls = []

    async def understand(self, frame, image, detections=None, text_observations=None):
        self.calls.append((frame, detections, text_observations))
        return self.analysis


def run(tool, context, /, **args):
    payload = json.dumps(args)
    wrapper = ToolContext(context=context, tool_name=tool, tool_call_id="call_test",
                          tool_arguments=payload)
    raw = asyncio.run(TOOLS[tool].on_invoke_tool(wrapper, payload))
    return json.loads(raw)


def context(db=None, *, reader=None, store=None, understanding=None, detections=None):
    frame = CurrentFrame(id="f1", image=b"fake-image",
                         detections=[d.model_dump() for d in (detections or [])])
    return LumaContext(db=db, frame=frame, identity_reader=reader,
                       identity_store=store,
                       understanding=understanding or FakeUnderstanding())


def count(db, query):
    return db.read(query)[0]["n"]


# ---- matching rules -----------------------------------------------------------------------

def test_the_three_spoken_certainty_bands_are_exact():
    assert certainty_for(0.85) == "certain"
    assert certainty_for(0.84) == "fairly sure"
    assert certainty_for(0.75) == "fairly sure"
    assert certainty_for(0.74) == "not sure"


def test_similarity_maps_to_a_conservative_confidence_and_never_goes_past_099():
    assert confidence_for("person", 0.10) == 0.0          # below the same-subject floor
    assert confidence_for("person", 0.54) == pytest.approx(0.75, abs=0.001)
    assert confidence_for("person", 1.0) == 0.99
    assert confidence_for("pet", 0.0) == 0.0


def test_only_enrolled_identities_are_named_and_an_unseen_person_gets_no_match():
    enrolled = [sample(embedding=(1.0, 0.0))]

    matched = match_identities([observation(embedding=(1.0, 0.0))], enrolled)
    stranger = match_identities([observation(embedding=(0.0, 1.0))], enrolled)

    assert [m.name for m in matched] == ["Sarah"]
    assert matched[0].confidence >= 0.85
    assert stranger == []  # no generic "unknown person" is ever invented


def test_matching_is_per_kind_and_no_pet_is_matched_to_a_dog_of_another_species():
    cats = [sample(entity_id="pet_miso", name="Miso", kind="pet", embedding=(1.0, 0.0),
                   species="cat")]
    dog = observation(kind="pet", species="dog", embedding=(1.0, 0.0))
    person = observation(kind="person", embedding=(1.0, 0.0))

    assert match_identities([dog, person], cats) == []


def test_vision_prompt_lists_saved_names_but_still_forbids_guessing():
    frame = Frame(id="f1", uri="memory://frames/f1", identity_hints=[
        IdentityHint(identity_id="person_sarah", name="Sarah", kind="person",
                     confidence=0.92, certainty="certain", where="left"),
        IdentityHint(identity_id="pet_miso", name="Miso", kind="pet",
                     confidence=0.8, certainty="fairly sure", species="cat", where="right"),
    ])

    text = _prompt(frame, [], [])

    assert "Sarah (person, at left, certain)" in text
    assert "Miso (pet, at right, fairly sure, cat)" in text
    assert "never guess" in text and "If the candidate list says none" in text


# ---- observe(): identity work is opt-in and writes nothing --------------------------------

def test_plain_observe_never_runs_identity_work():
    reader = FakeIdentityReader(people=[observation()])

    result = run("observe", context(reader=reader), question="what is this?")

    assert reader.calls == []
    assert "identity_matches" not in result


def test_observe_with_recognition_passes_only_matched_names_to_the_vision_model(db):
    db.write("CREATE (e:Entity:Person {id:'person_sarah', name:'Sarah'}) "
             "CREATE (s:IdentitySample {id:'sample_sarah', entity_id:'person_sarah', "
             "kind:'person', embedding:$embedding}) "
             "CREATE (e)-[:HAS_REFERENCE]->(s)", {"embedding": [1.0, 0.0]})
    reader = FakeIdentityReader(people=[observation()])
    understanding = FakeUnderstanding()
    ctx = context(db=db, reader=reader, understanding=understanding)

    result = run("observe", ctx, question="who is this?", recognize_identity=True)

    assert reader.calls == [None]
    assert result["identity_checked"] is True
    assert result["identity_matches"] == [{
        "identity_id": "person_sarah", "name": "Sarah", "kind": "person",
        "species": None, "where": "ahead", "confidence": 0.99, "certainty": "certain",
    }]
    assert result["remembered"] == 0
    assert count(db, "MATCH (i:Image) RETURN count(i) AS n") == 0
    assert count(db, "MATCH (d:Detection) RETURN count(d) AS n") == 0
    assert understanding.calls[0][0].identity_hints[0].name == "Sarah"
    assert understanding.calls[0][0].identity_hints[0].certainty == "certain"
    assert understanding.calls[0][0].identity_hints[0].where == "ahead"


def test_an_unknown_face_returns_no_name_even_when_recognition_ran(db):
    reader = FakeIdentityReader(people=[observation(embedding=(0.0, 1.0))])
    ctx = context(db=db, reader=reader)

    result = run("observe", ctx, question="do you know this person?",
                 recognize_identity=True)

    assert result["identity_checked"] is True
    assert result["identity_matches"] == []
    assert ctx.last_observation is not None


def test_a_broken_identity_engine_degrades_to_a_plain_answer(db):
    reader = FakeIdentityReader(error=RuntimeError("model missing"))

    result = run("observe", context(db=db, reader=reader), question="who is this?",
                 recognize_identity=True)

    assert result["identity_checked"] is False
    assert result["identity_matches"] == []
    assert result["description"] == "A person is here."


# ---- enrollment: explicit, named, unambiguous -----------------------------------------------

def test_relationship_without_a_name_asks_once_and_saves_nothing(db, tmp_path):
    reader = FakeIdentityReader(people=[observation()])
    store = DiskIdentityStore(tmp_path / "identities")
    ctx = context(db=db, reader=reader, store=store)

    result = run("enroll_identity", ctx, name="my sister", kind="person")

    assert result == {"saved": False, "question": "What should I call them?"}
    assert reader.calls == []
    assert count(db, "MATCH (s:IdentitySample) RETURN count(s) AS n") == 0
    assert not (tmp_path / "identities").exists()


def test_a_generic_label_is_never_saved_as_an_identity(db, tmp_path):
    reader = FakeIdentityReader(people=[observation()])
    ctx = context(db=db, reader=reader, store=DiskIdentityStore(tmp_path / "identities"))

    result = run("enroll_identity", ctx, name="woman", kind="person")

    assert result["saved"] is False
    assert reader.calls == []
    assert count(db, "MATCH (s:IdentitySample) RETURN count(s) AS n") == 0


def test_agent_instructions_cover_self_introduction_and_recall_paraphrases():
    from backend.app.agent.luma import INSTRUCTIONS

    # Self-introduction is not limited to one wording. The examples use
    # placeholders, never a real-looking name the model could copy as a fact.
    for phrase in ("I'm [name]", "I am [name]", "my name's [name]",
                   "my name is [name]", "call me [name]", "I go by [name]"):
        assert phrase in INSTRUCTIONS
    assert 'relationship="self"' in INSTRUCTIONS
    for name in ("Asma", "Sarah", "Sam", "Omar", "Miso", "Rex"):
        assert name not in INSTRUCTIONS

    # Recall questions are not limited to one wording either.
    for phrase in ("do you know me?", "who am I?", "what's my name?",
                   "do you remember me?", "do you recognise me?"):
        assert phrase in INSTRUCTIONS

    # Introducing and asking in the same turn must enrol before answering.
    assert "enrol first" in INSTRUCTIONS


def test_introducing_yourself_saves_the_existing_self_person_and_is_recognised(db, tmp_path):
    reader = FakeIdentityReader(people=[observation()])
    ctx = context(db=db, reader=reader, store=DiskIdentityStore(tmp_path / "identities"))

    result = run("enroll_identity", ctx, name="Asma", kind="person", relationship="self")

    assert result["saved"] is True and result["relationship"] == "self"
    assert count(db, "MATCH (p:Entity:Person {id:'self', name:'Asma'}) RETURN count(p) AS n") == 1
    assert count(db, "MATCH (p:Entity:Person {name:'Me'}) RETURN count(p) AS n") == 0
    assert count(db, "MATCH (p:Entity:Person {name:'Asma'}) RETURN count(p) AS n") == 1
    assert count(db, "MATCH (:Entity {id:'self'})-[:KNOWS]->(:Person {name:'Asma'}) "
                     "RETURN count(*) AS n") == 0

    recalled = run("observe", ctx, question="do you know me?", recognize_identity=True)

    assert recalled["identity_matches"][0]["name"] == "Asma"
    assert recalled["identity_matches"][0]["certainty"] == "certain"


def test_enrolling_a_person_saves_a_protected_local_crop_and_the_relationship(db, tmp_path):
    reader = FakeIdentityReader(people=[observation(crop=b"small face crop")])
    store = DiskIdentityStore(tmp_path / "identities")
    ctx = context(db=db, reader=reader, store=store)

    result = run("enroll_identity", ctx, name="Sarah", kind="person", relationship="sister")

    assert result == {"saved": True, "name": "Sarah", "kind": "person",
                      "relationship": "sister", "samples": 1}
    rows = db.read(
        "MATCH (p:Entity:Person {name:'Sarah'})-[:HAS_REFERENCE]->(s:IdentitySample) "
        "RETURN s.id AS id, s.uri AS uri, s.kind AS kind, s.embedding AS embedding, "
        "s.protected AS protected, s.model AS model")
    assert len(rows) == 1 and rows[0]["kind"] == "person" and rows[0]["protected"] is True
    assert rows[0]["embedding"] == [1.0, 0.0] and rows[0]["model"] == "sface"
    crop = store.root / rows[0]["uri"].removeprefix("identities/")
    assert crop.read_bytes() == b"small face crop"
    assert count(db, "MATCH (:Entity {id:'self'})-[:KNOWS {relationship:'sister'}]->"
                     "(:Person {name:'Sarah'}) RETURN count(*) AS n") == 1


def test_enrolling_a_pet_stores_a_pet_and_ownership_not_a_person(db, tmp_path):
    reader = FakeIdentityReader(pets=[observation(kind="pet", species="cat", crop=b"miso crop")])
    ctx = context(db=db, reader=reader, store=DiskIdentityStore(tmp_path / "identities"))

    result = run("enroll_identity", ctx, name="Miso", kind="pet", species="cat")

    assert result["saved"] is True and result["samples"] == 1
    rows = db.read(
        "MATCH (p:Entity:Pet {name:'Miso'})-[:HAS_REFERENCE]->(s:IdentitySample) "
        "RETURN p.species AS species, s.kind AS kind, s.species AS sample_species")
    assert rows == [{"species": "cat", "kind": "pet", "sample_species": "cat"}]
    assert count(db, "MATCH (:Entity:Pet {name:'Miso'})-[:OWNED_BY]->(:Entity {id:'self'}) "
                     "RETURN count(*) AS n") == 1
    assert count(db, "MATCH (p:Entity:Person {name:'Miso'}) RETURN count(p) AS n") == 0


def test_two_visible_people_make_enrolment_ask_instead_of_guessing(db, tmp_path):
    first = observation(box=Box(x=0.1, y=0.3, w=0.2, h=0.3))
    second = observation(box=Box(x=0.6, y=0.3, w=0.2, h=0.3))
    reader = FakeIdentityReader(people=[first, second])
    ctx = context(db=db, reader=reader, store=DiskIdentityStore(tmp_path / "identities"))

    result = run("enroll_identity", ctx, name="Sarah", kind="person")

    assert result["saved"] is False and "more than one person" in result["question"]
    assert count(db, "MATCH (s:IdentitySample) RETURN count(s) AS n") == 0


def test_a_tiny_face_is_not_saved_as_a_reference(db, tmp_path):
    tiny = IdentityObservation(
        kind="person", embedding=(1.0, 0.0), crop=b"tiny", box=Box(x=0.5, y=0.5, w=0.02, h=0.02),
        confidence=0.95, source_width=20, source_height=20, crop_width=112, crop_height=112,
        label="person", model="sface", model_version="test")
    reader = FakeIdentityReader(people=[tiny])
    ctx = context(db=db, reader=reader, store=DiskIdentityStore(tmp_path / "identities"))

    result = run("enroll_identity", ctx, name="Sarah", kind="person")

    assert result["saved"] is False and "closer" in result["question"]
    assert count(db, "MATCH (s:IdentitySample) RETURN count(s) AS n") == 0


# ---- forgetting and retention ---------------------------------------------------------------

def test_forgetting_removes_samples_and_crops_but_keeps_the_person(db, tmp_path):
    store = DiskIdentityStore(tmp_path / "identities")
    reader = FakeIdentityReader(people=[observation()])
    ctx = context(db=db, reader=reader, store=store)
    run("enroll_identity", ctx, name="Sarah", kind="person", relationship="sister")
    uri = db.read("MATCH (s:IdentitySample) RETURN s.uri AS uri")[0]["uri"]
    crop = store.root / uri.removeprefix("identities/")
    assert crop.exists()

    result = run("forget_identity", ctx, name="Sarah", kind="person")

    assert result == {"forgotten": True, "name": "Sarah", "kind": "person",
                      "samples_removed": 1}
    assert not crop.exists()
    assert count(db, "MATCH (s:IdentitySample) RETURN count(s) AS n") == 0
    assert count(db, "MATCH (p:Entity:Person {name:'Sarah'}) RETURN count(p) AS n") == 1
    assert count(db, "MATCH (:Entity {id:'self'})-[:KNOWS]->(:Person {name:'Sarah'}) "
                     "RETURN count(*) AS n") == 1


def test_forgetting_someone_unknown_says_so_without_deleting_anything(db):
    result = run("forget_identity", context(db=db), name="Nobody", kind="person")

    assert result["forgotten"] is False and "don't have a saved person" in result["hint"]


def test_retention_expires_camera_frames_but_never_identity_references(db, tmp_path):
    identities = tmp_path / "identities"
    crop = identities / "person_sarah" / "sample_sarah.jpg"
    crop.parent.mkdir(parents=True)
    crop.write_bytes(b"reference")
    db.write("CREATE (e:Entity:Person {id:'person_sarah', name:'Sarah'}) "
             "CREATE (s:IdentitySample {id:'sample_sarah', entity_id:'person_sarah', "
             "kind:'person', uri:'identities/person_sarah/sample_sarah.jpg', "
             "embedding:$embedding, created_at:$at}) "
             "CREATE (e)-[:HAS_REFERENCE]->(s)", {"embedding": [1.0, 0.0], "at": OLD})

    result = prune(db, tmp_path / "frames", now=NOW)

    assert result.images == 0 and result.detections == 0
    assert crop.read_bytes() == b"reference"
    assert count(db, "MATCH (s:IdentitySample) RETURN count(s) AS n") == 1


# ---- the viewer never receives a vector or a crop path --------------------------------------

def test_identity_sample_properties_are_redacted_for_the_browser():
    labels = ["Entity", "IdentitySample"]
    props = clean_props({"id": "sample_sarah", "uri": "identities/person_sarah/sample.jpg",
                         "embedding": [0.1, 0.2, 0.3], "label": "reference photo"})

    safe = _identity_safe(labels, props)

    assert "uri" not in safe and "embedding" not in safe
    assert safe["label"] == "reference photo"
