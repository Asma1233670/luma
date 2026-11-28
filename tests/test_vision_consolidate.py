"""Only confident scene facts become durable memory, and they cite their frame."""
from datetime import datetime, timezone

from backend.app.vision.consolidate import consolidate
from backend.app.vision.models import Frame, MemoryCandidate, SceneAnalysis

WHEN = datetime(2026, 11, 28, 10, 0, tzinfo=timezone.utc)


def frame():
    return Frame(id="img1", uri="memory://frames/img1", captured_at=WHEN)


def analysis(candidates):
    return SceneAnalysis(description="A mug on the table.", memories=candidates)


def candidate(confidence, **overrides):
    data = dict(kind="sighting", text="My mug is on the kitchen table", thing="mug",
                place="kitchen table", context="on the table", confidence=confidence)
    data.update(overrides)
    return MemoryCandidate(**data)


def image(db):
    db.write("CREATE (i:Image {id:'img1', uri:'frames/x.jpg', captured_at:$when})", {"when": WHEN})


def test_high_confidence_fact_is_stored_with_evidence_place_and_time(db):
    image(db)
    result = consolidate(db, analysis([candidate(0.91)]), frame())

    assert len(result.stored) == 1 and result.hedges == [] and result.questions == []
    row = db.read(
        "MATCH (s:Sighting)-[:OF]->(e:Entity:Object {name:'mug'}) "
        "MATCH (s)-[:IN]->(p:Entity:Place {name:'kitchen table'}) "
        "MATCH (s)-[:EVIDENCE]->(i:Image {id:'img1'}) "
        "RETURN s.confidence AS confidence, s.at AS at, s.context AS context"
    )[0]
    assert row["confidence"] == 0.91 and row["at"] == WHEN and row["context"] == "on the table"


def test_mid_confidence_is_stored_but_marked_for_a_light_hedge(db):
    image(db)
    result = consolidate(db, analysis([candidate(0.8)]), frame())

    assert len(result.stored) == 1
    assert result.hedges == ["I think that's mug."]
    assert db.read("MATCH (s:Sighting) RETURN count(s) AS n")[0]["n"] == 1


def test_low_confidence_is_a_question_and_is_never_stored(db):
    image(db)
    result = consolidate(db, analysis([candidate(0.6, thing="glasses", place="the kitchen")]), frame())

    assert result.stored == [] and result.questions == ["Was that glasses in the kitchen?"]
    assert db.read("MATCH (s:Sighting) RETURN count(s) AS n")[0]["n"] == 0


def test_person_candidate_uses_the_person_entity_type(db):
    image(db)
    result = consolidate(db, analysis([
        candidate(0.9, kind="person", thing="Sarah", place=None, text="Sarah is here"),
    ]), frame())

    assert result.stored[0]["thing"] == "Sarah"
    assert db.read("MATCH (:Sighting)-[:OF]->(:Entity:Person {name:'Sarah'}) RETURN count(*) AS n")[0]["n"] == 1


def test_plain_text_fallback_still_grounds_the_fact(db):
    image(db)
    result = consolidate(db, analysis([
        MemoryCandidate(kind="sighting", text="A blue mug on the desk", confidence=0.95),
    ]), frame())

    assert result.stored[0]["thing"] == "A blue mug on the desk"


def test_uncertain_plain_text_fallback_asks_one_short_question(db):
    image(db)
    result = consolidate(db, analysis([
        MemoryCandidate(kind="sighting", text="The mug is on the desk", confidence=0.6),
    ]), frame())

    assert result.questions == ["Was I right about that?"]
    assert result.stored == []


def test_unsupported_kinds_are_not_turned_into_fake_sightings(db):
    image(db)
    result = consolidate(db, analysis([
        candidate(0.95, kind="reminder", thing="call Dad", place=None, text="Call Dad"),
        candidate(0.95, kind="other", thing="a nice day", place=None, text="It is a nice day"),
    ]), frame())

    assert result.stored == [] and result.questions == [] and result.hedges == []
    assert db.read("MATCH (s:Sighting) RETURN count(s) AS n")[0]["n"] == 0


def test_document_candidate_becomes_a_document_entity(db):
    image(db)
    result = consolidate(db, analysis([
        candidate(0.9, kind="document", thing="medicine label", place=None,
                  text="A medicine label on the counter"),
    ]), frame())

    assert result.stored[0]["thing"] == "medicine label"
    assert db.read("MATCH (:Sighting)-[:OF]->(:Entity:Document {name:'medicine label'}) "
                   "RETURN count(*) AS n")[0]["n"] == 1
