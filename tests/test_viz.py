import json
from datetime import datetime, timezone

import pytest

from app.agent.tools.graph_tools import ensure_entity, insert_node, link_known
from app.agent.tools.memory_tools import upsert_person
from viz.graph import classify, clean_value, display_name, read_graph


@pytest.fixture
def populated(db):
    """A small but realistic memory: a sister, glasses seen in the kitchen, an appointment."""
    sara = upsert_person(db, "Sara", relationship="sister", phone="555-0100")["person"]
    glasses = ensure_entity(db, "Object", "glasses")
    kitchen = ensure_entity(db, "Place", "kitchen")
    s = insert_node(db, "Sighting", "Event", "glasses seen",
                    {"at": datetime(2026, 11, 21, 8, 14, tzinfo=timezone.utc), "context": "on the table"})
    link_known(db, s["id"], "Event", "OF", glasses["id"], "Entity")
    link_known(db, s["id"], "Event", "IN", kitchen["id"], "Entity")
    link_known(db, s["id"], "Event", "WITH", sara["id"], "Entity")
    return db


def test_classify():
    assert classify(["Entity", "Person"]) == ("Person", "entity")
    assert classify(["Event", "Sighting"]) == ("Sighting", "event")
    assert classify(["EntityType"]) == ("EntityType", "registry")
    assert classify(["Image"]) == ("Image", "media")
    assert classify(["Detection"]) == ("Detection", "perception")
    assert classify(["Entity", "Vehicle"]) == ("Vehicle", "entity")     # agent-defined types work too
    assert classify([]) == ("Unlabeled", "other")


def test_display_names():
    assert display_name("Person", {"name": "Sara"}) == "Sara"
    assert display_name("Reminder", {"text": "Take ibuprofen twice daily with plenty of water after eating"}).endswith("…")
    assert display_name("Thing", {}) == "Thing"


def test_values_are_json_safe_and_embeddings_are_hidden():
    assert clean_value("embedding", [0.1] * 512) == "[512 numbers, hidden]"
    assert clean_value("at", datetime(2026, 11, 21, 8, 14, tzinfo=timezone.utc)) == "2026-11-21T08:14:00+00:00"
    assert len(clean_value("text", "x" * 5000)) <= 600
    json.dumps(clean_value("odd", object()))                              # anything unusual becomes text


def test_read_graph_returns_the_memory(populated):
    g = read_graph(populated.path)
    by_name = {n["name"]: n for n in g["nodes"]}
    assert by_name["Sara"]["layer"] == "entity" and by_name["Sara"]["props"]["phone"] == "555-0100"
    assert by_name["glasses seen"]["layer"] == "event"
    assert by_name["glasses seen"]["props"]["at"] == "2026-11-21T08:14:00+00:00"
    types = sorted(e["type"] for e in g["edges"])
    assert types == ["IN", "KNOWS", "OF", "WITH"]
    ids = {n["id"] for n in g["nodes"]}
    assert all(e["from"] in ids and e["to"] in ids for e in g["edges"])
    assert g["stats"]["truncated"] is False
    json.dumps(g)                                                          # the whole snapshot is JSON-serialisable


def test_reading_works_while_the_app_holds_the_writer(populated):
    # `populated` still has its writer open and never flushed: the viewer must still see everything
    assert any(n["name"] == "Sara" for n in read_graph(populated.path)["nodes"])


def test_viewer_cannot_modify_the_database(populated):
    before = read_graph(populated.path)["stats"]["nodes"]
    read_graph(populated.path)
    assert read_graph(populated.path)["stats"]["nodes"] == before


def test_big_graphs_keep_the_meaningful_layers(populated):
    g = read_graph(populated.path, max_nodes=5)      # the sample has exactly 5 world nodes (4 things + 1 event)
    assert g["stats"]["truncated"] and g["stats"]["nodes"] == 5 and g["stats"]["total_nodes"] > 5
    assert {n["layer"] for n in g["nodes"]} == {"entity", "event"}         # registry/media/perception are dropped first
