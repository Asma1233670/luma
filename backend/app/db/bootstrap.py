"""Create constraints, indexes and built-in types. Safe to run on every startup."""
from datetime import datetime, timezone
from pathlib import Path

from .client import LumaDB
from .registry import seed_builtin_types

SCHEMA_FILE = Path(__file__).parent / "schema" / "bootstrap.cypher"
# Nodes that carry embeddings -> vector index names and their default sizes.
VECTOR_TARGETS = {"Detection": "detection_embedding", "Image": "image_embedding",
                  "TextBlock": "textblock_embedding", "Entity": "entity_embedding"}
DEFAULT_VECTOR_DIMS = {"Detection": 512, "Image": 512, "TextBlock": 384, "Entity": 384}
# Marker node so we only rebuild vector indexes when the dimensions actually change.
META_ID = "vector_dimensions"


def _statements(text: str) -> list[str]:
    lines = [ln for ln in text.splitlines() if not ln.strip().startswith("//")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


def _resolve_dims(embed_dim: int | dict[str, int] | None) -> dict[str, int]:
    """embed_dim: An int applies to every label (legacy); a dict overrides selected labels."""
    dims = dict(DEFAULT_VECTOR_DIMS)
    if isinstance(embed_dim, dict):
        dims.update(embed_dim)
    elif embed_dim is not None:
        dims = {label: embed_dim for label in dims}
    for label, dim in dims.items():
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise ValueError(f"embedding dimension for {label} must be a positive int")
    return dims


def _stored_dims(db: LumaDB) -> dict[str, int]:
    rows = db.read("MATCH (m:Meta {id:$id}) RETURN m.dims AS dims", {"id": META_ID})
    if not rows:
        return {}
    out = {}
    for entry in rows[0]["dims"] or []:
        label, _, value = str(entry).partition(":")
        if label in VECTOR_TARGETS and value.isdigit():
            out[label] = int(value)
    return out


def bootstrap(db: LumaDB, embed_dim: int | dict[str, int] | None = None) -> None:
    """Create constraints, indexes, vector indexes and built-in types.

    Pass an int to give every label the same embedding size, or a dict such as
    settings.embed_dims for per-label embedding sizes. Vector indexes are rebuilt only when the
    stored dimensions differ, so ordinary startups stay cheap.
    """
    dims = _resolve_dims(embed_dim)
    for stmt in _statements(SCHEMA_FILE.read_text()):
        db.write(stmt)

    pairs = [f"{label}:{dims[label]}" for label in sorted(VECTOR_TARGETS)]
    if _stored_dims(db) != dims:
        for index in VECTOR_TARGETS.values():
            db.write(f"DROP INDEX {index} IF EXISTS")
        db.write("MERGE (m:Meta {id:$id}) SET m.dims=$dims, m.updated_at=$now",
                 {"id": META_ID, "dims": pairs, "now": datetime.now(timezone.utc)})

    for label, index in VECTOR_TARGETS.items():  # constants + validated ints only
        db.write(
            f"CREATE VECTOR INDEX {index} IF NOT EXISTS FOR (n:{label}) ON (n.embedding) "
            f"OPTIONS {{indexConfig: {{`vector.dimensions`: {dims[label]}, "
            f"`vector.similarity_function`: 'cosine'}}}}"
        )
    seed_builtin_types(db)
