# Luma graph schema

Two ideas: **layers** (what is locked vs. extensible) and **perception expires, memory doesn't**.

| Layer | Node labels | Lifetime | Agent can create? |
|---|---|---|---|
| Media | `Session`, `Image`, `AudioClip`, `TextBlock` | days (TTL) | no |
| Perception | `Detection`, `Utterance` | hours (TTL) | no |
| World: things | `:Entity` + `Person`, `Object`, `Place`, `Document`, `Medication` | permanent | yes, via the registry |
| World: events | `:Event` + `Sighting`, `Memory`, `Appointment`, `Reminder` | permanent | yes, via the registry |
| Registry | `EntityType` | permanent | `define_type` only |

Persistent nodes carry the base label `:Entity`; durable *events* carry `:Event`. Generic
queries use the base label; specific ones use the second label (`:Entity:Object`).

## Flow
```
Image -CONTAINS-> Detection -SIGHTING_OF-> Entity            (working memory, pruned)
Detection -ON|INSIDE|NEAR|LEFT_OF-> Detection                (geometry, from boxes)
Sighting -OF-> Entity, -IN-> Place, -EVIDENCE-> Image       (long-term, kept)
Sighting -WITH-> Person                                   (who was there)
Utterance/TextBlock -MENTIONS-> Entity ; Memory -ABOUT-> Entity
Appointment -WITH-> Person, -AT-> Place ; Reminder -ABOUT-> Appointment|Medication|...
Person -KNOWS {relationship}-> Person ; Object -OWNED_BY-> Person
Document -HAS_TEXT-> TextBlock ; Document -DESCRIBES-> Medication
Image -HAS_TEXT-> TextBlock                         (OCR evidence, only on remembered frames)
```

## Conventions
- Every node has a string `id`. Timestamps are datetimes (`at`, `captured_at`, `created_at`, `start`, `due`).
- Embeddings live in `embedding` (list of floats) on `Detection`, `Image`, `TextBlock`, `Entity`.
- Binary media stays on disk; the graph stores only `uri`.
- Agent-defined types go through `define_type()`: names are normalised (PascalCase labels,
  UPPER_SNAKE relationships), exact matches are reused, near-duplicates are flagged (threshold 0.8).
- Agent-authored Cypher runs on a read-only connection; writes only go through tools.

## Retention

- Raw frame bytes (`frames/...`): 48 hours. The `Image` node keeps its id but
  loses `uri` and gains `raw_expired_at`.
- `Image` and `Detection` nodes: 7 days. Deleting an `Image` removes its
  `EVIDENCE` edges but never the `Sighting` nodes they supported.
- `TextBlock`: 7 days, or 30 days when linked from a `Document` by `HAS_TEXT`.
- `Entity` and `Event` nodes, including `Sighting`, are durable until forgotten.
- Run `.venv/bin/python -m backend.app.cli prune` to apply these rules.