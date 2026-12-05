"""Local, agent-decided visual identity support.

People use YuNet + SFace face embeddings; pets use CLIP reference-image
similarity. Both run locally. Nothing here is a user-facing recognition mode:
the agent decides when to enrol, recognise or forget.
"""
from backend.app.vision.identity.matcher import (certainty_for, confidence_for,
                                                match_identities)
from backend.app.vision.identity.models import (EnrolledSample, IdentityMatch,
                                               IdentityObservation)
from backend.app.vision.identity.reader import IdentityReader, LocalIdentityReader
from backend.app.vision.identity.store import (DiskIdentityStore, IdentityStore,
                                              get_identity_store)

__all__ = [
    "DiskIdentityStore", "EnrolledSample", "IdentityMatch", "IdentityObservation",
    "IdentityReader", "IdentityStore", "LocalIdentityReader", "certainty_for",
    "confidence_for", "get_identity_store", "match_identities",
]
