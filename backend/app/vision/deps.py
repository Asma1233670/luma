"""Dependency seams: the API never constructs heavy objects itself."""
from __future__ import annotations

from functools import lru_cache

from backend.app.config import settings
from backend.app.db.bootstrap import bootstrap
from backend.app.db.client import LumaDB
from backend.app.vision.understanding import FrameUnderstanding, ModelUnderstanding
from backend.app.vision.detection.detector import Detector, YoloDetector
from backend.app.vision.ocr.rapid import RapidTextReader
from backend.app.vision.ocr.reader import TextReader
from backend.app.vision.perception import DeterministicPerception, Perception
from backend.app.vision.store import DiskFrameStore, FrameStore
from backend.app.vision.identity.reader import IdentityReader, LocalIdentityReader
from backend.app.vision.identity.store import DiskIdentityStore, IdentityStore


@lru_cache(maxsize=1)
def get_detector() -> Detector:
    return YoloDetector()


@lru_cache(maxsize=1)
def get_db() -> LumaDB:
    db = LumaDB(settings.db_path)
    bootstrap(db, settings.embed_dims)
    return db


def get_frame_store() -> FrameStore:
    return DiskFrameStore(settings.frames_dir)


@lru_cache(maxsize=1)
def get_understanding() -> FrameUnderstanding:
    return ModelUnderstanding()


@lru_cache(maxsize=1)
def get_text_reader() -> TextReader:
    return RapidTextReader()


@lru_cache(maxsize=1)
def get_identity_reader() -> IdentityReader:
    return LocalIdentityReader()


@lru_cache(maxsize=1)
def get_identity_store() -> IdentityStore:
    return DiskIdentityStore(settings.identities_dir)


def get_perception() -> Perception:
    return DeterministicPerception(get_detector(), get_understanding())
