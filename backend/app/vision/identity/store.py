"""Reference-crop storage: small files outside the expiring frame directory."""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Protocol

from backend.app.config import settings

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


class IdentityStore(Protocol):
    def save(self, data: bytes, entity_id: str, sample_id: str, suffix: str = ".jpg") -> str:
        """Store a reference crop and return a media-root-relative URI."""

    def delete(self, uri: str | None) -> None:
        """Remove a stored reference crop, if it exists."""


class DiskIdentityStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _path(self, entity_id: str, sample_id: str, suffix: str) -> Path:
        if not _SAFE_ID.match(entity_id) or not _SAFE_ID.match(sample_id):
            raise ValueError("Invalid identity id.")
        if suffix not in (".jpg", ".jpeg", ".png"):
            raise ValueError("Unsupported identity crop format.")
        return self.root / entity_id / f"{sample_id}{suffix}"

    def save(self, data: bytes, entity_id: str, sample_id: str, suffix: str = ".jpg") -> str:
        target = self._path(entity_id, sample_id, suffix)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        for path, mode in ((target.parent, 0o700), (target, 0o600)):
            try:
                os.chmod(path, mode)
            except OSError:  # some filesystems (WSL/Windows mounts) ignore modes
                pass
        return f"identities/{target.relative_to(self.root).as_posix()}"

    def delete(self, uri: str | None) -> None:
        if not uri or not uri.startswith("identities/"):
            return
        root = self.root.resolve()
        path = (self.root / uri[len("identities/"):]).resolve()
        if not path.is_relative_to(root):
            return
        path.unlink(missing_ok=True)
        try:
            path.parent.rmdir()
        except OSError:
            pass


def get_identity_store() -> IdentityStore:
    return DiskIdentityStore(settings.identities_dir)
