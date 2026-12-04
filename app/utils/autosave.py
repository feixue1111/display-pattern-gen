"""Crash-recovery autosave (M6, FR-6).

Every 60 seconds — and on close — the current project is written to a draft
file under the user cache directory.  If the application is killed rather
than closed, the draft survives and is offered for recovery on next start.

The draft is deliberately *not* the project file: it never overwrites the
user's work and is deleted once a real save happens.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from app.core.config import ProjectConfig
from app.io.project_io import loads_project
from app.utils import paths

logger = logging.getLogger(__name__)

DRAFT_NAME = "recovery_draft.json"
META_NAME = "recovery_draft.meta.json"
#: Autosave cadence required by the specification.
AUTOSAVE_INTERVAL_MS = 60_000
#: Drafts older than this are ignored (the user has clearly moved on).
MAX_DRAFT_AGE_S = 7 * 24 * 3600


@dataclass
class DraftInfo:
    """What a recovered draft contains and when it was written."""

    path: Path
    saved_at: float
    project_name: str
    layer_count: int
    resolution: tuple[int, int]

    @property
    def age_seconds(self) -> float:
        return max(0.0, time.time() - self.saved_at)

    def describe(self) -> str:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.saved_at))
        return (
            f"{self.project_name} · {self.resolution[0]}×{self.resolution[1]} · "
            f"{self.layer_count} 个图层 · {stamp}"
        )


def draft_path() -> Path:
    return paths.cache_dir() / DRAFT_NAME


def _meta_path() -> Path:
    return paths.cache_dir() / META_NAME


def save_draft(config: ProjectConfig, project_name: str = "未命名工程") -> Path:
    """Write the recovery draft atomically."""
    target = draft_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(config.to_dict(), ensure_ascii=False)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(payload, encoding="utf-8")
        temporary.replace(target)

        meta = {
            "saved_at": time.time(),
            "project_name": project_name,
            "layer_count": len(config.layers),
            "width": config.resolution.width,
            "height": config.resolution.height,
        }
        _meta_path().write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
    except OSError:
        # Autosave must never take the application down; log and move on.
        logger.warning("autosave failed", exc_info=True)
    return target


def has_draft() -> bool:
    return draft_path().exists()


def load_draft() -> tuple[ProjectConfig, DraftInfo] | None:
    """Return the draft and its metadata, or ``None`` when absent/stale."""
    target = draft_path()
    if not target.exists():
        return None

    try:
        stat = target.stat()
        modified = stat.st_mtime
        saved_at = modified
        name = "未命名工程"
        layers = 0
        width = height = 0

        meta_file = _meta_path()
        if meta_file.exists():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                saved_at = float(meta.get("saved_at", modified))
                name = str(meta.get("project_name", name))
                layers = int(meta.get("layer_count", 0))
                width = int(meta.get("width", 0))
                height = int(meta.get("height", 0))
            except (ValueError, json.JSONDecodeError):
                logger.warning("recovery metadata unreadable; using file mtime")

        if time.time() - saved_at > MAX_DRAFT_AGE_S:
            logger.info("ignoring stale recovery draft")
            return None

        config = loads_project(target.read_text(encoding="utf-8"))
        if not width or not height:
            width = config.resolution.width
            height = config.resolution.height
        if not layers:
            layers = len(config.layers)

        info = DraftInfo(
            path=target,
            saved_at=saved_at,
            project_name=name,
            layer_count=layers,
            resolution=(width, height),
        )
        return config, info
    except (OSError, ValueError, json.JSONDecodeError):
        logger.warning("recovery draft unreadable", exc_info=True)
        return None


def discard_draft() -> None:
    """Remove the draft; called after a successful real save."""
    for path in (draft_path(), _meta_path()):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("could not remove draft %s", path)
