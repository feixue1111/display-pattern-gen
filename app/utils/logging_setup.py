"""Logging configuration.

Writes to ``<app data>/logs/app.log`` with a 5-file rotating handler and
records a parameter snapshot alongside every substantive action so that any
problem can be reproduced later from the logs alone.
"""

from __future__ import annotations

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Any

from app.utils import paths

_LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MAX_BYTES = 5 * 1024 * 1024
_BACKUP_COUNT = 5

_configured = False


def setup_logging(level: int = logging.INFO, *, console: bool = True) -> Path:
    """Install the root logging handlers.  Safe to call more than once."""
    global _configured
    log_file = paths.logs_dir() / "app.log"

    if _configured:
        return log_file

    try:
        paths.ensure_dir(log_file.parent)
        file_handler: logging.Handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=_MAX_BYTES,
            backupCount=_BACKUP_COUNT,
            encoding="utf-8",
        )
    except OSError:
        # A read-only or missing user directory must never prevent the app
        # from starting; fall back to console-only logging.
        file_handler = logging.NullHandler()

    formatter = logging.Formatter(_LOG_FORMAT, _DATE_FORMAT)
    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(file_handler)

    if console and sys.stderr is not None:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(formatter)
        root.addHandler(stream)

    _configured = True
    logging.getLogger(__name__).info(
        "logging initialised, file=%s level=%s", log_file, logging.getLevelName(level)
    )
    return log_file


def snapshot(logger: logging.Logger, label: str, params: dict[str, Any]) -> None:
    """Log a compact, reproducible parameter snapshot."""
    parts = []
    for key in sorted(params):
        value = params[key]
        if isinstance(value, float):
            parts.append(f"{key}={value!r}")
        else:
            parts.append(f"{key}={value}")
    logger.info("%s | %s", label, " ".join(parts))
