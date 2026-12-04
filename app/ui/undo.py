"""Undo / redo for the main window (FR-7, M4).

A command-based stack that snapshots whole project configurations.  Snapshot
undo is chosen deliberately: the configuration is small (a few hundred bytes
for typical projects), and it covers *every* parameter change and
per-pixel edit uniformly, instead of needing a hand-written inverse for each
of the twenty-odd mutable fields.  The depth default of 100 exceeds the
required 50.

Coalescing keeps a drag from filling the stack: consecutive edits of the same
field within a short window merge into one entry.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

from app.core.config import ProjectConfig

logger = logging.getLogger(__name__)

DEFAULT_DEPTH = 100
#: Two same-field edits closer together than this merge into one step.
COALESCE_WINDOW_S = 0.8


@dataclass
class UndoEntry:
    """One restorable state."""

    config: ProjectConfig
    label: str
    timestamp: float


class UndoStack:
    """Bounded snapshot stack with optional coalescing."""

    def __init__(self, depth: int = DEFAULT_DEPTH) -> None:
        self._depth = max(1, depth)
        self._undo: list[UndoEntry] = []
        self._redo: list[UndoEntry] = []
        self._last_label: str | None = None
        self._last_time: float = 0.0
        self._listeners: list[Callable[[], None]] = []

    # -- notification ------------------------------------------------------

    def add_listener(self, callback: Callable[[], None]) -> None:
        self._listeners.append(callback)

    def _notify(self) -> None:
        for callback in self._listeners:
            callback()

    # -- stack operations --------------------------------------------------

    def push(self, config: ProjectConfig, label: str = "") -> None:
        """Record *config* as a restorable state.

        Called *before* applying a change, so the recorded state is the one to
        return to.  Repeated pushes with the same label inside the coalescing
        window are ignored.
        """
        now = time.monotonic()
        if (
            label
            and label == self._last_label
            and now - self._last_time < COALESCE_WINDOW_S
        ):
            self._last_time = now
            return

        self._undo.append(
            UndoEntry(config=config.clone(), label=label, timestamp=now)
        )
        if len(self._undo) > self._depth:
            self._undo.pop(0)
        self._redo.clear()
        self._last_label = label
        self._last_time = now
        self._notify()

    def undo(self, current: ProjectConfig) -> ProjectConfig | None:
        """Return the previous state, pushing *current* onto the redo stack."""
        if not self._undo:
            return None
        entry = self._undo.pop()
        self._redo.append(
            UndoEntry(config=current.clone(), label=entry.label, timestamp=time.monotonic())
        )
        self._last_label = None
        self._notify()
        return entry.config

    def redo(self, current: ProjectConfig) -> ProjectConfig | None:
        """Return the next state, pushing *current* back onto the undo stack."""
        if not self._redo:
            return None
        entry = self._redo.pop()
        self._undo.append(
            UndoEntry(config=current.clone(), label=entry.label, timestamp=time.monotonic())
        )
        self._last_label = None
        self._notify()
        return entry.config

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self._last_label = None
        self._notify()

    # -- introspection -----------------------------------------------------

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def depth(self) -> int:
        return self._depth

    def undo_label(self) -> str:
        return self._undo[-1].label if self._undo else ""

    def redo_label(self) -> str:
        return self._redo[-1].label if self._redo else ""

    def __len__(self) -> int:
        return len(self._undo)
