"""Shared colour-pair widgets for the two-tone patterns (V1.7).

`bars`, `checkerboard` and `gray_steps` each expose one or two colours that a
user must be able to set per channel.  Rather than three bespoke forms, this
module provides:

* :class:`ColourPair` — one colour: grey shortcut spin + link toggle + three
  channel rows, matching the Solid/Window wording;
* :class:`TwoColourForm` — a base form for patterns with a "value A / value B"
  pair;
* :class:`RampPair` — start/stop colour pair, used by the step wedge.

All of them emit ``valueChanged`` and expose ``values()`` / ``set_values()``.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFormLayout,
    QGroupBox,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import max_value
from app.ui.i18n import tr
from app.ui.rgb_forms import ChannelRow


class ColourPair(QWidget):
    """One colour: grey shortcut, link toggle, and three channel rows."""

    valueChanged = Signal()

    def __init__(
        self,
        prefix: str,
        grey_key: str,
        title_key: str,
        *,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._prefix = prefix
        self._grey_key = grey_key
        self._updating = False
        self._bit_depth = 8

        self.link_check = QCheckBox(tr(f"param.{prefix}_link"), self)
        self.link_check.setChecked(True)
        self.link_check.setToolTip(tr("param.channel_link.tooltip"))

        self.grey_row = ChannelRow(tr(title_key), 0, 255, self)
        self.grey_row.valueChanged.connect(self._on_grey_changed)

        self.channels_box = QGroupBox(tr("rgb.channels"), self)
        channel_layout = QVBoxLayout(self.channels_box)
        channel_layout.setContentsMargins(0, 2, 0, 2)
        self.rows = {
            "r": ChannelRow("R", 0, 255, self),
            "g": ChannelRow("G", 0, 255, self),
            "b": ChannelRow("B", 0, 255, self),
        }
        for suffix in ("r", "g", "b"):
            row = self.rows[suffix]
            channel_layout.addWidget(row)
            row.valueChanged.connect(self._on_channel_changed)
        self.channels_box.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.grey_row)
        layout.addWidget(self.link_check)
        layout.addWidget(self.channels_box)

        self.link_check.toggled.connect(self._on_link_toggled)

    # -- state -------------------------------------------------------------

    def configure(self, bit_depth: int) -> None:
        self._bit_depth = bit_depth
        top = max_value(bit_depth)
        for row in (self.grey_row, *self.rows.values()):
            row.set_top(top)

    def _apply_visibility(self) -> None:
        self.channels_box.setVisible(not self.link_check.isChecked())

    def _on_link_toggled(self, checked: bool) -> None:
        self._updating = True
        try:
            if checked:
                value = self.grey_row.value()
                for row in self.rows.values():
                    row.set_value(value)
        finally:
            self._updating = False
        self._apply_visibility()
        if not self._updating:
            self.valueChanged.emit()

    def _on_grey_changed(self, value: int) -> None:
        if self._updating:
            return
        if self.link_check.isChecked():
            self._updating = True
            try:
                for row in self.rows.values():
                    row.set_value(value)
            finally:
                self._updating = False
        self.valueChanged.emit()

    def _on_channel_changed(self, value: int) -> None:
        if self._updating:
            return
        if self.link_check.isChecked():
            self._updating = True
            try:
                for row in self.rows.values():
                    if row is not self.sender():
                        row.set_value(value)
                self.grey_row.set_value(value)
            finally:
                self._updating = False
        self.valueChanged.emit()

    # -- values -------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        linked = self.link_check.isChecked()
        grey = self.grey_row.value()
        out: dict[str, Any] = {
            self._grey_key: grey,
            f"{self._prefix}_link": linked,
        }
        for suffix in ("r", "g", "b"):
            out[f"{self._prefix}_{suffix}"] = (
                grey if linked else self.rows[suffix].value()
            )
        return out

    def set_values(self, params: dict[str, Any]) -> None:
        self._updating = True
        try:
            self.link_check.setChecked(bool(params.get(f"{self._prefix}_link", True)))
            grey = int(params.get(self._grey_key, 0))
            self.grey_row.set_value(grey)
            for suffix in ("r", "g", "b"):
                self.rows[suffix].set_value(
                    int(params.get(f"{self._prefix}_{suffix}", grey))
                )
        finally:
            self._updating = False
        self._apply_visibility()


class TwoColourForm(QWidget):
    """Base form body for a pattern with two colours (A and B)."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bit_depth = 8
        self.colour_a = ColourPair("a", "value_a", "param.value_a", parent=self)
        self.colour_b = ColourPair("b", "value_b", "param.value_b", parent=self)
        for pair in (self.colour_a, self.colour_b):
            pair.valueChanged.connect(self.valueChanged)

        self._extra_form = QFormLayout()
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(6)
        self._layout.addLayout(self._extra_form)

        box_a = QGroupBox(tr("param.value_a"), self)
        box_a.setLayout(_wrap(self.colour_a))
        box_b = QGroupBox(tr("param.value_b"), self)
        box_b.setLayout(_wrap(self.colour_b))
        self._layout.addWidget(box_a)
        self._layout.addWidget(box_b)
        self.setMinimumHeight(520)

    def configure(self, bit_depth: int) -> None:
        self._bit_depth = bit_depth
        self.colour_a.configure(bit_depth)
        self.colour_b.configure(bit_depth)

    def refresh_visibility(self) -> None:
        self.colour_a._apply_visibility()
        self.colour_b._apply_visibility()

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out.update(self.colour_a.values())
        out.update(self.colour_b.values())
        out.update(self._extra_values())
        return out

    def set_values(self, params: dict[str, Any]) -> None:
        self.colour_a.set_values(params)
        self.colour_b.set_values(params)
        self._extra_set_values(params)

    def _extra_values(self) -> dict[str, Any]:
        return {}

    def _extra_set_values(self, params: dict[str, Any]) -> None:
        return

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth)


class RampPair(QWidget):
    """Start/stop colours for the grey-step wedge."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bit_depth = 8
        self.start = ColourPair("start", "start", "param.start_value", parent=self)
        self.stop = ColourPair("stop", "stop", "param.stop_value", parent=self)
        for pair in (self.start, self.stop):
            pair.valueChanged.connect(self.valueChanged)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        box_start = QGroupBox(tr("param.start_value"), self)
        box_start.setLayout(_wrap(self.start))
        box_stop = QGroupBox(tr("param.stop_value"), self)
        box_stop.setLayout(_wrap(self.stop))
        layout.addWidget(box_start)
        layout.addWidget(box_stop)

    def configure(self, bit_depth: int) -> None:
        self._bit_depth = bit_depth
        self.start.configure(bit_depth)
        self.stop.configure(bit_depth)

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        out.update(self.start.values())
        out.update(self.stop.values())
        return out

    def set_values(self, params: dict[str, Any]) -> None:
        self.start.set_values(params)
        self.stop.set_values(params)

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth)


def _wrap(widget: QWidget) -> QVBoxLayout:
    layout = QVBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(widget)
    return layout
