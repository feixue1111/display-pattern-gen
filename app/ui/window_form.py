"""Bespoke parameter form for the Window pattern (V1.6, FR-X4).

This is the piece V1.5 was missing: the Window pattern previously rendered
through the generic :class:`~app.ui.param_form.ParamForm`, which only knows how
to lay out primitive widgets.  Everything new — content mode, R/G/B, the
per-pixel editor entry point, the tiling group — lives here.

Reuse rather than duplication:

* channel rows come from :class:`app.ui.rgb_forms.ChannelRow`;
* the per-pixel editor is :class:`app.ui.patch_editor.PatchEditorDialog`,
  driven through composition with the window's content wrapped as a
  :class:`~app.core.patch.Patch`;
* tiling reuses nothing of ``rule_form`` because that form is bound to patch
  storage, but the widgets mirror its layout so both look the same.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import max_value
from app.core.patch import Patch
from app.core.patterns.window_content import (
    overrides_from_dict,
    overrides_to_dict,
)
from app.core.pixel_overrides import OverrideMap
from app.ui.i18n import tr
from app.ui.patch_editor import PatchEditorDialog
from app.ui.rgb_forms import ChannelRow

logger = logging.getLogger(__name__)


class WindowForm(QWidget):
    """Window pattern parameters: content, per-pixel editing and tiling."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating = False
        self._bit_depth = 8
        self._color_mode = "rgb"
        self._overrides = OverrideMap()

        # ---- geometry ----------------------------------------------------
        self.x_spin = self._spin(0, 8191, 0)
        self.y_spin = self._spin(0, 8191, 0)
        self.w_spin = self._spin(1, 8192, 1)
        self.h_spin = self._spin(1, 8192, 1)

        # ---- content -----------------------------------------------------
        self.mode_combo = QComboBox(self)
        self.mode_combo.setMinimumWidth(120)
        self.mode_combo.addItem(tr("window_content.const"), "const")
        self.mode_combo.addItem(tr("window_content.pixel_edit"), "pixel_edit")

        self.link_check = QCheckBox(tr("rgb.sync"), self)
        self.link_check.setChecked(True)
        self.link_check.setToolTip(tr("rgb.sync.tooltip"))

        self.grey_row = ChannelRow(tr("param.value"), 255, 255, self)
        self.red_row = ChannelRow("R", 255, 255, self)
        self.green_row = ChannelRow("G", 255, 255, self)
        self.blue_row = ChannelRow("B", 255, 255, self)

        self._channel_box = QGroupBox(tr("rgb.channels"), self)
        channel_layout = QVBoxLayout(self._channel_box)
        channel_layout.setContentsMargins(0, 2, 0, 2)
        for row in (self.red_row, self.green_row, self.blue_row):
            channel_layout.addWidget(row)
            row.valueChanged.connect(self._on_channel_changed)

        self._grey_box = QGroupBox(tr("window_content.grey_box"), self)
        grey_layout = QVBoxLayout(self._grey_box)
        grey_layout.addWidget(self.link_check)
        grey_layout.addWidget(self.grey_row)
        self.grey_row.valueChanged.connect(self._on_grey_changed)

        # The edited block is independent of the window size: a small rule
        # block tiled by rule is exactly how "few pixels fill the window" works.
        self.edit_w = self._spin(1, 256, 8)
        self.edit_h = self._spin(1, 256, 8)
        self.edit_w.setToolTip(tr("window_content.edit_size.tooltip"))
        self.edit_h.setToolTip(tr("window_content.edit_size.tooltip"))

        self.edit_button = QPushButton(tr("window_content.edit"), self)
        self.edit_button.clicked.connect(self._open_editor)
        self.edit_w.valueChanged.connect(self._on_edit_size_changed)
        self.edit_h.valueChanged.connect(self._on_edit_size_changed)
        self._edit_summary = QLabel(self)
        self._edit_summary.setWordWrap(True)

        # ---- tiling ------------------------------------------------------
        self.tile_check = QCheckBox(tr("window_content.tile"), self)
        self.tile_check.setChecked(False)

        self._tile_hint = QLabel(self)
        self._tile_hint.setWordWrap(True)
        self._tile_hint.setStyleSheet("color: #7f8c8d;")
        self._tile_hint.setVisible(False)

        self.target_combo = QComboBox(self)
        self.target_combo.setMinimumWidth(150)
        self.target_combo.addItem(tr("scope.canvas"), "canvas")
        self.target_combo.addItem(tr("window_target.window_only"), "window_only")
        self.target_combo.setToolTip(tr("param.window_tile_target.tooltip"))

        self.origin_combo = QComboBox(self)
        self.origin_combo.setMinimumWidth(120)
        self.origin_combo.addItem(tr("origin.window"), "window")
        self.origin_combo.addItem(tr("origin.canvas"), "canvas")
        self.origin_combo.setToolTip(tr("param.tile_origin.tooltip"))

        self._origin_notice = QLabel(self)
        self._origin_notice.setWordWrap(True)
        self._origin_notice.setStyleSheet("color: #7f8c8d;")

        self.tile_mode_combo = QComboBox(self)
        self.tile_mode_combo.setMinimumWidth(120)
        for value, label in (
            ("repeat", "tile_mode.repeat"),
            ("mirror_x", "tile_mode.mirror_x"),
            ("mirror_y", "tile_mode.mirror_y"),
            ("mirror_xy", "tile_mode.mirror_xy"),
            ("clamp_edge", "tile_mode.clamp_edge"),
        ):
            self.tile_mode_combo.addItem(tr(label), value)

        self.offset_combo = QComboBox(self)
        self.offset_combo.setMinimumWidth(120)
        for value, label in (
            ("none", "offset.none"),
            ("row_parity", "offset.row_parity"),
            ("col_parity", "offset.col_parity"),
            ("hex", "offset.hex"),
            ("custom", "offset.custom"),
        ):
            self.offset_combo.addItem(tr(label), value)

        self.offset_x = self._spin(-256, 256, 0)
        self.offset_y = self._spin(-256, 256, 0)
        self.scale_spin = self._spin(1, 8, 1)

        self.rotation_combo = QComboBox(self)
        for angle in (0, 90, 180, 270):
            self.rotation_combo.addItem(f"{angle}°", angle)

        # ---- assembly ----------------------------------------------------
        geo_form = QFormLayout()
        geo_form.addRow("x / y", self._pair(self.x_spin, self.y_spin))
        geo_form.addRow("w / h", self._pair(self.w_spin, self.h_spin))
        geo_box = QGroupBox(tr("window_content.geometry"), self)
        geo_box.setLayout(geo_form)

        content_form = QFormLayout()
        content_form.addRow(tr("param.window_content_mode"), self.mode_combo)
        content_form.addRow(self._grey_box)
        content_form.addRow(self._channel_box)
        content_form.addRow(
            tr("window_content.edit_size"), self._pair(self.edit_w, self.edit_h)
        )
        content_form.addRow("", self.edit_button)
        content_form.addRow("", self._edit_summary)
        # The enable switch must live outside the group it toggles: keeping it
        # inside meant a collapsed rule group also hid the control needed to
        # expand it, making tiling unreachable from the UI.
        content_form.addRow(tr("window_content.tile"), self.tile_check)
        content_form.addRow("", self._tile_hint)
        content_box = QGroupBox(tr("window_content.section"), self)
        content_box.setLayout(content_form)

        tile_form = QFormLayout()
        tile_form.addRow(tr("param.window_tile_target"), self.target_combo)
        tile_form.addRow(tr("param.tile_origin"), self.origin_combo)
        tile_form.addRow("", self._origin_notice)
        tile_form.addRow(tr("param.tile_mode"), self.tile_mode_combo)
        tile_form.addRow(tr("param.offset_pattern"), self.offset_combo)
        tile_form.addRow("offset x / y", self._pair(self.offset_x, self.offset_y))
        tile_form.addRow(tr("param.scale"), self.scale_spin)
        tile_form.addRow(tr("param.rotation"), self.rotation_combo)
        tile_box = QGroupBox(tr("window_content.tile_section"), self)
        tile_box.setLayout(tile_form)
        tile_box.setVisible(False)
        self._tile_box = tile_box

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(geo_box)
        layout.addWidget(content_box)
        layout.addWidget(tile_box)
        self.setMinimumHeight(460)

        # ---- wiring ------------------------------------------------------
        for spin in (self.x_spin, self.y_spin, self.w_spin, self.h_spin,
                     self.offset_x, self.offset_y, self.scale_spin):
            spin.valueChanged.connect(self._emit)
        for combo in (self.target_combo, self.origin_combo,
                      self.tile_mode_combo, self.offset_combo,
                      self.rotation_combo):
            combo.currentIndexChanged.connect(self._emit)
        # The content mode drives which controls apply, so it needs its own
        # handler rather than the generic emit.
        self.mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        self.tile_check.toggled.connect(self._on_tile_toggled)
        self.target_combo.currentIndexChanged.connect(
            lambda _index: self._refresh_tile_hint()
        )
        self.link_check.toggled.connect(self._on_link_toggled)
        self.grey_row.valueChanged.connect(self._on_grey_changed)

    # -- construction helpers ----------------------------------------------

    def _spin(self, minimum: int, maximum: int, value: int) -> QSpinBox:
        spin = QSpinBox(self)
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        spin.setMinimumWidth(90)
        return spin

    @staticmethod
    def _pair(left: QWidget, right: QWidget) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(left, 1)
        row.addWidget(right, 1)
        return holder

    # -- mode handling ------------------------------------------------------

    def configure(self, bit_depth: int, color_mode: str) -> None:
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        top = max_value(bit_depth)
        for row in (self.grey_row, self.red_row, self.green_row, self.blue_row):
            row.set_top(top)
        self._apply_mode_visibility()

    def _apply_mode_visibility(self) -> None:
        """Show the fill controls, and always offer the content editor.

        The editor used to be hidden unless the mode was already set to
        ``pixel_edit``, which made it undiscoverable: the mode combo sat right
        above an entry point that only appeared after changing it.  Opening
        the editor now switches the mode automatically.
        """
        linked = self.link_check.isChecked()
        self._channel_box.setVisible(not linked)
        self._grey_box.setVisible(True)
        self.edit_button.setVisible(True)
        self._edit_summary.setVisible(True)

    def _on_link_toggled(self, checked: bool) -> None:
        self._updating = True
        try:
            if checked:
                value = self.grey_row.value()
                for row in (self.red_row, self.green_row, self.blue_row):
                    row.set_value(value)
        finally:
            self._updating = False
        self._apply_mode_visibility()
        self._emit()

    def _on_grey_changed(self, value: int) -> None:
        if self._updating:
            return
        if self.link_check.isChecked():
            self._updating = True
            try:
                for row in (self.red_row, self.green_row, self.blue_row):
                    row.set_value(value)
            finally:
                self._updating = False
        self._emit()

    def _on_channel_changed(self, value: int) -> None:
        if self._updating:
            return
        if self.link_check.isChecked():
            sender = self.sender()
            self._updating = True
            try:
                for row in (self.red_row, self.green_row, self.blue_row):
                    if row is not sender:
                        row.set_value(value)
                self.grey_row.set_value(value)
            finally:
                self._updating = False
        self._emit()

    def _on_mode_changed(self, _index: int) -> None:
        self._apply_mode_visibility()
        self._emit()

    def _on_tile_toggled(self, checked: bool) -> None:
        self._tile_box.setVisible(checked)
        self._tile_hint.setVisible(checked)
        self._refresh_tile_hint()
        self._refresh_origin_notice()
        self._emit()

    def _refresh_tile_hint(self) -> None:
        """Spell out what happens outside the window for the current target."""
        inside_only = str(self.target_combo.currentData()) == "window_only"
        self._tile_hint.setText(
            tr("window_content.hint.window_only") if inside_only
            else tr("window_content.hint.canvas")
        )
        # The background colour only matters when the frame is fully covered.
        self._origin_notice.setVisible(True)

    def _refresh_origin_notice(self) -> None:
        mode = str(self.origin_combo.currentData())
        self._origin_notice.setText(
            tr("window.origin.notice").format(
                mode=tr("origin.window") if mode == "window" else tr("origin.canvas")
            )
        )

    def _emit(self) -> None:
        if not self._updating:
            self.valueChanged.emit()

    # -- editor -------------------------------------------------------------

    def _open_editor(self) -> None:
        """Open the shared patch editor on this window's content (FR-X2)."""
        width = max(1, self.edit_w.value())
        height = max(1, self.edit_h.value())
        fill = self._fill_triple()

        content = np.full((height, width, 3), 0, dtype=np.uint16)
        content[:, :] = fill

        # Apply stored overrides into the block the editor will show.
        top = max_value(self._bit_depth)
        for key, values in self._overrides.entries.items():
            from app.core.pixel_overrides import parse_key

            parsed = parse_key(key)
            if parsed is None:
                continue
            x, y = parsed
            if 0 <= x < width and 0 <= y < height:
                padded = list(values) + [0] * (3 - len(values))
                content[y, x] = [min(top, max(0, int(c))) for c in padded[:3]]

        patch = Patch(width, height, content, source="manual")
        dialog = PatchEditorDialog(
            patch,
            bit_depth=self._bit_depth,
            color_mode=self._color_mode,
            parent=self,
        )
        if dialog.exec() != PatchEditorDialog.DialogCode.Accepted:
            return

        edited = dialog.result_patch()
        self._sync_overrides_from_block(edited.pixels, fill, width, height, top)
        # Per-pixel data only takes effect in pixel_edit mode, so switch it
        # rather than silently storing overrides that the renderer ignores.
        if len(self._overrides) and str(self.mode_combo.currentData()) != "pixel_edit":
            self._updating = True
            try:
                index = self.mode_combo.findData("pixel_edit")
                if index >= 0:
                    self.mode_combo.setCurrentIndex(index)
            finally:
                self._updating = False
            self._apply_mode_visibility()
        self._refresh_summary()
        self._emit()

    def _on_edit_size_changed(self, _value: int) -> None:
        self._refresh_edit_size_hint()
        self._emit()

    def _refresh_edit_size_hint(self) -> None:
        self._edit_summary.setText(
            tr("window_content.edit_size.hint").format(
                ew=self.edit_w.value(), eh=self.edit_h.value(),
                ww=self.w_spin.value(), wh=self.h_spin.value(),
            )
        )

    def _fill_triple(self) -> tuple[int, int, int]:
        """The constant fill colour, honouring the channel-link toggle."""
        if self.link_check.isChecked():
            value = self.grey_row.value()
            return (value, value, value)
        return (
            self.red_row.value(),
            self.green_row.value(),
            self.blue_row.value(),
        )

    def _sync_overrides_from_block(
        self,
        pixels: Any,
        fill: tuple[int, int, int],
        width: int,
        height: int,
        top: int,
    ) -> None:
        """Rebuild the sparse override map from the editor's dense block.

        Pixels equal to the constant fill are dropped, so the map stays sparse
        and a later change to the fill colour still applies to them.
        """
        self._overrides = OverrideMap()
        reference = [min(top, max(0, int(c))) for c in fill]
        for y in range(height):
            for x in range(width):
                current = [int(c) for c in pixels[y, x]]
                if current != reference:
                    self._overrides.set(x, y, current)

    def _refresh_summary(self) -> None:
        """Show how many pixels are overridden and what they will fill."""
        count = len(self._overrides)
        if count:
            self._edit_summary.setText(
                tr("rgb.override_summary").format(n=count)
                + "  "
                + tr("window_content.edit_size.hint").format(
                    ew=self.edit_w.value(), eh=self.edit_h.value(),
                    ww=self.w_spin.value(), wh=self.h_spin.value(),
                )
            )
        else:
            self._refresh_edit_size_hint()

    # -- values -------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        linked = self.link_check.isChecked()
        grey = self.grey_row.value()
        return {
            "x": self.x_spin.value(),
            "y": self.y_spin.value(),
            "w": self.w_spin.value(),
            "h": self.h_spin.value(),
            "content_mode": str(self.mode_combo.currentData()),
            "value": grey,
            "solid_link": linked,
            "solid_r": grey if linked else self.red_row.value(),
            "solid_g": grey if linked else self.green_row.value(),
            "solid_b": grey if linked else self.blue_row.value(),
            "pixel_overrides": overrides_to_dict(self._overrides),
            "edit_w": self.edit_w.value(),
            "edit_h": self.edit_h.value(),
            "tile_enabled": self.tile_check.isChecked(),
            "tile_target": str(self.target_combo.currentData()),
            "tile_origin": str(self.origin_combo.currentData()),
            "tile_mode": str(self.tile_mode_combo.currentData()),
            "offset_pattern": str(self.offset_combo.currentData()),
            "offset_x": self.offset_x.value(),
            "offset_y": self.offset_y.value(),
            "scale": self.scale_spin.value(),
            "rotation": int(self.rotation_combo.currentData()),
            "background_r": 0,
            "background_g": 0,
            "background_b": 0,
        }

    def set_values(self, params: dict[str, Any]) -> None:
        self._updating = True
        try:
            self.x_spin.setValue(int(params.get("x", 0)))
            self.y_spin.setValue(int(params.get("y", 0)))
            self.w_spin.setValue(max(1, int(params.get("w", 1))))
            self.h_spin.setValue(max(1, int(params.get("h", 1))))

            mode_index = self.mode_combo.findData(params.get("content_mode", "const"))
            if mode_index >= 0:
                self.mode_combo.setCurrentIndex(mode_index)

            self.link_check.setChecked(bool(params.get("solid_link", True)))
            grey = int(params.get("value", 255))
            self.grey_row.set_value(grey)
            self.red_row.set_value(int(params.get("solid_r", grey)))
            self.green_row.set_value(int(params.get("solid_g", grey)))
            self.blue_row.set_value(int(params.get("solid_b", grey)))

            self.edit_w.setValue(max(1, int(params.get("edit_w", 8))))
            self.edit_h.setValue(max(1, int(params.get("edit_h", 8))))

            self._overrides = overrides_from_dict(
                params.get("pixel_overrides") or {},
                bit_depth=self._bit_depth,
            )

            self.tile_check.setChecked(bool(params.get("tile_enabled", False)))
            for combo, key in (
                (self.target_combo, "tile_target"),
                (self.origin_combo, "tile_origin"),
                (self.tile_mode_combo, "tile_mode"),
                (self.offset_combo, "offset_pattern"),
            ):
                index = combo.findData(params.get(key, ""))
                if index >= 0:
                    combo.setCurrentIndex(index)
            self.offset_x.setValue(int(params.get("offset_x", 0)))
            self.offset_y.setValue(int(params.get("offset_y", 0)))
            self.scale_spin.setValue(int(params.get("scale", 1)))
            index = self.rotation_combo.findData(params.get("rotation", 0))
            if index >= 0:
                self.rotation_combo.setCurrentIndex(index)
        finally:
            self._updating = False

        self._apply_mode_visibility()
        self._tile_box.setVisible(self.tile_check.isChecked())
        self._tile_hint.setVisible(self.tile_check.isChecked())
        self._refresh_tile_hint()
        self._refresh_origin_notice()
        self._refresh_summary()

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth, self._color_mode)
