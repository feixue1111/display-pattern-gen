"""Bespoke parameter form for the rule-tile layer (FR-15).

The auto-generated :class:`~app.ui.param_form.ParamForm` cannot express the
patch workflow (size, content source, editor launch, import), so the rule
layer supplies its own form through ``PatternBase.custom_form``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import max_value, quantise_for_8bit
from app.core.patch import MAX_PATCH, MIN_PATCH, Patch
from app.core.patterns.base import all_patterns, get_pattern
from app.core.patterns.rule_tile import (
    MAX_SCALE,
    MIN_SCALE,
    OFFSET_PATTERNS,
    TILE_MODES,
)
from app.ui.i18n import tr
from app.ui.patch_editor import PatchEditorDialog

logger = logging.getLogger(__name__)

TILE_MODE_LABELS = {
    "repeat": "tile_mode.repeat",
    "mirror_x": "tile_mode.mirror_x",
    "mirror_y": "tile_mode.mirror_y",
    "mirror_xy": "tile_mode.mirror_xy",
    "clamp_edge": "tile_mode.clamp_edge",
}

OFFSET_LABELS = {
    "none": "offset.none",
    "row_parity": "offset.row_parity",
    "col_parity": "offset.col_parity",
    "hex": "offset.hex",
    "custom": "offset.custom",
}

class ArrangementRow(QWidget):
    """Two widgets side by side, for compact x/y and w/h parameter rows."""

    def __init__(
        self, left: QWidget, right: QWidget, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        row.addWidget(left, 1)
        row.addWidget(right, 1)


SOURCE_LABELS = (
    ("blank", "patch.source.blank"),
    ("pattern", "patch.source.pattern"),
    ("manual", "patch.source.manual"),
    ("import", "patch.source.import"),
)


class RuleTileForm(QWidget):
    """Patch definition plus tiling rule, emitting the layer's params dict."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bit_depth = 8
        self._color_mode = "gray"
        self._patch: Patch | None = None
        self._updating = False

        # ---- patch definition -------------------------------------------
        self.width_spin = self._spin(1, MAX_PATCH, 8)
        self.height_spin = self._spin(1, MAX_PATCH, 8)
        self.source_combo = QComboBox(self)
        self.source_combo.setMinimumWidth(120)
        for value, label in SOURCE_LABELS:
            self.source_combo.addItem(tr(label), value)

        self.pattern_combo = QComboBox(self)
        self.pattern_combo.setMinimumWidth(120)
        for pattern_cls in all_patterns():
            if pattern_cls.type_id == "rule_tile":
                continue
            self.pattern_combo.addItem(tr(pattern_cls.display_name), pattern_cls.type_id)

        # Blank fill: one value in grey mode, three independent channels in
        # RGB mode.  Keeping both sets of widgets lets mode switches retain
        # whatever the user typed without re-creating the form.
        self.blank_value = self._spin(0, max_value(8), 0)
        self.blank_r = self._spin(0, max_value(8), 0)
        self.blank_g = self._spin(0, max_value(8), 0)
        self.blank_b = self._spin(0, max_value(8), 0)
        self.blank_sync = QPushButton(tr("rgb.sync"), self)
        self.blank_sync.setCheckable(True)
        self.blank_sync.setChecked(True)
        self.blank_sync.setToolTip(tr("rgb.sync.tooltip"))

        self._blank_rgb_container = QWidget(self)
        blank_rgb_layout = QVBoxLayout(self._blank_rgb_container)
        blank_rgb_layout.setContentsMargins(0, 0, 0, 0)
        blank_rgb_layout.setSpacing(2)
        blank_rgb_layout.addWidget(self.blank_sync)
        for label, spin in (
            ("param.red", self.blank_r),
            ("param.green", self.blank_g),
            ("param.blue", self.blank_b),
        ):
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(QLabel(tr(label), self))
            row.addWidget(spin, 1)
            blank_rgb_layout.addLayout(row)

        self.generate_button = QPushButton(tr("patch.generate"), self)
        self.solid_1x1_button = QPushButton(tr("patch.solid_1x1"), self)
        self.solid_1x1_button.setToolTip(tr("patch.solid_1x1.tooltip"))
        self.edit_button = QPushButton(tr("patch.edit"), self)
        self.import_button = QPushButton(tr("patch.import"), self)

        self.preview_label = QLabel(self)
        self.preview_label.setFixedSize(96, 96)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet(
            "border: 1px solid #666; background: #26262a;"
        )

        actions = QHBoxLayout()
        actions.addWidget(self.generate_button)
        actions.addWidget(self.solid_1x1_button)
        actions.addWidget(self.edit_button)
        actions.addWidget(self.import_button)

        patch_form = QFormLayout()
        patch_form.addRow(tr("patch.width"), self.width_spin)
        patch_form.addRow(tr("patch.height"), self.height_spin)
        patch_form.addRow(tr("patch.source"), self.source_combo)
        patch_form.addRow(tr("patch.pattern"), self.pattern_combo)
        patch_form.addRow(tr("patch.blank_value"), self.blank_value)
        patch_form.addRow(tr("patch.blank_rgb"), self._blank_rgb_container)
        patch_form.addRow("", actions)
        patch_form.addRow(tr("patch.preview"), self.preview_label)

        patch_box = QGroupBox(tr("patch.section"), self)
        patch_box.setLayout(patch_form)

        # ---- tiling rule -------------------------------------------------
        self.tile_mode_combo = QComboBox(self)
        self.tile_mode_combo.setMinimumWidth(120)
        for mode in TILE_MODES:
            self.tile_mode_combo.addItem(tr(TILE_MODE_LABELS[mode]), mode)

        self.offset_pattern_combo = QComboBox(self)
        self.offset_pattern_combo.setMinimumWidth(120)
        for pattern in OFFSET_PATTERNS:
            self.offset_pattern_combo.addItem(tr(OFFSET_LABELS[pattern]), pattern)

        self.offset_x = self._spin(-256, 256, 0)
        self.offset_y = self._spin(-256, 256, 0)
        self.scale_spin = self._spin(MIN_SCALE, MAX_SCALE, 1)
        self.rotation_combo = QComboBox(self)
        self.rotation_combo.setMinimumWidth(90)
        for angle in (0, 90, 180, 270):
            self.rotation_combo.addItem(f"{angle}°", angle)

        self.randomize_check = QCheckBox(tr("patch.randomize"), self)
        self.jitter_amplitude = self._spin(0, 255, 8)
        self.jitter_position = self._spin(0, 3, 0)
        self.seed_salt = self._spin(0, 1 << 20, 0)

        self.random_notice = QLabel(tr("patch.randomize.notice"), self)
        self.random_notice.setWordWrap(True)
        self.random_notice.setStyleSheet("color: #c0392b;")
        self.random_notice.setVisible(False)

        self.subpixel_check = QCheckBox(tr("patch.subpixel"), self)
        self.subpixel_check.setToolTip(tr("patch.subpixel.tooltip"))
        self.subpixel_check.toggled.connect(self._on_subpixel_toggled)
        self.subpixel_notice = QLabel(tr("patch.subpixel.notice"), self)
        self.subpixel_notice.setWordWrap(True)
        self.subpixel_notice.setStyleSheet("color: #8a6d3b;")

        rule_form = QFormLayout()
        rule_form.addRow(tr("param.tile_mode"), self.tile_mode_combo)
        rule_form.addRow(tr("param.offset_pattern"), self.offset_pattern_combo)
        rule_form.addRow(tr("param.offset_x"), self.offset_x)
        rule_form.addRow(tr("param.offset_y"), self.offset_y)
        rule_form.addRow(tr("param.scale"), self.scale_spin)
        rule_form.addRow(tr("param.rotation"), self.rotation_combo)
        rule_form.addRow("", self.randomize_check)
        rule_form.addRow(tr("param.jitter_amplitude"), self.jitter_amplitude)
        rule_form.addRow(tr("param.jitter_position"), self.jitter_position)
        rule_form.addRow(tr("param.seed_salt"), self.seed_salt)
        rule_form.addRow("", self.subpixel_check)
        rule_form.addRow("", self.subpixel_notice)

        rule_box = QGroupBox(tr("patch.rule_section"), self)
        rule_box.setLayout(rule_form)

        # ---- window scope (V1.5) ----------------------------------------
        self.scope_combo = QComboBox(self)
        self.scope_combo.setMinimumWidth(120)
        for value, label in (
            ("canvas", "scope.canvas"),
            ("window", "scope.window"),
        ):
            self.scope_combo.addItem(tr(label), value)
        self.scope_combo.setToolTip(tr("param.tile_scope.tooltip"))

        self.origin_combo = QComboBox(self)
        self.origin_combo.setMinimumWidth(120)
        for value, label in (
            ("window", "origin.window"),
            ("canvas", "origin.canvas"),
        ):
            self.origin_combo.addItem(tr(label), value)
        self.origin_combo.setToolTip(tr("param.tile_origin.tooltip"))

        self.window_source_combo = QComboBox(self)
        self.window_source_combo.setMinimumWidth(120)
        for value, label in (
            ("inline", "window_source.inline"),
            ("layer", "window_source.layer"),
        ):
            self.window_source_combo.addItem(tr(label), value)

        self.window_layer_edit = QLineEdit(self)
        self.window_layer_edit.setPlaceholderText("layer id")

        self.window_x = self._spin(0, 8191, 0)
        self.window_y = self._spin(0, 8191, 0)
        self.window_w = self._spin(0, 8192, 256)
        self.window_h = self._spin(0, 8192, 256)
        self.background_r = self._spin(0, max_value(8), 0)
        self.background_g = self._spin(0, max_value(8), 0)
        self.background_b = self._spin(0, max_value(8), 0)

        self._origin_notice = QLabel(self)
        self._origin_notice.setWordWrap(True)
        self._origin_notice.setStyleSheet("color: #7f8c8d;")

        window_form = QFormLayout()
        window_form.addRow(tr("param.tile_scope"), self.scope_combo)
        window_form.addRow(tr("param.tile_origin"), self.origin_combo)
        window_form.addRow("", self._origin_notice)
        window_form.addRow(tr("param.window_source"), self.window_source_combo)
        window_form.addRow(tr("param.window_layer"), self.window_layer_edit)
        window_form.addRow("x / y", ArrangementRow(self.window_x, self.window_y))
        window_form.addRow("w / h", ArrangementRow(self.window_w, self.window_h))
        window_form.addRow(
            tr("param.background_r"),
            ArrangementRow(self.background_r, self.background_g),
        )
        window_form.addRow("", self.background_b)

        self._window_box = QGroupBox(tr("window.section"), self)
        self._window_box.setLayout(window_form)
        self._window_box.setVisible(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(patch_box)
        layout.addWidget(rule_box)
        layout.addWidget(self._window_box)
        layout.addWidget(self.random_notice)

        # ---- wiring ------------------------------------------------------
        for widget in (
            self.width_spin,
            self.height_spin,
            self.offset_x,
            self.offset_y,
            self.scale_spin,
            self.jitter_amplitude,
            self.jitter_position,
            self.seed_salt,
        ):
            widget.valueChanged.connect(self._emit)

        for combo in (
            self.source_combo,
            self.tile_mode_combo,
            self.offset_pattern_combo,
            self.rotation_combo,
            self.pattern_combo,
        ):
            combo.currentIndexChanged.connect(self._emit)

        self.scope_combo.currentIndexChanged.connect(self._on_scope_changed)
        self.origin_combo.currentIndexChanged.connect(self._on_origin_changed)
        self.window_source_combo.currentIndexChanged.connect(self._on_window_source)
        self.window_layer_edit.editingFinished.connect(self._emit)
        for spin in (self.window_x, self.window_y, self.window_w, self.window_h,
                     self.background_r, self.background_g, self.background_b):
            spin.valueChanged.connect(self._emit)

        self.blank_value.valueChanged.connect(self._emit)
        for spin in (self.blank_r, self.blank_g, self.blank_b):
            spin.valueChanged.connect(self._on_blank_channel)
        self.blank_sync.toggled.connect(self._on_blank_sync_toggled)
        self.randomize_check.toggled.connect(self._on_randomize)
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)

        self.generate_button.clicked.connect(self._generate_patch)
        self.solid_1x1_button.clicked.connect(self._make_1x1)
        self.edit_button.clicked.connect(self._edit_patch)
        self.import_button.clicked.connect(self._import_patch)

        self._on_source_changed(0)

    # -- construction helpers ---------------------------------------------

    def _spin(self, minimum: int, maximum: int, value: int) -> QSpinBox:
        spin = QSpinBox(self)
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        # Qt renders squeezed spin boxes as "!" when negative values must be
        # shown; a floor on the width keeps the number legible.
        spin.setMinimumWidth(90)
        return spin

    def configure(self, bit_depth: int, color_mode: str) -> None:
        """Called by the layer panel when bit depth or colour mode changes."""
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        top = max_value(bit_depth)
        for spin in (self.blank_value, self.blank_r, self.blank_g, self.blank_b,
                     self.background_r, self.background_g, self.background_b):
            spin.setMaximum(top)
        self.blank_value.setValue(min(self.blank_value.value(), top))
        for spin in (self.blank_r, self.blank_g, self.blank_b):
            spin.setValue(min(spin.value(), top))
        self._apply_blank_mode_visibility()
        self._refresh_preview()

    def _on_scope_changed(self, _index: int) -> None:
        self._window_box.setVisible(str(self.scope_combo.currentData()) == "window")
        self._emit()

    def _on_origin_changed(self, _index: int) -> None:
        mode = str(self.origin_combo.currentData())
        self._origin_notice.setText(
            tr("window.origin.notice").format(
                mode=tr("origin.window") if mode == "window" else tr("origin.canvas")
            )
        )
        self._emit()

    def _on_window_source(self, _index: int) -> None:
        referenced = str(self.window_source_combo.currentData()) == "layer"
        self.window_layer_edit.setEnabled(referenced)
        for spin in (self.window_x, self.window_y, self.window_w, self.window_h):
            spin.setEnabled(not referenced)
        self._emit()

    def _apply_blank_mode_visibility(self) -> None:
        """Grey mode shows one value; RGB mode shows three channels."""
        rgb = self._color_mode == "rgb"
        self.blank_value.setVisible(not rgb)
        self._blank_rgb_container.setVisible(rgb)

    def _on_blank_sync_toggled(self, checked: bool) -> None:
        if not checked:
            return
        # Linking copies the red channel into green and blue immediately, so
        # the user sees the effect without touching a second field.
        self._updating = True
        try:
            self.blank_g.setValue(self.blank_r.value())
            self.blank_b.setValue(self.blank_r.value())
        finally:
            self._updating = False
        self._emit()

    def _on_blank_channel(self, value: int) -> None:
        if self._updating:
            return
        if self.blank_sync.isChecked():
            self._updating = True
            try:
                sender = self.sender()
                for spin in (self.blank_r, self.blank_g, self.blank_b):
                    if spin is not sender:
                        spin.setValue(value)
            finally:
                self._updating = False
        self._emit()

    def _blank_kwargs(self) -> dict[str, int]:
        """Colour arguments for :meth:`Patch.blank` under the active mode."""
        if self._color_mode != "rgb":
            return {"value": self.blank_value.value()}
        return {
            "value": self.blank_value.value(),
            "red": self.blank_r.value(),
            "green": self.blank_g.value(),
            "blue": self.blank_b.value(),
        }

    # -- public API --------------------------------------------------------

    def values(self) -> dict[str, Any]:
        payload = self._patch.to_dict() if self._patch is not None else {}
        return {
            "patch": payload,
            "rule_kind": "template",
            "tile_mode": str(self.tile_mode_combo.currentData()),
            "offset_pattern": str(self.offset_pattern_combo.currentData()),
            "offset_x": self.offset_x.value(),
            "offset_y": self.offset_y.value(),
            "scale": self.scale_spin.value(),
            "rotation": int(self.rotation_combo.currentData()),
            "randomize": self.randomize_check.isChecked(),
            "jitter_amplitude": self.jitter_amplitude.value(),
            "jitter_position": self.jitter_position.value(),
            "seed_salt": self.seed_salt.value(),
            "subpixel_domain": self.subpixel_check.isChecked(),
            "tile_scope": str(self.scope_combo.currentData()),
            "tile_origin": str(self.origin_combo.currentData()),
            "window_source": str(self.window_source_combo.currentData()),
            "window_layer": self.window_layer_edit.text().strip(),
            "window_x": self.window_x.value(),
            "window_y": self.window_y.value(),
            "window_w": self.window_w.value(),
            "window_h": self.window_h.value(),
            "background_r": self.background_r.value(),
            "background_g": self.background_g.value(),
            "background_b": self.background_b.value(),
        }

    def set_values(self, params: dict[str, Any]) -> None:
        self._updating = True
        try:
            payload = params.get("patch") or {}
            if payload:
                try:
                    self._patch = Patch.from_dict(payload)
                except Exception:
                    logger.warning("could not decode stored patch", exc_info=True)
                    self._patch = None
                if self._patch is not None:
                    self.width_spin.setValue(self._patch.width)
                    self.height_spin.setValue(self._patch.height)
                    self.source_combo.setCurrentIndex(
                        max(0, self.source_combo.findData(self._patch.source))
                    )
                    # Restore whatever produced a blank patch so the controls
                    # match what is actually rendered.
                    producer = self._patch.source_params or {}
                    if "r" in producer:
                        self.blank_r.setValue(int(producer.get("r", 0)))
                        self.blank_g.setValue(int(producer.get("g", 0)))
                        self.blank_b.setValue(int(producer.get("b", 0)))
                    if "value" in producer:
                        self.blank_value.setValue(int(producer.get("value", 0)))

            self._set_combo(self.tile_mode_combo, params.get("tile_mode", "repeat"))
            self._set_combo(
                self.offset_pattern_combo, params.get("offset_pattern", "none")
            )
            self._set_combo(self.rotation_combo, params.get("rotation", 0))

            self.offset_x.setValue(int(params.get("offset_x", 0)))
            self.offset_y.setValue(int(params.get("offset_y", 0)))
            self.scale_spin.setValue(int(params.get("scale", 1)))
            self.randomize_check.setChecked(bool(params.get("randomize", False)))
            self.jitter_amplitude.setValue(int(params.get("jitter_amplitude", 8)))
            self.jitter_position.setValue(int(params.get("jitter_position", 0)))
            self.seed_salt.setValue(int(params.get("seed_salt", 0)))
            self.subpixel_check.setChecked(bool(params.get("subpixel_domain", False)))

            self._set_combo(self.scope_combo, params.get("tile_scope", "canvas"))
            self._set_combo(self.origin_combo, params.get("tile_origin", "window"))
            self._set_combo(
                self.window_source_combo, params.get("window_source", "inline")
            )
            self.window_layer_edit.setText(str(params.get("window_layer", "")))
            self.window_x.setValue(int(params.get("window_x", 0)))
            self.window_y.setValue(int(params.get("window_y", 0)))
            self.window_w.setValue(int(params.get("window_w", 256)))
            self.window_h.setValue(int(params.get("window_h", 256)))
            for spin, key in (
                (self.background_r, "background_r"),
                (self.background_g, "background_g"),
                (self.background_b, "background_b"),
            ):
                spin.setValue(int(params.get(key, 0)))
        finally:
            self._updating = False

        self._window_box.setVisible(
            str(self.scope_combo.currentData()) == "window"
        )
        self._on_origin_changed(0)
        self._on_window_source(0)

        # Refresh dependent widgets without re-emitting: set_values must be a
        # pure "load" operation, otherwise rebuilding the form would write the
        # widget values straight back over the layer being loaded.
        self._updating = True
        try:
            self._on_randomize(self.randomize_check.isChecked())
            self._on_source_changed(0)
            self._refresh_preview()
        finally:
            self._updating = False

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth, self._color_mode)

    @staticmethod
    def _set_combo(combo: QComboBox, value: Any) -> None:
        index = combo.findData(value)
        if index >= 0:
            combo.setCurrentIndex(index)

    # -- patch sources -----------------------------------------------------

    def _on_source_changed(self, _index: int) -> None:
        source = str(self.source_combo.currentData())
        self.pattern_combo.setEnabled(source == "pattern")
        self.blank_value.setEnabled(source == "blank")

    def _current_size(self) -> tuple[int, int]:
        return (
            max(MIN_PATCH, self.width_spin.value()),
            max(MIN_PATCH, self.height_spin.value()),
        )

    def _generate_patch(self) -> None:
        """Build the patch from the chosen source (FR-9 a/b)."""
        source = str(self.source_combo.currentData())
        width, height = self._current_size()

        try:
            if source == "blank":
                patch = Patch.blank(
                    width,
                    height,
                    color_mode=self._color_mode,
                    bit_depth=self._bit_depth,
                    **self._blank_kwargs(),
                )
            elif source == "pattern":
                type_id = str(self.pattern_combo.currentData())
                pattern_cls = get_pattern(type_id)
                patch = Patch.from_pattern(
                    type_id,
                    pattern_cls.default_params(),
                    width=width,
                    height=height,
                    bit_depth=self._bit_depth,
                    color_mode=self._color_mode,
                )
            else:
                QMessageBox.information(
                    self,
                    tr("patch.generate"),
                    tr("patch.manual_hint"),
                )
                return
        except Exception as exc:
            logger.warning("patch generation failed", exc_info=True)
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("patch.generate_failed"), str(exc)
            )
            return

        self._patch = patch
        self._refresh_preview()
        self._emit()

    def _make_1x1(self) -> None:
        """FR-P7: one-click 1×1 patch from the current colour.

        This is the shortest path to "fill the whole canvas with one colour":
        a 1×1 patch plus ``repeat`` is exactly that.
        """
        top = max_value(self._bit_depth)
        if self._color_mode == "rgb":
            red, green, blue = (
                self.blank_r.value(), self.blank_g.value(), self.blank_b.value()
            )
        else:
            red = green = blue = min(self.blank_value.value(), top)

        self._updating = True
        try:
            self.width_spin.setValue(1)
            self.height_spin.setValue(1)
            self.source_combo.setCurrentIndex(
                self.source_combo.findData("blank")
            )
        finally:
            self._updating = False

        self._patch = Patch(
            1, 1,
            np.array([[[red, green, blue]]], dtype=np.uint16)
            if self._color_mode == "rgb"
            else np.array([[red]], dtype=np.uint16),
            source="blank",
            source_params=(
                {"value": red, "r": red, "g": green, "b": blue}
                if self._color_mode == "rgb"
                else {"value": red}
            ),
        )
        self._refresh_preview()
        self._emit()

    def _edit_patch(self) -> None:
        width, height = self._current_size()
        if self._patch is None:
            self._patch = Patch.blank(
                width,
                height,
                color_mode=self._color_mode,
                bit_depth=self._bit_depth,
                **self._blank_kwargs(),
            )
        elif (self._patch.width, self._patch.height) != (width, height):
            self._patch = self._patch.resized(width, height)

        dialog = PatchEditorDialog(
            self._patch,
            bit_depth=self._bit_depth,
            color_mode=self._color_mode,
            parent=self,
        )
        if dialog.exec() == PatchEditorDialog.DialogCode.Accepted:
            self._patch = dialog.result_patch()
            self._refresh_preview()
            self._emit()

    def _import_patch(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            tr("patch.import"),
            "",
            tr("patch.import_filter"),
        )
        if not filename:
            return

        width, height = self._current_size()
        path = Path(filename)

        # Ask how to reconcile a size mismatch before doing anything.
        from PIL import Image

        try:
            with Image.open(path) as handle:
                source_size = handle.size
        except OSError as exc:
            QMessageBox.warning(self, tr("patch.import_failed"), str(exc))  # type: ignore[call-arg]  # PySide6 stub
            return

        fit = "scale"
        if source_size != (width, height):
            answer = QMessageBox.question(
                self,
                tr("patch.size_mismatch"),
                tr("patch.size_mismatch.body").format(
                    sw=source_size[0], sh=source_size[1], w=width, h=height
                ),
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if answer == QMessageBox.StandardButton.Cancel:
                return
            fit = "crop" if answer == QMessageBox.StandardButton.No else "scale"

        try:
            patch = Patch.from_image(
                path,
                width=width,
                height=height,
                bit_depth=self._bit_depth,
                color_mode=self._color_mode,
                fit=fit,
            )
        except Exception as exc:
            logger.warning("patch import failed", exc_info=True)
            QMessageBox.warning(self, tr("patch.import_failed"), str(exc))  # type: ignore[call-arg]  # PySide6 stub
            return

        self._patch = patch
        self._refresh_preview()
        self._emit()

    # -- preview -----------------------------------------------------------

    def _refresh_preview(self) -> None:
        if self._patch is None:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText(tr("patch.preview.empty"))
            return

        eight = quantise_for_8bit(self._patch.pixels, self._bit_depth)
        height, width = eight.shape[:2]
        if eight.ndim == 2:
            image = QImage(
                eight.data,
                width,
                height,
                eight.strides[0],
                QImage.Format.Format_Grayscale8,
            )
        else:
            image = QImage(
                eight.data,
                width,
                height,
                eight.strides[0],
                QImage.Format.Format_RGB888,
            )
        pixmap = QPixmap.fromImage(image.copy()).scaled(
            92,
            92,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.preview_label.setText("")
        self.preview_label.setPixmap(pixmap)
        self.preview_label.setToolTip(
            f"{width}×{height} · {self._patch.source}"
        )

    # -- signals -----------------------------------------------------------

    def _on_subpixel_toggled(self, checked: bool) -> None:
        self.subpixel_notice.setVisible(checked)
        if not self._updating:
            self._emit()

    def _on_randomize(self, checked: bool) -> None:
        self.random_notice.setVisible(checked)
        self.jitter_amplitude.setEnabled(checked)
        self.jitter_position.setEnabled(checked)
        if not self._updating:
            self._emit()

    def _emit(self) -> None:
        if not self._updating:
            self.valueChanged.emit()
