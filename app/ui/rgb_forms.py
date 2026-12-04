"""RGB channel input widgets (V1.2, FR-B).

A channel row pairs a spin box with a slider and accepts hexadecimal entry
(``0xFF``), which engineers expect for display work.  The pair stays in sync
both ways.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import max_value, parse_value
from app.ui.i18n import tr

if TYPE_CHECKING:
    from app.core.pixel_overrides import OverrideMap


def _as_int(value: object, default: int) -> int:
    """Coerce a project-file value to int without raising."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return default


class ChannelRow(QWidget):
    """One channel: label, slider, numeric field, hex field."""

    valueChanged = Signal(int)

    def __init__(self, label: str, value: int = 0, top: int = 255,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._top = top
        self._updating = False

        self.name_label = QLabel(label, self)
        self.name_label.setMinimumWidth(16)

        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setRange(0, top)
        self.slider.setValue(value)

        self.spin = QSpinBox(self)
        self.spin.setRange(0, top)
        self.spin.setValue(value)
        self.spin.setMinimumWidth(78)
        self.spin.setKeyboardTracking(False)

        self.hex_edit = QLineEdit(self)
        self.hex_edit.setMaximumWidth(78)
        self.hex_edit.setText(f"0x{value:0{(top.bit_length() + 3) // 4}X}")
        self.hex_edit.setToolTip(tr("rgb.hex.tooltip"))

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(self.name_label)
        layout.addWidget(self.slider, 1)
        layout.addWidget(self.spin)
        layout.addWidget(self.hex_edit)

        self.slider.valueChanged.connect(self._on_slider)
        self.spin.valueChanged.connect(self._on_spin)
        self.hex_edit.editingFinished.connect(self._on_hex)

    # -- sync --------------------------------------------------------------

    def _on_slider(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.spin.setValue(value)
            self.hex_edit.setText(self._hex(value))
        finally:
            self._updating = False
        self.valueChanged.emit(value)

    def _on_spin(self, value: int) -> None:
        if self._updating:
            return
        self._updating = True
        try:
            self.slider.setValue(value)
            self.hex_edit.setText(self._hex(value))
        finally:
            self._updating = False
        self.valueChanged.emit(value)

    def _on_hex(self) -> None:
        if self._updating:
            return
        try:
            value, clamped = parse_value(self.hex_edit.text(), 16)  # 16-bit space
        except ValueError:
            self.hex_edit.setText(self._hex(self.spin.value()))
            return
        value = min(value, self._top)
        self._updating = True
        try:
            self.slider.setValue(value)
            self.spin.setValue(value)
            self.hex_edit.setText(self._hex(value))
        finally:
            self._updating = False
        if clamped or value != self.spin.value():
            self.valueChanged.emit(value)
        else:
            self.valueChanged.emit(value)

    def _hex(self, value: int) -> str:
        width = max(2, (self._top.bit_length() + 3) // 4)
        return f"0x{value:0{width}X}"

    # -- public ------------------------------------------------------------

    def value(self) -> int:
        return self.spin.value()

    def set_value(self, value: int, *, silent: bool = True) -> None:
        value = max(0, min(self._top, int(value)))
        was = self._updating
        self._updating = silent or self._updating
        try:
            self.slider.setValue(value)
            self.spin.setValue(value)
            self.hex_edit.setText(self._hex(value))
        finally:
            self._updating = was

    def set_top(self, top: int) -> None:
        """Re-range for a new bit depth, clamping the current value."""
        self._top = max(1, top)
        current = min(self.spin.value(), self._top)
        self._updating = True
        try:
            self.slider.setRange(0, self._top)
            self.spin.setRange(0, self._top)
            self.slider.setValue(current)
            self.spin.setValue(current)
            self.hex_edit.setText(self._hex(current))
        finally:
            self._updating = False


class SolidRgbForm(QWidget):
    """Solid pattern parameters for RGB mode (FR-B)."""

    valueChanged = Signal()

    CHANNEL_LABELS = ("R", "G", "B")

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating = False
        self._bit_depth = 8
        self._color_mode = "rgb"

        self.sync_check = QPushButton(tr("rgb.sync"), self)
        self.sync_check.setCheckable(True)
        self.sync_check.setChecked(True)
        self.sync_check.setToolTip(tr("rgb.sync.tooltip"))

        self.red = ChannelRow("R", 255, 255, self)
        self.green = ChannelRow("G", 255, 255, self)
        self.blue = ChannelRow("B", 255, 255, self)

        channels_box = QGroupBox(tr("rgb.channels"), self)
        channels_layout = QVBoxLayout(channels_box)
        for row in (self.red, self.green, self.blue):
            channels_layout.addWidget(row)

        preset_row = QHBoxLayout()
        self.preset_buttons: list[QPushButton] = []
        for key, label in (
            ("red", "rgb.preset.red"),
            ("green", "rgb.preset.green"),
            ("blue", "rgb.preset.blue"),
            ("white", "rgb.preset.white"),
            ("black", "rgb.preset.black"),
        ):
            button = QPushButton(tr(label), self)
            button.clicked.connect(lambda _checked=False, k=key: self._apply_preset(k))
            preset_row.addWidget(button)
            self.preset_buttons.append(button)
        presets_box = QGroupBox(tr("rgb.presets"), self)
        presets_box.setLayout(preset_row)

        self._notice = QLabel(tr("rgb.override_notice"), self)
        self._notice.setWordWrap(True)
        self._notice.setStyleSheet("color: #8a6d3b;")

        # Grey-mode single value, shown instead of the three channels.
        self.gray_row = ChannelRow(tr("rgb.gray_label"), 128, 255, self)
        self._gray_hint = QLabel(tr("rgb.gray.hint"), self)
        self._gray_hint.setWordWrap(True)
        self._gray_hint.setStyleSheet("color: #7f8c8d;")

        self._gray_box = QGroupBox(tr("rgb.gray_box"), self)
        gray_layout = QVBoxLayout(self._gray_box)
        gray_layout.addWidget(self.gray_row)
        gray_layout.addWidget(self._gray_hint)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.sync_check)
        layout.addWidget(channels_box)
        layout.addWidget(presets_box)
        layout.addWidget(self._notice)
        layout.addWidget(self._gray_box)

        self._channels_box = channels_box
        self._presets_box = presets_box

        for row in (self.red, self.green, self.blue):
            row.valueChanged.connect(self._on_channel_changed)
        self.gray_row.valueChanged.connect(self._on_gray_changed)

        self._apply_mode_visibility()

    # -- mode --------------------------------------------------------------

    def _apply_mode_visibility(self) -> None:
        rgb = self._color_mode == "rgb"
        self._channels_box.setVisible(rgb)
        self._presets_box.setVisible(rgb)
        self.sync_check.setVisible(rgb)
        self._notice.setVisible(rgb)
        self._gray_box.setVisible(not rgb)

    def configure(self, bit_depth: int, color_mode: str) -> None:
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        top = max_value(bit_depth)
        for row in (self.red, self.green, self.blue, self.gray_row):
            row.set_top(top)
        self._apply_mode_visibility()

    # -- change handling ---------------------------------------------------

    def _on_channel_changed(self, value: int) -> None:
        if self._updating:
            return
        if self.sync_check.isChecked():
            sender = self.sender()
            self._updating = True
            try:
                for row in (self.red, self.green, self.blue):
                    if row is not sender:
                        row.set_value(value)
            finally:
                self._updating = False
        self.valueChanged.emit()

    def _on_gray_changed(self, _value: int) -> None:
        if not self._updating:
            self.valueChanged.emit()

    def _apply_preset(self, key: str) -> None:
        top = max_value(self._bit_depth)
        table = {
            "red": (top, 0, 0),
            "green": (0, top, 0),
            "blue": (0, 0, top),
            "white": (top, top, top),
            "black": (0, 0, 0),
        }
        r, g, b = table[key]
        self._updating = True
        try:
            self.red.set_value(r)
            self.green.set_value(g)
            self.blue.set_value(b)
            self.sync_check.setChecked(False)
        finally:
            self._updating = False
        self.valueChanged.emit()

    # -- values ------------------------------------------------------------

    def values(self) -> dict[str, int]:
        if self._color_mode == "rgb":
            return {
                "r": self.red.value(),
                "g": self.green.value(),
                "b": self.blue.value(),
                "value": self.gray_row.value(),
            }
        return {"value": self.gray_row.value()}

    def set_values(self, params: dict[str, object]) -> None:
        self._updating = True
        try:
            self.red.set_value(_as_int(params.get("r"), 255))
            self.green.set_value(_as_int(params.get("g"), 255))
            self.blue.set_value(_as_int(params.get("b"), 255))
            self.gray_row.set_value(_as_int(params.get("value"), 128))
        finally:
            self._updating = False

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth, self._color_mode)


class RgbBrushForm(QWidget):
    """Per-pixel RGB editing controls (V1.2, FR-C).

    Holds the enable switch, the brush colour, the brush size and the
    override-map actions.  Painting itself happens in the canvas editor, which
    receives this form's state.
    """

    valueChanged = Signal()

    SIZE_CHOICES = (1, 2, 4, 8)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating = False
        self._bit_depth = 8
        self._color_mode = "rgb"
        self._overrides: dict[str, list[int]] = {}

        from app.core.pixel_overrides import OverrideMap

        self._map = OverrideMap()

        self.enabled_check = QPushButton(tr("rgb.enable_edit"), self)
        self.enabled_check.setCheckable(True)
        self.enabled_check.setChecked(False)

        self.brush = SolidRgbForm(self)
        self.brush.sync_check.setChecked(False)
        self.brush._notice.setVisible(False)

        self.size_combo = QSpinBox(self)
        self.size_combo.setRange(1, 64)
        self.size_combo.setValue(1)
        self.size_combo.setMinimumWidth(80)

        self.edit_button = QPushButton(tr("canvas.open_editor"), self)
        self.edit_button.clicked.connect(self._open_editor)
        self.clear_button = QPushButton(tr("rgb.clear_overrides"), self)
        self.clear_button.clicked.connect(self._clear_overrides)

        self._summary = QLabel(self)
        self._summary.setWordWrap(True)

        self._warning = QLabel(tr("rgb.override_warning"), self)
        self._warning.setWordWrap(True)
        self._warning.setStyleSheet("color: #c0392b;")

        actions = QHBoxLayout()
        actions.addWidget(self.edit_button)
        actions.addWidget(self.clear_button)

        size_form = QFormLayout()
        size_form.addRow(tr("rgb.brush_size"), self.size_combo)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.enabled_check)
        layout.addWidget(self.brush)
        layout.addLayout(size_form)
        layout.addLayout(actions)
        layout.addWidget(self._summary)
        layout.addWidget(self._warning)
        # The brush embeds a full RGB form; without a floor Qt squeezes the
        # rows until the labels overlap.
        self.setMinimumHeight(420)

        self.enabled_check.toggled.connect(self._on_enabled)
        self.brush.valueChanged.connect(self._emit)
        self.size_combo.valueChanged.connect(self._emit)
        self._refresh_summary()

    # -- configuration -----------------------------------------------------

    def configure(self, bit_depth: int, color_mode: str) -> None:
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        self.brush.configure(bit_depth, color_mode)
        self._refresh_summary()

    def set_map(self, override_map: OverrideMap) -> None:
        from app.core.pixel_overrides import OverrideMap

        self._map = OverrideMap(override_map.copy().entries)
        self._refresh_summary()

    def current_map(self) -> OverrideMap:
        from app.core.pixel_overrides import OverrideMap

        return OverrideMap(self._map.copy().entries)

    def brush_values(self) -> list[int]:
        values = self.brush.values()
        if self._color_mode == "rgb":
            return [values["r"], values["g"], values["b"]]
        return [values["value"]]

    # -- actions -----------------------------------------------------------

    def _on_enabled(self, checked: bool) -> None:
        self._warning.setVisible(checked and len(self._map) > 0)
        self._refresh_summary()
        if not self._updating:
            self._emit()

    def _open_editor(self) -> None:
        from app.ui.rgb_editor import RgbOverrideDialog

        width, height = self._canvas_size
        base = self._base_image
        if base is None:
            # A blank backdrop of the right shape keeps the editor usable
            # before the first render completes.
            channels = 3 if self._color_mode == "rgb" else 1
            if channels == 3:
                base = np.zeros(
                    (self._canvas_size[1], self._canvas_size[0], 3), dtype=np.uint16
                )
            else:
                base = np.zeros(
                    (self._canvas_size[1], self._canvas_size[0]), dtype=np.uint16
                )
        dialog = RgbOverrideDialog(
            base=base,
            bit_depth=self._bit_depth,
            color_mode=self._color_mode,
            overrides=self.current_map(),
            brush_values=self.brush_values(),
            brush_size=self.size_combo.value(),
            parent=self,
        )
        if dialog.exec() == RgbOverrideDialog.DialogCode.Accepted:
            self.set_map(dialog.override_map())
            self._emit()

    def _clear_overrides(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        if len(self._map) == 0:
            return
        answer = QMessageBox.question(
            self,
            tr("rgb.clear_overrides"),
            tr("rgb.clear_confirm").format(n=len(self._map)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self._map.clear()
        self._refresh_summary()
        self._emit()

    # -- state -------------------------------------------------------------

    _canvas_size: tuple[int, int] = (1920, 1080)
    _base_image: npt.NDArray[np.uint16] | None = None

    def set_canvas_size(self, width: int, height: int) -> None:
        self._canvas_size = (width, height)
        self._refresh_summary()

    def set_base_image(self, image: npt.NDArray[np.uint16] | None) -> None:
        """The composited layer stack, used as the editor's backdrop.

        Without it the editor would show a black canvas and the user could not
        see what their overrides are covering.
        """
        self._base_image = image

    def _refresh_summary(self) -> None:
        self._summary.setText(
            tr("rgb.override_summary").format(n=len(self._map))
        )
        self._warning.setVisible(
            self.enabled_check.isChecked() and len(self._map) > 0
        )

    def _emit(self) -> None:
        if not self._updating:
            self.valueChanged.emit()

    # -- project values ----------------------------------------------------

    def values(self) -> dict[str, object]:
        brush = self.brush.values()
        return {
            "enabled": self.enabled_check.isChecked(),
            "overrides": self._map.to_dict(),
            "brush_r": brush.get("r", brush.get("value", 255)),
            "brush_g": brush.get("g", brush.get("value", 255)),
            "brush_b": brush.get("b", brush.get("value", 255)),
            "brush_size": self.size_combo.value(),
        }

    def set_values(self, params: dict[str, object]) -> None:
        from app.core.pixel_overrides import OverrideMap

        self._updating = True
        try:
            self.enabled_check.setChecked(bool(params.get("enabled", False)))
            payload = params.get("overrides") or {}
            self._map = OverrideMap.from_dict(
                payload,
                bit_depth=self._bit_depth,
                channels=3 if self._color_mode == "rgb" else 1,
            )
            self.brush.set_values(
                {
                    "r": params.get("brush_r", 255),
                    "g": params.get("brush_g", 255),
                    "b": params.get("brush_b", 255),
                    "value": params.get("brush_r", 255),
                }
            )
            self.size_combo.setValue(_as_int(params.get("brush_size"), 1))
        finally:
            self._updating = False
        self._refresh_summary()

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth, self._color_mode)
