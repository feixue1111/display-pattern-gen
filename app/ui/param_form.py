"""Parameter form builder driven by :class:`ParamSpec` declarations.

A pattern's UI is generated from its ``param_specs``; no hand-written widget
code exists per pattern.  This is what makes adding a pattern a two-step
operation.
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QWidget,
)

from app.core.patterns.base import ParamSpec, ParamType
from app.ui.i18n import tr

logger = logging.getLogger(__name__)


class ParamForm(QWidget):
    """A form of widgets bound to a parameter dict."""

    valueChanged = Signal()

    def __init__(self, specs: tuple[ParamSpec, ...], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._specs = specs
        self._widgets: dict[str, QWidget] = {}
        self._bit_depth = 8
        self._updating = False

        layout = QFormLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        for spec in specs:
            widget = self._build_widget(spec)
            self._widgets[spec.key] = widget
            layout.addRow(tr(spec.label), widget)
            if spec.tooltip:
                widget.setToolTip(tr(spec.tooltip))

        self.setLayout(layout)

    # -- public API --------------------------------------------------------

    def set_bit_depth(self, bit_depth: int) -> None:
        """Update integer ranges that are bounded by the bit depth."""
        self._bit_depth = bit_depth
        top = (1 << bit_depth) - 1
        for spec in self._specs:
            if spec.kind is ParamType.INT and spec.max_is_bitdepth:
                widget = self._widgets.get(spec.key)
                if isinstance(widget, QSpinBox):
                    self._updating = True
                    try:
                        widget.setMaximum(top)
                    finally:
                        self._updating = False

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for spec in self._specs:
            widget = self._widgets[spec.key]
            out[spec.key] = self._read_widget(spec, widget)
        return out

    def set_values(self, params: dict[str, Any]) -> None:
        self._updating = True
        try:
            for spec in self._specs:
                widget = self._widgets.get(spec.key)
                if widget is None:
                    continue
                self._write_widget(spec, widget, params.get(spec.key, spec.default))
        finally:
            self._updating = False

    def set_enabled_for(self, key: str, enabled: bool) -> None:
        widget = self._widgets.get(key)
        if widget is not None:
            widget.setEnabled(enabled)

    # -- widget construction ----------------------------------------------

    def _build_widget(self, spec: ParamSpec) -> QWidget:
        if spec.kind is ParamType.INT:
            spin = QSpinBox()
            spin.setRange(
                0 if spec.minimum is None else int(spec.minimum),
                (1 << 16) - 1 if spec.max_is_bitdepth else int(spec.maximum or 1 << 20),
            )
            spin.setValue(int(spec.default))
            spin.setKeyboardTracking(False)
            spin.valueChanged.connect(self._emit_changed)
            return spin

        if spec.kind is ParamType.FLOAT:
            dspin = QDoubleSpinBox()
            dspin.setDecimals(3)
            dspin.setSingleStep(0.1)
            dspin.setRange(
                0.0 if spec.minimum is None else float(spec.minimum),
                1e9 if spec.maximum is None else float(spec.maximum),
            )
            dspin.setValue(float(spec.default))
            dspin.setKeyboardTracking(False)
            dspin.valueChanged.connect(self._emit_changed)
            return dspin

        if spec.kind is ParamType.BOOL:
            check = QCheckBox()
            check.setChecked(bool(spec.default))
            check.toggled.connect(self._emit_changed)
            return check

        if spec.kind is ParamType.CHOICE:
            combo = QComboBox()
            for value, label in spec.choices:
                combo.addItem(tr(label), value)
            index = combo.findData(spec.default)
            combo.setCurrentIndex(max(0, index))
            combo.currentIndexChanged.connect(self._emit_changed)
            return combo

        line = QLineEdit(str(spec.default))
        line.editingFinished.connect(self._emit_changed)
        return line

    def _read_widget(self, spec: ParamSpec, widget: QWidget) -> Any:
        if isinstance(widget, QSpinBox):
            return widget.value()
        if isinstance(widget, QDoubleSpinBox):
            return widget.value()
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        if isinstance(widget, QComboBox):
            return widget.currentData()
        if isinstance(widget, QLineEdit):
            return widget.text()
        return spec.default

    def _write_widget(self, spec: ParamSpec, widget: QWidget, value: Any) -> None:
        if isinstance(widget, QSpinBox):
            widget.setValue(int(value))
        elif isinstance(widget, QDoubleSpinBox):
            widget.setValue(float(value))
        elif isinstance(widget, QCheckBox):
            widget.setChecked(bool(value))
        elif isinstance(widget, QComboBox):
            index = widget.findData(value)
            if index >= 0:
                widget.setCurrentIndex(index)
        elif isinstance(widget, QLineEdit):
            widget.setText(str(value))

    def _emit_changed(self, *_args: object) -> None:
        if not self._updating:
            self.valueChanged.emit()
