"""Parameter forms for the two-tone patterns (V1.7).

Each wraps the pattern's non-colour parameters around a shared
:class:`~app.ui.colour_form.ColourPair`, so every grey value in these patterns
can be set per channel.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.ui.colour_form import ColourPair, RampPair
from app.ui.i18n import tr


def _spin(minimum: int, maximum: int, value: int) -> QSpinBox:
    spin = QSpinBox()
    spin.setRange(minimum, maximum)
    spin.setValue(value)
    spin.setKeyboardTracking(False)
    spin.setMinimumWidth(90)
    return spin


def _combo(choices: list[tuple[str, str]], current: str) -> QComboBox:
    combo = QComboBox()
    combo.setMinimumWidth(120)
    for value, label in choices:
        combo.addItem(tr(label), value)
    index = combo.findData(current)
    if index >= 0:
        combo.setCurrentIndex(index)
    return combo


class CheckerboardForm(QWidget):
    """Checkerboard: cell size, phase and two independent colours."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bit_depth = 8
        self.cell_w = _spin(1, 4096, 8)
        self.cell_h = _spin(1, 4096, 8)
        self.phase = _spin(0, 1, 0)
        self.colour_a = ColourPair("a", "value_a", "param.value_a", parent=self)
        self.colour_b = ColourPair("b", "value_b", "param.value_b", parent=self)

        geometry = QFormLayout()
        geometry.addRow(tr("param.cell_width"), self.cell_w)
        geometry.addRow(tr("param.cell_height"), self.cell_h)
        geometry.addRow(tr("param.phase"), self.phase)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(geometry)
        from PySide6.QtWidgets import QGroupBox

        for pair in (self.colour_a, self.colour_b):
            box = QGroupBox(tr("param.value_a") if pair is self.colour_a
                            else tr("param.value_b"), self)
            inner = QVBoxLayout(box)
            inner.setContentsMargins(0, 2, 0, 2)
            inner.addWidget(pair)
            layout.addWidget(box)
            pair.valueChanged.connect(self.valueChanged)

        self.cell_w.valueChanged.connect(self.valueChanged)
        self.cell_h.valueChanged.connect(self.valueChanged)
        self.phase.valueChanged.connect(self.valueChanged)

    def configure(self, bit_depth: int) -> None:
        self._bit_depth = bit_depth
        self.colour_a.configure(bit_depth)
        self.colour_b.configure(bit_depth)

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth)

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "cell_w": self.cell_w.value(),
            "cell_h": self.cell_h.value(),
            "phase": self.phase.value(),
        }
        out.update(self.colour_a.values())
        out.update(self.colour_b.values())
        return out

    def set_values(self, params: dict[str, Any]) -> None:
        self.cell_w.setValue(int(params.get("cell_w", 8)))
        self.cell_h.setValue(int(params.get("cell_h", 8)))
        self.phase.setValue(int(params.get("phase", 0)))
        self.colour_a.set_values(params)
        self.colour_b.set_values(params)


class BarsForm(QWidget):
    """Bars: orientation, period, duty, phase and two colours."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bit_depth = 8
        self.orientation = _combo(
            [
                ("horizontal", "orientation.horizontal"),
                ("vertical", "orientation.vertical"),
                ("diag45", "orientation.diag45"),
                ("diag135", "orientation.diag135"),
            ],
            "vertical",
        )
        self.period = _spin(1, 8192, 16)
        self.duty = QDoubleSpinBox()
        self.duty.setDecimals(3)
        self.duty.setSingleStep(0.05)
        self.duty.setRange(0.0, 1.0)
        self.duty.setValue(0.5)
        self.duty.setKeyboardTracking(False)
        self.phase = _spin(0, 8191, 0)

        self.colour_a = ColourPair("a", "value_a", "param.value_a", parent=self)
        self.colour_b = ColourPair("b", "value_b", "param.value_b", parent=self)

        geometry = QFormLayout()
        geometry.addRow(tr("param.orientation"), self.orientation)
        geometry.addRow(tr("param.period"), self.period)
        geometry.addRow(tr("param.duty"), self.duty)
        geometry.addRow(tr("param.phase"), self.phase)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(geometry)
        from PySide6.QtWidgets import QGroupBox

        for pair in (self.colour_a, self.colour_b):
            box = QGroupBox(tr("param.value_a") if pair is self.colour_a
                            else tr("param.value_b"), self)
            inner = QVBoxLayout(box)
            inner.setContentsMargins(0, 2, 0, 2)
            inner.addWidget(pair)
            layout.addWidget(box)
            pair.valueChanged.connect(self.valueChanged)

        self.orientation.currentIndexChanged.connect(self.valueChanged)
        self.period.valueChanged.connect(self.valueChanged)
        self.duty.valueChanged.connect(self.valueChanged)
        self.phase.valueChanged.connect(self.valueChanged)

    def configure(self, bit_depth: int) -> None:
        self._bit_depth = bit_depth
        self.colour_a.configure(bit_depth)
        self.colour_b.configure(bit_depth)

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth)

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "orientation": str(self.orientation.currentData()),
            "period": self.period.value(),
            "duty": self.duty.value(),
            "phase": self.phase.value(),
        }
        out.update(self.colour_a.values())
        out.update(self.colour_b.values())
        return out

    def set_values(self, params: dict[str, Any]) -> None:
        index = self.orientation.findData(str(params.get("orientation", "vertical")))
        if index >= 0:
            self.orientation.setCurrentIndex(index)
        self.period.setValue(int(params.get("period", 16)))
        self.duty.setValue(float(params.get("duty", 0.5)))
        self.phase.setValue(int(params.get("phase", 0)))
        self.colour_a.set_values(params)
        self.colour_b.set_values(params)


class GrayStepsForm(QWidget):
    """Step wedge: steps, distribution, gamma, layout, start and stop colours."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bit_depth = 8
        self.steps = _spin(1, 256, 8)
        self.distribution = _combo(
            [("linear", "dist.linear"), ("log", "dist.log"),
             ("gamma", "dist.gamma")],
            "linear",
        )
        self.gamma = QDoubleSpinBox()
        self.gamma.setDecimals(3)
        self.gamma.setSingleStep(0.1)
        self.gamma.setRange(0.01, 10.0)
        self.gamma.setValue(2.2)
        self.gamma.setKeyboardTracking(False)
        self.layout_combo = _combo(
            [("horizontal", "layout.horizontal"), ("vertical", "layout.vertical"),
             ("checker", "layout.checker")],
            "horizontal",
        )
        self.ramp = RampPair(parent=self)
        self.ramp.valueChanged.connect(self.valueChanged)

        geometry = QFormLayout()
        geometry.addRow(tr("param.step_count"), self.steps)
        geometry.addRow(tr("param.distribution"), self.distribution)
        geometry.addRow(tr("param.gamma"), self.gamma)
        geometry.addRow(tr("param.layout"), self.layout_combo)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(geometry)
        layout.addWidget(self.ramp)

        self.steps.valueChanged.connect(self.valueChanged)
        self.distribution.currentIndexChanged.connect(self.valueChanged)
        self.gamma.valueChanged.connect(self.valueChanged)
        self.layout_combo.currentIndexChanged.connect(self.valueChanged)

    def configure(self, bit_depth: int) -> None:
        self._bit_depth = bit_depth
        self.ramp.configure(bit_depth)

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth)

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "steps": self.steps.value(),
            "distribution": str(self.distribution.currentData()),
            "gamma": self.gamma.value(),
            "layout": str(self.layout_combo.currentData()),
        }
        out.update(self.ramp.values())
        return out

    def set_values(self, params: dict[str, Any]) -> None:
        self.steps.setValue(int(params.get("steps", 8)))
        index = self.distribution.findData(str(params.get("distribution", "linear")))
        if index >= 0:
            self.distribution.setCurrentIndex(index)
        self.gamma.setValue(float(params.get("gamma", 2.2)))
        index = self.layout_combo.findData(str(params.get("layout", "horizontal")))
        if index >= 0:
            self.layout_combo.setCurrentIndex(index)
        self.ramp.set_values(params)


class GradientForm(QWidget):
    """Gradient: direction, gamma, and start/stop colours per channel."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._bit_depth = 8
        self.direction = _combo(
            [("horizontal", "orientation.horizontal"),
             ("vertical", "orientation.vertical"),
             ("radial", "orientation.radial")],
            "horizontal",
        )
        self.gamma = QDoubleSpinBox()
        self.gamma.setDecimals(3)
        self.gamma.setSingleStep(0.1)
        self.gamma.setRange(0.01, 10.0)
        self.gamma.setValue(1.0)
        self.gamma.setKeyboardTracking(False)
        self.ramp = RampPair(parent=self)
        self.ramp.valueChanged.connect(self.valueChanged)

        geometry = QFormLayout()
        geometry.addRow(tr("param.direction"), self.direction)
        geometry.addRow(tr("param.gamma"), self.gamma)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(geometry)
        layout.addWidget(self.ramp)

        self.direction.currentIndexChanged.connect(self.valueChanged)
        self.gamma.valueChanged.connect(self.valueChanged)

    def configure(self, bit_depth: int) -> None:
        self._bit_depth = bit_depth
        self.ramp.configure(bit_depth)

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth)

    def values(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "direction": str(self.direction.currentData()),
            "gamma": self.gamma.value(),
        }
        out.update(self.ramp.values())
        return out

    def set_values(self, params: dict[str, Any]) -> None:
        index = self.direction.findData(str(params.get("direction", "horizontal")))
        if index >= 0:
            self.direction.setCurrentIndex(index)
        self.gamma.setValue(float(params.get("gamma", 1.0)))
        self.ramp.set_values(params)
