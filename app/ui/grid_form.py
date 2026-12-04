"""Bespoke forms for the M4 patterns.

* :class:`GridForm` edits an M×N grid of grey values (FR-2 b).
* :class:`PixelForm` launches the canvas editor (FR-2 d).
"""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import max_value
from app.core.patterns.gray_grid import MAX_GRID
from app.core.patterns.pixel_edit import PixelEditPattern
from app.ui.canvas_editor import CanvasEditorDialog, PaintMap
from app.ui.i18n import tr

logger = logging.getLogger(__name__)


class GridForm(QWidget):
    """M×N table of grey values with row/column increments."""

    valueChanged = Signal()

    MAX_CELLS = 256  # 16×16 inline; larger grids use increments

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating = False
        self._bit_depth = 8
        self._color_mode = "gray"
        self._editors: list[QLineEdit] = []

        self.cols_spin = QSpinBox(self)
        self.cols_spin.setRange(1, MAX_GRID)
        self.cols_spin.setValue(4)
        self.cols_spin.setMinimumWidth(80)

        self.rows_spin = QSpinBox(self)
        self.rows_spin.setRange(1, MAX_GRID)
        self.rows_spin.setValue(3)
        self.rows_spin.setMinimumWidth(80)

        self.row_increment = QSpinBox(self)
        self.row_increment.setRange(-32768, 32768)
        self.row_increment.setValue(0)
        self.row_increment.setMinimumWidth(110)

        self.col_increment = QSpinBox(self)
        self.col_increment.setRange(-32768, 32768)
        self.col_increment.setValue(0)
        self.col_increment.setMinimumWidth(110)

        shape_row = QFormLayout()
        shape_row.addRow(tr("param.grid_cols"), self.cols_spin)
        shape_row.addRow(tr("param.grid_rows"), self.rows_spin)
        shape_row.addRow(tr("param.grid_row_increment"), self.row_increment)
        shape_row.addRow(tr("param.grid_col_increment"), self.col_increment)

        shape_box = QGroupBox(tr("grid.shape"), self)
        shape_box.setLayout(shape_row)

        self._grid_container = QWidget(self)
        self._grid_layout = QGridLayout(self._grid_container)
        self._grid_layout.setContentsMargins(0, 0, 0, 0)
        self._grid_layout.setSpacing(2)

        self._hint = QLabel(self)
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet("color: #8a6d3b;")

        self.fill_all_button = QPushButton(tr("grid.fill_all"), self)
        self.fill_all_button.clicked.connect(self._on_fill_all)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(shape_box)
        layout.addWidget(self._grid_container)
        layout.addWidget(self.fill_all_button)
        layout.addWidget(self._hint)

        self.cols_spin.valueChanged.connect(self._rebuild)
        self.rows_spin.valueChanged.connect(self._rebuild)
        self.row_increment.valueChanged.connect(self._emit)
        self.col_increment.valueChanged.connect(self._emit)

        self._rebuild()

    # -- grid construction -------------------------------------------------

    def _rebuild(self) -> None:
        while self._grid_layout.count():
            item = self._grid_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._editors.clear()

        cols = self.cols_spin.value()
        rows = self.rows_spin.value()
        total = cols * rows
        inline = total <= self.MAX_CELLS

        self._grid_container.setVisible(inline)
        self.fill_all_button.setVisible(inline)
        self._hint.setText(
            "" if inline else tr("grid.too_many").format(n=total, limit=self.MAX_CELLS)
        )
        if not inline:
            if not self._updating:
                self.valueChanged.emit()
            return

        top = max_value(self._bit_depth)
        validator = QIntValidator(-1, top, self)

        for row in range(rows):
            for col in range(cols):
                editor = QLineEdit(self._grid_container)
                editor.setAlignment(Qt.AlignmentFlag.AlignCenter)
                editor.setValidator(validator)
                editor.setMaximumWidth(56)
                editor.setText("0")
                editor.editingFinished.connect(self._emit)
                self._grid_layout.addWidget(editor, row, col)
                self._editors.append(editor)

        if not self._updating:
            self.valueChanged.emit()

    def configure(self, bit_depth: int, color_mode: str) -> None:
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        top = max_value(bit_depth)
        for editor in self._editors:
            editor.setValidator(QIntValidator(-1, top, self))
        self._rebuild()

    # -- values ------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        cells: list[int] = []
        for editor in self._editors:
            try:
                cells.append(int(editor.text() or "0"))
            except ValueError:
                cells.append(0)
        return {
            "cols": self.cols_spin.value(),
            "rows": self.rows_spin.value(),
            "values": cells,
            "row_increment": self.row_increment.value(),
            "col_increment": self.col_increment.value(),
        }

    def set_values(self, params: dict[str, Any]) -> None:
        self._updating = True
        try:
            self.cols_spin.setValue(int(params.get("cols", 4)))
            self.rows_spin.setValue(int(params.get("rows", 3)))
            self.row_increment.setValue(int(params.get("row_increment", 0)))
            self.col_increment.setValue(int(params.get("col_increment", 0)))
        finally:
            self._updating = False

        self._rebuild()

        stored = params.get("values") or []
        self._updating = True
        try:
            for index, editor in enumerate(self._editors):
                value = stored[index] if index < len(stored) else 0
                editor.setText(str(value))
        finally:
            self._updating = False

    def _on_fill_all(self) -> None:
        if not self._editors:
            return
        seed = self._editors[0].text()
        for editor in self._editors[1:]:
            editor.setText(seed)
        self._emit()

    def _emit(self) -> None:
        if not self._updating:
            self.valueChanged.emit()

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(bit_depth, self._color_mode)


class PixelForm(QWidget):
    """Entry point to the full-canvas pixel editor."""

    valueChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._updating = False
        self._bit_depth = 8
        self._color_mode = "gray"
        self._width = 1920
        self._height = 1080
        self._paint = PaintMap.empty()
        self._background = 0

        self.background_spin = QSpinBox(self)
        self.background_spin.setRange(0, 65535)
        self.background_spin.setValue(0)
        self.background_spin.setMinimumWidth(110)

        self.edit_button = QPushButton(tr("canvas.open_editor"), self)
        self.edit_button.clicked.connect(self._open_editor)

        self._summary = QLabel(self)
        self._summary.setWordWrap(True)

        form = QFormLayout()
        form.addRow(tr("canvas.background"), self.background_spin)
        form.addRow("", self.edit_button)
        form.addRow("", self._summary)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(form)

        self.background_spin.valueChanged.connect(self._emit)
        self._refresh_summary()

    def configure(
        self, bit_depth: int, color_mode: str, width: int, height: int
    ) -> None:
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        self._width = width
        self._height = height
        self.background_spin.setMaximum(max_value(bit_depth))
        self._refresh_summary()

    def set_canvas_size(self, width: int, height: int) -> None:
        self._width = width
        self._height = height
        self._refresh_summary()

    # -- editor ------------------------------------------------------------

    def _open_editor(self) -> None:
        dialog = CanvasEditorDialog(
            width=self._width,
            height=self._height,
            bit_depth=self._bit_depth,
            color_mode=self._color_mode,
            background=self.background_spin.value(),
            paint=self._paint,
            parent=self,
        )
        if dialog.exec() == CanvasEditorDialog.DialogCode.Accepted:
            self._paint = dialog.paint()
            self._background = dialog.background()
            self._updating = True
            try:
                self.background_spin.setValue(self._background)
            finally:
                self._updating = False
            self._refresh_summary()
            self._emit()

    def _refresh_summary(self) -> None:
        self._summary.setText(
            tr("canvas.summary").format(
                n=len(self._paint), w=self._width, h=self._height
            )
        )

    # -- values ------------------------------------------------------------

    def values(self) -> dict[str, Any]:
        return {
            "background": self.background_spin.value(),
            "paint": PixelEditPattern.encode_paint(
                self._paint.coords, self._paint.values
            ),
        }

    def set_values(self, params: dict[str, Any]) -> None:
        self._updating = True
        try:
            self.background_spin.setValue(int(params.get("background", 0)))
        finally:
            self._updating = False
        try:
            coords, values = PixelEditPattern.decode_paint(
                str(params.get("paint", ""))
            )
            self._paint = PaintMap(coords, values)
        except Exception:
            logger.warning("could not decode pixel paint map", exc_info=True)
            self._paint = PaintMap.empty()
        self._refresh_summary()

    def _emit(self) -> None:
        if not self._updating:
            self.valueChanged.emit()

    def set_bit_depth(self, bit_depth: int) -> None:
        self.configure(
            bit_depth, self._color_mode, self._width, self._height
        )
