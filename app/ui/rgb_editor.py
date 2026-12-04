"""RGB per-pixel override editor (V1.2, FR-C).

A separate dialog from the grey-scale :mod:`app.ui.canvas_editor`: that one
edits a *layer's paint map*, whereas this one edits the project-wide RGB
override table that sits on top of the whole layer stack.  Keeping them apart
means the grey path is untouched and its behaviour cannot regress.

Tools: brush (with square size), flood fill, Bresenham line, colour picker and
an eraser that removes a pixel's override so the layer below shows through.
"""

from __future__ import annotations

import logging

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import max_value, quantise_for_8bit
from app.core.pixel_overrides import OverrideMap, parse_key
from app.ui.i18n import tr

logger = logging.getLogger(__name__)

TOOL_BRUSH = "brush"
TOOL_FILL = "fill"
TOOL_LINE = "line"
TOOL_PICK = "pick"
TOOL_ERASE = "erase"

TOOL_LABELS = (
    (TOOL_BRUSH, "rgb.tool.brush"),
    (TOOL_FILL, "rgb.tool.fill"),
    (TOOL_LINE, "rgb.tool.line"),
    (TOOL_PICK, "rgb.tool.pick"),
    (TOOL_ERASE, "rgb.tool.erase"),
)


class OverrideCanvas(QWidget):
    """Downscaled canvas showing the composited image plus the override map."""

    cursorMoved = Signal(int, int, object)
    changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._width = 1
        self._height = 1
        self._bit_depth = 8
        self._color_mode = "rgb"
        self._base: npt.NDArray[np.uint16] | None = None
        self._map = OverrideMap()
        self._tool = TOOL_BRUSH
        self._brush: list[int] = [255, 255, 255]
        self._brush_size = 1
        self._zoom = 1.0
        self._offset = QPoint(0, 0)
        self._painting = False
        self._line_start: tuple[int, int] | None = None
        self._line_preview: tuple[tuple[int, int], tuple[int, int]] | None = None

        self.setMouseTracking(True)
        self.setMinimumSize(460, 340)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # -- configuration -----------------------------------------------------

    def configure(
        self,
        *,
        width: int,
        height: int,
        bit_depth: int,
        color_mode: str,
        base: npt.NDArray[np.uint16],
        override_map: OverrideMap,
    ) -> None:
        self._width = max(1, width)
        self._height = max(1, height)
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        self._base = base
        self._map = OverrideMap({k: list(v) for k, v in override_map.entries.items()})
        self._fit()
        self.update()

    def set_tool(self, tool: str) -> None:
        self._tool = tool

    def set_brush(self, values: list[int]) -> None:
        self._brush = [int(v) for v in values]

    def set_brush_size(self, size: int) -> None:
        self._brush_size = max(1, int(size))

    def override_map(self) -> OverrideMap:
        return OverrideMap({k: list(v) for k, v in self._map.entries.items()})

    # -- geometry ----------------------------------------------------------

    def _fit(self) -> None:
        scale = min(
            (self.width() - 8) / self._width,
            (self.height() - 8) / self._height,
        )
        self._zoom = max(0.01, min(8.0, scale))
        self._offset = QPoint(
            int((self.width() - self._width * self._zoom) / 2),
            int((self.height() - self._height * self._zoom) / 2),
        )

    def resizeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().resizeEvent(event)
        self._fit()

    def _to_pixel(self, position: QPoint) -> tuple[int, int] | None:
        x = int((position.x() - self._offset.x()) / self._zoom)
        y = int((position.y() - self._offset.y()) / self._zoom)
        if 0 <= x < self._width and 0 <= y < self._height:
            return x, y
        return None

    # -- composition -------------------------------------------------------

    def _compose(self) -> npt.NDArray[np.uint16]:
        """Base image with the override map applied (what export would show)."""
        if self._base is None:
            return np.zeros((self._height, self._width, 3), dtype=np.uint16)

        canvas = self._base.copy()
        top = max_value(self._bit_depth)
        for key, value in self._map.entries.items():
            parsed = parse_key(key)
            if parsed is None:
                continue
            x, y = parsed
            if not (0 <= x < self._width and 0 <= y < self._height):
                continue
            if canvas.ndim == 3:
                channels = list(value) + [0] * (3 - len(value))
                canvas[y, x] = [min(top, max(0, int(c))) for c in channels[:3]]
            else:
                canvas[y, x] = min(top, max(0, int(value[0])))
        return canvas

    def paintEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(32, 32, 36))

        canvas = self._compose()
        eight = np.ascontiguousarray(quantise_for_8bit(canvas, self._bit_depth))
        image = (
            QImage(
                eight.data, self._width, self._height, eight.strides[0],
                QImage.Format.Format_Grayscale8,
            )
            if eight.ndim == 2
            else QImage(
                eight.data, self._width, self._height, eight.strides[0],
                QImage.Format.Format_RGB888,
            )
        )
        target = QRect(
            self._offset.x(), self._offset.y(),
            max(1, int(self._width * self._zoom)),
            max(1, int(self._height * self._zoom)),
        )
        painter.drawImage(target, image.copy())
        painter.setPen(QPen(QColor(0, 200, 255), 1))
        painter.drawRect(target.adjusted(0, 0, -1, -1))

        if self._line_preview is not None:
            (x0, y0), (x1, y1) = self._line_preview
            painter.setPen(QPen(QColor(255, 140, 0), 1, Qt.PenStyle.DashLine))
            painter.drawLine(
                self._offset.x() + int((x0 + 0.5) * self._zoom),
                self._offset.y() + int((y0 + 0.5) * self._zoom),
                self._offset.x() + int((x1 + 0.5) * self._zoom),
                self._offset.y() + int((y1 + 0.5) * self._zoom),
            )

    # -- painting primitives -----------------------------------------------

    def _brush_coords(self, x: int, y: int) -> list[tuple[int, int]]:
        size = self._brush_size
        if size <= 1:
            return [(x, y)]
        start = size // 2
        return [
            (x + dx, y + dy)
            for dx in range(-start, size - start)
            for dy in range(-start, size - start)
            if 0 <= x + dx < self._width and 0 <= y + dy < self._height
        ]

    def _paint(self, x: int, y: int) -> None:
        coords = self._brush_coords(x, y)
        if self._tool == TOOL_ERASE:
            for cx, cy in coords:
                self._map.remove(cx, cy)
        else:
            self._map.set_many(coords, self._brush)

    def _paint_line(self, start: tuple[int, int], end: tuple[int, int]) -> None:
        x0, y0 = start
        x1, y1 = end
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        error = dx + dy
        while True:
            self._paint(x0, y0)
            if x0 == x1 and y0 == y1:
                break
            doubled = 2 * error
            if doubled >= dy:
                error += dy
                x0 += sx
            if doubled <= dx:
                error += dx
                y0 += sy

    def _flood_fill(self, x: int, y: int) -> None:
        canvas = self._compose()
        top = max_value(self._bit_depth)
        target = (
            tuple(int(c) for c in canvas[y, x])
            if canvas.ndim == 3
            else int(canvas[y, x])
        )
        padded = [int(v) for v in self._brush[:3]] + [0, 0, 0]
        replacement: object
        if canvas.ndim == 3:
            replacement = tuple(
                min(top, max(0, padded[index])) for index in range(3)
            )
        else:
            replacement = min(top, max(0, int(self._brush[0])))
        if target == replacement:
            return

        visited = np.zeros((self._height, self._width), dtype=bool)
        stack = [(x, y)]
        coords: list[tuple[int, int]] = []

        while stack:
            cx, cy = stack.pop()
            if cx < 0 or cx >= self._width or cy < 0 or cy >= self._height:
                continue
            if visited[cy, cx]:
                continue
            current = (
                tuple(int(c) for c in canvas[cy, cx])
                if canvas.ndim == 3
                else int(canvas[cy, cx])
            )
            if current != target:
                continue
            visited[cy, cx] = True
            coords.append((cx, cy))
            stack.append((cx + 1, cy))
            stack.append((cx - 1, cy))
            stack.append((cx, cy + 1))
            stack.append((cx, cy - 1))

        if coords:
            self._map.set_many(coords, self._brush)

    # -- interaction -------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        target = self._to_pixel(event.position().toPoint())
        if target is None:
            return
        x, y = target

        if self._tool == TOOL_PICK:
            canvas = self._compose()
            if canvas.ndim == 3:
                self._brush = [int(c) for c in canvas[y, x]]
            else:
                self._brush = [int(canvas[y, x])]
            self.changed.emit()
            self.cursorMoved.emit(x, y, tuple(self._brush) if canvas.ndim == 3
                                  else self._brush[0])
            return

        if self._tool == TOOL_LINE:
            if self._line_start is None:
                self._line_start = (x, y)
                self._line_preview = (self._line_start, self._line_start)
            else:
                self._paint_line(self._line_start, (x, y))
                self._line_start = None
                self._line_preview = None
                self.changed.emit()
            self.update()
            return

        if self._tool == TOOL_FILL:
            self._flood_fill(x, y)
            self.changed.emit()
            self.update()
            return

        self._painting = True
        self._paint(x, y)
        self.changed.emit()
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        target = self._to_pixel(event.position().toPoint())
        if target is None:
            self.cursorMoved.emit(-1, -1, None)
            return

        x, y = target
        canvas = self._compose()
        value = canvas[y, x]
        payload: object = (
            tuple(int(c) for c in value) if canvas.ndim == 3 else int(value)
        )
        self.cursorMoved.emit(x, y, payload)

        if self._painting and self._tool in (TOOL_BRUSH, TOOL_ERASE):
            self._paint(x, y)
            self.changed.emit()
            self.update()
        elif self._line_start is not None and self._tool == TOOL_LINE:
            self._line_preview = (self._line_start, (x, y))
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._painting = False
        super().mouseReleaseEvent(event)


class RgbOverrideDialog(QDialog):
    """Modal editor for the project-wide RGB override map."""

    def __init__(
        self,
        *,
        base: npt.NDArray[np.uint16],
        bit_depth: int,
        color_mode: str,
        overrides: OverrideMap,
        brush_values: list[int],
        brush_size: int = 1,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("rgb.editor.title"))
        self.resize(960, 720)
        self._bit_depth = bit_depth

        height, width = base.shape[:2]
        self.canvas = OverrideCanvas(self)
        self.canvas.configure(
            width=width, height=height, bit_depth=bit_depth,
            color_mode=color_mode, base=base, override_map=overrides,
        )
        self.canvas.set_brush(brush_values)
        self.canvas.set_brush_size(brush_size)

        self._coord = QLabel(tr("patch.coord.none"), self)
        self._pixel = QLabel(tr("rgb.pixel.none"), self)
        self._brush = QLabel(self)
        self._count = QLabel(self)

        tool_combo = QComboBox(self)
        for tool, label in TOOL_LABELS:
            tool_combo.addItem(tr(label), tool)
        tool_combo.currentIndexChanged.connect(
            lambda _i: self.canvas.set_tool(str(tool_combo.currentData()))
        )

        size_spin = QSpinBox(self)
        size_spin.setRange(1, 64)
        size_spin.setValue(brush_size)
        size_spin.setMinimumWidth(80)
        size_spin.valueChanged.connect(self.canvas.set_brush_size)

        tools_box = QGroupBox(tr("patch.tools"), self)
        tools_form = QFormLayout(tools_box)
        tools_form.addRow(tr("patch.tool"), tool_combo)
        tools_form.addRow(tr("rgb.brush_size"), size_spin)

        clear_button = QPushButton(tr("rgb.clear_overrides"), self)
        clear_button.clicked.connect(self._clear)

        status = QHBoxLayout()
        status.addWidget(self._coord)
        status.addWidget(self._pixel)
        status.addWidget(self._brush)
        status.addWidget(self._count)
        status.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(status)
        layout.addWidget(tools_box)
        layout.addWidget(clear_button)
        layout.addWidget(buttons)

        self.canvas.cursorMoved.connect(self._on_cursor)
        self.canvas.changed.connect(self._refresh)
        self._refresh()

    # -- handlers ----------------------------------------------------------

    def _clear(self) -> None:
        from PySide6.QtWidgets import QMessageBox

        if len(self.canvas.override_map()) == 0:
            return
        answer = QMessageBox.question(
            self, tr("rgb.clear_overrides"),
            tr("rgb.clear_confirm").format(n=len(self.canvas.override_map())),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self.canvas._base is not None:
            self.canvas.configure(
                width=self.canvas._width, height=self.canvas._height,
                bit_depth=self._bit_depth, color_mode="rgb",
                base=self.canvas._base, override_map=OverrideMap(),
            )
        self._refresh()

    def _refresh(self) -> None:
        self._count.setText(
            tr("rgb.override_summary").format(n=len(self.canvas.override_map()))
        )
        brush = self.canvas._brush
        if len(brush) >= 3:
            self._brush.setText(f"brush: R{brush[0]} G{brush[1]} B{brush[2]}")
        else:
            self._brush.setText(f"brush: {brush[0]}")

    def _on_cursor(self, x: int, y: int, value: object) -> None:
        if x < 0 or y < 0:
            self._coord.setText(tr("patch.coord.none"))
            return
        self._coord.setText(f"({x}, {y})")
        if value is None:
            self._pixel.setText(tr("rgb.pixel.none"))
        elif isinstance(value, tuple):
            self._pixel.setText(f"({value[0]}, {value[1]}, {value[2]})")
        else:
            self._pixel.setText(f"({value})")
        self._refresh()

    def override_map(self) -> OverrideMap:
        return self.canvas.override_map()

    def brush_values(self) -> list[int]:
        return list(self.canvas._brush)
