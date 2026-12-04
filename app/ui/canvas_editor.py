"""Canvas pixel editor (FR-2 d, M4).

A full-resolution painting surface for the ``pixel_edit`` layer.  Unlike the
patch editor — which edits a small repeating unit — this one works on the
logical canvas, so it renders at a downsampled scale while displaying exact
coordinates and values.

Tools: brush, flood fill, line, picker.  Every stroke returns a new paint map;
the dialog itself holds no undo state, because undo lives in the main window's
project-wide stack.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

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
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import max_value, parse_value, quantise_for_8bit
from app.ui.i18n import tr

logger = logging.getLogger(__name__)

TOOL_BRUSH = "brush"
TOOL_FILL = "fill"
TOOL_LINE = "line"
TOOL_PICK = "pick"

TOOL_LABELS = (
    (TOOL_BRUSH, "patch.tool.brush"),
    (TOOL_FILL, "patch.tool.fill"),
    (TOOL_LINE, "patch.tool.line"),
    (TOOL_PICK, "patch.tool.pick"),
)


@dataclass
class PaintMap:
    """Sparse overlay: coordinates plus values, one row per painted pixel."""

    coords: npt.NDArray[np.int64]
    values: npt.NDArray[np.uint16]

    @classmethod
    def empty(cls) -> PaintMap:
        return cls(
            coords=np.zeros((0, 2), dtype=np.int64),
            values=np.zeros((0,), dtype=np.uint16),
        )

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def copy(self) -> PaintMap:
        return PaintMap(self.coords.copy(), self.values.copy())

    def with_point(self, x: int, y: int, value: int, *, replace: bool = True) -> PaintMap:
        """Return a new map with one point set (replacing an existing one)."""
        if replace and len(self):
            keep = ~((self.coords[:, 0] == x) & (self.coords[:, 1] == y))
            coords = self.coords[keep]
            values = self.values[keep]
        else:
            coords = self.coords
            values = self.values
        return PaintMap(
            coords=np.vstack([coords, np.array([[x, y]], dtype=np.int64)]),
            values=np.concatenate(
                [values, np.array([value], dtype=np.uint16)]
            ),
        )

    def with_points(
        self, xs: npt.ArrayLike, ys: npt.ArrayLike, value: int
    ) -> PaintMap:
        """Bulk add many coordinates at one value, de-duplicating them."""
        xa = np.asarray(xs, dtype=np.int64).ravel()
        ya = np.asarray(ys, dtype=np.int64).ravel()
        if xa.size == 0:
            return self.copy()
        count = min(xa.size, ya.size)
        new = np.stack([xa[:count], ya[:count]], axis=1)

        if len(self):
            existing: set[tuple[int, int]] = {
                (int(row[0]), int(row[1])) for row in self.coords
            }
            keep = np.array(
                [
                    (int(row[0]), int(row[1])) not in existing
                    for row in new
                ],
                dtype=bool,
            )
            new = new[keep]
        if new.shape[0] == 0:
            return self.copy()
        return PaintMap(
            coords=np.vstack([self.coords, new.astype(np.int64)]),
            values=np.concatenate(
                [
                    self.values,
                    np.full(new.shape[0], value, dtype=np.uint16),
                ]
            ),
        )

    def lookup(self, x: int, y: int) -> int | None:
        if not len(self):
            return None
        hits = (self.coords[:, 0] == x) & (self.coords[:, 1] == y)
        if not hits.any():
            return None
        return int(self.values[np.argmax(hits)])

    def to_dict(self) -> dict[str, object]:
        from app.core.patterns.pixel_edit import PixelEditPattern

        return {
            "encoding_version": 1,
            "count": len(self),
            "paint": PixelEditPattern.encode_paint(self.coords, self.values),
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> PaintMap:
        from app.core.patterns.pixel_edit import PixelEditPattern

        coords, values = PixelEditPattern.decode_paint(str(data.get("paint", "")))
        return cls(coords, values)


class CanvasWidget(QWidget):
    """Downscaled canvas view with exact coordinate reporting."""

    cursorMoved = Signal(int, int, object)
    edited = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._width = 1
        self._height = 1
        self._bit_depth = 8
        self._color_mode = "gray"
        self._background = 0
        self._paint = PaintMap.empty()
        self._tool = TOOL_BRUSH
        self._value = 0
        self._zoom = 1.0
        self._offset = QPoint(0, 0)
        self._line_start: tuple[int, int] | None = None
        self._line_preview: tuple[tuple[int, int], tuple[int, int]] | None = None
        self._painting = False

        self.setMouseTracking(True)
        self.setMinimumSize(420, 320)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # -- configuration -----------------------------------------------------

    def configure(
        self,
        width: int,
        height: int,
        *,
        bit_depth: int,
        color_mode: str,
        background: int,
        paint: PaintMap,
    ) -> None:
        self._width = max(1, width)
        self._height = max(1, height)
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        self._background = background
        self._paint = paint.copy()
        self._fit()
        self.update()

    def set_paint(self, paint: PaintMap) -> None:
        self._paint = paint.copy()
        self.update()

    def paint_map(self) -> PaintMap:
        return self._paint.copy()

    def set_background(self, value: int) -> None:
        self._background = value
        self.update()

    def set_tool(self, tool: str) -> None:
        self._tool = tool

    def set_value(self, value: int) -> None:
        self._value = value

    @property
    def canvas_size(self) -> tuple[int, int]:
        return self._width, self._height

    # -- geometry ----------------------------------------------------------

    def _fit(self) -> None:
        if self._width <= 0 or self._height <= 0:
            return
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

    # -- rendering ---------------------------------------------------------

    def _compose(self) -> npt.NDArray[np.uint16]:
        top = max_value(self._bit_depth)
        background = min(max(0, self._background), top)
        canvas: npt.NDArray[np.uint16]
        if self._color_mode == "rgb":
            canvas = np.full((self._height, self._width, 3), background, dtype=np.uint16)
        else:
            canvas = np.full((self._height, self._width), background, dtype=np.uint16)

        if len(self._paint):
            coords = self._paint.coords
            values = np.clip(self._paint.values.astype(np.int64), 0, top).astype(np.uint16)
            inside = (
                (coords[:, 0] >= 0)
                & (coords[:, 0] < self._width)
                & (coords[:, 1] >= 0)
                & (coords[:, 1] < self._height)
            )
            xs = coords[inside, 0]
            ys = coords[inside, 1]
            vals = values[inside]
            if canvas.ndim == 3:
                canvas[ys, xs, :] = vals[:, None]
            else:
                canvas[ys, xs] = vals
        return canvas

    def paintEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(32, 32, 36))

        canvas = self._compose()
        eight = np.ascontiguousarray(quantise_for_8bit(canvas, self._bit_depth))
        image = (
            QImage(
                eight.data,
                self._width,
                self._height,
                eight.strides[0],
                QImage.Format.Format_Grayscale8,
            )
            if eight.ndim == 2
            else QImage(
                eight.data,
                self._width,
                self._height,
                eight.strides[0],
                QImage.Format.Format_RGB888,
            )
        )
        target = QRect(
            self._offset.x(),
            self._offset.y(),
            max(1, int(self._width * self._zoom)),
            max(1, int(self._height * self._zoom)),
        )
        painter.drawImage(
            target,
            image.copy(),
        )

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

    # -- interaction -------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        target = self._to_pixel(event.position().toPoint())
        if target is None:
            return
        x, y = target

        if self._tool == TOOL_PICK:
            picked = self._paint.lookup(x, y)
            self._value = int(picked) if picked is not None else self._background
            self.edited.emit()
            return

        if self._tool == TOOL_LINE:
            if self._line_start is None:
                self._line_start = (x, y)
                self._line_preview = (self._line_start, self._line_start)
            else:
                self._paint = self._paint.with_points(
                    *self._line_points(self._line_start, (x, y)),
                    value=self._value,
                )
                self._line_start = None
                self._line_preview = None
                self.edited.emit()
            self.update()
            return

        self._painting = True
        if self._tool == TOOL_FILL:
            xs, ys = self._flood_fill(x, y)
            self._paint = self._paint.with_points(xs, ys, value=self._value)
            self._painting = False
            self.edited.emit()
            self.update()
            return

        self._paint = self._paint.with_point(x, y, self._value)
        self.edited.emit()
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        target = self._to_pixel(event.position().toPoint())
        if target is None:
            self.cursorMoved.emit(-1, -1, None)
            return

        x, y = target
        painted = self._paint.lookup(x, y)
        value: object = painted if painted is not None else self._background
        if self._color_mode == "rgb":
            value = (value, value, value)
        self.cursorMoved.emit(x, y, value)

        if self._painting and self._tool == TOOL_BRUSH:
            self._paint = self._paint.with_point(x, y, self._value)
            self.edited.emit()
            self.update()
        elif self._line_start is not None and self._tool == TOOL_LINE:
            self._line_preview = (self._line_start, (x, y))
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._painting = False
        super().mouseReleaseEvent(event)

    # -- primitives --------------------------------------------------------

    @staticmethod
    def _line_points(
        start: tuple[int, int], end: tuple[int, int]
    ) -> tuple[list[int], list[int]]:
        """Bresenham line, returned as parallel coordinate lists."""
        x0, y0 = start
        x1, y1 = end
        xs: list[int] = []
        ys: list[int] = []

        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        error = dx + dy

        while True:
            xs.append(x0)
            ys.append(y0)
            if x0 == x1 and y0 == y1:
                break
            doubled = 2 * error
            if doubled >= dy:
                error += dy
                x0 += sx
            if doubled <= dx:
                error += dx
                y0 += sy
        return xs, ys

    def _flood_fill(self, x: int, y: int) -> tuple[list[int], list[int]]:
        """Bounded flood fill over the *composed* image.

        The canvas can be up to 8192², so this walks a boolean visited array
        rather than a per-pixel recursion.
        """
        canvas = self._compose()
        target = canvas[y, x] if canvas.ndim == 2 else tuple(int(c) for c in canvas[y, x])

        visited = np.zeros((self._height, self._width), dtype=bool)
        stack = [(x, y)]
        xs: list[int] = []
        ys: list[int] = []

        while stack:
            cx, cy = stack.pop()
            if cx < 0 or cx >= self._width or cy < 0 or cy >= self._height:
                continue
            if visited[cy, cx]:
                continue
            current = (
                canvas[cy, cx]
                if canvas.ndim == 2
                else tuple(int(c) for c in canvas[cy, cx])
            )
            if current != target:
                continue
            visited[cy, cx] = True
            xs.append(cx)
            ys.append(cy)
            stack.append((cx + 1, cy))
            stack.append((cx - 1, cy))
            stack.append((cx, cy + 1))
            stack.append((cx, cy - 1))

        return xs, ys


class CanvasEditorDialog(QDialog):
    """Modal editor for the pixel_edit layer."""

    def __init__(
        self,
        *,
        width: int,
        height: int,
        bit_depth: int,
        color_mode: str,
        background: int,
        paint: PaintMap,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("canvas.editor.title"))
        self.resize(900, 700)
        self._bit_depth = bit_depth

        self.canvas = CanvasWidget(self)
        self.canvas.configure(
            width,
            height,
            bit_depth=bit_depth,
            color_mode=color_mode,
            background=background,
            paint=paint,
        )

        self._coord_label = QLabel(tr("patch.coord.none"), self)
        self._value_label = QLabel(tr("patch.value.none"), self)
        self._count_label = QLabel(self)

        tool_combo = QComboBox(self)
        for tool, label in TOOL_LABELS:
            tool_combo.addItem(tr(label), tool)
        tool_combo.currentIndexChanged.connect(
            lambda _index: self.canvas.set_tool(str(tool_combo.currentData()))
        )

        self.value_edit = QLineEdit(self)
        self.value_edit.setText(str(max_value(bit_depth)))
        self.value_edit.editingFinished.connect(self._apply_value)

        self.background_edit = QLineEdit(self)
        self.background_edit.setText(str(background))
        self.background_edit.editingFinished.connect(self._apply_background)

        clear_button = QPushButton(tr("canvas.clear"), self)
        clear_button.clicked.connect(self._clear)

        tools_box = QGroupBox(tr("patch.tools"), self)
        tools_layout = QFormLayout(tools_box)
        tools_layout.addRow(tr("patch.tool"), tool_combo)
        tools_layout.addRow(tr("patch.value"), self.value_edit)
        tools_layout.addRow(tr("canvas.background"), self.background_edit)
        tools_layout.addRow("", clear_button)

        status = QHBoxLayout()
        status.addWidget(self._coord_label)
        status.addWidget(self._value_label)
        status.addWidget(self._count_label)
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
        layout.addWidget(buttons)

        self.canvas.cursorMoved.connect(self._on_cursor)
        self.canvas.edited.connect(self._refresh_count)
        self._refresh_count()

    # -- handlers ----------------------------------------------------------

    def _apply_value(self) -> None:
        try:
            value, clamped = parse_value(self.value_edit.text(), self._bit_depth)
        except ValueError as exc:
            self._value_label.setText(str(exc))
            return
        if clamped:
            self.value_edit.setText(str(value))
        self.canvas.set_value(value)

    def _apply_background(self) -> None:
        try:
            value, _ = parse_value(self.background_edit.text(), self._bit_depth)
        except ValueError:
            return
        self.canvas.set_background(value)

    def _clear(self) -> None:
        self.canvas.set_paint(PaintMap.empty())
        self._refresh_count()

    def _refresh_count(self) -> None:
        self._count_label.setText(
            tr("canvas.count").format(n=len(self.canvas.paint_map()))
        )

    def _on_cursor(self, x: int, y: int, value: object) -> None:
        if x < 0 or y < 0:
            self._coord_label.setText(tr("patch.coord.none"))
            return
        self._coord_label.setText(f"({x}, {y})")
        if value is None:
            self._value_label.setText(tr("patch.value.none"))
        elif isinstance(value, tuple):
            self._value_label.setText(f"R{value[0]} G{value[1]} B{value[2]}")
        else:
            self._value_label.setText(str(value))

    # -- results -----------------------------------------------------------

    def background(self) -> int:
        try:
            value, _ = parse_value(self.background_edit.text(), self._bit_depth)
        except ValueError:
            return 0
        return value

    def paint(self) -> PaintMap:
        return self.canvas.paint_map()
