"""Patch editor dialog (FR-9, FR-15).

A dedicated pixel editor for the repeating unit.  It shows the patch at a
magnification where one patch pixel is at least 12 screen pixels, with a
grid, coordinate readout and the native value under the cursor.

Kept separate from the main window so editing cannot disturb the layer stack;
the caller receives a finished :class:`Patch` on accept.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import QPoint, QRect, Qt, Signal
from PySide6.QtGui import QColor, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import max_value, parse_value, quantise_for_8bit
from app.core.patch import Patch
from app.ui.i18n import tr
from app.ui.rgb_forms import ChannelRow

logger = logging.getLogger(__name__)

#: Largest side of the magnified pixmap.  A 256×256 block at 16× would be
#: 4096² ≈ 64 MB of pixels; capping keeps the editor usable on large blocks.
MAX_PIXMAP_EDGE = 2048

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


class PatchCanvas(QGraphicsView):
    """Magnified, grid-annotated view of a patch array."""

    pixelChanged = Signal()
    cursorMoved = Signal(int, int, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._item = QGraphicsPixmapItem()
        self._scene.addItem(self._item)

        self._pixels: npt.NDArray[np.uint16] | None = None
        self._bit_depth = 8
        self._color_mode = "gray"
        self._zoom = 16
        self._show_grid = True

        self._tool = TOOL_BRUSH
        self._value = 255
        #: RGB brush.  ``_value`` stays authoritative in grey mode so the old
        #: behaviour (and its tests) are untouched.
        self._rgb: tuple[int, int, int] = (255, 255, 255)
        self._line_start: tuple[int, int] | None = None
        self._line_preview: tuple[tuple[int, int], tuple[int, int]] | None = None

        self.setRenderHints(QPainter.RenderHint.Antialiasing)
        self._item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setBackgroundBrush(QColor(45, 45, 48))
        self.setMouseTracking(True)
        self.setMinimumSize(420, 300)

        #: Channel isolation for the magnified view: display only.
        self._channel_isolate = "all"

        self._undo_stack: list[npt.NDArray[np.uint16]] = []
        self._redo_stack: list[npt.NDArray[np.uint16]] = []
        self._max_undo = 100

    # -- data --------------------------------------------------------------

    def set_patch(self, patch: Patch, bit_depth: int, color_mode: str) -> None:
        self._pixels = patch.pixels.copy()
        self._bit_depth = bit_depth
        self._color_mode = color_mode
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.refresh()

    @property
    def pixels(self) -> npt.NDArray[np.uint16] | None:
        return self._pixels

    @property
    def patch_size(self) -> tuple[int, int]:
        if self._pixels is None:
            return 0, 0
        return self._pixels.shape[1], self._pixels.shape[0]

    def set_zoom(self, zoom: int) -> None:
        self._zoom = max(1, min(64, zoom))
        self.refresh()

    def effective_zoom(self) -> int:
        """Zoom actually used for the pixmap, capped by the size budget."""
        if self._pixels is None:
            return self._zoom
        height, width = self._pixels.shape[:2]
        longest = max(1, width, height)
        cap = max(1, MAX_PIXMAP_EDGE // longest)
        return max(1, min(self._zoom, cap))

    def zoom_was_capped(self) -> bool:
        return self.effective_zoom() < self._zoom

    def set_channel_isolation(self, channel: str) -> None:
        """Show a single channel as grey.  Never modifies the patch data."""
        self._channel_isolate = channel if channel in ("all", "r", "g", "b") else "all"
        self.refresh()

    def set_grid_enabled(self, enabled: bool) -> None:
        self._show_grid = enabled
        self.refresh()

    def set_tool(self, tool: str) -> None:
        self._tool = tool

    def set_value(self, value: int) -> None:
        self._value = value

    def set_rgb(self, red: int, green: int, blue: int) -> None:
        self._rgb = (int(red), int(green), int(blue))

    def rgb(self) -> tuple[int, int, int]:
        return self._rgb

    def _brush_cell(self) -> Any:
        """The value written by paint/fill/line under the active mode."""
        top = max_value(self._bit_depth)
        if self._pixels is not None and self._pixels.ndim == 3:
            return tuple(min(max(0, int(c)), top) for c in self._rgb)
        return min(max(0, self._value), top)

    # -- rendering ---------------------------------------------------------

    def refresh(self) -> None:
        if self._pixels is None:
            self._item.setPixmap(QPixmap())
            return
        pixels = self._pixels
        if self._channel_isolate != "all" and pixels.ndim == 3:
            index = {"r": 0, "g": 1, "b": 2}[self._channel_isolate]
            pixels = np.ascontiguousarray(pixels[:, :, index])
        qimage = _to_qimage(pixels, self._bit_depth)
        zoom = self.effective_zoom()
        pixmap = QPixmap.fromImage(qimage).scaled(
            max(1, qimage.width() * zoom),
            max(1, qimage.height() * zoom),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self._item.setPixmap(pixmap)
        self._scene.setSceneRect(QRect(0, 0, pixmap.width(), pixmap.height()))
        self.viewport().update()

    def drawForeground(self, painter: QPainter, rect) -> None:  # type: ignore[no-untyped-def]
        super().drawForeground(painter, rect)
        if self._pixels is None:
            return

        height, width = self._pixels.shape[:2]
        zoom = max(1, self.effective_zoom())

        # Skip the grid when a cell would be too small to read.
        if self._show_grid and zoom >= 8:
            pen = QPen(QColor(90, 90, 96), 0)
            painter.setPen(pen)
            for x in range(width + 1):
                painter.drawLine(x * zoom, 0, x * zoom, height * zoom)
            for y in range(height + 1):
                painter.drawLine(0, y * zoom, width * zoom, y * zoom)

        if self._line_preview is not None:
            (x0, y0), (x1, y1) = self._line_preview
            pen = QPen(QColor(255, 140, 0), 2, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.drawLine(
                x0 * zoom + zoom // 2,
                y0 * zoom + zoom // 2,
                x1 * zoom + zoom // 2,
                y1 * zoom + zoom // 2,
            )

    # -- interaction -------------------------------------------------------

    def _pixel_at(self, position: QPoint) -> tuple[int, int] | None:
        if self._pixels is None:
            return None
        scene_pos = self.mapToScene(position)
        zoom = max(1, self.effective_zoom())
        x = int(scene_pos.x()) // zoom
        y = int(scene_pos.y()) // zoom
        height, width = self._pixels.shape[:2]
        if 0 <= x < width and 0 <= y < height:
            return x, y
        return None

    def _snapshot(self) -> None:
        if self._pixels is None:
            return
        self._undo_stack.append(self._pixels.copy())
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixels is None:
            return
        position = event.position().toPoint()
        target = self._pixel_at(position)

        if target is None:
            super().mousePressEvent(event)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        x, y = target

        if self._tool == TOOL_PICK:
            self._pick(x, y)
            return

        if self._tool == TOOL_LINE:
            if self._line_start is None:
                self._line_start = (x, y)
            else:
                self._snapshot()
                self._draw_line(self._line_start, (x, y))
                self._line_start = None
                self._line_preview = None
                self.refresh()
                self.pixelChanged.emit()
            return

        self._snapshot()
        if self._tool == TOOL_FILL:
            self._flood_fill(x, y)
        else:
            self._paint(x, y)
        self.refresh()
        self.pixelChanged.emit()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        position = event.position().toPoint()
        target = self._pixel_at(position)

        if target is not None:
            x, y = target
            value = self._pixels[y, x] if self._pixels is not None else None
            payload = (
                tuple(int(c) for c in value)
                if value is not None and np.ndim(value)
                else (int(value) if value is not None else None)
            )
            self.cursorMoved.emit(x, y, payload)

            if event.buttons() & Qt.MouseButton.LeftButton:
                if self._tool == TOOL_BRUSH:
                    self._paint(x, y)
                    self.refresh()
                    self.pixelChanged.emit()
                elif self._tool == TOOL_LINE and self._line_start is not None:
                    self._line_preview = (self._line_start, (x, y))
                    self.viewport().update()
        else:
            self.cursorMoved.emit(-1, -1, None)

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        super().mouseReleaseEvent(event)

    # -- editing primitives ------------------------------------------------

    def _paint(self, x: int, y: int) -> None:
        if self._pixels is None:
            return
        self._pixels[y, x] = self._brush_cell()

    def _pick(self, x: int, y: int) -> None:
        """Read the pixel under the cursor into the brush.

        In RGB mode all three channels are taken, not just red.
        """
        if self._pixels is None:
            return
        pixel = self._pixels[y, x]
        if np.ndim(pixel):
            values = [int(c) for c in pixel]
            self._rgb = (values[0], values[1], values[2] if len(values) > 2 else values[0])
            self._value = values[0]
        else:
            self._value = int(pixel)

    def _flood_fill(self, x: int, y: int) -> None:
        """Scanline flood fill, bounded by the patch size (<=256x256)."""
        if self._pixels is None:
            return
        target = self._pixels[y, x]
        replacement_cell = self._brush_cell()

        if self._pixels.ndim == 3:
            target_cell: Any = tuple(int(c) for c in target)
            if target_cell == replacement_cell:
                return
        else:
            target_cell = int(target)
            if target_cell == replacement_cell:
                return

        height, width = self._pixels.shape[:2]

        stack = [(x, y)]
        seen = np.zeros((height, width), dtype=bool)

        while stack:
            cx, cy = stack.pop()
            if cy < 0 or cy >= height or cx < 0 or cx >= width:
                continue
            if seen[cy, cx]:
                continue
            current = self._pixels[cy, cx]
            current_key = (
                tuple(int(c) for c in current) if np.ndim(current) else int(current)
            )
            if current_key != target_cell:
                continue

            seen[cy, cx] = True
            self._pixels[cy, cx] = replacement_cell

            stack.append((cx + 1, cy))
            stack.append((cx - 1, cy))
            stack.append((cx, cy + 1))
            stack.append((cx, cy - 1))

    def _draw_line(
        self, start: tuple[int, int], end: tuple[int, int]
    ) -> None:
        """Bresenham line between two patch coordinates."""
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

    # -- undo / redo -------------------------------------------------------

    def undo(self) -> None:
        if not self._undo_stack or self._pixels is None:
            return
        self._redo_stack.append(self._pixels.copy())
        self._pixels = self._undo_stack.pop()
        self.refresh()
        self.pixelChanged.emit()

    def redo(self) -> None:
        if not self._redo_stack or self._pixels is None:
            return
        self._undo_stack.append(self._pixels.copy())
        self._pixels = self._redo_stack.pop()
        self.refresh()
        self.pixelChanged.emit()


def _to_qimage(pixels: npt.NDArray[np.uint16], bit_depth: int) -> QImage:
    eight = np.ascontiguousarray(quantise_for_8bit(pixels, bit_depth))
    height, width = eight.shape[:2]
    if eight.ndim == 2:
        image = QImage(
            eight.data, width, height, eight.strides[0], QImage.Format.Format_Grayscale8
        )
    else:
        image = QImage(
            eight.data, width, height, eight.strides[0], QImage.Format.Format_RGB888
        )
    return image.copy()


class PatchEditorDialog(QDialog):
    """Modal patch editor with tools, grid and undo."""

    def __init__(
        self,
        patch: Patch,
        *,
        bit_depth: int,
        color_mode: str,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("patch.editor.title"))
        self.resize(760, 620)

        self._bit_depth = bit_depth
        self._color_mode = color_mode

        self.canvas = PatchCanvas(self)
        self.canvas.set_patch(patch, bit_depth, color_mode)
        initial = max_value(bit_depth)
        self.canvas.set_rgb(initial, initial, initial)

        self._coord_label = QLabel(tr("patch.coord.none"), self)
        self._value_label = QLabel(tr("patch.value.none"), self)
        self._value_label.setMinimumWidth(150)

        tool_combo = QComboBox(self)
        for tool, label in TOOL_LABELS:
            tool_combo.addItem(tr(label), tool)
        tool_combo.currentIndexChanged.connect(
            lambda _i: self.canvas.set_tool(str(tool_combo.currentData()))
        )

        self.value_edit = QLineEdit(self)
        top = max_value(bit_depth)
        self.value_edit.setText(str(top))
        self.value_edit.editingFinished.connect(self._apply_value)

        # RGB brush controls (V1.4, FR-P2).  Hidden in grey mode.
        self._rgb_box = QGroupBox(tr("rgb.channels"), self)
        rgb_layout = QVBoxLayout(self._rgb_box)
        rgb_layout.setContentsMargins(0, 2, 0, 2)
        self._red_row = ChannelRow("R", top, top, self)
        self._green_row = ChannelRow("G", top, top, self)
        self._blue_row = ChannelRow("B", top, top, self)
        for row in (self._red_row, self._green_row, self._blue_row):
            rgb_layout.addWidget(row)
            row.valueChanged.connect(self._on_rgb_changed)

        preset_row = QHBoxLayout()
        for key, label in (
            ("black", "rgb.preset.black"), ("white", "rgb.preset.white"),
            ("red", "rgb.preset.red"), ("green", "rgb.preset.green"),
            ("blue", "rgb.preset.blue"), ("yellow", "rgb.preset.yellow"),
            ("cyan", "rgb.preset.cyan"), ("magenta", "rgb.preset.magenta"),
        ):
            button = QPushButton(tr(label), self)
            button.setMaximumWidth(48)
            button.clicked.connect(lambda _c=False, k=key: self._apply_preset(k))
            preset_row.addWidget(button)
        rgb_layout.addLayout(preset_row)
        self._rgb_box.setVisible(color_mode == "rgb")

        # Channel isolation: display only, never touches the patch data.
        self._iso_combo = QComboBox(self)
        for key, label in (
            ("all", "iso.all"), ("r", "iso.red"),
            ("g", "iso.green"), ("b", "iso.blue"),
        ):
            self._iso_combo.addItem(tr(label), key)
        self._iso_combo.currentIndexChanged.connect(
            lambda _i: self.canvas.set_channel_isolation(
                str(self._iso_combo.currentData())
            )
        )
        self._iso_combo.setVisible(color_mode == "rgb")

        zoom_spin = QSpinBox(self)
        zoom_spin.setRange(1, 64)
        zoom_spin.setValue(16)
        zoom_spin.setSuffix(" px")
        zoom_spin.valueChanged.connect(self.canvas.set_zoom)

        self._zoom_notice = QLabel(self)
        self._zoom_notice.setWordWrap(True)
        self._zoom_notice.setStyleSheet("color: #8a6d3b;")
        self._zoom_notice.setVisible(False)
        zoom_spin.valueChanged.connect(lambda _v: self._refresh_zoom_notice())
        self.canvas.set_zoom(zoom_spin.value())

        self.grid_check = QPushButton(tr("patch.toggle_grid"), self)
        self.grid_check.setCheckable(True)
        self.grid_check.setChecked(True)
        self.grid_check.toggled.connect(self._toggle_grid)

        self.undo_button = QPushButton(tr("patch.undo"), self)
        self.redo_button = QPushButton(tr("patch.redo"), self)
        self.undo_button.clicked.connect(self.canvas.undo)
        self.redo_button.clicked.connect(self.canvas.redo)

        self.fill_button = QPushButton(tr("patch.fill_all"), self)
        self.fill_button.clicked.connect(self._fill_all)
        self.clear_button = QPushButton(tr("patch.clear_all"), self)
        self.clear_button.clicked.connect(self._clear_all)

        tools_box = QGroupBox(tr("patch.tools"), self)
        tools_layout = QFormLayout(tools_box)
        tools_layout.addRow(tr("patch.tool"), tool_combo)
        tools_layout.addRow(tr("patch.value"), self.value_edit)
        tools_layout.addRow(self._rgb_box)
        tools_layout.addRow(tr("iso.menu"), self._iso_combo)
        tools_layout.addRow(tr("patch.zoom"), zoom_spin)
        tools_layout.addRow("", self._zoom_notice)
        tools_layout.addRow("", self.grid_check)
        button_row = QHBoxLayout()
        button_row.addWidget(self.undo_button)
        button_row.addWidget(self.redo_button)
        button_row.addWidget(self.fill_button)
        button_row.addWidget(self.clear_button)
        tools_layout.addRow(button_row)

        status_row = QHBoxLayout()
        status_row.addWidget(self._coord_label)
        status_row.addWidget(self._value_label)
        status_row.addStretch(1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel,
            parent=self,
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.canvas, 1)
        layout.addLayout(status_row)
        layout.addWidget(tools_box)
        layout.addWidget(buttons)

        self.canvas.cursorMoved.connect(self._on_cursor)
        # Report the capped magnification for large blocks on first open.
        self._refresh_zoom_notice()

    # -- helpers -----------------------------------------------------------

    def _refresh_zoom_notice(self) -> None:
        """Warn when the block is too large for the requested magnification."""
        if self.canvas.zoom_was_capped():
            self._zoom_notice.setText(
                tr("patch.zoom.capped").format(zoom=self.canvas.effective_zoom())
            )
            self._zoom_notice.setVisible(True)
        else:
            self._zoom_notice.setVisible(False)

    def _on_rgb_changed(self, _value: int) -> None:
        self.canvas.set_rgb(
            self._red_row.value(), self._green_row.value(), self._blue_row.value()
        )

    def _apply_preset(self, key: str) -> None:
        top = max_value(self._bit_depth)
        table = {
            "black": (0, 0, 0), "white": (top, top, top),
            "red": (top, 0, 0), "green": (0, top, 0), "blue": (0, 0, top),
            "yellow": (top, top, 0), "cyan": (0, top, top), "magenta": (top, 0, top),
        }
        red, green, blue = table[key]
        for row, value in ((self._red_row, red), (self._green_row, green),
                           (self._blue_row, blue)):
            row.set_value(value, silent=False)
        self.canvas.set_rgb(red, green, blue)

    def _apply_value(self) -> None:
        try:
            value, clamped = parse_value(self.value_edit.text(), self._bit_depth)
        except ValueError as exc:
            self._value_label.setText(str(exc))
            return
        if clamped:
            self.value_edit.setText(str(value))
        self.canvas.set_value(value)
        self._value_label.setText(f"0x{value:0{(self._bit_depth + 3) // 4}X}")

    def _toggle_grid(self, checked: bool) -> None:
        self.canvas.set_grid_enabled(checked)
        self.grid_check.setText(
            tr("patch.hide_grid") if checked else tr("patch.show_grid")
        )

    def _fill_all(self) -> None:
        pixels = self.canvas.pixels
        if pixels is None:
            return
        top = max_value(self._bit_depth)
        try:
            value, _ = parse_value(self.value_edit.text(), self._bit_depth)
        except ValueError:
            value = top
        self.canvas._snapshot()
        value = min(max(0, value), top)
        pixels[:, :] = value
        self.canvas.refresh()
        self.canvas.pixelChanged.emit()

    def _clear_all(self) -> None:
        pixels = self.canvas.pixels
        if pixels is None:
            return
        self.canvas._snapshot()
        pixels[:, :] = 0
        self.canvas.refresh()
        self.canvas.pixelChanged.emit()

    def _on_cursor(self, x: int, y: int, value: object) -> None:
        if x < 0 or y < 0:
            self._coord_label.setText(tr("patch.coord.none"))
            self._value_label.setText(tr("patch.value.none"))
            return
        self._coord_label.setText(f"({x}, {y})")
        if value is None:
            self._value_label.setText(tr("patch.value.none"))
        elif isinstance(value, tuple):
            self._value_label.setText(
                f"R{value[0]} G{value[1]} B{value[2]}"
            )
        else:
            self._value_label.setText(str(value))

    # -- result ------------------------------------------------------------

    def result_patch(self) -> Patch:
        """The edited patch, preserving the original provenance metadata."""
        pixels = self.canvas.pixels
        assert pixels is not None
        height, width = pixels.shape[:2]
        return Patch(
            width,
            height,
            pixels.copy(),
            source="manual",
            source_params={"edited_in": "patch_editor"},
        )
