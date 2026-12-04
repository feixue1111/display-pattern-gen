"""Central preview widget.

Renders an ``ndarray`` through :class:`QImage` at the correct scale, supports
zoom / pan / fit and reports the cursor's pixel coordinate and native value.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QGraphicsScene,
    QGraphicsView,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import quantise_for_8bit

MIN_ZOOM = 0.01
MAX_ZOOM = 32.0


class PreviewView(QGraphicsView):
    """Zoomable image view with a pixel-accuracy readout."""

    cursorMoved = Signal(int, int, object)  # x, y, tuple[int,...] | None
    zoomChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = self._scene.addPixmap(QPixmap())
        self._image: npt.NDArray[np.uint16] | None = None
        self._bit_depth = 8
        self._zoom = 1.0
        self._fit_mode = True

        self.setRenderHints(
            QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.Antialiasing
        )
        # Nearest-neighbour drawing keeps pixel boundaries exact when zoomed
        # past 1:1, which is what an engineer checking a single pixel needs.
        self._pixmap_item.setTransformationMode(Qt.TransformationMode.FastTransformation)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(QColor(32, 32, 32))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

        #: Optional display-only gamma applied when converting to QImage.
        self._preview_gamma = 1.0

        #: Channel isolation for RGB previews: "all" | "r" | "g" | "b".
        #: Display-only; export always uses the full composite.
        self._channel_isolate = "all"

        #: Seam guide overlay (FR-11).  Purely visual: never affects export.
        self._seam_enabled = False
        self._seam_period: tuple[int, int] | None = None
        self._seam_offset_x = 0
        self._seam_offsets: tuple[int, ...] = ()

    # -- image input -------------------------------------------------------

    def set_image(
        self, image: npt.NDArray[np.uint16] | None, bit_depth: int = 8
    ) -> None:
        self._image = image
        self._bit_depth = bit_depth
        if image is None:
            self._pixmap_item.setPixmap(QPixmap())
            self._scene.setSceneRect(QRectF())
            return

        qimage = self._to_qimage(image, bit_depth)
        self._pixmap_item.setPixmap(QPixmap.fromImage(qimage))
        self._scene.setSceneRect(QRectF(qimage.rect()))
        if self._fit_mode:
            self.fit_to_window()

    def set_seam_guides(
        self,
        enabled: bool,
        *,
        period: tuple[int, int] | None = None,
        offset_x: int = 0,
        row_offsets: tuple[int, ...] = (),
    ) -> None:
        """Show or hide the tiling seam overlay (FR-11).

        *period* is the on-screen tile size in image pixels, *row_offsets* the
        per-row horizontal offset so the guides land on the real boundaries
        rather than an idealised grid.
        """
        self._seam_enabled = enabled
        self._seam_period = period
        self._seam_offset_x = offset_x
        self._seam_offsets = tuple(row_offsets)
        self.viewport().update()

    def drawForeground(self, painter: QPainter, rect) -> None:  # type: ignore[no-untyped-def]
        super().drawForeground(painter, rect)
        if not self._seam_enabled or self._seam_period is None or self._image is None:
            return

        period_w, period_h = self._seam_period
        if period_w <= 0 or period_h <= 0:
            return

        height, width = self._image.shape[:2]
        pen = QPen(QColor(0, 200, 255, 160), 0)
        pen.setCosmetic(True)
        painter.setPen(pen)

        rows = self._seam_offsets or (self._seam_offset_x,)
        for y in range(0, height + 1, period_h):
            shift = rows[(y // period_h) % len(rows)] if rows else 0
            start_x = (shift % period_w) - period_w
            x = start_x
            while x <= width:
                if x >= 0:
                    painter.drawLine(x, y, x, min(y + period_h, height))
                x += period_w
            painter.drawLine(0, y, width, y)

    def set_channel_isolation(self, channel: str) -> None:
        """Show a single channel as grey.  Never affects exported data."""
        self._channel_isolate = channel if channel in ("all", "r", "g", "b") else "all"
        if self._image is not None:
            qimage = self._to_qimage(self._image, self._bit_depth)
            self._pixmap_item.setPixmap(QPixmap.fromImage(qimage))

    def set_preview_gamma(self, gamma: float) -> None:
        self._preview_gamma = max(0.05, min(10.0, gamma))
        if self._image is not None:
            qimage = self._to_qimage(self._image, self._bit_depth)
            self._pixmap_item.setPixmap(QPixmap.fromImage(qimage))

    # -- conversion --------------------------------------------------------

    def _to_qimage(
        self, image: npt.NDArray[np.uint16], bit_depth: int
    ) -> QImage:
        """Convert a native-value array to an 8-bit QImage for display.

        This is the *only* place gamma is applied; it never touches exported
        data.
        """
        eight = quantise_for_8bit(image, bit_depth)

        # Channel isolation happens before gamma so the same LUT applies.
        if self._channel_isolate != "all" and eight.ndim == 3:
            index = {"r": 0, "g": 1, "b": 2}[self._channel_isolate]
            eight = np.ascontiguousarray(eight[:, :, index])

        if self._preview_gamma != 1.0:
            lut = np.array(
                [
                    round(((i / 255.0) ** (1.0 / self._preview_gamma)) * 255.0)
                    for i in range(256)
                ],
                dtype=np.uint8,
            )
            eight = lut[eight]

        eight = np.ascontiguousarray(eight)
        height, width = eight.shape[:2]

        if eight.ndim == 2:
            qimage = QImage(
                eight.data,
                width,
                height,
                eight.strides[0],
                QImage.Format.Format_Grayscale8,
            )
        else:
            qimage = QImage(
                eight.data,
                width,
                height,
                eight.strides[0],
                QImage.Format.Format_RGB888,
            )
        # Copy so the QImage does not reference the numpy buffer after return.
        return qimage.copy()

    # -- zoom --------------------------------------------------------------

    @property
    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, factor: float, *, anchor_center: bool = True) -> None:
        factor = max(MIN_ZOOM, min(MAX_ZOOM, factor))
        self._fit_mode = False
        if anchor_center:
            self.setTransformationAnchor(
                QGraphicsView.ViewportAnchor.AnchorViewCenter
            )
        self.resetTransform()
        self.scale(factor, factor)
        self._zoom = factor
        self.zoomChanged.emit(factor)

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom * 1.5)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom / 1.5)

    def fit_to_window(self) -> None:
        self._fit_mode = True
        rect = self._scene.sceneRect()
        if rect.isNull() or rect.width() <= 0 or rect.height() <= 0:
            return
        self.resetTransform()
        self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom = self.transform().m11()
        self.zoomChanged.emit(self._zoom)

    def wheelEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        delta = event.angleDelta().y()
        if delta == 0:
            return
        step = 1.25 if delta > 0 else 1 / 1.25
        self._fit_mode = False
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        target = max(MIN_ZOOM, min(MAX_ZOOM, self._zoom * step))
        applied = target / self._zoom if self._zoom else 1.0
        self.scale(applied, applied)
        self._zoom = target
        self.zoomChanged.emit(self._zoom)

    def resizeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().resizeEvent(event)
        if self._fit_mode:
            self.fit_to_window()

    # -- cursor readout ----------------------------------------------------

    def mouseMoveEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().mouseMoveEvent(event)
        if self._image is None:
            return

        scene_pos: QPointF = self.mapToScene(event.position().toPoint())
        x = int(math.floor(scene_pos.x()))
        y = int(math.floor(scene_pos.y()))
        height, width = self._image.shape[:2]

        if 0 <= x < width and 0 <= y < height:
            pixel = self._image[y, x]
            value: object = (
                tuple(int(c) for c in pixel)
                if np.ndim(pixel)
                else int(pixel)
            )
            self.cursorMoved.emit(x, y, value)
        else:
            self.cursorMoved.emit(x, y, None)


class PreviewPane(QWidget):
    """Preview view plus its status strip."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.view = PreviewView(self)

        self._zoom_label = QLabel(self.tr("缩放：适应窗口"))
        self._coord_label = QLabel(self.tr("坐标：—, —"))
        self._value_label = QLabel(self.tr("像素值：—"))
        self._value_label.setMinimumWidth(180)

        strip = QWidget(self)
        from PySide6.QtWidgets import QHBoxLayout

        strip_layout = QHBoxLayout(strip)
        strip_layout.setContentsMargins(8, 2, 8, 2)
        strip_layout.setSpacing(18)
        strip_layout.addWidget(self._zoom_label)
        strip_layout.addWidget(self._coord_label)
        strip_layout.addWidget(self._value_label)
        strip_layout.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.view, 1)
        layout.addWidget(strip)

        self.view.cursorMoved.connect(self._on_cursor)
        self.view.zoomChanged.connect(self._on_zoom)

    def _on_cursor(self, x: int, y: int, value: object) -> None:
        self._coord_label.setText(f"坐标：{x}, {y}")
        if value is None:
            self._value_label.setText("像素值：—")
        elif isinstance(value, tuple):
            self._value_label.setText(
                f"像素值：R{value[0]} G{value[1]} B{value[2]}"
            )
        else:
            self._value_label.setText(f"像素值：{value}")

    def _on_zoom(self, factor: float) -> None:
        if self.view._fit_mode:
            self._zoom_label.setText("缩放：适应窗口")
        else:
            self._zoom_label.setText(f"缩放：{factor * 100:.0f}%")
