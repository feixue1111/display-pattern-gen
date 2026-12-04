"""Sub-pixel arrangement panel and magnified cell preview (FR-3, FR-15).

The preview draws one arrangement cell at 1 cell-pixel == N screen pixels with
a coordinate grid, so an engineer can confirm the layout before rendering a
full frame.
"""

from __future__ import annotations

import contextlib
import logging

import numpy as np
from PySide6.QtCore import QRect, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.arrangement.dsl import (
    ArrangementSpec,
    get_preset,
    preset_names,
)
from app.core.arrangement.renderer import (
    cell_patch,
    describe,
    suggested_supersample,
)
from app.core.bitmath import quantise_for_8bit
from app.ui.i18n import tr
from app.utils.errors import ArrangementError

logger = logging.getLogger(__name__)

#: Screen pixels per cell pixel in the magnified view (FR-3 asks for 8–16).
PREVIEW_ZOOM_MIN = 8
PREVIEW_ZOOM_MAX = 32


class CellPreview(QWidget):
    """Draws one arrangement cell with a grid and per-sub-pixel labels."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._spec: ArrangementSpec | None = None
        self._patch: np.ndarray | None = None
        self._zoom = 24
        self.setMinimumSize(180, 180)

    def set_spec(self, spec: ArrangementSpec) -> None:
        self._spec = spec
        try:
            self._patch = cell_patch(spec, bit_depth=8, amplitude=255)
        except ArrangementError:
            self._patch = None
        self.setMinimumSize(
            max(180, spec.cell_width_px * self._zoom + 40),
            max(180, spec.cell_height_px * self._zoom + 40),
        )
        self.update()

    def set_zoom(self, zoom: int) -> None:
        self._zoom = max(PREVIEW_ZOOM_MIN, min(PREVIEW_ZOOM_MAX, zoom))
        if self._spec is not None:
            self.set_spec(self._spec)

    def paintEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(38, 38, 42))

        if self._spec is None or self._patch is None:
            painter.setPen(QColor(160, 160, 160))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("arr.preview.none"))
            return

        spec = self._spec
        cell_w, cell_h = spec.cell_width_px, spec.cell_height_px
        zoom = self._zoom

        width = cell_w * zoom
        height = cell_h * zoom
        origin_x = (self.width() - width) // 2
        origin_y = (self.height() - height) // 2

        eight = np.ascontiguousarray(
            quantise_for_8bit(self._patch, 8)
        )
        image = QImage(
            eight.data, cell_w, cell_h, eight.strides[0], QImage.Format.Format_RGB888
        ).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            width,
            height,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        painter.drawPixmap(origin_x, origin_y, pixmap)

        # Grid on cell-pixel boundaries.
        painter.setPen(QPen(QColor(120, 120, 130), 0))
        for column in range(cell_w + 1):
            x = origin_x + column * zoom
            painter.drawLine(x, origin_y, x, origin_y + height)
        for row in range(cell_h + 1):
            y = origin_y + row * zoom
            painter.drawLine(origin_x, y, origin_x + width, y)

        # Sub-pixel labels.
        font = QFont()
        font.setPointSize(max(7, zoom // 4))
        painter.setFont(font)
        for subpixel in spec.subpixels:
            centre_x = origin_x + (subpixel.x + subpixel.w / 2) * zoom
            centre_y = origin_y + (subpixel.y + subpixel.h / 2) * zoom
            painter.setPen(QColor(0, 0, 0) if subpixel.color == "W" else QColor(255, 255, 255))
            painter.drawText(
                QRect(
                    int(centre_x - zoom * subpixel.w / 2),
                    int(centre_y - zoom * subpixel.h / 2),
                    int(zoom * subpixel.w),
                    int(zoom * subpixel.h),
                ),
                Qt.AlignmentFlag.AlignCenter,
                subpixel.color,
            )

        # Cell outline.
        painter.setPen(QPen(QColor(0, 200, 255), 2))
        painter.drawRect(QRect(origin_x, origin_y, width, height))


class ArrangementDialog(QDialog):
    """Standalone window for editing an arrangement description."""

    def __init__(self, spec: ArrangementSpec, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("arr.dialog.title"))
        self.resize(560, 620)
        self._spec = spec

        self.preview = CellPreview(self)
        self.preview.set_spec(spec)

        self._summary = QLabel(describe(spec), self)
        self._summary.setWordWrap(True)

        zoom_spin = QSpinBox(self)
        zoom_spin.setRange(PREVIEW_ZOOM_MIN, PREVIEW_ZOOM_MAX)
        zoom_spin.setValue(24)
        zoom_spin.setSuffix(" px")
        zoom_spin.valueChanged.connect(self.preview.set_zoom)

        import_button = QPushButton(tr("arr.import"), self)
        import_button.clicked.connect(self._import)
        export_button = QPushButton(tr("arr.export"), self)
        export_button.clicked.connect(self._export)

        buttons_row = QHBoxLayout()
        buttons_row.addWidget(QLabel(tr("arr.zoom"), self))
        buttons_row.addWidget(zoom_spin)
        buttons_row.addStretch(1)
        buttons_row.addWidget(import_button)
        buttons_row.addWidget(export_button)

        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=self)
        box.rejected.connect(self.reject)
        box.accepted.connect(self.accept)

        layout = QVBoxLayout(self)
        layout.addWidget(self.preview, 1)
        layout.addWidget(self._summary)
        layout.addLayout(buttons_row)
        layout.addWidget(box)

    def spec(self) -> ArrangementSpec:
        return self._spec

    def _import(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, tr("arr.import"), "", "JSON (*.json)"
        )
        if not filename:
            return
        try:
            spec = ArrangementSpec.load(__import__("pathlib").Path(filename))
        except ArrangementError as exc:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("arr.import_failed"), exc.user_text()
            )
            return
        issues = spec.issues()
        if not issues.ok:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("arr.import_failed"), issues.to_text()
            )
            return
        self._spec = spec
        self.preview.set_spec(spec)
        self._summary.setText(describe(spec))

    def _export(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self, tr("arr.export"), f"{self._spec.name}.json", "JSON (*.json)"
        )
        if not filename:
            return
        try:
            self._spec.save(__import__("pathlib").Path(filename))
        except OSError as exc:
            QMessageBox.warning(self, tr("arr.export_failed"), str(exc))  # type: ignore[call-arg]  # PySide6 stub


class ArrangementPanel(QGroupBox):
    """Left-panel group controlling the sub-pixel arrangement."""

    settingsChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(tr("arr.section"), parent)
        self._updating = False
        self._spec: ArrangementSpec = get_preset("rgb_stripe")

        self.enabled_check = QCheckBox(tr("arr.enabled"), self)
        self.enabled_check.setChecked(False)

        self.preset_combo = QComboBox(self)
        for name in preset_names():
            try:
                spec = get_preset(name)
            except ArrangementError:
                continue
            self.preset_combo.addItem(spec.name, name)
        self.preset_combo.setMinimumWidth(150)

        self.supersample_spin = QSpinBox(self)
        self.supersample_spin.setRange(1, 8)
        self.supersample_spin.setValue(1)
        self.supersample_spin.setMinimumWidth(90)

        self.detail_button = QPushButton(tr("arr.open_dialog"), self)
        self.detail_button.clicked.connect(self._open_dialog)

        self._label = QLabel(self)
        self._label.setWordWrap(True)
        self._label.setStyleSheet("color: #7f8c8d;")

        self._notice = QLabel(tr("arr.size_notice"), self)
        self._notice.setWordWrap(True)

        form = QFormLayout()
        form.addRow("", self.enabled_check)
        form.addRow(tr("arr.preset"), self.preset_combo)
        form.addRow(tr("arr.supersample"), self.supersample_spin)
        form.addRow("", self.detail_button)
        form.addRow("", self._label)
        form.addRow("", self._notice)

        layout = QVBoxLayout(self)
        layout.addLayout(form)

        self.enabled_check.toggled.connect(self._on_enabled)
        self.preset_combo.currentIndexChanged.connect(self._on_preset)
        self.supersample_spin.valueChanged.connect(self._on_supersample)

        self._refresh()

    # -- helpers -----------------------------------------------------------

    def _open_dialog(self) -> None:
        dialog = ArrangementDialog(self._spec, self)
        dialog.exec()
        self._spec = dialog.spec()
        self._refresh()

    def _on_enabled(self, _checked: bool) -> None:
        self._refresh()
        if not self._updating:
            self.settingsChanged.emit()

    def _on_preset(self, _index: int) -> None:
        name = str(self.preset_combo.currentData())
        try:
            self._spec = get_preset(name)
        except ArrangementError:
            return
        # Suggest a supersample that can resolve the new cell.
        self._updating = True
        try:
            self.supersample_spin.setValue(suggested_supersample(self._spec))
        finally:
            self._updating = False
        self._refresh()
        if not self._updating:
            self.settingsChanged.emit()

    def _on_supersample(self, _value: int) -> None:
        self._refresh()
        if not self._updating:
            self.settingsChanged.emit()

    def _refresh(self) -> None:
        enabled = self.enabled_check.isChecked()
        self.supersample_spin.setEnabled(enabled)
        self._label.setText(
            describe(self._spec) if self._spec else tr("arr.preview.none")
        )
        self._notice.setVisible(enabled)
        if not enabled:
            self._notice.setText(tr("arr.size_notice"))

    # -- public ------------------------------------------------------------

    def set_config(self, width: int, height: int) -> None:
        """Refresh the output-size notice for the current resolution."""
        if not self.enabled_check.isChecked():
            self._notice.setText(tr("arr.size_notice.hidden").format(w=width, h=height))
            return
        scale = self.supersample_spin.value()
        self._notice.setText(
            tr("arr.size_notice.active").format(
                w=width, h=height, s=scale, ow=width * scale, oh=height * scale
            )
        )

    def arrangement_params(self) -> dict[str, object]:
        return {
            "preset": str(self.preset_combo.currentData()),
            "supersample": int(self.supersample_spin.value()),
            "enabled": bool(self.enabled_check.isChecked()),
            "override": {},
        }

    def set_arrangement_params(
        self, *, preset: str, supersample: int, enabled: bool
    ) -> None:
        self._updating = True
        try:
            index = self.preset_combo.findData(preset)
            if index >= 0:
                self.preset_combo.setCurrentIndex(index)
                with contextlib.suppress(ArrangementError):
                    self._spec = get_preset(preset)
            self.supersample_spin.setValue(int(supersample))
            self.enabled_check.setChecked(bool(enabled))
        finally:
            self._updating = False
        self._refresh()

    def current_spec(self) -> ArrangementSpec:
        return self._spec
