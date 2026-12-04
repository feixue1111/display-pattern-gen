"""Preset library dialog (M5).

Lists pattern and arrangement presets, applies one to the selected layer, and
saves the current layer back as a new preset.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.core.config import LayerConfig
from app.io import presets_io
from app.ui.i18n import tr
from app.utils.errors import AppError

logger = logging.getLogger(__name__)


class PresetDialog(QDialog):
    """Modeless-friendly preset browser."""

    def __init__(
        self,
        *,
        current_layer: LayerConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(tr("preset.title"))
        self.resize(680, 520)
        self._current_layer = current_layer
        self._presets: list[presets_io.Preset] = []
        self._applied: presets_io.Preset | None = None

        self.kind_combo = QComboBox(self)
        self.kind_combo.addItem(tr("preset.kind.pattern"), presets_io.PATTERN_KIND)
        self.kind_combo.addItem(
            tr("preset.kind.arrangement"), presets_io.ARRANGEMENT_KIND
        )

        self.list_widget = QListWidget(self)
        self.list_widget.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.list_widget.currentRowChanged.connect(self._on_selection)

        self._detail = QLabel(self)
        self._detail.setWordWrap(True)
        self._detail.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )

        self.apply_button = QPushButton(tr("preset.apply"), self)
        self.apply_button.clicked.connect(self._on_apply)
        self.save_button = QPushButton(tr("preset.save_current"), self)
        self.save_button.clicked.connect(self._on_save_current)
        self.import_button = QPushButton(tr("preset.import"), self)
        self.import_button.clicked.connect(self._on_import)
        self.export_button = QPushButton(tr("preset.export"), self)
        self.export_button.clicked.connect(self._on_export)
        self.delete_button = QPushButton(tr("preset.delete"), self)
        self.delete_button.clicked.connect(self._on_delete)

        buttons = QHBoxLayout()
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.save_button)
        buttons.addStretch(1)
        buttons.addWidget(self.import_button)
        buttons.addWidget(self.export_button)
        buttons.addWidget(self.delete_button)

        close_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, parent=self)
        close_box.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(self.kind_combo)
        layout.addWidget(self.list_widget, 1)
        layout.addWidget(self._detail)
        layout.addLayout(buttons)
        layout.addWidget(close_box)

        self.kind_combo.currentIndexChanged.connect(self._reload)
        self._reload()

    # -- population --------------------------------------------------------

    def _reload(self) -> None:
        kind = str(self.kind_combo.currentData())
        self._presets = presets_io.list_presets(kind)
        self.list_widget.clear()

        if not self._presets:
            self.list_widget.addItem(QListWidgetItem(tr("preset.empty")))
            self._detail.clear()
            return

        for preset in self._presets:
            label = f"{preset.name}"
            if preset.builtin:
                label += f"  ·  {tr('preset.builtin')}"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, preset.name)
            self.list_widget.addItem(item)
        self.list_widget.setCurrentRow(0)

    def _selected(self) -> presets_io.Preset | None:
        row = self.list_widget.currentRow()
        if 0 <= row < len(self._presets):
            return self._presets[row]
        return None

    def _on_selection(self, _row: int) -> None:
        preset = self._selected()
        if preset is None:
            self._detail.clear()
            return

        if preset.kind == presets_io.PATTERN_KIND:
            problems = presets_io.validate_pattern_preset(preset)
            if problems:
                self._detail.setText(
                    f"{tr('preset.invalid')}: {'; '.join(problems)}"
                )
                return
            keys = ", ".join(sorted(preset.params)[:8])
            self._detail.setText(
                f"{tr('preset.type')}: {preset.type_id}\n"
                f"{tr('preset.summary')}: {keys}"
            )
        else:
            presets_io.Preset(
                name=preset.name, kind=preset.kind, path=preset.path,
                payload=preset.payload,
            )
            self._detail.setText(
                f"{tr('preset.type')}: {preset.describe()}"
            )

    # -- actions -----------------------------------------------------------

    def _on_apply(self) -> None:
        preset = self._selected()
        if preset is None:
            return
        if self._current_layer is None:
            QMessageBox.information(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.title"), tr("preset.apply_no_layer")
            )
            return
        if preset.kind != presets_io.PATTERN_KIND:
            QMessageBox.information(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.title"), tr("preset.apply_wrong_kind")
            )
            return

        problems = presets_io.validate_pattern_preset(preset)
        if problems:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.invalid"), "\n".join(problems)
            )
            return

        self._applied = preset
        self.accept()

    def applied_preset(self) -> presets_io.Preset | None:
        """The preset the user chose to apply, if any."""
        return self._applied

    def _on_save_current(self) -> None:
        if self._current_layer is None:
            QMessageBox.information(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.save_title"), tr("preset.apply_no_layer")
            )
            return

        default_name = f"{self._current_layer.type}-preset"
        name, accepted = QInputDialog.getText(
            self, tr("preset.save_title"), tr("preset.name_prompt"), text=default_name
        )
        if not accepted or not name.strip():
            return

        preset = presets_io.preset_from_layer(self._current_layer, name.strip())
        try:
            presets_io.save_preset(preset, overwrite=True)
        except AppError as exc:
            QMessageBox.warning(self, tr("preset.save_title"), exc.user_text())  # type: ignore[call-arg]  # PySide6 stub
            return

        self._reload()
        QMessageBox.information(  # type: ignore[call-arg]  # PySide6 stub
            self, tr("preset.save_title"), tr("preset.saved").format(name=name)
        )

    def _on_import(self) -> None:
        kind = str(self.kind_combo.currentData())
        filename, _ = QFileDialog.getOpenFileName(
            self, tr("preset.import"), "", "JSON (*.json)"
        )
        if not filename:
            return
        try:
            preset = presets_io.import_preset(Path(filename), kind)
        except AppError as exc:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.import_failed"), exc.user_text()
            )
            return
        self._reload()
        QMessageBox.information(  # type: ignore[call-arg]  # PySide6 stub
            self, tr("preset.import"),
            tr("preset.saved").format(name=preset.name),
        )

    def _on_export(self) -> None:
        preset = self._selected()
        if preset is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, tr("preset.export"), f"{preset.name}.json", "JSON (*.json)"
        )
        if not filename:
            return
        try:
            presets_io.export_preset(preset, Path(filename))
        except AppError as exc:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.export_failed"), exc.user_text()
            )

    def _on_delete(self) -> None:
        preset = self._selected()
        if preset is None:
            return
        if preset.builtin:
            QMessageBox.information(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.delete"), tr("preset.builtin_readonly")
            )
            return

        answer = QMessageBox.question(
            self,
            tr("preset.delete"),
            tr("preset.delete_confirm").format(name=preset.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        try:
            presets_io.delete_preset(preset)
        except AppError as exc:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.delete"), exc.user_text()
            )
            return
        self._reload()
