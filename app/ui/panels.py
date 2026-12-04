"""Left-hand parameter panels: resolution, bit depth, export, layers."""

from __future__ import annotations

import logging
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.core.bitmath import SUPPORTED_BIT_DEPTHS
from app.core.config import (
    MAX_DIMENSION,
    MIN_DIMENSION,
    RESOLUTION_PRESETS,
    Resolution,
)
from app.core.patterns.base import PatternBase, all_patterns
from app.ui.i18n import tr
from app.ui.param_form import ParamForm

logger = logging.getLogger(__name__)

CUSTOM_SENTINEL = -1


def _pattern_label(type_id: str) -> str:
    """Return the i18n key for a pattern type id."""
    from app.core.patterns.base import get_pattern

    try:
        return get_pattern(type_id).display_name
    except Exception:
        return type_id


class ResolutionPanel(QGroupBox):
    """Resolution preset / custom size with aspect-ratio lock."""

    resolutionChanged = Signal(int, int)
    customEditingChanged = Signal()  # emitted when the user is mid-edit

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(self.tr("① 分辨率"), parent)
        self._applying = False

        self.preset_combo = QComboBox(self)
        for index, (width, height) in enumerate(RESOLUTION_PRESETS):
            self.preset_combo.addItem(f"{width} × {height}", index)
        self.preset_combo.addItem(self.tr("自定义…"), CUSTOM_SENTINEL)
        self.preset_combo.setCurrentIndex(
            self.preset_combo.findData(RESOLUTION_PRESETS.index((1920, 1080)))
        )

        self.width_spin = self._make_dimension_spin(1920)
        self.height_spin = self._make_dimension_spin(1080)

        self.lock_aspect = QCheckBox(self.tr("锁定宽高比"), self)
        self.lock_aspect.setChecked(False)

        self._aspect_ratio = 1920 / 1080
        self._updating_aspect = False

        size_row = QHBoxLayout()
        size_row.addWidget(QLabel(self.tr("宽"), self))
        size_row.addWidget(self.width_spin, 1)
        size_row.addSpacing(8)
        size_row.addWidget(QLabel(self.tr("高"), self))
        size_row.addWidget(self.height_spin, 1)

        self._info_label = QLabel(self.tr("输出位图：1920 × 1080"), self)
        self._info_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addWidget(self.preset_combo)
        layout.addLayout(size_row)
        layout.addWidget(self.lock_aspect)
        layout.addWidget(self._info_label)

        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        self.width_spin.valueChanged.connect(self._on_width_changed)
        self.height_spin.valueChanged.connect(self._on_height_changed)

    # -- helpers -----------------------------------------------------------

    def _make_dimension_spin(self, value: int) -> QSpinBox:
        spin = QSpinBox(self)
        spin.setRange(MIN_DIMENSION, MAX_DIMENSION)
        spin.setValue(value)
        spin.setKeyboardTracking(False)
        spin.setSuffix(" px")
        return spin

    def _on_preset_changed(self, _index: int) -> None:
        if self._applying:
            return
        data = self.preset_combo.currentData()
        if data == CUSTOM_SENTINEL:
            return
        width, height = RESOLUTION_PRESETS[int(data)]
        self._applying = True
        try:
            self.width_spin.setValue(width)
            self.height_spin.setValue(height)
            self._aspect_ratio = width / height
        finally:
            self._applying = False
        self._emit_resolution()

    def _on_width_changed(self, value: int) -> None:
        if self._applying:
            return
        self._mark_custom()
        if self.lock_aspect.isChecked() and not self._updating_aspect:
            self._updating_aspect = True
            try:
                target = max(
                    MIN_DIMENSION, min(MAX_DIMENSION, round(value / self._aspect_ratio))
                )
                self.height_spin.setValue(target)
            finally:
                self._updating_aspect = False
        self._emit_resolution()

    def _on_height_changed(self, value: int) -> None:
        if self._applying:
            return
        self._mark_custom()
        if self.lock_aspect.isChecked() and not self._updating_aspect:
            self._updating_aspect = True
            try:
                target = max(
                    MIN_DIMENSION, min(MAX_DIMENSION, round(value * self._aspect_ratio))
                )
                self.width_spin.setValue(target)
            finally:
                self._updating_aspect = False
        self._emit_resolution()

    def _mark_custom(self) -> None:
        if self._applying:
            return
        data = self.preset_combo.currentData()
        if data != CUSTOM_SENTINEL:
            self._applying = True
            try:
                self.preset_combo.setCurrentIndex(
                    self.preset_combo.findData(CUSTOM_SENTINEL)
                )
            finally:
                self._applying = False

    def _emit_resolution(self) -> None:
        self.resolutionChanged.emit(self.width_spin.value(), self.height_spin.value())

    # -- public ------------------------------------------------------------

    def resolution(self) -> Resolution:
        return Resolution(
            width=self.width_spin.value(),
            height=self.height_spin.value(),
            keep_aspect=self.lock_aspect.isChecked(),
        )

    def set_resolution(self, resolution: Resolution) -> None:
        self._applying = True
        try:
            self.width_spin.setValue(resolution.width)
            self.height_spin.setValue(resolution.height)
            self.lock_aspect.setChecked(resolution.keep_aspect)
            self._aspect_ratio = resolution.width / max(1, resolution.height)
            match = RESOLUTION_PRESETS.index(
                (resolution.width, resolution.height)
            ) if (resolution.width, resolution.height) in RESOLUTION_PRESETS else None
            target = (
                self.preset_combo.findData(match)
                if match is not None
                else self.preset_combo.findData(CUSTOM_SENTINEL)
            )
            self.preset_combo.setCurrentIndex(target)
        finally:
            self._applying = False

    def set_output_info(self, text: str) -> None:
        self._info_label.setText(text)


class BitDepthPanel(QGroupBox):
    """Bit depth and colour mode."""

    bitDepthChanged = Signal(int)
    colorModeChanged = Signal(str)
    previewGammaChanged = Signal(bool, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(self.tr("② 位深 / 灰阶"), parent)

        self.depth_combo = QComboBox(self)
        for depth in SUPPORTED_BIT_DEPTHS:
            self.depth_combo.addItem(f"{depth} bit", depth)
        self.depth_combo.setCurrentIndex(SUPPORTED_BIT_DEPTHS.index(8))

        self.mode_combo = QComboBox(self)
        self.mode_combo.addItem(self.tr("灰度（单通道）"), "gray")
        self.mode_combo.addItem(self.tr("RGB（8bit × 3）"), "rgb")

        self.gamma_preview = QCheckBox(self.tr("Gamma / EOTF 预览"), self)
        self.gamma_value = QDoubleSpinBox(self)
        self.gamma_value.setDecimals(2)
        self.gamma_value.setRange(0.5, 4.0)
        self.gamma_value.setSingleStep(0.1)
        self.gamma_value.setValue(2.2)
        self.gamma_value.setEnabled(False)

        self._gamma_notice = QLabel(
            self.tr("⚠ 仅影响预览显示，不改变导出数值"), self
        )
        self._gamma_notice.setWordWrap(True)
        self._gamma_notice.setStyleSheet("color: #c0392b;")
        self._gamma_notice.setVisible(False)

        gamma_row = QHBoxLayout()
        gamma_row.addWidget(self.gamma_preview)
        gamma_row.addWidget(self.gamma_value)
        gamma_row.addStretch(1)

        form = QFormLayout()
        form.addRow(self.tr("位深"), self.depth_combo)
        form.addRow(self.tr("色彩模式"), self.mode_combo)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(gamma_row)
        layout.addWidget(self._gamma_notice)

        self.depth_combo.currentIndexChanged.connect(self._on_depth)
        self.mode_combo.currentIndexChanged.connect(self._on_mode)
        self.gamma_preview.toggled.connect(self._on_gamma_toggled)
        self.gamma_value.valueChanged.connect(self._on_gamma_value)

    def _on_depth(self, _index: int) -> None:
        self.bitDepthChanged.emit(int(self.depth_combo.currentData()))

    def _on_mode(self, _index: int) -> None:
        self.colorModeChanged.emit(str(self.mode_combo.currentData()))

    def _on_gamma_toggled(self, checked: bool) -> None:
        self.gamma_value.setEnabled(checked)
        self._gamma_notice.setVisible(checked)
        self.previewGammaChanged.emit(checked, self.gamma_value.value())

    def _on_gamma_value(self, value: float) -> None:
        if self.gamma_preview.isChecked():
            self.previewGammaChanged.emit(True, value)

    # -- public ------------------------------------------------------------

    def bit_depth(self) -> int:
        return int(self.depth_combo.currentData())

    def color_mode(self) -> str:
        return str(self.mode_combo.currentData())

    def set_bit_depth(self, depth: int) -> None:
        index = self.depth_combo.findData(depth)
        if index >= 0:
            self.depth_combo.blockSignals(True)
            self.depth_combo.setCurrentIndex(index)
            self.depth_combo.blockSignals(False)

    def set_color_mode(self, mode: str) -> None:
        index = self.mode_combo.findData(mode)
        if index >= 0:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(index)
            self.mode_combo.blockSignals(False)


class ExportPanel(QGroupBox):
    """Output format, quality and directory."""

    settingsChanged = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(self.tr("⑤ 导出设置"), parent)

        self.png_check = QCheckBox("PNG", self)
        self.png_check.setChecked(True)
        self.bmp_check = QCheckBox("BMP", self)
        self.jpg_check = QCheckBox("JPG", self)

        formats_row = QHBoxLayout()
        formats_row.addWidget(self.png_check)
        formats_row.addWidget(self.bmp_check)
        formats_row.addWidget(self.jpg_check)
        formats_row.addStretch(1)

        self.png_compress = QSpinBox(self)
        self.png_compress.setRange(0, 9)
        self.png_compress.setValue(6)

        self.jpeg_quality = QSpinBox(self)
        self.jpeg_quality.setRange(1, 100)
        self.jpeg_quality.setValue(95)

        self.jpeg_444 = QCheckBox(self.tr("4:4:4 无子采样"), self)
        self.jpeg_444.setChecked(True)

        self.template_edit = QLineEdit(self)
        self.template_edit.setText(
            "{pattern}_{resolution}_{bitdepth}_{date}_{time}_{index}"
        )
        self.template_edit.setToolTip(
            self.tr(
                "可用占位符：{pattern} {resolution} {bitdepth} {date} {time} {index} {seed}"
            )
        )

        self.dir_edit = QLineEdit(self)
        self.dir_edit.setPlaceholderText(self.tr("选择导出目录…"))
        browse = QPushButton(self.tr("浏览…"), self)
        browse.clicked.connect(self._browse)

        dir_row = QHBoxLayout()
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(browse)

        form = QFormLayout()
        form.addRow(self.tr("格式"), formats_row)
        form.addRow(self.tr("PNG 压缩级别"), self.png_compress)
        form.addRow(self.tr("JPG 质量"), self.jpeg_quality)
        form.addRow("", self.jpeg_444)
        form.addRow(self.tr("文件名模板"), self.template_edit)
        form.addRow(self.tr("输出目录"), dir_row)

        layout = QVBoxLayout(self)
        layout.addLayout(form)

        for widget in (self.png_check, self.bmp_check, self.jpg_check):
            widget.toggled.connect(self.settingsChanged)
        self.png_compress.valueChanged.connect(self.settingsChanged)
        self.jpeg_quality.valueChanged.connect(self.settingsChanged)
        self.jpeg_444.toggled.connect(self.settingsChanged)
        self.template_edit.editingFinished.connect(self.settingsChanged)
        self.dir_edit.editingFinished.connect(self.settingsChanged)

    def _browse(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, self.tr("选择导出目录"), self.dir_edit.text() or ""
        )
        if directory:
            self.dir_edit.setText(directory)
            self.settingsChanged.emit()

    def formats(self) -> list[str]:
        out: list[str] = []
        if self.png_check.isChecked():
            out.append("png")
        if self.bmp_check.isChecked():
            out.append("bmp")
        if self.jpg_check.isChecked():
            out.append("jpg")
        return out

    def set_formats(self, formats: list[str]) -> None:
        self.png_check.setChecked("png" in formats)
        self.bmp_check.setChecked("bmp" in formats)
        self.jpg_check.setChecked("jpg" in formats)


class LayerPanel(QGroupBox):
    """Layer stack list and the selected layer's parameter form."""

    layerSelected = Signal(int)
    layerParamsChanged = Signal(int, dict)
    layerTypeChanged = Signal(int, str)
    layerVisibilityChanged = Signal(int, bool)
    addLayerRequested = Signal()
    removeLayerRequested = Signal()
    moveLayerRequested = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(self.tr("④ 图案图层栈"), parent)
        self._forms: dict[str, ParamForm] = {}
        self._current_index = 0
        self._bit_depth = 8
        self._color_mode = "gray"
        self._canvas_size: tuple[int, int] = (1920, 1080)
        self._building = False


        self.list_widget = QListWidget(self)
        self.list_widget.setMaximumHeight(140)
        self.list_widget.currentRowChanged.connect(self._on_row_changed)

        self.type_combo = QComboBox(self)
        for pattern_cls in all_patterns():
            self.type_combo.addItem(tr(pattern_cls.display_name), pattern_cls.type_id)
        self.type_combo.currentIndexChanged.connect(self._on_type_changed)

        self.visible_check = QCheckBox(self.tr("可见"), self)
        self.visible_check.setChecked(True)
        self.visible_check.toggled.connect(self._on_visibility)

        self.blend_combo = QComboBox(self)
        for mode in ("over", "add", "max", "min"):
            self.blend_combo.addItem(tr(f"blend.{mode}"), mode)

        add_button = QPushButton(self.tr("＋ 添加"), self)
        remove_button = QPushButton(self.tr("－ 删除"), self)
        up_button = QPushButton(self.tr("↑ 上移"), self)
        add_button.clicked.connect(self.addLayerRequested)
        remove_button.clicked.connect(self.removeLayerRequested)
        up_button.clicked.connect(lambda: self.moveLayerRequested.emit(-1))

        buttons = QHBoxLayout()
        buttons.addWidget(add_button)
        buttons.addWidget(remove_button)
        buttons.addWidget(up_button)
        buttons.addStretch(1)

        self.form_container = QWidget(self)
        self.form_layout = QVBoxLayout(self.form_container)
        self.form_layout.setContentsMargins(0, 4, 0, 0)
        self.form_layout.setSizeConstraint(
            QVBoxLayout.SizeConstraint.SetMinimumSize
        )
        # Let the container grow to whatever the active form needs; the outer
        # QScrollArea handles overflow, so a fixed minimum here would squash
        # the controls into a one-pixel strip.
        self.form_container.setMinimumHeight(200)

        meta_form = QFormLayout()
        meta_form.addRow(self.tr("图案类型"), self.type_combo)
        meta_form.addRow(self.tr("混合模式"), self.blend_combo)
        meta_form.addRow("", self.visible_check)

        layout = QVBoxLayout(self)
        layout.addWidget(self.list_widget)
        layout.addLayout(buttons)
        layout.addLayout(meta_form)
        layout.addWidget(self.form_container, 1)

        self.blend_combo.currentIndexChanged.connect(self._on_blend_changed)

    # -- population --------------------------------------------------------

    def set_layer_configs(self, layers: list[Any]) -> None:
        """Rebuild the list from a list of :class:`LayerConfig`."""
        self._building = True
        try:
            self.list_widget.clear()
            for layer in layers:
                item = QListWidgetItem(tr(_pattern_label(layer.type)))
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(
                    Qt.CheckState.Checked if layer.visible else Qt.CheckState.Unchecked
                )
                self.list_widget.addItem(item)
            if layers:
                self.list_widget.setCurrentRow(0)
        finally:
            self._building = False
        if layers:
            self._load_layer(0, layers[0])

    def update_layer_row(self, index: int, layer: Any) -> None:
        if 0 <= index < self.list_widget.count():
            item = self.list_widget.item(index)
            item.setText(tr(_pattern_label(layer.type)))
            item.setCheckState(
                Qt.CheckState.Checked if layer.visible else Qt.CheckState.Unchecked
            )

    def refresh_layer_type(self, index: int, layer: Any) -> None:
        """Rebuild the parameter form after the layer type changed."""
        self.update_layer_row(index, layer)
        self._load_layer(index, layer)

    def select_layer(self, index: int, layer: Any) -> None:
        """Load *layer* into the detail widgets without re-emitting changes."""
        self._load_layer(index, layer)

    def select_row(self, index: int, layer: Any = None) -> None:
        """Move the selection and load *layer* into the detail form.

        Signals are blocked to avoid re-entering the change handler, which
        means the form has to be populated explicitly — otherwise the panel
        keeps showing the previously selected layer's parameters.
        """
        if not (0 <= index < self.list_widget.count()):
            return
        self.list_widget.blockSignals(True)
        try:
            self.list_widget.setCurrentRow(index)
        finally:
            self.list_widget.blockSignals(False)

        if layer is not None:
            self._load_layer(index, layer)
        else:
            self._current_index = index

    def current_row(self) -> int:
        return self.list_widget.currentRow()

    def _load_layer(self, index: int, layer: Any) -> None:
        self._current_index = index
        self._building = True
        try:
            type_index = self.type_combo.findData(layer.type)
            if type_index >= 0:
                self.type_combo.setCurrentIndex(type_index)
            blend_index = self.blend_combo.findData(layer.blend)
            if blend_index >= 0:
                self.blend_combo.setCurrentIndex(blend_index)
            self.visible_check.setChecked(layer.visible)
        finally:
            self._building = False

        form = self._form_for(layer.type, layer.params)
        self._show_form(form)

    def _form_for(self, type_id: str, params: dict[str, Any]) -> QWidget:
        """Build the parameter form, honouring a pattern's ``custom_form``."""
        from app.core.patterns.base import get_pattern

        pattern_cls: type[PatternBase] = get_pattern(type_id)

        if pattern_cls.custom_form in (
            "checker_form", "bars_form", "steps_form", "gradient_form"
        ):
            from app.ui import tone_forms

            factory = {
                "checker_form": tone_forms.CheckerboardForm,
                "bars_form": tone_forms.BarsForm,
                "steps_form": tone_forms.GrayStepsForm,
                "gradient_form": tone_forms.GradientForm,
            }[pattern_cls.custom_form]
            tone_form: Any = factory(self)
            tone_form.configure(self._bit_depth)
            tone_form.set_values(params)
            tone_form.valueChanged.connect(self._on_form_changed)
            return tone_form

        if pattern_cls.custom_form == "window_form":
            from app.ui.window_form import WindowForm

            window_form = WindowForm(self)
            window_form.configure(self._bit_depth, self._color_mode)
            window_form.set_values(params)
            window_form.valueChanged.connect(self._on_form_changed)
            return window_form

        if pattern_cls.custom_form == "solid_rgb_form":
            from app.ui.rgb_forms import SolidRgbForm

            solid_form = SolidRgbForm(self)
            solid_form.configure(self._bit_depth, self._color_mode)
            solid_form.set_values(params)
            solid_form.valueChanged.connect(self._on_form_changed)
            return solid_form

        if pattern_cls.custom_form == "rgb_brush_form":
            from app.ui.rgb_forms import RgbBrushForm

            brush_form = RgbBrushForm(self)
            brush_form.configure(self._bit_depth, self._color_mode)
            brush_form.set_canvas_size(self._canvas_size[0], self._canvas_size[1])
            brush_form.set_values(params)
            brush_form.valueChanged.connect(self._on_form_changed)
            return brush_form

        if pattern_cls.custom_form == "grid_form":
            from app.ui.grid_form import GridForm

            grid_form = GridForm(self)
            grid_form.configure(self._bit_depth, self._color_mode)
            grid_form.set_values(params)
            grid_form.valueChanged.connect(self._on_form_changed)
            return grid_form

        if pattern_cls.custom_form == "pixel_form":
            from app.ui.grid_form import PixelForm

            pixel_form = PixelForm(self)
            pixel_form.configure(
                self._bit_depth,
                self._color_mode,
                self._canvas_size[0],
                self._canvas_size[1],
            )
            pixel_form.set_values(params)
            pixel_form.valueChanged.connect(self._on_form_changed)
            return pixel_form

        if pattern_cls.custom_form == "rule_form":
            from app.ui.rule_form import RuleTileForm

            rule_form = RuleTileForm(self)
            rule_form.configure(self._bit_depth, self._color_mode)
            rule_form.set_values(params)
            rule_form.valueChanged.connect(self._on_form_changed)
            return rule_form

        form = ParamForm(pattern_cls.param_specs, self)
        form.set_values(pattern_cls.coerce_params(params))
        form.valueChanged.connect(self._on_form_changed)
        return form

    def _show_form(self, form: QWidget) -> None:
        while self.form_layout.count():
            item = self.form_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._active_form = form
        form.setParent(self.form_container)
        self.form_layout.addWidget(form)

    # -- handlers ----------------------------------------------------------

    def _on_row_changed(self, row: int) -> None:
        if self._building or row < 0:
            return
        self._current_index = row
        self.layerSelected.emit(row)

    def _on_type_changed(self, _index: int) -> None:
        if self._building:
            return
        type_id = str(self.type_combo.currentData())
        self.layerTypeChanged.emit(self._current_index, type_id)

    def _on_visibility(self, checked: bool) -> None:
        if self._building:
            return
        self.layerVisibilityChanged.emit(self._current_index, checked)

    def _on_blend_changed(self, _index: int) -> None:
        if self._building:
            return
        form = getattr(self, "_active_form", None)
        getter = getattr(form, "values", None)
        params: dict[str, Any] = getter() if callable(getter) else {}
        params["__blend__"] = str(self.blend_combo.currentData())
        self.layerParamsChanged.emit(self._current_index, params)

    def _on_form_changed(self) -> None:
        if self._building:
            return
        form = getattr(self, "_active_form", None)
        if form is None:
            return
        self.layerParamsChanged.emit(self._current_index, form.values())

    def set_bit_depth(self, bit_depth: int) -> None:
        self._bit_depth = bit_depth
        form = getattr(self, "_active_form", None)
        setter = getattr(form, "set_bit_depth", None)
        if callable(setter):
            setter(bit_depth)

    def set_color_mode(self, color_mode: str) -> None:
        """Track the canvas colour mode so patch sources render correctly."""
        self._color_mode = color_mode
        form = getattr(self, "_active_form", None)
        configure = getattr(form, "configure", None)
        if callable(configure):
            configure(self._bit_depth, color_mode)

    def set_canvas_size(self, width: int, height: int) -> None:
        """Track the canvas size for forms that need it (pixel editor)."""
        self._canvas_size = (width, height)
        form = getattr(self, "_active_form", None)
        setter = getattr(form, "set_canvas_size", None)
        if callable(setter):
            setter(width, height)

    def set_base_image(self, image: object) -> None:
        """Feed the composited stack to the RGB editor as its backdrop."""
        form = getattr(self, "_active_form", None)
        setter = getattr(form, "set_base_image", None)
        if callable(setter):
            setter(image)
