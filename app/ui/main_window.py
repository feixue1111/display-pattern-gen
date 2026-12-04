"""Main application window."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.export.writer import plan_downgrades
from app.io import presets_io
from app.io.project_io import load_project, save_project
from app.ui.arrangement_panel import ArrangementPanel
from app.ui.i18n import tr
from app.ui.panels import (
    BitDepthPanel,
    ExportPanel,
    LayerPanel,
    ResolutionPanel,
)
from app.ui.preset_dialog import PresetDialog
from app.ui.preview import PreviewPane
from app.ui.undo import UndoStack
from app.ui.workers import ExportWorker, RenderWorker, WorkerHandle, make_export_job
from app.utils import autosave, paths
from app.utils.errors import AppError

logger = logging.getLogger(__name__)

#: Debounce interval for live preview refresh while dragging a parameter.
PREVIEW_DEBOUNCE_MS = 120


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(self.tr("显示测试图案生成器"))
        self.resize(1400, 900)

        self._config = ProjectConfig()
        self._project_path: Path | None = None
        self._dirty = False
        self._render_handle: WorkerHandle | None = None
        self._export_handle: WorkerHandle | None = None
        self._last_image: np.ndarray | None = None
        self._pending_opus = False
        #: V1.1 view-only toggles; neither affects the exported file.
        self._seams_enabled = False
        self._isolate_layer = False
        #: Project-wide undo/redo (FR-7).  100 entries exceeds the required 50.
        self._undo = UndoStack(depth=100)
        self._restoring = False
        #: Monotonic token so a slow render cannot overwrite a newer one.
        self._render_generation = 0
        #: An autosave draft found at startup, offered from the Tools menu
        #: instead of a modal dialog (which hangs headless runs forever).
        self._pending_draft: tuple | None = None
        #: Handles whose threads are still winding down; kept alive so Qt does
        #: not destroy a QThread while its worker is still executing.
        self._retired_handles: list[WorkerHandle] = []

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_DEBOUNCE_MS)
        self._preview_timer.timeout.connect(self._start_preview_render)

        # Crash-recovery autosave: every 60 s per the specification.
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(autosave.AUTOSAVE_INTERVAL_MS)
        self._autosave_timer.timeout.connect(self._autosave_tick)
        self._autosave_timer.start()

        self._build_ui()
        self._build_actions()
        self._connect_signals()
        self._load_into_ui(self._config)
        self._set_default_export_dir()
        self._refresh_status()

        # Defer the first render until the window is actually on screen.  A
        # worker thread started inside __init__ races with the rest of the
        # widget tree's construction and can abort the process during shutdown.
        self._initial_render_scheduled = False

    def showEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        super().showEvent(event)
        if not getattr(self, "_initial_render_scheduled", False):
            self._initial_render_scheduled = True
            QTimer.singleShot(0, self._start_preview_render)
            QTimer.singleShot(0, lambda: self._offer_recovery(interactive=False))

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.resolution_panel = ResolutionPanel(self)
        self.bitdepth_panel = BitDepthPanel(self)
        self.arrangement_panel = ArrangementPanel(self)
        self.layer_panel = LayerPanel(self)
        self.export_panel = ExportPanel(self)

        for panel in (
            self.resolution_panel,
            self.bitdepth_panel,
            self.arrangement_panel,
            self.layer_panel,
            self.export_panel,
        ):
            panel.setCheckable(True)
            panel.setChecked(True)

        left_content = QWidget(self)
        left_layout = QVBoxLayout(left_content)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(10)
        for panel in (
            self.resolution_panel,
            self.bitdepth_panel,
            self.arrangement_panel,
            self.layer_panel,
            self.export_panel,
        ):
            left_layout.addWidget(panel)
        # No trailing stretch: the scroll area already sizes to its content,
        # and a stretch would collapse the panels' natural heights.
        left_content.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum
        )

        left_scroll = QScrollArea(self)
        left_scroll.setWidgetResizable(True)
        left_scroll.setWidget(left_content)
        left_scroll.setMinimumWidth(470)
        left_scroll.setMaximumWidth(720)

        self.preview_pane = PreviewPane(self)

        right_panel = QWidget(self)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.addWidget(QLabel(self.tr("预览信息"), self))
        self._info_label = QLabel(self)
        self._info_label.setWordWrap(True)
        self._info_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        right_layout.addWidget(self._info_label)
        right_layout.addStretch(1)
        right_panel.setMinimumWidth(220)

        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.addWidget(left_scroll)
        splitter.addWidget(self.preview_pane)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)
        splitter.setSizes([500, 760, 200])
        self.setCentralWidget(splitter)

        status = QStatusBar(self)
        self.setStatusBar(status)
        self._status_resolution = QLabel(self)
        self._status_depth = QLabel(self)
        self._status_mode = QLabel(self)
        self._status_memory = QLabel(self)
        self._status_time = QLabel(self)
        for widget in (
            self._status_resolution,
            self._status_depth,
            self._status_mode,
            self._status_memory,
            self._status_time,
        ):
            status.addPermanentWidget(widget)

    def _build_actions(self) -> None:
        self.act_new = QAction(self.tr("新建(&N)"), self)
        self.act_new.setShortcut(QKeySequence.StandardKey.New)
        self.act_open = QAction(self.tr("打开(&O)…"), self)
        self.act_open.setShortcut(QKeySequence.StandardKey.Open)
        self.act_save = QAction(self.tr("保存(&S)"), self)
        self.act_save.setShortcut(QKeySequence.StandardKey.Save)
        self.act_save_as = QAction(self.tr("另存为(&A)…"), self)
        self.act_save_as.setShortcut(QKeySequence.StandardKey.SaveAs)
        self.act_export = QAction(self.tr("导出(&E)…"), self)
        self.act_export.setShortcut("Ctrl+E")
        self.act_quit = QAction(self.tr("退出(&Q)"), self)
        self.act_quit.setShortcut(QKeySequence.StandardKey.Quit)

        self.act_zoom_in = QAction(self.tr("放大"), self)
        self.act_zoom_in.setShortcut("+")
        self.act_zoom_out = QAction(self.tr("缩小"), self)
        self.act_zoom_out.setShortcut("-")
        self.act_zoom_fit = QAction(self.tr("适应窗口"), self)
        self.act_zoom_fit.setShortcut("F")
        self.act_zoom_1x = QAction(self.tr("1:1"), self)
        self.act_zoom_2x = QAction(self.tr("2:1"), self)
        self.act_zoom_4x = QAction(self.tr("4:1"), self)

        self.act_undo = QAction(tr("edit.undo"), self)
        self.act_undo.setShortcut(QKeySequence.StandardKey.Undo)
        self.act_undo.setToolTip(tr("edit.undo.tooltip"))
        self.act_redo = QAction(tr("edit.redo"), self)
        self.act_redo.setShortcut("Ctrl+Y")
        self.act_redo.setToolTip(tr("edit.redo.tooltip"))

        self.act_refresh = QAction(self.tr("刷新预览"), self)
        self.act_refresh.setShortcut("F5")

        self.act_presets = QAction(tr("action.presets"), self)
        self.act_lang_zh = QAction(tr("lang.zh"), self)
        self.act_lang_en = QAction(tr("lang.en"), self)

        # Channel isolation preview (V1.2, FR-D).  Display-only.
        self.act_iso_all = QAction(tr("iso.all"), self)
        self.act_iso_r = QAction(tr("iso.red"), self)
        self.act_iso_g = QAction(tr("iso.green"), self)
        self.act_iso_b = QAction(tr("iso.blue"), self)
        for action in (self.act_iso_all, self.act_iso_r, self.act_iso_g, self.act_iso_b):
            action.setCheckable(True)
        self.act_iso_all.setChecked(True)

        self.act_about = QAction(self.tr("关于"), self)

        # -- 工具菜单（V1.1 / M3）------------------------------------------
        self.act_gen_patch_from_arrangement = QAction(
            tr("action.gen_patch_from_arrangement"), self
        )
        self.act_restore_draft = QAction(tr("recovery.restore_action"), self)
        self.act_reset_rule_layer = QAction(tr("action.reset_rule"), self)
        self.act_toggle_seams = QAction(tr("seam.show"), self)
        self.act_toggle_seams.setCheckable(True)
        self.act_isolate_layer = QAction(tr("action.isolate"), self)
        self.act_isolate_layer.setCheckable(True)

        file_menu = self.menuBar().addMenu(self.tr("文件(&F)"))
        file_menu.addAction(self.act_new)
        file_menu.addAction(self.act_open)
        file_menu.addSeparator()
        file_menu.addAction(self.act_save)
        file_menu.addAction(self.act_save_as)
        file_menu.addSeparator()
        file_menu.addAction(self.act_export)
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        edit_menu = self.menuBar().addMenu(self.tr("编辑(&E)"))
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)

        view_menu = self.menuBar().addMenu(self.tr("视图(&V)"))
        view_menu.addAction(self.act_zoom_in)
        view_menu.addAction(self.act_zoom_out)
        view_menu.addAction(self.act_zoom_fit)
        view_menu.addSeparator()
        view_menu.addAction(self.act_zoom_1x)
        view_menu.addAction(self.act_zoom_2x)
        view_menu.addAction(self.act_zoom_4x)
        view_menu.addSeparator()
        view_menu.addAction(self.act_refresh)
        view_menu.addSeparator()
        view_menu.addAction(self.act_toggle_seams)
        iso_menu = view_menu.addMenu(tr("iso.menu"))
        iso_menu.addAction(self.act_iso_all)
        iso_menu.addAction(self.act_iso_r)
        iso_menu.addAction(self.act_iso_g)
        iso_menu.addAction(self.act_iso_b)

        lang_menu = view_menu.addMenu(tr("lang.menu"))
        lang_menu.addAction(self.act_lang_zh)
        lang_menu.addAction(self.act_lang_en)

        tools_menu = self.menuBar().addMenu(self.tr("工具(&T)"))
        tools_menu.addAction(self.act_presets)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_gen_patch_from_arrangement)
        tools_menu.addAction(self.act_restore_draft)
        tools_menu.addAction(self.act_reset_rule_layer)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_isolate_layer)

        help_menu = self.menuBar().addMenu(self.tr("帮助(&H)"))
        help_menu.addAction(self.act_about)

        toolbar = QToolBar(self.tr("主工具栏"), self)
        toolbar.setIconSize(QSize(20, 20))
        toolbar.addAction(self.act_open)
        toolbar.addAction(self.act_save)
        toolbar.addSeparator()
        toolbar.addAction(self.act_export)
        toolbar.addSeparator()
        self._undo_tool_button = QToolButton(self)
        self._undo_tool_button.setDefaultAction(self.act_undo)
        self._undo_tool_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextOnly
        )
        self._redo_tool_button = QToolButton(self)
        self._redo_tool_button.setDefaultAction(self.act_redo)
        self._redo_tool_button.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextOnly
        )
        toolbar.addWidget(self._undo_tool_button)
        toolbar.addWidget(self._redo_tool_button)
        toolbar.addSeparator()
        toolbar.addAction(self.act_zoom_fit)
        toolbar.addAction(self.act_zoom_1x)
        toolbar.addAction(self.act_zoom_2x)
        toolbar.addAction(self.act_zoom_4x)
        toolbar.addSeparator()
        toolbar.addAction(self.act_gen_patch_from_arrangement)
        toolbar.addAction(self.act_reset_rule_layer)
        self.addToolBar(toolbar)

    def _connect_signals(self) -> None:
        self.act_new.triggered.connect(self._on_new)
        self.act_open.triggered.connect(self._on_open)
        self.act_save.triggered.connect(self._on_save)
        self.act_save_as.triggered.connect(self._on_save_as)
        self.act_export.triggered.connect(self._on_export)
        self.act_quit.triggered.connect(self.close)
        self.act_about.triggered.connect(self._on_about)
        self.act_refresh.triggered.connect(self._start_preview_render)
        self.act_presets.triggered.connect(self._on_open_presets)
        self.act_iso_all.triggered.connect(lambda: self._on_channel_isolation("all"))
        self.act_iso_r.triggered.connect(lambda: self._on_channel_isolation("r"))
        self.act_iso_g.triggered.connect(lambda: self._on_channel_isolation("g"))
        self.act_iso_b.triggered.connect(lambda: self._on_channel_isolation("b"))
        self.act_lang_zh.triggered.connect(lambda: self._on_language("zh_CN"))
        self.act_lang_en.triggered.connect(lambda: self._on_language("en"))
        self.act_undo.triggered.connect(self._on_undo)
        self.act_redo.triggered.connect(self._on_redo)

        self.act_toggle_seams.toggled.connect(self._on_toggle_seams)
        self.act_isolate_layer.toggled.connect(self._on_toggle_isolate)
        self.act_reset_rule_layer.triggered.connect(self._on_reset_rule_layer)
        self.act_restore_draft.triggered.connect(
            lambda: self._offer_recovery(interactive=True)
        )
        self.act_gen_patch_from_arrangement.triggered.connect(
            self._on_gen_patch_from_arrangement
        )

        self.act_zoom_in.triggered.connect(self.preview_pane.view.zoom_in)
        self.act_zoom_out.triggered.connect(self.preview_pane.view.zoom_out)
        self.act_zoom_fit.triggered.connect(self.preview_pane.view.fit_to_window)
        self.act_zoom_1x.triggered.connect(lambda: self.preview_pane.view.set_zoom(1.0))
        self.act_zoom_2x.triggered.connect(lambda: self.preview_pane.view.set_zoom(2.0))
        self.act_zoom_4x.triggered.connect(lambda: self.preview_pane.view.set_zoom(4.0))

        self.arrangement_panel.settingsChanged.connect(self._on_arrangement_changed)

        self.resolution_panel.resolutionChanged.connect(self._on_resolution_changed)
        self.bitdepth_panel.bitDepthChanged.connect(self._on_bit_depth_changed)
        self.bitdepth_panel.colorModeChanged.connect(self._on_color_mode_changed)
        self.bitdepth_panel.previewGammaChanged.connect(self._on_preview_gamma)

        self.layer_panel.layerSelected.connect(self._on_layer_selected)
        self.layer_panel.layerParamsChanged.connect(self._on_layer_params)
        self.layer_panel.layerTypeChanged.connect(self._on_layer_type)
        self.layer_panel.layerVisibilityChanged.connect(self._on_layer_visibility)
        self.layer_panel.addLayerRequested.connect(self._on_add_layer)
        self.layer_panel.removeLayerRequested.connect(self._on_remove_layer)
        self.layer_panel.moveLayerRequested.connect(self._on_move_layer)

        self.export_panel.settingsChanged.connect(self._on_export_settings)

        self._undo.add_listener(self._refresh_undo_actions)
        self._refresh_undo_actions()

    # ------------------------------------------------------------------
    # Config <-> UI synchronisation
    # ------------------------------------------------------------------

    def _maybe_upgrade_to_rgb(self, config: ProjectConfig) -> bool:
        """Switch a grey project to RGB when a rule layer carries colour.

        Confirmed with the user (V1.4 Q1): rather than silently dropping the
        patch's colours, the canvas follows the data.  The upgrade only fires
        when the patch has channels that differ — a migrated grey patch stays
        byte-identical (V1.4 Q3 / AC-P11).
        """
        if config.color_mode == "rgb":
            return False
        if not self._has_colour_patch(config):
            return False

        config.color_mode = "rgb"
        if not self._restoring:
            QMessageBox.information(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("pattern.rule_tile"), tr("patch.mode.upgraded")
            )
        return True

    @staticmethod
    def _has_colour_patch(config: ProjectConfig) -> bool:
        from app.core.patch import Patch
        from app.core.patterns.rule_tile import patch_is_colour

        for layer in config.layers:
            if layer.type != "rule_tile" or not layer.visible:
                continue
            payload = (layer.params or {}).get("patch") or {}
            try:
                patch = Patch.from_dict(payload)
            except Exception:
                continue
            if patch_is_colour(patch.pixels):
                return True
        return False

    def _load_into_ui(self, config: ProjectConfig) -> None:
        self._maybe_upgrade_to_rgb(config)
        self.resolution_panel.set_resolution(config.resolution)
        self.bitdepth_panel.set_bit_depth(config.bit_depth)
        self.bitdepth_panel.set_color_mode(config.color_mode)
        self.arrangement_panel.set_arrangement_params(
            preset=config.arrangement.preset,
            supersample=config.arrangement.supersample,
            enabled=config.arrangement.enabled,
        )
        self.layer_panel.set_canvas_size(config.resolution.width, config.resolution.height)
        self.layer_panel.set_layer_configs(config.layers)
        self.layer_panel.set_bit_depth(config.bit_depth)
        self.export_panel.set_formats(config.export.formats)
        self.export_panel.png_compress.setValue(config.export.png_compress)
        self.export_panel.jpeg_quality.setValue(config.export.jpeg_quality)
        self.export_panel.template_edit.setText(config.export.filename_template)
        self.export_panel.dir_edit.setText(config.export.output_dir)

    def _set_default_export_dir(self) -> None:
        if not self.export_panel.dir_edit.text():
            self.export_panel.dir_edit.setText(str(paths.default_export_dir()))

    def _refresh_status(self) -> None:
        config = self._config
        width, height = config.output_size()
        self._status_resolution.setText(f"分辨率：{width}×{height}")
        self._status_depth.setText(f"位深：{config.bit_depth} bit")
        self._status_mode.setText(
            f"模式：{'RGB' if config.color_mode == 'rgb' else '灰度'}"
        )
        memory = config.estimated_memory_bytes() / (1024 * 1024)
        self._status_memory.setText(f"内存：{memory:.0f} MB")
        self.arrangement_panel.set_config(
            config.resolution.width, config.resolution.height
        )
        self.resolution_panel.set_output_info(
            f"逻辑分辨率：{config.resolution.width} × {config.resolution.height}\n"
            f"输出位图：{width} × {height}"
        )
        self._info_label.setText(
            f"逻辑：{config.resolution.width} × {config.resolution.height}\n"
            f"输出：{width} × {height}\n"
            f"位深：{config.bit_depth} bit\n"
            f"图层数：{len(config.layers)}"
        )

    # ------------------------------------------------------------------
    # Preview rendering
    # ------------------------------------------------------------------

    def _schedule_preview(self) -> None:
        self._preview_timer.start()

    def _start_preview_render(self) -> None:
        # Cancel the previous render but never block the UI thread waiting for
        # it: worker.run() ends by emitting finished, which is delivered on the
        # main event loop, so a synchronous wait() here would deadlock.  Stale
        # results are discarded in _on_preview_ready via the generation token.
        if self._render_handle is not None:
            self._render_handle.cancel()
            self._retired_handles.append(self._render_handle)
            self._render_handle = None

        self._render_generation += 1
        generation = self._render_generation

        config = self._config.clone()

        # Isolated preview (FR-12): render only the selected layer so the user
        # can verify a rule layer that is hidden underneath an opaque one.
        if self._isolate_layer and 0 <= self.layer_panel.current_row() < len(
            config.layers
        ):
            selected = config.layers[self.layer_panel.current_row()]
            config.layers = [
                LayerConfig(
                    id=selected.id,
                    type=selected.type,
                    params=dict(selected.params),
                    blend="over",
                    visible=True,
                )
            ]

        worker = RenderWorker(config)
        handle = WorkerHandle(worker)
        self._render_handle = handle
        worker.finished.connect(
            lambda image, gen=generation: self._on_preview_ready(image, gen)
        )
        worker.failed.connect(
            lambda message, suggestion, gen=generation: self._on_render_failed(
                message, suggestion, gen
            )
        )
        worker.elapsed.connect(self._on_render_elapsed)
        handle.start()

    def _on_preview_ready(self, image: Any, generation: int = 0) -> None:
        if generation and generation != self._render_generation:
            # A newer render has already been requested; drop this result.
            return
        self._last_image = image
        self.preview_pane.view.set_image(image, self._config.bit_depth)
        self._refresh_seam_guides()
        self._render_handle = None

    def _on_render_failed(
        self, message: str, suggestion: str, generation: int = 0
    ) -> None:
        if generation and generation != self._render_generation:
            return
        self._render_handle = None
        self._status_time.setText("渲染失败")
        QMessageBox.warning(self, self.tr("渲染失败"), f"{message}\n\n{suggestion}")  # type: ignore[call-arg]  # PySide6 stub

    def _on_render_elapsed(self, seconds: float) -> None:
        self._status_time.setText(f"耗时：{seconds * 1000:.0f} ms")

    # ------------------------------------------------------------------
    # Parameter handlers
    # ------------------------------------------------------------------

    def _on_resolution_changed(self, width: int, height: int) -> None:
        self._record("分辨率")
        self._config.resolution = Resolution(
            width=width, height=height,
            keep_aspect=self.resolution_panel.lock_aspect.isChecked(),
        )
        self.layer_panel.set_canvas_size(width, height)
        self._refresh_status()
        self._schedule_preview()

    def _on_bit_depth_changed(self, depth: int) -> None:
        self._record("位深")
        self._config.bit_depth = depth
        self.layer_panel.set_bit_depth(depth)
        self._refresh_status()
        self._schedule_preview()

    def _on_arrangement_changed(self) -> None:
        from app.core.config import ArrangementConfig

        self._record("像素排列")
        params = self.arrangement_panel.arrangement_params()
        self._config.arrangement = ArrangementConfig(
            preset=str(params["preset"]),
            supersample=int(str(params["supersample"])),
            enabled=bool(params["enabled"]),
            override={},
        )
        self._refresh_status()
        self._schedule_preview()

    def _on_color_mode_changed(self, mode: str) -> None:
        self._record("色彩模式")
        self._config.color_mode = mode
        self.layer_panel.set_color_mode(mode)
        self._refresh_status()
        self._schedule_preview()

    def _on_preview_gamma(self, enabled: bool, gamma: float) -> None:
        self.preview_pane.view.set_preview_gamma(gamma if enabled else 1.0)

    def _on_layer_selected(self, index: int) -> None:
        if 0 <= index < len(self._config.layers):
            self.layer_panel.select_layer(index, self._config.layers[index])

    def _on_layer_params(self, index: int, params: dict[str, Any]) -> None:
        if not (0 <= index < len(self._config.layers)):
            return
        self._record(f"图层参数 {self._config.layers[index].type}")
        layer = self._config.layers[index]
        blend = params.pop("__blend__", None)
        if blend is not None:
            layer.blend = str(blend)
        from app.core.patterns.base import get_pattern

        layer.params = get_pattern(layer.type).coerce_params(params)
        self._schedule_preview()

    def _on_layer_type(self, index: int, type_id: str) -> None:
        if not (0 <= index < len(self._config.layers)):
            return
        from app.core.patterns.base import get_pattern

        self._record("图层类型")
        layer = self._config.layers[index]
        layer.type = type_id
        layer.params = get_pattern(type_id).default_params()
        self.layer_panel.refresh_layer_type(index, layer)
        self._schedule_preview()

    def _on_layer_visibility(self, index: int, visible: bool) -> None:
        if 0 <= index < len(self._config.layers):
            self._record("图层显隐")
            self._config.layers[index].visible = visible
            self._schedule_preview()

    def _on_add_layer(self) -> None:
        from app.core.config import LayerConfig

        self._record("添加图层")
        layer = LayerConfig(
            id=f"layer-{len(self._config.layers) + 1}",
            type="solid",
            params={"value": 128},
        )
        self._config.layers.append(layer)
        self.layer_panel.set_layer_configs(self._config.layers)
        self._refresh_status()
        self._schedule_preview()

    def _on_remove_layer(self) -> None:
        index = self.layer_panel.current_row()
        if len(self._config.layers) <= 1:
            QMessageBox.information(
                self, self.tr("无法删除"), self.tr("至少需要保留一个图层。")
            )
            return
        if 0 <= index < len(self._config.layers):
            self._record("删除图层")
            self._config.layers.pop(index)
            self.layer_panel.set_layer_configs(self._config.layers)
            self._refresh_status()
            self._schedule_preview()

    def _on_move_layer(self, delta: int) -> None:
        index = self.layer_panel.current_row()
        target = index + delta
        if 0 <= index < len(self._config.layers) and 0 <= target < len(self._config.layers):
            self._record("图层排序")
            layers = self._config.layers
            layers[index], layers[target] = layers[target], layers[index]
            self.layer_panel.set_layer_configs(layers)
            self.layer_panel.select_row(target, layers[target])
            self._schedule_preview()

    # ------------------------------------------------------------------
    # Presets, language and recovery (M5 / M6)
    # ------------------------------------------------------------------

    def _on_open_presets(self) -> None:
        index = self.layer_panel.current_row()
        layer = (
            self._config.layers[index]
            if 0 <= index < len(self._config.layers)
            else None
        )
        dialog = PresetDialog(current_layer=layer, parent=self)
        if dialog.exec() != PresetDialog.DialogCode.Accepted:
            return

        preset = dialog.applied_preset()
        if preset is None or layer is None:
            return

        self._record(f"应用预设 {preset.name}")
        try:
            updated = presets_io.apply_preset_to_layer(preset, layer)
        except AppError as exc:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("preset.title"), exc.user_text()
            )
            return

        self._config.layers[index] = updated
        self.layer_panel.set_layer_configs(self._config.layers)
        self.layer_panel.select_row(index, self._config.layers[index])
        self._refresh_status()
        self._schedule_preview()

    def _on_channel_isolation(self, channel: str) -> None:
        """Switch the preview to a single channel (display only)."""
        mapping = {
            "all": self.act_iso_all,
            "r": self.act_iso_r,
            "g": self.act_iso_g,
            "b": self.act_iso_b,
        }
        for key, action in mapping.items():
            action.blockSignals(True)
            action.setChecked(key == channel)
            action.blockSignals(False)

        self.preview_pane.view.set_channel_isolation(channel)
        if channel == "all":
            self._status_time.setText("")
        else:
            self._status_time.setText(tr("iso.notice"))

    def _on_language(self, language: str) -> None:
        from app.ui.i18n import set_language

        set_language(language)
        self._rebuild_ui_for_language()

    def _rebuild_ui_for_language(self) -> None:
        """Rebuild the whole widget tree after a language change.

        Widgets bake their text in at construction, and there are ~300 such
        call sites, so re-creating the tree is far more reliable than patching
        each label.  The old tree is destroyed *immediately* rather than via
        ``deleteLater``: a deferred delete leaves the previous splitter alive
        long enough to confuse the new layout, which collapsed every panel to
        its title bar.
        """
        # Stop timers that reference widgets about to be destroyed.
        self._preview_timer.stop()
        self._autosave_timer.stop()

        state = self._config.clone()
        path = self._project_path
        undo = self._undo
        auto_timer_interval = self._autosave_timer.interval()

        self._seams_enabled = False
        self._isolate_layer = False
        self._render_generation += 1

        old_central = self.takeCentralWidget()
        if old_central is not None:
            old_central.setParent(None)
            old_central.deleteLater()
            # Flush the deletion queue so the old splitter cannot influence
            # the geometry of the new one.
            from PySide6.QtWidgets import QApplication as _App

            _App.processEvents()
            _App.sendPostedEvents(None, 0)  # 0 == QEvent.DeferredDelete

        self.menuBar().clear()

        # Drop stale panel references before rebuilding.
        for attribute in (
            "resolution_panel",
            "bitdepth_panel",
            "arrangement_panel",
            "layer_panel",
            "export_panel",
            "preview_pane",
        ):
            if hasattr(self, attribute):
                delattr(self, attribute)
        self._undo = undo
        self._undo._listeners.clear()

        self._build_ui()
        self._build_actions()
        self._connect_signals()

        self._config = state
        self._project_path = path
        self._undo.add_listener(self._refresh_undo_actions)

        self._load_into_ui(self._config)
        self._refresh_status()
        self._refresh_undo_actions()

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(auto_timer_interval)
        self._autosave_timer.timeout.connect(self._autosave_tick)
        self._autosave_timer.start()

        # Force a layout pass before the first render so the panels get their
        # real geometry.
        self.centralWidget().adjustSize()
        self.show()
        from PySide6.QtWidgets import QApplication as _App2

        _App2.processEvents()
        self._schedule_preview()

    # ------------------------------------------------------------------
    # Crash-recovery autosave (M6)
    # ------------------------------------------------------------------

    def _autosave_tick(self) -> None:
        if self._restoring:
            return
        name = self._project_path.name if self._project_path else "未命名工程"
        autosave.save_draft(self._config, name)

    def _offer_recovery(self, *, interactive: bool = True) -> None:
        """Surface a draft left behind by an abnormal exit.

        A modal prompt here hangs any automated or headless run — nobody is
        there to click it, so the process waits forever.  Non-interactive
        callers therefore only record the draft's presence in the status bar;
        the Tools menu keeps a manual restore entry that shows the dialog.
        """
        loaded = autosave.load_draft()
        if loaded is None:
            return
        config, info = loaded
        self._pending_draft = loaded

        if not interactive:
            self._status_time.setText(tr("recovery.pending").format(
                time=time.strftime("%H:%M:%S", time.localtime(info.saved_at))
            ))
            return

        answer = QMessageBox.question(
            self,
            tr("recovery.title"),
            tr("recovery.found").format(detail=info.describe()),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            autosave.discard_draft()
            self._pending_draft = None
            return

        self._restore_draft()

    def _restore_draft(self) -> None:
        """Apply the pending autosave draft, if any."""
        pending = getattr(self, "_pending_draft", None)
        if pending is None:
            loaded = autosave.load_draft()
            if loaded is None:
                return
            pending = loaded
        config, _info = pending

        self._config = config
        self._project_path = None
        self._load_into_ui(config)
        self._refresh_status()
        self._start_preview_render()
        self._status_time.setText(tr("recovery.restored"))
        self._pending_draft = None

    # ------------------------------------------------------------------
    # Undo / redo (FR-7, M4)
    # ------------------------------------------------------------------

    def _record(self, label: str) -> None:
        """Snapshot the current config before a change is applied."""
        if self._restoring:
            return
        self._undo.push(self._config, label)

    def _refresh_undo_actions(self) -> None:
        self.act_undo.setEnabled(self._undo.can_undo)
        self.act_redo.setEnabled(self._undo.can_redo)
        self.act_undo.setText(
            f"{tr('edit.undo')} · {self._undo.undo_label()}"
            if self._undo.can_undo and self._undo.undo_label()
            else tr("edit.undo")
        )
        self.act_redo.setText(
            f"{tr('edit.redo')} · {self._undo.redo_label()}"
            if self._undo.can_redo and self._undo.redo_label()
            else tr("edit.redo")
        )

    def _on_undo(self) -> None:
        previous = self._undo.undo(self._config)
        if previous is None:
            return
        self._apply_restored(previous)

    def _on_redo(self) -> None:
        following = self._undo.redo(self._config)
        if following is None:
            return
        self._apply_restored(following)

    def _apply_restored(self, config: ProjectConfig) -> None:
        """Swap the whole project state in, then rebuild the UI from it."""
        self._restoring = True
        try:
            self._config = config
            self._load_into_ui(config)
            self._refresh_status()
        finally:
            self._restoring = False
        self._schedule_preview()

    # ------------------------------------------------------------------
    # V1.1 rule-layer helpers
    # ------------------------------------------------------------------

    def _selected_layer_index(self) -> int:
        return self.layer_panel.current_row()

    def _selected_rule_layer(self) -> LayerConfig | None:
        index = self._selected_layer_index()
        if 0 <= index < len(self._config.layers):
            layer = self._config.layers[index]
            if layer.type == "rule_tile":
                return layer
        # Fall back to the first rule layer in the stack.
        for layer in self._config.layers:
            if layer.type == "rule_tile":
                return layer
        return None

    def _on_toggle_seams(self, enabled: bool) -> None:
        if self._isolate_layer:
            return
        self._seams_enabled = enabled
        self.act_toggle_seams.setText(
            tr("seam.hide") if enabled else tr("seam.show")
        )
        self._refresh_seam_guides()

    def _refresh_seam_guides(self) -> None:
        """Recompute the seam overlay geometry from the active rule layer."""
        view = self.preview_pane.view
        if not self._seams_enabled:
            view.set_seam_guides(False)
            return

        layer = self._selected_rule_layer()
        if layer is None:
            view.set_seam_guides(False)
            return

        params = layer.params or {}
        payload = params.get("patch") or {}
        try:
            patch_w = int(payload.get("w", 0))
            patch_h = int(payload.get("h", 0))
        except (TypeError, ValueError):
            view.set_seam_guides(False)
            return

        if patch_w <= 0 or patch_h <= 0:
            view.set_seam_guides(False)
            return

        scale = max(1, int(params.get("scale", 1)))
        period = (patch_w * scale, patch_h * scale)

        offset_pattern = str(params.get("offset_pattern", "none"))
        offset_x = int(params.get("offset_x", 0))
        row_offsets = (
            (0, offset_x) if offset_pattern in ("row_parity", "hex") else (offset_x,)
        )

        view.set_seam_guides(
            True, period=period, offset_x=offset_x, row_offsets=row_offsets
        )

    def _on_toggle_isolate(self, enabled: bool) -> None:
        self._isolate_layer = enabled
        if enabled:
            self._seams_enabled = False
            self.act_toggle_seams.blockSignals(True)
            self.act_toggle_seams.setChecked(False)
            self.act_toggle_seams.setText(tr("seam.show"))
            self.act_toggle_seams.blockSignals(False)
            self.preview_pane.view.set_seam_guides(False)
        self._start_preview_render()

    def _on_gen_patch_from_arrangement(self) -> None:
        """FR-13: seed a rule layer's patch with the current arrangement cell."""
        from app.core.arrangement.renderer import cell_patch
        from app.core.patch import Patch
        from app.core.patterns.base import get_pattern

        spec = self.arrangement_panel.current_spec()
        try:
            cell = cell_patch(spec, bit_depth=self._config.bit_depth)
        except Exception as exc:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, tr("action.gen_patch_from_arrangement"), str(exc)
            )
            return

        patch = Patch(
            cell.shape[1],
            cell.shape[0],
            cell,
            source="arrangement",
            source_params={"preset": spec.name},
        )

        rule_layer = self._selected_rule_layer()
        if rule_layer is None:
            answer = QMessageBox.question(
                self,
                tr("action.gen_patch_from_arrangement"),
                tr("arr.gen_patch.no_layer")
                + "\n\n是否新建一个规律平铺图层？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            rule_layer = LayerConfig(
                id=f"layer-{len(self._config.layers) + 1}",
                type="rule_tile",
                params=get_pattern("rule_tile").default_params(),
            )
            self._config.layers.append(rule_layer)

        params = dict(rule_layer.params)
        params["patch"] = patch.to_dict()
        # A cell-sized patch repeats exactly one cell per logical pixel, which
        # reproduces the arrangement at 1x scale.
        params.setdefault("tile_mode", "repeat")
        params["scale"] = 1
        params["offset_x"] = spec.col_offset_px
        params["offset_y"] = 0
        if spec.offset_pattern in ("row_parity", "hex"):
            params["offset_pattern"] = "row_parity"
        rule_layer.params = params

        index = self._config.layers.index(rule_layer)
        self.layer_panel.set_layer_configs(self._config.layers)
        self.layer_panel.select_row(index, self._config.layers[index])
        self._refresh_status()
        self._schedule_preview()
        self._status_time.setText(
            tr("arr.gen_patch.done").format(w=patch.width, h=patch.height)
        )

    def _on_reset_rule_layer(self) -> None:
        """Restore the selected rule layer to factory parameters (FR-15)."""
        from app.core.patterns.base import get_pattern

        layer = self._selected_rule_layer()
        if layer is None:
            QMessageBox.information(
                self,
                tr("action.reset_rule"),
                tr("action.reset_rule.no_layer"),
            )
            return

        answer = QMessageBox.question(
            self,
            tr("action.reset_rule"),
            tr("action.reset_rule.confirm"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        layer.params = get_pattern("rule_tile").default_params()
        index = self._config.layers.index(layer)
        self.layer_panel.set_layer_configs(self._config.layers)
        self.layer_panel.select_row(index, self._config.layers[index])
        self._refresh_seam_guides()
        self._schedule_preview()

    def _on_export_settings(self) -> None:
        self._config.export.formats = self.export_panel.formats()
        self._config.export.png_compress = self.export_panel.png_compress.value()
        self._config.export.jpeg_quality = self.export_panel.jpeg_quality.value()
        self._config.export.filename_template = self.export_panel.template_edit.text()
        self._config.export.output_dir = self.export_panel.dir_edit.text()
        self._refresh_status()

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _on_export(self) -> None:
        self._on_export_settings()

        if not self._config.export.formats:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, self.tr("无法导出"), self.tr("请至少选择一种导出格式。")
            )
            return

        notices = plan_downgrades(
            bit_depth=self._config.bit_depth,
            color_mode=self._config.color_mode,
            formats=self._config.export.formats,
        )
        if notices:
            text = "\n\n".join(notices)
            answer = QMessageBox.question(
                self,
                self.tr("导出格式转换提示"),
                f"{text}\n\n是否继续导出？",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Yes,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        if self._last_image is None:
            QMessageBox.warning(  # type: ignore[call-arg]  # PySide6 stub
                self, self.tr("无法导出"), self.tr("预览尚未生成，请稍候再试。")
            )
            return

        out_dir = Path(self._config.export.output_dir or paths.default_export_dir())

        progress = QProgressDialog(
            self.tr("正在导出…"), self.tr("取消"), 0, 100, self
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.show()

        job = make_export_job(self._last_image, self._config, out_dir)
        worker = ExportWorker(job)
        handle = WorkerHandle(worker)
        self._export_handle = handle

        worker.progress.connect(
            lambda fraction, message: (
                progress.setValue(int(fraction * 100)),  # type: ignore[func-returns-value]  # PySide6 stub
                progress.setLabelText(message),  # type: ignore[func-returns-value]  # PySide6 stub
            )
        )

        def on_finished(results: list[Any]) -> None:
            progress.close()
            self._export_handle = None
            total_bytes = sum(r.bytes_written for r in results)
            total_time = sum(r.elapsed_s for r in results)
            lines = "\n".join(
                f"{r.path.name}  ({r.bytes_written:,} 字节)" for r in results
            )
            box = QMessageBox(self)
            box.setWindowTitle(self.tr("导出完成"))
            box.setText(
                f"共 {len(results)} 个文件，{total_bytes:,} 字节，"
                f"耗时 {total_time:.2f} 秒\n\n{lines}"
            )
            open_button = box.addButton(
                self.tr("打开所在目录"), QMessageBox.ButtonRole.ActionRole
            )
            box.addButton(QMessageBox.StandardButton.Ok)
            box.exec()
            if box.clickedButton() is open_button:
                self._open_directory(out_dir)

        def on_failed(message: str, suggestion: str) -> None:
            progress.close()
            self._export_handle = None
            QMessageBox.critical(  # type: ignore[call-arg]  # PySide6 stub
                self, self.tr("导出失败"), f"{message}\n\n{suggestion}"
            )

        worker.finished.connect(on_finished)
        worker.failed.connect(on_failed)
        progress.canceled.connect(handle.cancel)
        handle.start()

    def _open_directory(self, directory: Path) -> None:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    # ------------------------------------------------------------------
    # File actions
    # ------------------------------------------------------------------

    def _on_new(self) -> None:
        if not self._confirm_discard():
            return
        self._config = ProjectConfig()
        self._project_path = None
        self._load_into_ui(self._config)
        self._set_default_export_dir()
        self._refresh_status()
        self._start_preview_render()

    def _on_open(self) -> None:
        if not self._confirm_discard():
            return
        filename, _ = QFileDialog.getOpenFileName(
            self,
            self.tr("打开工程"),
            str(self._project_path.parent) if self._project_path else "",
            self.tr("工程文件 (*.json);;所有文件 (*)"),
        )
        if not filename:
            return
        migration_notes: list[str] = []
        try:
            config = load_project(Path(filename), report=migration_notes)
        except AppError as exc:
            QMessageBox.critical(  # type: ignore[call-arg]  # PySide6 stub
                self, self.tr("打开失败"), exc.user_text()
            )
            return
        if migration_notes:
            QMessageBox.information(  # type: ignore[call-arg]  # PySide6 stub
                self,
                self.tr("工程已升级"),
                "\n\n".join(migration_notes),
            )
        self._config = config
        self._project_path = Path(filename)
        self._load_into_ui(config)
        self._refresh_status()
        self._start_preview_render()

    def _on_save(self) -> None:
        if self._project_path is None:
            self._on_save_as()
            return
        self._save_to(self._project_path)

    def _on_save_as(self) -> None:
        filename, _ = QFileDialog.getSaveFileName(
            self,
            self.tr("另存工程"),
            str(self._project_path) if self._project_path else "project.json",
            self.tr("工程文件 (*.json)"),
        )
        if filename:
            self._save_to(Path(filename))

    def _save_to(self, path: Path) -> None:
        self._on_export_settings()
        try:
            save_project(self._config, path)
        except AppError as exc:
            QMessageBox.critical(self, self.tr("保存失败"), exc.user_text())  # type: ignore[call-arg]  # PySide6 stub
            return
        self._project_path = path
        self._dirty = False
        autosave.discard_draft()
        self._status_time.setText(tr("status.saved").format(name=path.name))

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _confirm_discard(self) -> bool:
        if not self._dirty:
            return True
        answer = QMessageBox.question(
            self,
            self.tr("未保存的更改"),
            self.tr("当前工程有未保存的更改，是否放弃？"),
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Discard

    def _on_about(self) -> None:
        QMessageBox.about(
            self,
            self.tr("关于"),
            self.tr(
                "显示测试图案生成器 1.9.1\n\n"
                "面向显示面板研发与产线调试的确定性测试图案工具。\n"
                "M1 里程碑：骨架、分辨率/位深设置、基础图案与三种格式导出。"
            ),
        )

    def closeEvent(self, event) -> None:  # type: ignore[no-untyped-def]
        if not self._confirm_discard():
            event.ignore()
            return

        # Every worker thread must be joined before the interpreter tears down
        # Qt, otherwise the process can abort during shutdown.  This includes
        # retired handles left over from rapid preview refreshes.
        for handle in [self._render_handle, self._export_handle, *self._retired_handles]:
            if handle is not None:
                handle.wait(3000)
        self._render_handle = None
        self._export_handle = None
        self._retired_handles.clear()
        event.accept()


def run() -> int:
    """Create the application object and show the main window."""
    import sys

    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator

    from app.utils.logging_setup import setup_logging

    setup_logging()
    application = QApplication(sys.argv)
    application.setApplicationName("DisplayPatternGen")
    application.setOrganizationName("DisplayPatternGen")

    # Qt's default family on Windows is Segoe UI, which carries no CJK glyphs;
    # without an explicit family the Chinese UI renders as tofu boxes even
    # though the system fonts are installed.
    from PySide6.QtGui import QFont, QFontDatabase

    families = set(QFontDatabase.families())
    for candidate in ("Microsoft YaHei UI", "Microsoft YaHei", "DengXian", "SimHei"):
        if candidate in families:
            application.setFont(QFont(candidate, 9))
            break

    # Qt's own strings (file dialogs, message-box buttons) follow the system
    # locale; our own strings come from app.ui.i18n.
    translator = QTranslator(application)
    locale = QLocale.system().name()
    qt_translations = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if translator.load(f"qtbase_{locale}", qt_translations):
        application.installTranslator(translator)

    from app.ui.i18n import set_language

    set_language("zh_CN" if locale.startswith("zh") else "en")

    icon_path = paths.assets_dir() / "icon.png"
    if icon_path.exists():
        application.setWindowIcon(QPixmap(str(icon_path)))

    window = MainWindow()
    window.show()
    return application.exec()
