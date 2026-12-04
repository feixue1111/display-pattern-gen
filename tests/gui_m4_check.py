"""GUI regression check for M4 (grid form, pixel form, undo/redo).

Writes a report and screenshot to ``_smoke/``; prints nothing because the
Windows GUI build may have no console.

    .venv\\Scripts\\python.exe tests/gui_m4_check.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.logging_setup import setup_logging

setup_logging(console=False)

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QPixmap
from PySide6.QtWidgets import QApplication

sys.argv = ["app"]
app = QApplication(sys.argv)
app.setFont(QFont("Microsoft YaHei UI", 9))

from app.core.config import LayerConfig
from app.ui.i18n import set_language
from app.ui.main_window import MainWindow

set_language("zh_CN")

OUT = Path(__file__).resolve().parent.parent / "_smoke"
OUT.mkdir(exist_ok=True)
_lines: list[str] = []


def log(message: str) -> None:
    _lines.append(message)
    (OUT / "gui_m4_check.txt").write_text(
        "\n".join(_lines) + "\n", encoding="utf-8"
    )


def render_and_wait(timeout: float = 20.0) -> np.ndarray | None:
    window._last_image = None
    window._start_preview_render()
    started = time.perf_counter()
    while window._last_image is None and time.perf_counter() - started < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return window._last_image


window = MainWindow()
window.resize(1900, 1100)
window.show()
app.processEvents()

# ---------------------------------------------------------------- undo/redo
log(f"undo enabled at start: {window.act_undo.isEnabled()}")
window._record("测试")
window._config.layers.append(
    LayerConfig(id="second", type="solid", params={"value": 200})
)
window._refresh_undo_actions()
log(f"after record+change: undo={window.act_undo.isEnabled()} "
    f"layers={len(window._config.layers)}")

window._on_undo()
app.processEvents()
log(f"after undo: layers={len(window._config.layers)} "
    f"redo={window.act_redo.isEnabled()}")

window._on_redo()
app.processEvents()
log(f"after redo: layers={len(window._config.layers)}")

# Deep undo: 60 steps must all be reachable (requirement is >= 50).
window._undo.clear()
for step in range(60):
    window._record(f"step{step}")
    window._config.layers[0].params["value"] = step
steps_undone = 0
while window._undo.can_undo and steps_undone < 100:
    window._on_undo()
    steps_undone += 1
log(f"consecutive undo steps performed: {steps_undone}")
log(f"undo depth setting: {window._undo.depth}")

# ----------------------------------------------------------- grid form
grid_layer = LayerConfig(
    id="grid", type="gray_grid",
    params={"cols": 4, "rows": 3, "values": [0, 40, 80, 120,
                                              160, 200, 240, 10,
                                              20, 30, 60, 90]},
)
window._config.layers = [grid_layer]
window._config.resolution.width = 64
window._config.resolution.height = 48
window.resolution_panel.width_spin.setValue(64)
window.resolution_panel.height_spin.setValue(48)
app.processEvents()
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()
form = window.layer_panel._active_form
log(f"grid form type: {type(form).__name__}")
if hasattr(form, "values"):
    log(f"grid form values cols={form.values().get('cols')} "
        f"rows={form.values().get('rows')} cells={len(form.values().get('values', []))}")

image = render_and_wait()
if image is not None:
    log(f"grid render shape: {image.shape}, unique={len(np.unique(image))}")
    log(f"grid corners: TL={int(image[0, 0])} TR={int(image[0, -1])} "
        f"BL={int(image[-1, 0])} BR={int(image[-1, -1])}")

# ----------------------------------------------------------- pixel form
pixel_layer = LayerConfig(
    id="pix", type="pixel_edit",
    params={"background": 20, "paint": ""},
)
window._config.layers = [pixel_layer]
app.processEvents()
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()
pixel_form = window.layer_panel._active_form
log(f"pixel form type: {type(pixel_form).__name__}")

# Exercise the paint map directly (the dialog itself needs a user click).
from app.core.patterns.pixel_edit import PixelEditPattern
from app.ui.canvas_editor import PaintMap

paint = PaintMap.empty()
paint = paint.with_point(3, 3, 255)
paint = paint.with_points([5, 6, 7], [5, 6, 7], value=128)
log(f"paint map size: {len(paint)}")
PixelEditPattern.encode_paint(paint.coords, paint.values)
log(f"paint payload is generated from {len(paint)} points")

# ------------------------------------------------------------- screenshot
window._config.layers = [grid_layer]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()
render_and_wait()
time.sleep(0.4)
app.processEvents()

pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "gui_m4_window.png"))
log(f"screenshot: {pixmap.width()}x{pixmap.height()}")
log("DONE")

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
