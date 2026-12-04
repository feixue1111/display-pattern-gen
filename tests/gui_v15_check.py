"""GUI check for V1.5: window-scoped tiling.

    .venv\\Scripts\\python.exe tests/gui_v15_check.py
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
from app.core.patch import Patch
from app.core.patterns.base import get_pattern
from app.ui.i18n import set_language
from app.ui.main_window import MainWindow

set_language("zh_CN")

OUT = Path(__file__).resolve().parent.parent / "_smoke"
OUT.mkdir(exist_ok=True)
_lines: list[str] = []


def log(message: str) -> None:
    _lines.append(message)
    (OUT / "gui_v15_check.txt").write_text(
        "\n".join(_lines) + "\n", encoding="utf-8"
    )


def render_and_wait(timeout: float = 25.0) -> np.ndarray | None:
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

window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("rgb")
)
window.resolution_panel.width_spin.setValue(128)
window.resolution_panel.height_spin.setValue(96)

patch = Patch(2, 2, np.full((2, 2, 3), 0, dtype=np.uint16))
patch.pixels[:, :] = (25, 127, 200)

layer = LayerConfig(
    id="rule", type="rule_tile", params=get_pattern("rule_tile").default_params()
)
layer.params["patch"] = patch.to_dict()
window._config.layers = [layer]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()

form = window.layer_panel._active_form
log(f"form: {type(form).__name__}")
log(f"window box visible at canvas scope: {form._window_box.isVisible()}")

# Switch to window scope and set an inline rectangle.
form.scope_combo.setCurrentIndex(form.scope_combo.findData("window"))
app.processEvents()
log(f"window box visible at window scope: {form._window_box.isVisible()}")

form.origin_combo.setCurrentIndex(form.origin_combo.findData("window"))
form.window_x.setValue(20)
form.window_y.setValue(16)
form.window_w.setValue(40)
form.window_h.setValue(32)
form.background_r.setValue(0)
form.background_g.setValue(0)
form.background_b.setValue(0)
app.processEvents()

params = form.values()
log(f"scope={params['tile_scope']} origin={params['tile_origin']} "
    f"win=({params['window_x']},{params['window_y']},{params['window_w']},{params['window_h']})")

layer.params = params
image = render_and_wait()
if image is not None:
    log(f"canvas: {image.shape}")
    log(f"inside(30,25):  {image[25, 30].tolist()} expect [25,127,200]")
    log(f"outside(19,25): {image[25, 19].tolist()} expect [0,0,0]")
    log(f"outside(60,25): {image[25, 60].tolist()} expect [0,0,0]")
    window_area = image[16:48, 20:60]
    log(f"window uniform: {bool(np.all(window_area == [25, 127, 200]))}")

# A lower layer must show through outside the window.
bg = LayerConfig(id="bg", type="solid", params={"r": 200, "g": 100, "b": 50})
window._config.layers = [bg, layer]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()
image = render_and_wait()
if image is not None:
    log(f"with lower layer, outside(19,25): {image[25, 19].tolist()} "
        f"expect [200,100,50]")
    log(f"with lower layer, inside(30,25):  {image[25, 30].tolist()} "
        f"expect [25,127,200]")

# Screenshot
render_and_wait()
for _ in range(30):
    app.processEvents()
    time.sleep(0.02)
pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "gui_v15_window.png"))
log(f"screenshot: {pixmap.width()}x{pixmap.height()}")
log("DONE")

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
