"""UI evidence for the Window tiling path: two screenshots showing the switch
is visible before enabling, and the rule controls after.

    .venv\\Scripts/python.exe tests/ui_evidence.py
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
LOG = OUT / "ui_evidence.txt"
LOG.write_text("", encoding="utf-8")


def log(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def settle(turns: int = 30) -> None:
    for _ in range(turns):
        app.processEvents()
        time.sleep(0.02)


def shot(name: str) -> None:
    # Spin boxes and sliders repaint asynchronously; force a full repaint and
    # give the event loop another pass or the capture shows stale values.
    window.repaint()
    settle(40)
    window.repaint()
    window.update()
    settle(10)
    pixmap = QPixmap(window.size())
    pixmap.fill(Qt.GlobalColor.white)
    window.render(pixmap)
    pixmap.save(str(OUT / name))
    log(f"screenshot: {name} {pixmap.width()}x{pixmap.height()}")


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

window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("rgb")
)
window.resolution_panel.width_spin.setValue(128)
window.resolution_panel.height_spin.setValue(96)
app.processEvents()

# Lower layer so the "outside the window" behaviour is visible.
window._config.layers = [
    LayerConfig(id="bg", type="solid", params={"r": 200, "g": 100, "b": 50})
]
window.layer_panel.set_layer_configs(window._config.layers)
window._on_add_layer()
app.processEvents()

panel = window.layer_panel
panel.select_row(1, window._config.layers[1])
panel.type_combo.setCurrentIndex(panel.type_combo.findData("window"))
app.processEvents()

form = panel._active_form
log(f"form: {type(form).__name__}")
log(f"tile switch visible on first selection: {form.tile_check.isVisible()}")

# --- Step 1: window selected, tiling still off -------------------------
form.x_spin.setValue(24)
form.y_spin.setValue(20)
form.w_spin.setValue(64)
form.h_spin.setValue(48)
form.link_check.setChecked(False)
form.red_row.set_value(25)
form.green_row.set_value(127)
form.blue_row.set_value(200)
app.processEvents()
log(f"before enabling: tile_box visible={form._tile_box.isVisible()} "
    f"switch visible={form.tile_check.isVisible()}")
render_and_wait()
shot("ui_step1_window_selected.png")

# --- Step 2: enable tiling, rules expand ------------------------------
form.tile_check.setChecked(True)
app.processEvents()
log(f"after enabling: tile_box visible={form._tile_box.isVisible()} "
    f"target visible={form.target_combo.isVisible()} "
    f"mode visible={form.tile_mode_combo.isVisible()}")
form.target_combo.setCurrentIndex(form.target_combo.findData("window_only"))
app.processEvents()
log(f"target={form.values()['tile_target']}")

image = render_and_wait()
if image is not None:
    log(f"preview: inside(40,30)={image[30, 40].tolist()} "
        f"outside(5,5)={image[5, 5].tolist()}")
shot("ui_step2_tiling_enabled.png")

log("DONE")
for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
