"""Screenshot of the Window panel with the new edit-size controls."""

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


def settle(turns: int = 40) -> None:
    for _ in range(turns):
        app.processEvents()
        time.sleep(0.02)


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
form.x_spin.setValue(24)
form.y_spin.setValue(20)
form.w_spin.setValue(64)
form.h_spin.setValue(48)
form.edit_w.setValue(8)
form.edit_h.setValue(8)
form.link_check.setChecked(False)
form.red_row.set_value(9)
form.green_row.set_value(9)
form.blue_row.set_value(9)
form.tile_check.setChecked(True)
app.processEvents()
form.target_combo.setCurrentIndex(form.target_combo.findData("window_only"))
app.processEvents()

# 2x2 four-colour rule, as the editor would produce.
from app.core.pixel_overrides import OverrideMap

overrides = OverrideMap()
overrides.set(0, 0, [255, 0, 0])
overrides.set(1, 0, [0, 255, 0])
overrides.set(0, 1, [0, 0, 255])
overrides.set(1, 1, [25, 127, 200])
form._overrides = overrides
form.edit_w.setValue(2)
form.edit_h.setValue(2)
form.mode_combo.setCurrentIndex(form.mode_combo.findData("pixel_edit"))
form._refresh_summary()
app.processEvents()

window._config.layers[1].params = form.values()
image = render_and_wait()
if image is not None:
    print("inside", image[20, 24].tolist(), "outside", image[0, 0].tolist())

render_and_wait()
settle()
window.repaint()
settle(10)
pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "ui_edit_size_panel.png"))
print("saved", pixmap.width(), pixmap.height())

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
