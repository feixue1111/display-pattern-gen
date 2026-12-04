"""Screenshot of the checkerboard panel showing per-channel colour rows."""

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
window.resolution_panel.width_spin.setValue(96)
window.resolution_panel.height_spin.setValue(64)
app.processEvents()

window._config.layers = [
    LayerConfig(id="c1", type="checkerboard", params={
        "cell_w": 12, "cell_h": 12,
        "a_link": False, "a_r": 255, "a_g": 0, "a_b": 0,
        "b_link": False, "b_r": 0, "b_g": 0, "b_b": 255,
    })
]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()

form = window.layer_panel._active_form
print("form:", type(form).__name__)
print("channel rows visible (a):", form.colour_a.channels_box.isVisible())
form.colour_a.link_check.setChecked(False)
form.colour_b.link_check.setChecked(False)
app.processEvents()
print("after unlink (a):", form.colour_a.channels_box.isVisible())
print("a values:", form.colour_a.values())

image = render_and_wait()
if image is not None:
    print("pixel(0,0):", image[0, 0].tolist(), " pixel(0,12):", image[0, 12].tolist())

render_and_wait()
settle()
window.repaint()
settle(10)
pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "ui_tone_rgb.png"))
print("saved", pixmap.width(), pixmap.height())

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
