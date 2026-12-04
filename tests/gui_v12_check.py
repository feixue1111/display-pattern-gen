"""GUI regression check for V1.2 per-pixel RGB editing.

Writes a report and screenshot to ``_smoke/``; prints nothing.

    .venv\\Scripts\\python.exe tests/gui_v12_check.py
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
from app.core.pixel_overrides import OverrideMap
from app.ui.i18n import set_language
from app.ui.main_window import MainWindow

set_language("zh_CN")

OUT = Path(__file__).resolve().parent.parent / "_smoke"
OUT.mkdir(exist_ok=True)
_lines: list[str] = []


def log(message: str) -> None:
    _lines.append(message)
    (OUT / "gui_v12_check.txt").write_text(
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

# Switch the canvas to RGB.
window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("rgb")
)
window.resolution_panel.width_spin.setValue(64)
window.resolution_panel.height_spin.setValue(48)
app.processEvents()

# Solid layer first, then a pixel_edit override layer.
solid = LayerConfig(id="s1", type="solid", params={"r": 255, "g": 0, "b": 0})
window._config.layers = [solid]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()

form = window.layer_panel._active_form
log(f"solid form type: {type(form).__name__}")
if hasattr(form, "values"):
    values = form.values()
    log(f"solid values: r={values.get('r')} g={values.get('g')} b={values.get('b')}")

image = render_and_wait()
if image is not None:
    log(f"solid render: shape={image.shape} pixel00={image[0, 0].tolist()}")

# ---- override layer -------------------------------------------------------
override_map = OverrideMap()
override_map.set(5, 5, [200, 100, 50])
for x in range(10, 14):
    for y in range(10, 14):
        override_map.set(x, y, [0, 255, 0])

edit_layer = LayerConfig(
    id="px1",
    type="pixel_edit",
    params={"enabled": True, "overrides": override_map.to_dict()},
)
window._config.layers.append(edit_layer)
window.layer_panel.set_layer_configs(window._config.layers)
window.layer_panel.select_row(1, window._config.layers[1])
app.processEvents()

px_form = window.layer_panel._active_form
log(f"pixel form type: {type(px_form).__name__}")
if hasattr(px_form, "values"):
    payload = px_form.values()
    log(f"pixel form enabled={payload.get('enabled')} "
        f"count={payload.get('overrides', {}).get('count')}")

image = render_and_wait()
if image is not None:
    log(f"(5,5)={image[5, 5].tolist()} expect [200, 100, 50]")
    log(f"(6,5)={image[6, 5].tolist()} expect [255, 0, 0]")
    log(f"(10,10)={image[10, 10].tolist()} expect [0, 255, 0]")
    log(f"(13,13)={image[13, 13].tolist()} expect [0, 255, 0]")
    log(f"(14,14)={image[14, 14].tolist()} expect [255, 0, 0]")

# ---- channel isolation ----------------------------------------------------
for channel, label in (("all", "all"), ("r", "R"), ("g", "G"), ("b", "B")):
    window._on_channel_isolation(channel)
    app.processEvents()
    log(f"isolation {label}: status='{window._status_time.text()}'")
window._on_channel_isolation("all")
app.processEvents()

# ---- screenshot -----------------------------------------------------------
render_and_wait()
for _ in range(30):
    app.processEvents()
    time.sleep(0.02)
pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "gui_v12_rgb.png"))
log(f"screenshot: {pixmap.width()}x{pixmap.height()}")
log("DONE")

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
