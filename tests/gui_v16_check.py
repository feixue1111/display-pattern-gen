"""GUI check for V1.6: Window pattern with RGB content and tiling (AC-X15).

    .venv\\Scripts\\python.exe tests/gui_v16_check.py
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
    (OUT / "gui_v16_check.txt").write_text(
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

# ---- AC-X15 path: pattern type = Window ------------------------------------
window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("rgb")
)
window.resolution_panel.width_spin.setValue(96)
window.resolution_panel.height_spin.setValue(64)

window._config.layers = [LayerConfig(id="w1", type="window", params={})]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()

form = window.layer_panel._active_form
log(f"selected form: {type(form).__name__}")
assert "WindowForm" in type(form).__name__, "Window did not get its custom form"

# Set R/G/B independently (unlink first).
form.link_check.setChecked(False)
form.red_row.set_value(25)
form.green_row.set_value(127)
form.blue_row.set_value(200)
form.w_spin.setValue(1)
form.h_spin.setValue(1)
app.processEvents()
values = form.values()
log(f"const RGB: r={values['solid_r']} g={values['solid_g']} b={values['solid_b']} "
    f"w={values['w']} h={values['h']}")

# Enable tiling, target=canvas.
form.tile_check.setChecked(True)
app.processEvents()
log(f"tile box visible: {form._tile_box.isVisible()}")
form.target_combo.setCurrentIndex(form.target_combo.findData("canvas"))
app.processEvents()
values = form.values()
log(f"tile_enabled={values['tile_enabled']} target={values['tile_target']} "
    f"mode={values['tile_mode']}")

window._config.layers[0].params = values
image = render_and_wait()
if image is not None:
    log(f"canvas shape: {image.shape}")
    log(f"pixel(0,0):   {image[0, 0].tolist()} expect [25,127,200]")
    log(f"pixel(95,63): {image[63, 95].tolist()} expect [25,127,200]")
    log(f"whole canvas uniform: "
        f"{bool(np.all(image == [25, 127, 200]))}")

# ---- window_only with a lower layer ----------------------------------------
bg = LayerConfig(id="bg", type="solid", params={"r": 200, "g": 100, "b": 50})
form2_values = dict(values)
form2_values["tile_target"] = "window_only"
form2_values["x"] = 20
form2_values["y"] = 16
form2_values["w"] = 40
form2_values["h"] = 32
window._config.layers = [
    bg,
    LayerConfig(id="w1", type="window", params=form2_values),
]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()

image = render_and_wait()
if image is not None:
    log(f"window_only inside(30,25):  {image[25, 30].tolist()} expect [25,127,200]")
    log(f"window_only outside(5,5):    {image[5, 5].tolist()} expect [200,100,50]")

# ---- screenshot --------------------------------------------------------------
render_and_wait()
for _ in range(30):
    app.processEvents()
    time.sleep(0.02)
pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "gui_v16_window.png"))
log(f"screenshot: {pixmap.width()}x{pixmap.height()}")
log("DONE")

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
