"""模拟用户界面操作，逐步验证窗口平铺是否可用。"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.utils.logging_setup import setup_logging

setup_logging(console=False)

import numpy as np
from PySide6.QtGui import QFont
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
LOG = OUT / "ui_probe.txt"
LOG.write_text("", encoding="utf-8")


def log(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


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
log("window built")

# ---- 用户路径：切成 RGB，加一个底层纯色 -------------------------------
window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("rgb")
)
window.resolution_panel.width_spin.setValue(64)
window.resolution_panel.height_spin.setValue(48)
app.processEvents()
log("mode=rgb resolution=64x48")

window._config.layers = [
    LayerConfig(id="bg", type="solid", params={"r": 200, "g": 100, "b": 50})
]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()

# ---- 用户路径：添加第二个图层，图案类型切到「窗口」 -------------------
window._on_add_layer()
app.processEvents()
log(f"layers after add: {[ly.type for ly in window._config.layers]}")

layer_panel = window.layer_panel
layer_panel.select_row(1, window._config.layers[1])
layer_panel.type_combo.setCurrentIndex(layer_panel.type_combo.findData("window"))
app.processEvents()

form = layer_panel._active_form
log(f"form after type switch: {type(form).__name__}")
log(f"layer type in config: {window._config.layers[1].type}")

# ---- 检查面板上到底有哪些控件可见 -------------------------------------
for name in ("x_spin", "y_spin", "w_spin", "h_spin", "mode_combo",
             "link_check", "red_row", "green_row", "blue_row",
             "edit_button", "tile_check", "target_combo", "origin_combo",
             "tile_mode_combo", "offset_combo", "scale_spin"):
    widget = getattr(form, name, None)
    if widget is None:
        log(f"  MISSING widget: {name}")
    else:
        log(f"  {name}: visible={widget.isVisible()} enabled={widget.isEnabled()}")

log(f"  tile box visible: {form._tile_box.isVisible()}")

# ---- 用户设置参数 -----------------------------------------------------
form.x_spin.setValue(16)
form.y_spin.setValue(12)
form.w_spin.setValue(32)
form.h_spin.setValue(24)
form.link_check.setChecked(False)
form.red_row.set_value(25)
form.green_row.set_value(127)
form.blue_row.set_value(200)
form.tile_check.setChecked(True)
app.processEvents()
form.target_combo.setCurrentIndex(form.target_combo.findData("window_only"))
app.processEvents()

log(f"  after enabling tiling: tile_box={form._tile_box.isVisible()} "
    f"target={form.target_combo.isVisible()} mode={form.tile_mode_combo.isVisible()}")

values = form.values()
log(f"form.values(): x={values['x']} y={values['y']} w={values['w']} h={values['h']}")
log(f"  content_mode={values['content_mode']} rgb=({values['solid_r']},{values['solid_g']},{values['solid_b']}) link={values['solid_link']}")
log(f"  tile_enabled={values['tile_enabled']} target={values['tile_target']} mode={values['tile_mode']}")

# 关键：UI 的改动是否真的写进了 config？
log(f"config params after UI edit: tile_enabled={window._config.layers[1].params.get('tile_enabled')}")

image = render_and_wait()
if image is None:
    log("PREVIEW FAILED")
else:
    log(f"preview shape: {image.shape}")
    log(f"  inside(20,16): {image[16, 20].tolist()}")
    log(f"  outside(5,5):  {image[5, 5].tolist()}")
    log(f"  edge(15,16):   {image[16, 15].tolist()}")

log("DONE")
