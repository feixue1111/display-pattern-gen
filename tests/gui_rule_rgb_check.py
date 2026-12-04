"""GUI check: rule-layer blank fill with independent R/G/B.

    .venv\\Scripts/python.exe tests/gui_rule_rgb_check.py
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
from app.core.patterns.base import get_pattern
from app.ui.i18n import set_language
from app.ui.main_window import MainWindow

set_language("zh_CN")

OUT = Path(__file__).resolve().parent.parent / "_smoke"
OUT.mkdir(exist_ok=True)
_lines: list[str] = []


def log(message: str) -> None:
    _lines.append(message)
    (OUT / "gui_rule_rgb_check.txt").write_text(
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

# Grey mode first: the blank fill row must show a single value.
window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("gray")
)
window.resolution_panel.width_spin.setValue(32)
window.resolution_panel.height_spin.setValue(24)
window._config.layers = [
    LayerConfig(
        id="rule", type="rule_tile", params=get_pattern("rule_tile").default_params()
    )
]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()

form = window.layer_panel._active_form
log(f"form: {type(form).__name__}")
log(f"grey mode: blank_value visible={form.blank_value.isVisible()} "
    f"rgb block visible={form._blank_rgb_container.isVisible()}")

# Switch to RGB mode: three channel spins must appear.
window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("rgb")
)
app.processEvents()
log(f"rgb mode: blank_value visible={form.blank_value.isVisible()} "
    f"rgb block visible={form._blank_rgb_container.isVisible()}")

# Fill the patch with an unmistakable colour and generate it.
form.source_combo.setCurrentIndex(form.source_combo.findData("blank"))
form.blank_sync.setChecked(False)
form.blank_r.setValue(255)
form.blank_g.setValue(0)
form.blank_b.setValue(128)
form.width_spin.setValue(8)
form.height_spin.setValue(8)
app.processEvents()

form._generate_patch()
app.processEvents()

patch = form._patch
log(f"patch: {None if patch is None else (patch.width, patch.height, patch.channels)}")
if patch is not None:
    log(f"patch pixel: {patch.pixels[0, 0].tolist()}")
    log(f"producer: {patch.source_params}")

image = render_and_wait()
if image is not None:
    log(f"render shape: {image.shape}")
    log(f"pixel(0,0): {image[0, 0].tolist()} expect [255, 0, 128]")
    log(f"pixel(31,23): {image[23, 31].tolist()} expect [255, 0, 128]")

# Round-trip through the project file.
from app.io.project_io import load_project, save_project

path = OUT / "rule_rgb_proj.json"
window._on_export_settings()
window._config.layers[0].params = form.values()
save_project(window._config, path)
reloaded = load_project(path)
payload = reloaded.layers[0].params.get("patch") or {}
log(f"saved patch source: {payload.get('source')} "
    f"producer={payload.get('source_params')}")
path.unlink(missing_ok=True)

render_and_wait()
for _ in range(30):
    app.processEvents()
    time.sleep(0.02)
pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "gui_rule_rgb.png"))
log(f"screenshot: {pixmap.width()}x{pixmap.height()}")
log("DONE")

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
