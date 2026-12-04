"""GUI check for V1.4: RGB patches in the rule layer.

    .venv\\Scripts\\python.exe tests/gui_v14_check.py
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
from app.ui.i18n import set_language
from app.ui.main_window import MainWindow

set_language("zh_CN")

OUT = Path(__file__).resolve().parent.parent / "_smoke"
OUT.mkdir(exist_ok=True)
_lines: list[str] = []


def log(message: str) -> None:
    _lines.append(message)
    (OUT / "gui_v14_check.txt").write_text(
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

# Start from GREY mode with a grey patch, then introduce colour.
window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("gray")
)
window.resolution_panel.width_spin.setValue(96)
window.resolution_panel.height_spin.setValue(64)

grey = Patch(4, 4, np.full((4, 4), 128, dtype=np.uint16))
window._config.layers = [
    LayerConfig(
        id="rule", type="rule_tile",
        params={"patch": grey.to_dict(), "tile_mode": "repeat"},
    )
]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()

image = render_and_wait()
if image is not None:
    log(f"grey patch: image ndim={image.ndim} value={int(image[0, 0])}")

form = window.layer_panel._active_form
log(f"form: {type(form).__name__}")
log(f"1x1 button present: {hasattr(form, 'solid_1x1_button')}")

# Switch to RGB and make a 1x1 patch from the colour spin boxes.
window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("rgb")
)
app.processEvents()
log(f"after rgb switch: color_mode={window._config.color_mode}")
log(f"rgb block visible={form._blank_rgb_container.isVisible()}")

form.blank_sync.setChecked(False)
form.blank_r.setValue(25)
form.blank_g.setValue(127)
form.blank_b.setValue(200)
app.processEvents()

form._make_1x1()
app.processEvents()

patch = form._patch
log(f"1x1 patch: {None if patch is None else (patch.width, patch.height, patch.channels)}")
if patch is not None:
    log(f"1x1 pixel: {patch.pixels[0, 0].tolist()}")

image = render_and_wait()
if image is not None:
    log(f"canvas shape: {image.shape}")
    log(f"pixel(0,0):   {image[0, 0].tolist()} expect [25,127,200]")
    log(f"pixel(95,63): {image[63, 95].tolist()} expect [25,127,200]")
    uniform = bool(
        np.all(image[:, :, 0] == 25)
        and np.all(image[:, :, 1] == 127)
        and np.all(image[:, :, 2] == 200)
    )
    log(f"whole canvas uniform: {uniform}")

# Auto-upgrade path: grey project + coloured patch.
grey_project = {
    "schema_version": 3,
    "resolution": {"width": 32, "height": 32},
    "color_mode": "gray",
    "bit_depth": 8,
    "layers": [
        {
            "id": "r", "type": "rule_tile",
            "params": {
                "patch": Patch(
                    1, 1, np.array([[[25, 127, 200]]], dtype=np.uint16)
                ).to_dict(),
                "tile_mode": "repeat",
            },
        }
    ],
}
from app.core.config import ProjectConfig

config = ProjectConfig.from_dict(grey_project)
log(f"loaded grey project, color_mode before upgrade: {config.color_mode}")
log(f"has colour patch: {window._has_colour_patch(config)}")

# Screenshot
render_and_wait()
for _ in range(30):
    app.processEvents()
    time.sleep(0.02)
pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "gui_v14_rgb_patch.png"))
log(f"screenshot: {pixmap.width()}x{pixmap.height()}")
log("DONE")

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
