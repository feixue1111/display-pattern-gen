"""GUI regression check for the V1.1 rule layer.

Runs headless, drives the real widgets, and writes a screenshot plus a short
report to ``_smoke/``.  Prints nothing on stdout because Windows GUI builds
may not have a console attached.

Run with::

    .venv\\Scripts\\python.exe tests/gui_rule_check.py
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

OUT_DIR = Path(__file__).resolve().parent.parent / "_smoke"
OUT_DIR.mkdir(exist_ok=True)
_lines: list[str] = []


def log(message: str) -> None:
    _lines.append(message)
    (OUT_DIR / "gui_rule_check.txt").write_text(
        "\n".join(_lines) + "\n", encoding="utf-8"
    )


window = MainWindow()
window.resize(1900, 1100)
window.show()
app.processEvents()

# ---------------------------------------------------------------- build layer
patch = Patch.from_pattern(
    "checkerboard",
    {"cell_w": 4, "cell_h": 4, "value_a": 0, "value_b": 255},
    width=8,
    height=8,
    bit_depth=8,
    color_mode="gray",
)
rule_layer = LayerConfig(
    id="rule-1",
    type="rule_tile",
    params={
        "patch": patch.to_dict(),
        "tile_mode": "repeat",
        "offset_pattern": "row_parity",
        "offset_x": 2,
        "scale": 1,
    },
)
window._config.layers = [rule_layer]
window.resolution_panel.width_spin.setValue(640)
window.resolution_panel.height_spin.setValue(360)
app.processEvents()
window.layer_panel.set_layer_configs(window._config.layers)
window._refresh_status()

# Loading the layer into the panel rebuilds its form; set_values must not
# write back, so the config is exactly what this script built.
window._config.layers[0] = rule_layer
window.layer_panel.select_row(0)
window.layer_panel.select_layer(0, rule_layer)
app.processEvents()
log(f"config after panel load: resolution="
    f"{window._config.resolution.width}x{window._config.resolution.height} "
    f"layers={[ly.type for ly in window._config.layers]} "
    f"tile_mode={window._config.layers[0].params.get('tile_mode')} "
    f"offset_x={window._config.layers[0].params.get('offset_x')}")

log(f"layers: {[layer.type for layer in window._config.layers]}")
log(f"layer panel rows: {window.layer_panel.list_widget.count()}")
log(f"active form: {type(window.layer_panel._active_form).__name__}")

# ------------------------------------------------------------ seam guides on
window.act_toggle_seams.setChecked(True)
app.processEvents()
log(f"seams enabled: {window._seams_enabled}")

def render_and_wait(timeout: float = 15.0) -> np.ndarray | None:
    """Trigger a preview render and wait for a *new* image to arrive."""
    window._last_image = None
    window._start_preview_render()
    started = time.perf_counter()
    while window._last_image is None and time.perf_counter() - started < timeout:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    return window._last_image


# ------------------------------------------------------------ render preview
image = render_and_wait()
if image is None:
    log("PREVIEW FAILED")
else:
    log(f"preview shape: {image.shape}")
    log(f"preview unique values: {sorted(set(np.unique(image).tolist()))}")
    log(f"row0 first 8: {image[0, :8].tolist()}")
    log(f"row1 first 8: {image[1, :8].tolist()}")
    log(f"rows differ: {not np.array_equal(image[0], image[1])}")

# --------------------------------------------------------- isolate preview
window.act_isolate_layer.setChecked(True)
app.processEvents()
log(f"isolate enabled: {window._isolate_layer}")
image = render_and_wait()
log(f"isolated preview shape: {None if image is None else image.shape}")

window.act_isolate_layer.setChecked(False)
app.processEvents()
log("isolate disabled")

# ------------------------------------------------------------------ reset
log(f"reset action enabled: {window.act_reset_rule_layer.isEnabled()}")
log(f"gen-from-arrangement enabled (expected False in V1.1): "
    f"{window.act_gen_patch_from_arrangement.isEnabled()}")

# --------------------------------------------------------------- screenshot
render_and_wait()
time.sleep(0.4)
app.processEvents()

pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT_DIR / "gui_rule_window.png"))
log(f"screenshot: {pixmap.width()}x{pixmap.height()}")
log("DONE")

# Join every worker before the interpreter tears down Qt.
for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
