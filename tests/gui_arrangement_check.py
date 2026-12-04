"""GUI regression check for M3 sub-pixel arrangement.

Drives the real widgets headlessly and writes a screenshot plus a report to
``_smoke/``.  Prints nothing: the Windows GUI build may lack a console.

    .venv\\Scripts\\python.exe tests/gui_arrangement_check.py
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
    (OUT / "gui_arrangement_check.txt").write_text(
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

# A white solid layer so the sub-pixel colours are unmistakable.
window._config.layers = [
    LayerConfig(id="l1", type="solid", params={"r": 255, "g": 255, "b": 255})
]
window.bitdepth_panel.mode_combo.setCurrentIndex(
    window.bitdepth_panel.mode_combo.findData("rgb")
)
window.resolution_panel.width_spin.setValue(32)
window.resolution_panel.height_spin.setValue(16)
app.processEvents()
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()
log(f"presets in combo: {window.arrangement_panel.preset_combo.count()}")

# Enable sub-pixel rendering at 3x with the RGB stripe preset.
window.arrangement_panel.preset_combo.setCurrentIndex(
    window.arrangement_panel.preset_combo.findData("rgb_stripe")
)
app.processEvents()
window.arrangement_panel.supersample_spin.setValue(3)
window.arrangement_panel.enabled_check.setChecked(True)
app.processEvents()

log(f"config arrangement: preset={window._config.arrangement.preset} "
    f"s={window._config.arrangement.supersample} "
    f"enabled={window._config.arrangement.enabled}")
log(f"output_size from config: {window._config.output_size()}")

image = render_and_wait()
if image is None:
    log("PREVIEW FAILED")
else:
    log(f"preview shape: {image.shape}")
    log("expected: (48, 96, 3) for 32x16 logical at 3x")
    first_row = image[0, :6].tolist()
    log(f"row0 first 6 sub-pixels: {first_row}")
    has_rgb_order = (
        first_row[0] == [255, 0, 0]
        and first_row[1] == [0, 255, 0]
        and first_row[2] == [0, 0, 255]
    )
    log(f"R/G/B order correct: {has_rgb_order}")

# FR-13: generate a patch from the arrangement.  Add the rule layer first so
# the action takes its non-interactive path (it asks via QMessageBox when no
# rule layer exists, which would block a headless run).
from app.core.patterns.base import get_pattern

window._config.layers.append(
    LayerConfig(
        id="rule-1",
        type="rule_tile",
        params=get_pattern("rule_tile").default_params(),
    )
)
window.layer_panel.set_layer_configs(window._config.layers)
window.layer_panel.select_row(1)
app.processEvents()
window._on_gen_patch_from_arrangement()
app.processEvents()
rule_layers = [layer for layer in window._config.layers if layer.type == "rule_tile"]
log(f"rule layers after FR-13 action: {len(rule_layers)}")
if rule_layers:
    payload = rule_layers[0].params.get("patch") or {}
    log(f"generated patch size: {payload.get('w')}x{payload.get('h')} "
        f"channels={payload.get('channels')} source={payload.get('source')}")

# Screenshot with the arrangement dialog preview visible in the panel.
render_and_wait()
time.sleep(0.4)
app.processEvents()

pixmap = QPixmap(window.size())
pixmap.fill(Qt.GlobalColor.white)
window.render(pixmap)
pixmap.save(str(OUT / "gui_arrangement_window.png"))
log(f"screenshot: {pixmap.width()}x{pixmap.height()}")
log("DONE")
