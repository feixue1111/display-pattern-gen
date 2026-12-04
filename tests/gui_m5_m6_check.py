"""GUI regression check for M5 presets and M6 language/recovery.

Writes a report and screenshots to ``_smoke/``; prints nothing.

    .venv\\Scripts\\python.exe tests/gui_m5_m6_check.py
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
from app.ui.i18n import set_language, tr
from app.ui.main_window import MainWindow

OUT = Path(__file__).resolve().parent.parent / "_smoke"
OUT.mkdir(exist_ok=True)
_lines: list[str] = []


def log(message: str) -> None:
    _lines.append(message)
    (OUT / "gui_m5_m6_check.txt").write_text(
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


def screenshot(name: str) -> None:
    """Render, then let the widget tree settle before capturing.

    A rebuilt UI needs several event-loop turns to lay out; grabbing earlier
    produces a screenshot with collapsed panels even though the live window is
    correct.
    """
    image = render_and_wait()
    log(f"  render before screenshot: {None if image is None else image.shape}")
    for _ in range(30):
        app.processEvents()
        time.sleep(0.02)
    pixmap = QPixmap(window.size())
    pixmap.fill(Qt.GlobalColor.white)
    window.render(pixmap)
    pixmap.save(str(OUT / name))
    log(f"screenshot {name}: {pixmap.width()}x{pixmap.height()}")
    log(f"  panel geometry: resolution={window.resolution_panel.geometry().getRect()} "
        f"layers={window.layer_panel.geometry().getRect()}")


set_language("zh_CN")

window = MainWindow()
window.resize(1900, 1100)
window.show()
app.processEvents()

# ------------------------------------------------------------- preset library
from app.io import presets_io

pattern_presets = presets_io.list_presets(presets_io.PATTERN_KIND)
arrangement_presets = presets_io.list_presets(presets_io.ARRANGEMENT_KIND)
log(f"pattern presets: {len(pattern_presets)} "
    f"(builtin={sum(1 for p in pattern_presets if p.builtin)})")
log(f"arrangement presets: {len(arrangement_presets)}")

# Apply a built-in preset to a layer through the same code path the dialog uses.
window._config.layers = [LayerConfig(id="l1", type="solid", params={"value": 1})]
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()
log(f"layer before preset: type={window._config.layers[0].type}")

target = next(p for p in pattern_presets if p.type_id == "checkerboard")
updated = presets_io.apply_preset_to_layer(target, window._config.layers[0])
window._config.layers[0] = updated
window.layer_panel.set_layer_configs(window._config.layers)
app.processEvents()
log(f"layer after preset '{target.name}': type={updated.type} "
    f"cell_w={updated.params.get('cell_w')}")

# ---------------------------------------------------------------- language
set_language("en")
log(f"after en: pattern.solid='{tr('pattern.solid')}' "
    f"edit.undo='{tr('edit.undo')}'")
window._rebuild_ui_for_language()
app.processEvents()
log(f"menu bar rebuilt, menus={len(window.menuBar().actions())}")
screenshot("gui_m6_english.png")

set_language("zh_CN")
window._rebuild_ui_for_language()
app.processEvents()
log(f"after zh: pattern.solid='{tr('pattern.solid')}'")
log(f"window title: {window.windowTitle()}")

# ---------------------------------------------------------------- autosave
from app.utils import autosave

autosave.discard_draft()
window._autosave_tick()
log(f"draft written: {autosave.has_draft()}")
loaded = autosave.load_draft()
if loaded is not None:
    config, info = loaded
    log(f"draft detail: {info.describe()}")
    log(f"draft layers: {len(config.layers)} resolution="
        f"{config.resolution.width}x{config.resolution.height}")
autosave.discard_draft()
log(f"draft after discard: {autosave.has_draft()}")

# ---------------------------------------------------------------- screenshot
screenshot("gui_m5_m6_chinese.png")
log("DONE")

for handle in [window._render_handle, window._export_handle, *window._retired_handles]:
    if handle is not None:
        handle.wait(3000)
