"""V1.6.2 evidence: independent edit size, small rule tiling a big window,
and the editor opening for large blocks.

    .venv\\Scripts/python.exe tests/ui_edit_size.py
"""

from __future__ import annotations

import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

app = QApplication(["probe"])

OUT = Path(__file__).resolve().parent.parent / "_smoke"
OUT.mkdir(exist_ok=True)
LOG = OUT / "ui_edit_size.txt"
LOG.write_text("", encoding="utf-8")


def log(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.pipeline import render_project
from app.ui import patch_editor
from app.ui.window_form import WindowForm

try:
    host = QWidget()
    layout = QVBoxLayout(host)
    form = WindowForm()
    layout.addWidget(form)
    host.resize(460, 1000)
    host.show()
    app.processEvents()

    # --- 大窗口 + 小编辑块 -------------------------------------------
    form.w_spin.setValue(256)
    form.h_spin.setValue(256)
    form.edit_w.setValue(8)
    form.edit_h.setValue(8)
    form.link_check.setChecked(False)
    form.red_row.set_value(9)
    form.green_row.set_value(9)
    form.blue_row.set_value(9)
    app.processEvents()
    log(f"window 256x256, edit block {form.edit_w.value()}x{form.edit_h.value()}")
    log(f"edit button visible: {form.edit_button.isVisible()}")

    # --- 编辑器能打开（此前 256 会因 4096^2 pixmap 失败） --------------
    captured = {}

    def fake_exec(self) -> int:
        log(f"  editor opened, patch shape {self.canvas.pixels.shape}")
        log(f"  effective zoom {self.canvas.effective_zoom()} "
            f"(requested {self.canvas._zoom}, capped={self.canvas.zoom_was_capped()})")
        pm = self.canvas._item.pixmap()
        log(f"  pixmap {pm.width()}x{pm.height()}")
        captured["shape"] = self.canvas.pixels.shape
        return patch_editor.PatchEditorDialog.DialogCode.Rejected

    original = patch_editor.PatchEditorDialog.exec
    patch_editor.PatchEditorDialog.exec = fake_exec
    started = time.perf_counter()
    try:
        form.edit_button.click()
    finally:
        patch_editor.PatchEditorDialog.exec = original
    log(f"  open took {(time.perf_counter() - started) * 1000:.0f} ms")

    # --- 大块（256）也能开 -------------------------------------------
    form.edit_w.setValue(256)
    form.edit_h.setValue(256)
    app.processEvents()
    patch_editor.PatchEditorDialog.exec = fake_exec
    started = time.perf_counter()
    try:
        form.edit_button.click()
    finally:
        patch_editor.PatchEditorDialog.exec = original
    log(f"  256x256 block open took {(time.perf_counter() - started) * 1000:.0f} ms")
    log(f"  256 block effective zoom: {captured.get('shape')}")

    # --- 小规则铺满大窗口 --------------------------------------------
    form.edit_w.setValue(2)
    form.edit_h.setValue(2)
    form.w_spin.setValue(32)
    form.h_spin.setValue(32)
    form.x_spin.setValue(8)
    form.y_spin.setValue(8)
    form.tile_check.setChecked(True)
    form.target_combo.setCurrentIndex(form.target_combo.findData("window_only"))
    app.processEvents()

    # Inject a 2x2 four-colour rule, as the editor would produce.
    from app.core.pixel_overrides import OverrideMap

    overrides = OverrideMap()
    overrides.set(0, 0, [255, 0, 0])
    overrides.set(1, 0, [0, 255, 0])
    overrides.set(0, 1, [0, 0, 255])
    overrides.set(1, 1, [25, 127, 200])
    form._overrides = overrides
    form.mode_combo.setCurrentIndex(form.mode_combo.findData("pixel_edit"))
    app.processEvents()

    values = form.values()
    log(f"values: edit={values['edit_w']}x{values['edit_h']} "
        f"window={values['w']}x{values['h']} "
        f"tile={values['tile_enabled']} target={values['tile_target']}")

    config = ProjectConfig(
        resolution=Resolution(width=64, height=64), color_mode="rgb",
        layers=[
            LayerConfig(id="bg", type="solid", params={"r": 200, "g": 100, "b": 50}),
            LayerConfig(id="w", type="window", params=values),
        ],
    )
    image = render_project(config).image
    checks = {
        "inside(8,8)": image[8, 8].tolist() == [255, 0, 0],
        "inside(9,8)": image[8, 9].tolist() == [0, 255, 0],
        "inside(8,9)": image[9, 8].tolist() == [0, 0, 255],
        "inside(9,9)": image[9, 9].tolist() == [25, 127, 200],
        "wrap(10,8)": image[8, 10].tolist() == [255, 0, 0],
        "corner(39,39)": image[39, 39].tolist() == [25, 127, 200],
        "outside(0,0)": image[0, 0].tolist() == [200, 100, 50],
        "outside(45,45)": image[45, 45].tolist() == [200, 100, 50],
    }
    for name, ok in checks.items():
        log(f"  {name}: {'PASS' if ok else 'FAIL'}")
    log(f"RESULT: {'PASS' if all(checks.values()) else 'FAIL'}")

    host.close()
except Exception:
    log("EXCEPTION:\n" + traceback.format_exc())
