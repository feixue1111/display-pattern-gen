"""End-to-end check that the Window content editor opens and its edits land.

    .venv\\Scripts/python.exe tests/ui_editor_e2e.py
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

app = QApplication(["probe"])

OUT = Path(__file__).resolve().parent.parent / "_smoke"
OUT.mkdir(exist_ok=True)
LOG = OUT / "ui_editor_e2e.txt"
LOG.write_text("", encoding="utf-8")


def log(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


from app.ui import patch_editor
from app.ui.window_form import WindowForm

try:
    host = QWidget()
    layout = QVBoxLayout(host)
    form = WindowForm()
    layout.addWidget(form)
    host.resize(420, 900)
    host.show()
    app.processEvents()

    form.w_spin.setValue(6)
    form.h_spin.setValue(6)
    form.link_check.setChecked(False)
    form.red_row.set_value(10)
    form.green_row.set_value(20)
    form.blue_row.set_value(30)
    app.processEvents()

    log(f"button visible: {form.edit_button.isVisible()}")
    log(f"fill triple: {form._fill_triple()}")

    # Intercept the modal dialog, paint one pixel, and accept.
    original_exec = patch_editor.PatchEditorDialog.exec

    def fake_exec(self) -> int:
        log(f"  dialog opened with patch shape {self.canvas.pixels.shape}")
        log(f"  initial pixel (1,1) = {self.canvas.pixels[1, 1].tolist()}")
        self.canvas.set_rgb(200, 100, 50)
        self.canvas._paint(1, 1)
        log(f"  painted pixel (1,1) = {self.canvas.pixels[1, 1].tolist()}")
        return patch_editor.PatchEditorDialog.DialogCode.Accepted

    patch_editor.PatchEditorDialog.exec = fake_exec
    try:
        form.edit_button.click()
    finally:
        patch_editor.PatchEditorDialog.exec = original_exec

    app.processEvents()
    values = form.values()
    log(f"content_mode after edit: {values['content_mode']}")
    log(f"override count: {values['pixel_overrides']['count']}")
    log(f"override entries: {values['pixel_overrides']['entries']}")

    # Render through the real pipeline.
    from app.core.config import LayerConfig, ProjectConfig, Resolution
    from app.core.pipeline import render_project

    config = ProjectConfig(
        resolution=Resolution(width=16, height=16), color_mode="rgb",
        layers=[LayerConfig(id="w", type="window", params=values)],
    )
    image = render_project(config).image
    log(f"render (1,1) = {image[1, 1].tolist()}  expect [200, 100, 50]")
    log(f"render (2,2) = {image[2, 2].tolist()}  expect [10, 20, 30]")

    ok = image[1, 1].tolist() == [200, 100, 50] and image[2, 2].tolist() == [10, 20, 30]
    log(f"RESULT: {'PASS' if ok else 'FAIL'}")
except Exception:
    log("EXCEPTION:\n" + traceback.format_exc())
