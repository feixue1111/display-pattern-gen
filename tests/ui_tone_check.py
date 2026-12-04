"""Verify the three tone patterns expose per-channel colour controls.

    .venv\\Scripts/python.exe tests/ui_tone_check.py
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
LOG = OUT / "ui_tone_check.txt"
LOG.write_text("", encoding="utf-8")


def log(message: str) -> None:
    with LOG.open("a", encoding="utf-8") as handle:
        handle.write(message + "\n")


from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.patterns.base import get_pattern
from app.core.pipeline import render_project

try:
    cases = {
        "checkerboard": {
            "cell_w": 2, "cell_h": 2,
            "a_link": False, "a_r": 255, "a_g": 0, "a_b": 0,
            "b_link": False, "b_r": 0, "b_g": 0, "b_b": 255,
        },
        "bars": {
            "orientation": "vertical", "period": 4, "duty": 0.5,
            "a_link": False, "a_r": 0, "a_g": 255, "a_b": 0,
            "b_link": False, "b_r": 128, "b_g": 0, "b_b": 128,
        },
        "gray_steps": {
            "start": 0, "stop": 255, "steps": 4, "layout": "horizontal",
            "start_link": False, "start_r": 0, "start_g": 0, "start_b": 0,
            "stop_link": False, "stop_r": 255, "stop_g": 128, "stop_b": 64,
        },
    }

    for type_id, params in cases.items():
        form_cls = get_pattern(type_id)
        log(f"{type_id}: custom_form={form_cls.custom_form}")

        from app.ui import tone_forms

        factory = {
            "checker_form": tone_forms.CheckerboardForm,
            "bars_form": tone_forms.BarsForm,
            "steps_form": tone_forms.GrayStepsForm,
        }[form_cls.custom_form]

        host = QWidget()
        layout = QVBoxLayout(host)
        form = factory(host)
        layout.addWidget(form)
        host.resize(440, 800)
        host.show()
        app.processEvents()

        form.configure(8)
        form.set_values(form_cls.coerce_params(params))
        app.processEvents()

        values = form.values()
        log(f"  form values: "
            f"a=({values.get('a_r')},{values.get('a_g')},{values.get('a_b')}) "
            f"b=({values.get('b_r')},{values.get('b_g')},{values.get('b_b')})")

        config = ProjectConfig(
            resolution=Resolution(width=16, height=16), color_mode="rgb",
            layers=[LayerConfig(id="p", type=type_id, params=params)],
        )
        image = render_project(config).image
        log(f"  render (0,0)={image[0, 0].tolist()}  (0,8)={image[0, 8].tolist()}")
        host.close()

    # Grey-mode regression: old single values must still work.
    for type_id in ("checkerboard", "bars", "gray_steps"):
        config = ProjectConfig(
            resolution=Resolution(width=16, height=16), color_mode="gray",
            layers=[LayerConfig(id="p", type=type_id, params={})],
        )
        image = render_project(config).image
        log(f"{type_id} grey mode: ndim={image.ndim} sample={int(image[0, 0])}")

    log("DONE")
except Exception:
    log("EXCEPTION:\n" + traceback.format_exc())
