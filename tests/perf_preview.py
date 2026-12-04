"""Preview latency measurement (FR-6: <= 200 ms refresh).

The packaged/GUI Python on Windows writes stdout to a non-console handle, so
results are appended to ``_smoke/perf_preview.txt`` instead of printed.
"""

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

from app.ui.main_window import MainWindow

OUT = Path(__file__).resolve().parent.parent / "_smoke" / "perf_preview.txt"
OUT.parent.mkdir(exist_ok=True)
_lines: list[str] = []


def _log(message: str) -> None:
    _lines.append(message)
    OUT.write_text("\n".join(_lines) + "\n", encoding="utf-8")


window = MainWindow()
window.resize(1400, 900)
window.show()
app.processEvents()

view = window.preview_pane.view
for (width, height), label in [((1920, 1080), "1080p"), ((3840, 2160), "4K")]:
    image = np.random.default_rng(0).integers(
        0, 256, size=(height, width), dtype=np.uint16
    )
    started = time.perf_counter()
    view._to_qimage(image, 8)
    elapsed = time.perf_counter() - started
    status = "OK" if elapsed <= 0.200 else "SLOW"
    _log(f"{label} QImage conversion: {elapsed * 1000:.1f} ms ({status})")

config = window._config.clone()
config.resolution.width, config.resolution.height = 1920, 1080
window._config = config
window._start_preview_render()

started = time.perf_counter()
while window._last_image is None and time.perf_counter() - started < 10:
    app.processEvents()
    time.sleep(0.005)
total = (time.perf_counter() - started) * 1000
_log(f"full preview cycle (render + display): {total:.1f} ms")
