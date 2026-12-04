"""GUI entry point.

Run with ``python -m app.gui`` (or the packaged executable).
"""

from __future__ import annotations

import sys

from app.ui.main_window import run

if __name__ == "__main__":
    sys.exit(run())
