"""Export pipeline (FR-5).

Writers are deliberately hand-rolled where Pillow cannot meet the
requirement — 16-bit RGB PNG is unsupported by Pillow, and Pillow's PNG
encoder always emits an ancillary chunk we want to control.  Everything here
is deterministic: same input array + same parameters → identical bytes.
"""

from .filename import build_filename, parse_template
from .writer import ExportJob, ExportResult, export, plan_downgrades

__all__ = [
    "ExportJob",
    "ExportResult",
    "build_filename",
    "export",
    "parse_template",
    "plan_downgrades",
]
