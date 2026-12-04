"""Sub-pixel arrangement DSL and renderer (FR-3)."""

from .dsl import (
    BUILTIN_PRESETS,
    ArrangementSpec,
    Subpixel,
    all_presets,
    get_preset,
    preset_names,
)
from .renderer import (
    ArrangementRenderer,
    build_weight_table,
    cell_patch,
    describe,
    render_arrangement,
    suggested_supersample,
)

__all__ = [
    "BUILTIN_PRESETS",
    "ArrangementRenderer",
    "ArrangementSpec",
    "Subpixel",
    "all_presets",
    "build_weight_table",
    "cell_patch",
    "describe",
    "get_preset",
    "preset_names",
    "render_arrangement",
    "suggested_supersample",
]
