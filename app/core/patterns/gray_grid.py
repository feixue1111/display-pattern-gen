"""Zone grid grey levels (FR-2 b).

Divides the canvas into an M×N grid where every cell carries its own grey
value, with optional row/column increments so that a whole dimension can be
ramped without typing M·N numbers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from app.core.patterns.base import (
    ParamSpec,
    ParamType,
    PatternBase,
    PatternContext,
    register_pattern,
)

MAX_GRID: int = 64


@register_pattern
class GrayGridPattern(PatternBase):
    type_id = "gray_grid"
    display_name = "pattern.gray_grid"
    custom_form = "grid_form"

    param_specs = (
        ParamSpec("cols", "param.grid_cols", ParamType.INT, 4, 1, MAX_GRID),
        ParamSpec("rows", "param.grid_rows", ParamType.INT, 3, 1, MAX_GRID),
        ParamSpec(
            "values",
            "param.grid_values",
            ParamType.PIXELS,
            default=(),
            tooltip="param.grid_values.tooltip",
        ),
        ParamSpec(
            "row_increment",
            "param.grid_row_increment",
            ParamType.INT,
            0,
            -32768,
            32768,
            tooltip="param.grid_row_increment.tooltip",
        ),
        ParamSpec(
            "col_increment",
            "param.grid_col_increment",
            ParamType.INT,
            0,
            -32768,
            32768,
            tooltip="param.grid_col_increment.tooltip",
        ),
    )

    # -- helpers -----------------------------------------------------------

    @classmethod
    def make_grid(
        cls, cols: int, rows: int, values: list[int] | None = None, fill: int = 0
    ) -> list[int]:
        """Build a flat ``rows × cols`` value list, padding or trimming."""
        size = max(1, cols) * max(1, rows)
        grid = list(values or [])
        if len(grid) < size:
            grid.extend([fill] * (size - len(grid)))
        return grid[:size]

    def _resolved_grid(self, top: int) -> tuple[int, int, npt.NDArray[np.int32]]:
        cols = max(1, min(MAX_GRID, int(self.params["cols"])))
        rows = max(1, min(MAX_GRID, int(self.params["rows"])))

        raw = self.params.get("values") or ()
        flat: list[int] = []
        if isinstance(raw, list | tuple):
            for item in raw:
                try:
                    flat.append(int(item))
                except (TypeError, ValueError):
                    flat.append(0)

        grid = np.array(
            self.make_grid(cols, rows, flat), dtype=np.int64
        ).reshape(rows, cols)

        row_step = int(self.params["row_increment"])
        col_step = int(self.params["col_increment"])
        if row_step:
            grid += np.arange(rows, dtype=np.int64)[:, None] * row_step
        if col_step:
            grid += np.arange(cols, dtype=np.int64)[None, :] * col_step

        return cols, rows, np.clip(grid, 0, top).astype(np.int32)

    # -- generation --------------------------------------------------------

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        cols, rows, grid = self._resolved_grid(top)

        # Cell edges: distribute W (and H) across the columns (and rows) so
        # that every pixel belongs to exactly one cell, remainder included.
        x_edges = np.linspace(0, ctx.width, cols + 1).astype(np.int64)
        y_edges = np.linspace(0, ctx.height, rows + 1).astype(np.int64)

        xs = np.arange(ctx.width, dtype=np.int64)
        ys = np.arange(ctx.height, dtype=np.int64)

        col_index = np.clip(np.searchsorted(x_edges, xs, side="right") - 1, 0, cols - 1)
        row_index = np.clip(np.searchsorted(y_edges, ys, side="right") - 1, 0, rows - 1)

        image = grid[row_index][:, col_index].astype(np.uint16)

        if ctx.is_rgb:
            return np.repeat(image[:, :, None], 3, axis=2)
        return image


def parse_grid_values(value: Any) -> list[int]:
    """Coerce a stored grid payload into a flat integer list."""
    if not isinstance(value, list | tuple):
        return []
    out: list[int] = []
    for item in value:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            out.append(0)
    return out
