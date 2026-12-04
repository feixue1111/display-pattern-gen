"""Single-pixel / single-dot marker (FR-4.5).

The coordinate list may be edited directly or imported from a text or CSV
file; see :meth:`parse_coordinate_file`.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path

import numpy as np
import numpy.typing as npt

from app.core.patterns.base import (
    ParamSpec,
    ParamType,
    PatternBase,
    PatternContext,
    register_pattern,
)
from app.core.patterns.masks import coordinate_mask


@register_pattern
class DotPattern(PatternBase):
    type_id = "dot"
    display_name = "pattern.dot"
    param_specs = (
        ParamSpec("x", "param.x", ParamType.INT, 0, 0, 8191),
        ParamSpec("y", "param.y", ParamType.INT, 0, 0, 8191),
        ParamSpec(
            "size", "param.size", ParamType.INT, 1, 1, 1024,
            tooltip="param.size.tooltip",
        ),
        ParamSpec("value", "param.value", ParamType.INT, 255, 0, max_is_bitdepth=True),
        ParamSpec(
            "coords",
            "param.coord_list",
            ParamType.COORDS,
            default=(),
            tooltip="param.coord_list.tooltip",
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        size = max(1, int(self.params["size"]))
        value = min(int(self.params["value"]), top)

        # A size of 1 means the exact pixel; larger sizes centre the block.
        offset = size // 2
        single_x = int(self.params["x"]) - offset
        single_y = int(self.params["y"]) - offset

        coords = list(self.params["coords"])
        xs = [single_x] + [c[0] for c in coords]
        ys = [single_y] + [c[1] for c in coords]

        mask = np.zeros((ctx.height, ctx.width), dtype=np.bool_)
        for dx in range(size):
            for dy in range(size):
                xa = np.asarray(xs, dtype=np.int64) + dx
                ya = np.asarray(ys, dtype=np.int64) + dy
                mask |= coordinate_mask(ctx.width, ctx.height, xa, ya)

        image = np.where(mask, value, 0).astype(np.uint16)
        if ctx.is_rgb:
            return np.repeat(image[:, :, None], 3, axis=2)
        return image


COORD_HEADER_TOKENS = ("x", "y", "col", "row")


def parse_coordinate_file(path: Path) -> list[tuple[int, int]]:
    """Read a coordinate list from a ``.txt`` or ``.csv`` file.

    Accepted layouts (one point per line):

    * ``x,y``
    * ``x y``
    * ``x<TAB>y``
    * comma/semicolon delimited with a header row containing ``x``/``y``
    * CSV rows with extra columns (only the first two are used)

    Blank lines and ``#`` comments are ignored.  Raises :class:`ValueError`
    with a line number when a row cannot be parsed.
    """
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError:
        text = path.read_text(encoding="latin-1")

    points: list[tuple[int, int]] = []
    for lineno, raw in enumerate(io.StringIO(text), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        fields: list[str] = []
        if "," in line or ";" in line or "\t" in line:
            delimiter = "," if "," in line else (";" if ";" in line else "\t")
            fields = [f.strip() for f in next(csv.reader([line], delimiter=delimiter))]
        else:
            fields = line.split()

        if len(fields) < 2:
            raise ValueError(f"第 {lineno} 行：需要至少两列 (x, y)，实际为 {line!r}")

        first, second = fields[0].lower(), fields[1].lower()
        if first in COORD_HEADER_TOKENS and second in COORD_HEADER_TOKENS:
            continue  # header row

        try:
            x = int(float(fields[0]))
            y = int(float(fields[1]))
        except ValueError as exc:
            raise ValueError(f"第 {lineno} 行：坐标不是数字，{line!r}") from exc
        points.append((x, y))

    return points
