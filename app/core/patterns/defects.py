"""Defect injection (FR-4.10).

Marks individual pixels or plus-shaped crosses at a caller-supplied list of
coordinates, for exercising correction and repair algorithms.
"""

from __future__ import annotations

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
class DefectPattern(PatternBase):
    type_id = "defects"
    display_name = "pattern.defects"
    param_specs = (
        ParamSpec(
            "defect_value", "param.defect_value", ParamType.INT, 255, 0,
            max_is_bitdepth=True,
        ),
        ParamSpec(
            "background", "param.background", ParamType.INT, 0, 0, max_is_bitdepth=True
        ),
        ParamSpec(
            "shape",
            "param.defect_shape",
            ParamType.CHOICE,
            "pixel",
            choices=(("pixel", "defect_shape.pixel"), ("cross", "defect_shape.cross")),
        ),
        ParamSpec("count", "param.defect_count", ParamType.INT, 0, 0, 100000,
                  tooltip="param.defect_count.tooltip"),
        ParamSpec(
            "coords",
            "param.coord_list",
            ParamType.COORDS,
            default=(),
            tooltip="param.coord_list.tooltip",
        ),
        ParamSpec(
            "seed_salt", "param.seed_salt", ParamType.INT, 0, 0, 1 << 20
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        defect_value = min(int(self.params["defect_value"]), top)
        background = min(int(self.params["background"]), top)
        shape = str(self.params["shape"])
        count = max(0, int(self.params["count"]))
        salt = int(self.params["seed_salt"])

        coords = list(self.params["coords"] or [])
        xs = [int(c[0]) for c in coords] if coords else []
        ys = [int(c[1]) for c in coords] if coords else []

        if count > 0:
            # Bulk defects drawn from the project seed so the layout is
            # reproducible and independent of layer order.
            rng = ctx.derive_rng(salt)
            random_x = rng.integers(0, max(1, ctx.width), size=count)
            random_y = rng.integers(0, max(1, ctx.height), size=count)
            xs.extend(int(v) for v in random_x)
            ys.extend(int(v) for v in random_y)

        mask = coordinate_mask(
            ctx.width, ctx.height, xs, ys, cross=(shape == "cross")
        )

        image: npt.NDArray[np.uint16]
        if ctx.is_rgb:
            image = np.empty((ctx.height, ctx.width, 3), dtype=np.uint16)
            image[:, :] = background
            image[mask] = defect_value
            return image

        image = np.full((ctx.height, ctx.width), background, dtype=np.uint16)
        image[mask] = defect_value
        return image
