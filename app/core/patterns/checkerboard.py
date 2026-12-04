"""Checkerboard (FR-4.3)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from app.core.bitmath import clamp_array
from app.core.patterns.base import (
    ParamSpec,
    ParamType,
    PatternBase,
    PatternContext,
    register_pattern,
)
from app.core.patterns.colour_params import (
    apply_colour,
    colour_param_specs,
    triple_from_params,
)
from app.core.patterns.masks import checker_mask


@register_pattern
class CheckerboardPattern(PatternBase):
    type_id = "checkerboard"
    display_name = "pattern.checkerboard"
    custom_form = "checker_form"
    param_specs = (
        ParamSpec("cell_w", "param.cell_width", ParamType.INT, 8, 1, 4096),
        ParamSpec("cell_h", "param.cell_height", ParamType.INT, 8, 1, 4096),
        ParamSpec("value_a", "param.value_a", ParamType.INT, 0, 0, max_is_bitdepth=True),
        ParamSpec(
            "value_b", "param.value_b", ParamType.INT, 255, 0, max_is_bitdepth=True
        ),
        ParamSpec(
            "phase", "param.phase", ParamType.INT, 0, 0, 1,
            tooltip="param.phase.checker.tooltip",
        ),
        *colour_param_specs(
            "a", "value_a", "value_a", default=0, grey_default=0
        ),
        *colour_param_specs(
            "b", "value_b", "value_b", default=255, grey_default=255
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        cell_w = int(self.params["cell_w"])
        cell_h = int(self.params["cell_h"])
        phase = int(self.params["phase"])

        colour_a = triple_from_params(
            self.params, "a", "value_a", bit_depth=ctx.bit_depth
        )
        colour_b = triple_from_params(
            self.params, "b", "value_b", bit_depth=ctx.bit_depth
        )

        mask = checker_mask(ctx.width, ctx.height, cell_w, cell_h, phase)
        # The mask is True on odd-parity cells, so value_a belongs on the
        # False branch: the top-left cell of the canvas is always value_a
        # when phase is 0.
        image = ctx.empty()
        apply_colour(image, ~mask, colour_a, bit_depth=ctx.bit_depth)
        apply_colour(image, mask, colour_b, bit_depth=ctx.bit_depth)
        return clamp_array(image, ctx.bit_depth)
