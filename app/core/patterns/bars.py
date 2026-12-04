"""Stripes / bars (FR-4.4).

Supports horizontal, vertical and 45°/135° orientations with a freely
adjustable period, duty cycle and phase.
"""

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
from app.core.patterns.masks import bar_values, coordinate_grids


@register_pattern
class BarsPattern(PatternBase):
    type_id = "bars"
    display_name = "pattern.bars"
    custom_form = "bars_form"
    param_specs = (
        ParamSpec(
            "orientation",
            "param.orientation",
            ParamType.CHOICE,
            "vertical",
            choices=(
                ("horizontal", "orientation.horizontal"),
                ("vertical", "orientation.vertical"),
                ("diag45", "orientation.diag45"),
                ("diag135", "orientation.diag135"),
            ),
        ),
        ParamSpec("period", "param.period", ParamType.INT, 16, 1, 8192),
        ParamSpec(
            "duty", "param.duty", ParamType.FLOAT, 0.5, 0.0, 1.0,
            tooltip="param.duty.tooltip",
        ),
        ParamSpec("phase", "param.phase", ParamType.INT, 0, 0, 8191),
        ParamSpec("value_a", "param.value_a", ParamType.INT, 0, 0, max_is_bitdepth=True),
        ParamSpec(
            "value_b", "param.value_b", ParamType.INT, 255, 0, max_is_bitdepth=True
        ),
        *colour_param_specs("a", "value_a", "value_a", default=0, grey_default=0),
        *colour_param_specs(
            "b", "value_b", "value_b", default=255, grey_default=255
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        orientation = str(self.params["orientation"])
        period = int(self.params["period"])
        duty = float(self.params["duty"])
        phase = int(self.params["phase"])

        if orientation == "vertical":
            mask = bar_values(ctx.width, ctx.height, period, duty, phase, vertical=True)
        elif orientation == "horizontal":
            mask = bar_values(
                ctx.width, ctx.height, period, duty, phase, vertical=False
            )
        else:
            mask = self._diagonal_mask(
                ctx.width, ctx.height, period, duty, phase, orientation
            )

        colour_a = triple_from_params(
            self.params, "a", "value_a", bit_depth=ctx.bit_depth
        )
        colour_b = triple_from_params(
            self.params, "b", "value_b", bit_depth=ctx.bit_depth
        )

        image = ctx.empty()
        apply_colour(image, mask, colour_a, bit_depth=ctx.bit_depth)
        apply_colour(image, ~mask, colour_b, bit_depth=ctx.bit_depth)
        return clamp_array(image, ctx.bit_depth)

    @staticmethod
    def _diagonal_mask(
        width: int, height: int, period: int, duty: float, phase: int, orientation: str
    ) -> npt.NDArray[np.bool_]:
        x, y = coordinate_grids(width, height)
        on_length = max(1, int(round(period * duty)))
        axis = x + y if orientation == "diag45" else x - y
        return ((axis + phase) % period) < on_length
