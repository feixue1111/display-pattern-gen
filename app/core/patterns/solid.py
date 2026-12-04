"""Solid colour fill (FR-4.1)."""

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


@register_pattern
class SolidPattern(PatternBase):
    type_id = "solid"
    display_name = "pattern.solid"
    custom_form = "solid_rgb_form"
    param_specs = (
        ParamSpec(
            "value",
            "param.value",
            ParamType.INT,
            default=128,
            minimum=0,
            max_is_bitdepth=True,
            tooltip="param.value.tooltip",
        ),
        ParamSpec(
            "r",
            "param.red",
            ParamType.INT,
            default=255,
            minimum=0,
            max_is_bitdepth=True,
        ),
        ParamSpec(
            "g",
            "param.green",
            ParamType.INT,
            default=255,
            minimum=0,
            max_is_bitdepth=True,
        ),
        ParamSpec(
            "b",
            "param.blue",
            ParamType.INT,
            default=255,
            minimum=0,
            max_is_bitdepth=True,
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        if ctx.is_rgb:
            # In RGB mode r/g/b take precedence.  A value that differs from
            # the default is treated as an explicit neutral-grey request so
            # that switching a project from grey to RGB does not silently
            # turn a mid-grey fill into white.
            r = min(int(self.params["r"]), top)
            g = min(int(self.params["g"]), top)
            b = min(int(self.params["b"]), top)
            value = min(int(self.params["value"]), top)
            if (r, g, b) == (255, 255, 255) and value != 128:
                r = g = b = value
            image = ctx.empty()
            image[:, :, 0] = r
            image[:, :, 1] = g
            image[:, :, 2] = b
            return image
        image = ctx.empty()
        image[:, :] = min(int(self.params["value"]), top)
        return clamp_array(image, ctx.bit_depth)
