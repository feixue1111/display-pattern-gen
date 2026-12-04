"""Gradient (FR-4.8): horizontal, vertical or radial, with optional gamma."""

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
from app.core.patterns.colour_params import colour_param_specs, triple_from_params
from app.core.patterns.masks import radial_ramp, ramp_axis


@register_pattern
class GradientPattern(PatternBase):
    type_id = "gradient"
    display_name = "pattern.gradient"
    custom_form = "gradient_form"
    param_specs = (
        ParamSpec(
            "direction",
            "param.direction",
            ParamType.CHOICE,
            "horizontal",
            choices=(
                ("horizontal", "orientation.horizontal"),
                ("vertical", "orientation.vertical"),
                ("radial", "orientation.radial"),
            ),
        ),
        ParamSpec("start", "param.start_value", ParamType.INT, 0, 0, max_is_bitdepth=True),
        ParamSpec("stop", "param.stop_value", ParamType.INT, 255, 0, max_is_bitdepth=True),
        ParamSpec(
            "gamma",
            "param.gamma",
            ParamType.FLOAT,
            1.0,
            0.01,
            10.0,
            tooltip="param.gamma.tooltip",
        ),
        *colour_param_specs(
            "start", "start", "start_value", default=0, grey_default=0
        ),
        *colour_param_specs(
            "stop", "stop", "stop_value", default=255, grey_default=255
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        direction = str(self.params["direction"])
        gamma = float(self.params["gamma"])

        colour_start = triple_from_params(
            self.params, "start", "start", bit_depth=ctx.bit_depth
        )
        colour_stop = triple_from_params(
            self.params, "stop", "stop", bit_depth=ctx.bit_depth
        )

        top = float(ctx.top_value)
        planes: list[npt.NDArray[np.uint16]] = []
        for first, last in zip(colour_start, colour_stop, strict=True):
            lo = max(0.0, min(1.0, first / max(1.0, top)))
            hi = max(0.0, min(1.0, last / max(1.0, top)))
            ramp = self._ramp(ctx, direction, lo, hi)
            if gamma != 1.0:
                ramp = np.power(np.clip(ramp, 0.0, 1.0), gamma).astype(np.float32)
                # Re-anchor the endpoints so start/stop remain exact.
                span = hi - lo
                ramp = (lo + span * ramp).astype(np.float32)
            planes.append(
                np.clip(np.rint(ramp * top), 0.0, top).astype(np.uint16)
            )

        if not ctx.is_rgb:
            # Grey canvas: collapse with the pipeline's own BT.601 weights.
            stacked = np.stack(planes, axis=0).astype(np.uint32)
            grey = (stacked[0] * 77 + stacked[1] * 150 + stacked[2] * 29) // 256
            return grey.astype(np.uint16)

        image = np.empty((ctx.height, ctx.width, 3), dtype=np.uint16)
        for channel, plane in enumerate(planes):
            image[:, :, channel] = plane
        return image

    @staticmethod
    def _ramp(
        ctx: PatternContext, direction: str, lo: float, hi: float
    ) -> npt.NDArray[np.float32]:
        if direction == "radial":
            cx = (ctx.width - 1) / 2.0
            cy = (ctx.height - 1) / 2.0
            return radial_ramp(ctx.width, ctx.height, cx=cx, cy=cy, lo=lo, hi=hi)
        return ramp_axis(
            ctx.width,
            ctx.height,
            horizontal=(direction == "horizontal"),
            lo=lo,
            hi=hi,
        )
