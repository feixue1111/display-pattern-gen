"""Gray step wedge (FR-4.2).

Supports linear / logarithmic / gamma distributions and three layouts:
horizontal bands, vertical bands and a checkerboard arrangement.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from app.core.patterns.base import (
    ParamSpec,
    ParamType,
    PatternBase,
    PatternContext,
    register_pattern,
)
from app.core.patterns.colour_params import (
    as_grey,
    colour_param_specs,
    triple_from_params,
)
from app.core.patterns.masks import step_index, step_values


@register_pattern
class GrayStepsPattern(PatternBase):
    type_id = "gray_steps"
    display_name = "pattern.gray_steps"
    custom_form = "steps_form"
    param_specs = (
        ParamSpec(
            "start", "param.start_value", ParamType.INT, 0, 0, max_is_bitdepth=True
        ),
        ParamSpec(
            "stop", "param.stop_value", ParamType.INT, 255, 0, max_is_bitdepth=True
        ),
        ParamSpec(
            "steps", "param.step_count", ParamType.INT, 8, 1, 256,
            tooltip="param.step_count.tooltip",
        ),
        ParamSpec(
            "distribution",
            "param.distribution",
            ParamType.CHOICE,
            "linear",
            choices=(
                ("linear", "dist.linear"),
                ("log", "dist.log"),
                ("gamma", "dist.gamma"),
            ),
        ),
        ParamSpec(
            "gamma",
            "param.gamma",
            ParamType.FLOAT,
            2.2,
            0.01,
            10.0,
            tooltip="param.gamma.steps.tooltip",
        ),
        ParamSpec(
            "layout",
            "param.layout",
            ParamType.CHOICE,
            "horizontal",
            choices=(
                ("horizontal", "layout.horizontal"),
                ("vertical", "layout.vertical"),
                ("checker", "layout.checker"),
            ),
        ),
        *colour_param_specs(
            "start", "start", "start_value", default=0, grey_default=0
        ),
        *colour_param_specs(
            "stop", "stop", "stop_value", default=255, grey_default=255
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        steps = int(self.params["steps"])
        distribution = str(self.params["distribution"])
        gamma = float(self.params["gamma"])
        layout = str(self.params["layout"])

        colour_start = triple_from_params(
            self.params, "start", "start", bit_depth=ctx.bit_depth
        )
        colour_stop = triple_from_params(
            self.params, "stop", "stop", bit_depth=ctx.bit_depth
        )

        if layout == "horizontal":
            idx = step_index(ctx.width, ctx.height, steps, horizontal=True)
        elif layout == "vertical":
            idx = step_index(ctx.width, ctx.height, steps, horizontal=False)
        else:
            idx = self._checker_index(ctx.width, ctx.height, steps)

        # Each channel is ramped independently from its start value to its
        # stop value, so a wedge from (0,0,0) to (255,128,64) sweeps all three.
        planes = []
        for first, last in zip(colour_start, colour_stop, strict=True):
            ramp = step_values(
                float(first), float(last), steps, distribution, gamma
            )
            planes.append(np.clip(np.rint(ramp), 0, top).astype(np.uint16))

        if not ctx.is_rgb:
            grey = np.array(
                [as_grey(tuple(plane[i] for plane in planes)) for i in range(steps)],
                dtype=np.uint16,
            )
            return grey[idx].astype(np.uint16)

        image = np.empty((ctx.height, ctx.width, 3), dtype=np.uint16)
        for channel, plane in enumerate(planes):
            image[:, :, channel] = plane[idx]
        return image

    @staticmethod
    def _checker_index(width: int, height: int, steps: int) -> npt.NDArray[np.int32]:
        """Tile the step sequence as a checkerboard.

        The board uses ``ceil(sqrt(steps))`` columns so the result stays as
        square as possible for any step count.
        """
        cols = max(1, int(math.ceil(math.sqrt(steps))))
        rows = max(1, int(math.ceil(steps / cols)))
        cell_w = max(1, width // (cols * 2))
        cell_h = max(1, height // (rows * 2))

        xs = np.arange(width, dtype=np.int64)[None, :]
        ys = np.arange(height, dtype=np.int64)[:, None]
        cx = np.broadcast_to(xs // cell_w, (height, width))
        cy = np.broadcast_to(ys // cell_h, (height, width))
        col = cx // 2
        row = cy // 2
        index = row * cols + col
        return np.clip(index, 0, steps - 1).astype(np.int32)
