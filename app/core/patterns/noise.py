"""Noise (FR-4.9).

Both models are driveable by the project seed, so the same project always
produces the same bytes.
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


@register_pattern
class NoisePattern(PatternBase):
    type_id = "noise"
    display_name = "pattern.noise"
    param_specs = (
        ParamSpec(
            "model",
            "param.noise_model",
            ParamType.CHOICE,
            "uniform",
            choices=(("uniform", "noise.uniform"), ("gaussian", "noise.gaussian")),
        ),
        ParamSpec(
            "amplitude",
            "param.amplitude",
            ParamType.INT,
            32,
            0,
            32768,
            tooltip="param.amplitude.tooltip",
        ),
        ParamSpec(
            "mean", "param.mean", ParamType.INT, 128, 0, max_is_bitdepth=True
        ),
        ParamSpec(
            "independent_channels",
            "param.independent_channels",
            ParamType.BOOL,
            True,
            tooltip="param.independent_channels.tooltip",
        ),
        ParamSpec(
            "seed_salt",
            "param.seed_salt",
            ParamType.INT,
            0,
            0,
            1 << 20,
            tooltip="param.seed_salt.tooltip",
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        model = str(self.params["model"])
        amplitude = max(0, int(self.params["amplitude"]))
        mean = min(int(self.params["mean"]), top)
        independent = bool(self.params["independent_channels"])
        salt = int(self.params["seed_salt"])

        rng = ctx.derive_rng(salt)
        channels = 3 if (ctx.is_rgb and independent) else 1
        shape: tuple[int, int] = (ctx.height, ctx.width)

        if model == "gaussian":
            # Sigma chosen so that ~99.7% of samples fall inside the requested
            # amplitude, which is what an engineer means by "amplitude".
            sigma = amplitude / 3.0
            noise = np.rint(rng.normal(0.0, sigma, size=(channels, *shape)))
        else:
            noise = rng.integers(
                -amplitude, amplitude + 1, size=(channels, *shape)
            ).astype(np.float64)

        values = np.clip(noise + mean, 0, top).astype(np.uint16)

        if ctx.is_rgb:
            if independent:
                return np.moveaxis(values, 0, -1).astype(np.uint16)
            return np.repeat(values[0][:, :, None], 3, axis=2)
        return values[0]
