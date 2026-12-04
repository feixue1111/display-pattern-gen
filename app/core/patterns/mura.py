"""Mura / low-frequency non-uniformity simulation (FR-4.11).

Synthesises smooth blotches by summing a few random sinusoids and normalising
the result.  Built for detection-algorithm testing: the spatial frequency and
the amplitude are both directly controllable.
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


@register_pattern
class MuraPattern(PatternBase):
    type_id = "mura"
    display_name = "pattern.mura"
    param_specs = (
        ParamSpec(
            "base", "param.mura_base", ParamType.INT, 128, 0, max_is_bitdepth=True,
            tooltip="param.mura_base.tooltip",
        ),
        ParamSpec(
            "amplitude", "param.mura_amplitude", ParamType.INT, 24, 0, 32768,
            tooltip="param.mura_amplitude.tooltip",
        ),
        ParamSpec(
            "spatial_frequency", "param.mura_frequency", ParamType.FLOAT, 3.0,
            0.05, 200.0, tooltip="param.mura_frequency.tooltip",
        ),
        ParamSpec(
            "components", "param.mura_components", ParamType.INT, 4, 1, 32,
            tooltip="param.mura_components.tooltip",
        ),
        ParamSpec("seed_salt", "param.seed_salt", ParamType.INT, 0, 0, 1 << 20),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        base = min(int(self.params["base"]), top)
        amplitude = max(0, int(self.params["amplitude"]))
        frequency = max(0.05, float(self.params["spatial_frequency"]))
        components = max(1, int(self.params["components"]))
        salt = int(self.params["seed_salt"])

        rng = ctx.derive_rng(salt)

        xs = np.arange(ctx.width, dtype=np.float32)[None, :] / max(1, ctx.width)
        ys = np.arange(ctx.height, dtype=np.float32)[:, None] / max(1, ctx.height)

        field = np.zeros((ctx.height, ctx.width), dtype=np.float64)
        max_abs = 0.0
        for _ in range(components):
            angle = float(rng.uniform(0.0, 2.0 * math.pi))
            cycles = frequency * float(rng.uniform(0.5, 1.5))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            wave = np.sin(
                cycles * (cos_a * xs + sin_a * ys) * 2.0 * math.pi + phase
            )
            field += wave
            max_abs += 1.0

        if max_abs > 0.0:
            field /= max_abs  # now within [-1, 1]

        values = np.rint(base + field * amplitude)
        values = np.clip(values, 0, top).astype(np.uint16)

        if ctx.is_rgb:
            return np.repeat(values[:, :, None], 3, axis=2)
        return values
