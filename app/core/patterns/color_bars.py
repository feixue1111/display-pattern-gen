"""Colour bars (FR-4.7).

Two modes: the eight standard SMPTE-style bars, or a custom count with a
user-supplied list of hex colours.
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

#: 75% SMPTE colour bars, expressed in 8-bit terms (0-191).
STANDARD_BARS_8BIT: tuple[tuple[int, int, int], ...] = (
    (191, 191, 191),  # white
    (191, 191, 0),  # yellow
    (0, 191, 191),  # cyan
    (0, 191, 0),  # green
    (191, 0, 191),  # magenta
    (191, 0, 0),  # red
    (0, 0, 191),  # blue
    (0, 0, 0),  # black
)


@register_pattern
class ColorBarsPattern(PatternBase):
    type_id = "color_bars"
    display_name = "pattern.color_bars"
    param_specs = (
        ParamSpec(
            "mode",
            "param.bar_mode",
            ParamType.CHOICE,
            "standard",
            choices=(
                ("standard", "bar_mode.standard"),
                ("custom", "bar_mode.custom"),
            ),
        ),
        ParamSpec(
            "count", "param.bar_count", ParamType.INT, 8, 1, 64,
            tooltip="param.bar_count.tooltip",
        ),
        ParamSpec(
            "colors",
            "param.bar_colors",
            ParamType.TEXT,
            "FFFFFF,FFFF00,00FFFF,00FF00,FF00FF,FF0000,0000FF,000000",
            tooltip="param.bar_colors.tooltip",
        ),
        ParamSpec(
            "vertical",
            "param.vertical_bars",
            ParamType.BOOL,
            True,
            tooltip="param.vertical_bars.tooltip",
        ),
    )

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        mode = str(self.params["mode"])
        count = int(self.params["count"])
        vertical = bool(self.params["vertical"])

        palette = self._palette(mode, count, str(self.params["colors"]), top)
        count = palette.shape[0]

        n = ctx.width if vertical else ctx.height
        positions = np.arange(n, dtype=np.int64)
        index = np.clip((positions * count) // max(1, n), 0, count - 1)

        if vertical:
            bars = palette[index][None, :, :]
            image = np.broadcast_to(bars, (ctx.height, ctx.width, 3))
        else:
            bars = palette[index][:, None, :]
            image = np.broadcast_to(bars, (ctx.height, ctx.width, 3))

        return np.ascontiguousarray(image, dtype=np.uint16)

    @staticmethod
    def _palette(mode: str, count: int, colors_text: str, top: int) -> npt.NDArray[np.uint16]:
        if mode == "standard":
            base = np.array(STANDARD_BARS_8BIT, dtype=np.uint32)
            scaled = (base * top + 127) // 255
            return scaled.astype(np.uint16)

        parsed = _parse_hex_colors(colors_text)
        if not parsed:
            parsed = [(255, 255, 255)]
        # Trim or pad to the requested count by cycling the palette.
        wanted = max(1, count)
        chosen = [parsed[i % len(parsed)] for i in range(wanted)]
        base = np.array(chosen, dtype=np.uint32)
        scaled = (base * top + 127) // 255
        return scaled.astype(np.uint16)


def _parse_hex_colors(text: str) -> list[tuple[int, int, int]]:
    """Parse ``RRGGBB`` or ``#RRGGBB`` tokens, comma/space/semicolon separated."""
    import re

    tokens = re.split(r"[,;\s]+", text.strip())
    out: list[tuple[int, int, int]] = []
    for token in tokens:
        raw = token.strip().lstrip("#")
        if len(raw) != 6:
            continue
        try:
            value = int(raw, 16)
        except ValueError:
            continue
        out.append(((value >> 16) & 0xFF, (value >> 8) & 0xFF, value & 0xFF))
    return out
