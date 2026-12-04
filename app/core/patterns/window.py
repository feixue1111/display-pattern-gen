"""Rectangular window / block pattern (FR-4.6, extended in V1.6).

A window now carries *content* (a constant colour or a per-pixel RGB block)
and can optionally **tile that content** using exactly the same engine the
Patch rule layer uses (:func:`app.core.patterns.rule_tile.tile_patch`).  That
shared call is what makes the two agree pixel for pixel (AC-X3).

``tile_enabled=False`` keeps the pre-V1.6 behaviour byte for byte: the block
is drawn at ``(x, y)`` and everything else is background — which is also what
old projects migrate to (AC-X12 / AC-X13).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from app.core.patterns.base import (
    ParamSpec,
    ParamType,
    PatternBase,
    PatternContext,
    register_pattern,
)
from app.core.patterns.window_content import WindowContent, content_from_params

# Imported lazily: ``rule_tile`` pulls in the whole pattern package, and this
# module is itself imported from that package's bootstrap, so a top-level
# import here would be circular.  The name is needed at call time only.
if TYPE_CHECKING:  # pragma: no cover
    from app.core.patterns.rule_tile import TileRule

TILE_TARGETS: tuple[str, ...] = ("canvas", "window_only")
TILE_ORIGINS: tuple[str, ...] = ("window", "canvas")


@register_pattern
class WindowPattern(PatternBase):
    type_id = "window"
    display_name = "pattern.window"
    custom_form = "window_form"

    param_specs = (
        # -- geometry -----------------------------------------------------
        ParamSpec("x", "param.x", ParamType.INT, 0, 0, 8191),
        ParamSpec("y", "param.y", ParamType.INT, 0, 0, 8191),
        ParamSpec("w", "param.width", ParamType.INT, 1, 1, 8192),
        ParamSpec("h", "param.height", ParamType.INT, 1, 1, 8192),
        # -- content ------------------------------------------------------
        ParamSpec(
            "content_mode",
            "param.window_content_mode",
            ParamType.CHOICE,
            "const",
            choices=(("const", "window_content.const"),
                     ("pixel_edit", "window_content.pixel_edit")),
        ),
        ParamSpec(
            "value",
            "param.value",
            ParamType.INT,
            255,
            0,
            max_is_bitdepth=True,
            tooltip="param.window_value.tooltip",
        ),
        ParamSpec(
            "solid_link",
            "param.window_solid_link",
            ParamType.BOOL,
            True,
            tooltip="param.window_solid_link.tooltip",
        ),
        ParamSpec("solid_r", "param.window_solid_r", ParamType.INT, 255, 0,
                  max_is_bitdepth=True),
        ParamSpec("solid_g", "param.window_solid_g", ParamType.INT, 255, 0,
                  max_is_bitdepth=True),
        ParamSpec("solid_b", "param.window_solid_b", ParamType.INT, 255, 0,
                  max_is_bitdepth=True),
        ParamSpec(
            "pixel_overrides",
            "param.window_pixel_overrides",
            ParamType.OVERRIDES,
            default={},
            tooltip="param.window_pixel_overrides.tooltip",
        ),
        ParamSpec(
            "edit_w", "param.window_edit_w", ParamType.INT, 0, 0, 256,
            tooltip="param.window_edit_size.tooltip",
        ),
        ParamSpec(
            "edit_h", "param.window_edit_h", ParamType.INT, 0, 0, 256,
            tooltip="param.window_edit_size.tooltip",
        ),
        ParamSpec("brush_r", "param.brush_r", ParamType.INT, 255, 0,
                  max_is_bitdepth=True),
        ParamSpec("brush_g", "param.brush_g", ParamType.INT, 255, 0,
                  max_is_bitdepth=True),
        ParamSpec("brush_b", "param.brush_b", ParamType.INT, 255, 0,
                  max_is_bitdepth=True),
        # -- tiling (V1.6) ------------------------------------------------
        ParamSpec("tile_enabled", "param.window_tile_enabled", ParamType.BOOL, False),
        ParamSpec(
            "tile_target",
            "param.window_tile_target",
            ParamType.CHOICE,
            "window_only",
            choices=(("canvas", "scope.canvas"),
                     ("window_only", "window_target.window_only")),
            tooltip="param.window_tile_target.tooltip",
        ),
        ParamSpec(
            "tile_origin",
            "param.tile_origin",
            ParamType.CHOICE,
            "window",
            choices=(("window", "origin.window"), ("canvas", "origin.canvas")),
            tooltip="param.tile_origin.tooltip",
        ),
        ParamSpec(
            "tile_mode",
            "param.tile_mode",
            ParamType.CHOICE,
            "repeat",
            choices=(
                ("repeat", "tile_mode.repeat"),
                ("mirror_x", "tile_mode.mirror_x"),
                ("mirror_y", "tile_mode.mirror_y"),
                ("mirror_xy", "tile_mode.mirror_xy"),
                ("clamp_edge", "tile_mode.clamp_edge"),
            ),
        ),
        ParamSpec(
            "offset_pattern",
            "param.offset_pattern",
            ParamType.CHOICE,
            "none",
            choices=(
                ("none", "offset.none"),
                ("row_parity", "offset.row_parity"),
                ("col_parity", "offset.col_parity"),
                ("hex", "offset.hex"),
                ("custom", "offset.custom"),
            ),
        ),
        ParamSpec("offset_x", "param.offset_x", ParamType.INT, 0, -256, 256),
        ParamSpec("offset_y", "param.offset_y", ParamType.INT, 0, -256, 256),
        ParamSpec("scale", "param.scale", ParamType.INT, 1, 1, 8),
        ParamSpec(
            "rotation",
            "param.rotation",
            ParamType.CHOICE,
            0,
            choices=(("0", "rotation.0"), ("90", "rotation.90"),
                     ("180", "rotation.180"), ("270", "rotation.270")),
        ),
        ParamSpec("background_r", "param.background_r", ParamType.INT, 0, 0,
                  max_is_bitdepth=True),
        ParamSpec("background_g", "param.background_g", ParamType.INT, 0, 0,
                  max_is_bitdepth=True),
        ParamSpec("background_b", "param.background_b", ParamType.INT, 0, 0,
                  max_is_bitdepth=True),
        # -- legacy extra rectangles --------------------------------------
        ParamSpec(
            "windows",
            "param.window_list",
            ParamType.RECTS,
            default=(),
            tooltip="param.window_list.tooltip",
        ),
    )

    # -- helpers -----------------------------------------------------------

    def content(self, ctx: PatternContext) -> WindowContent:
        """Materialise the window's content block for this render."""
        return content_from_params(
            self.params, bit_depth=ctx.bit_depth, color_mode=ctx.color_mode
        )

    def tile_rule(self) -> TileRule:
        """Translate the window's tiling parameters into the shared rule."""
        from app.core.patterns.rule_tile import TileRule

        rotation_raw = self.params.get("rotation", 0)
        try:
            rotation = int(rotation_raw)
        except (TypeError, ValueError):
            rotation = 0
        return TileRule(
            tile_mode=str(self.params.get("tile_mode", "repeat")),
            offset_pattern=str(self.params.get("offset_pattern", "none")),
            offset_x=int(self.params.get("offset_x", 0)),
            offset_y=int(self.params.get("offset_y", 0)),
            scale=int(self.params.get("scale", 1)),
            rotation=rotation,
        )

    def tile_target(self) -> str:
        target = str(self.params.get("tile_target", "window_only"))
        return target if target in TILE_TARGETS else "window_only"

    def tile_origin(self) -> str:
        origin = str(self.params.get("tile_origin", "window"))
        return origin if origin in TILE_ORIGINS else "window"

    def window_rect(self, ctx: PatternContext) -> tuple[int, int, int, int]:
        """The primary window rectangle, clipped to the canvas."""
        width = max(1, int(self.params.get("w", 1)))
        height = max(1, int(self.params.get("h", 1)))
        x = int(self.params.get("x", 0))
        y = int(self.params.get("y", 0))

        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(ctx.width, x + width)
        y1 = min(ctx.height, y + height)
        return x0, y0, max(0, x1 - x0), max(0, y1 - y0)

    # -- rendering ---------------------------------------------------------

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        content = self.content(ctx)

        if not bool(self.params.get("tile_enabled", False)):
            return self._draw_blocks(ctx, content.pixels)

        from app.core.patterns.rule_tile import tile_patch

        rule = self.tile_rule()
        canvas_origin = self.tile_origin() == "canvas"
        origin_x = int(self.params.get("x", 0)) if canvas_origin else 0
        origin_y = int(self.params.get("y", 0)) if canvas_origin else 0

        if self.tile_target() == "canvas":
            return tile_patch(
                content.pixels,
                rule,
                width=ctx.width,
                height=ctx.height,
                bit_depth=ctx.bit_depth,
                color_mode=ctx.color_mode,
                origin_x=origin_x,
                origin_y=origin_y,
            )

        # window_only: tile across the window rectangle.  Outside it the layer
        # contributes nothing (Q2: transparent, so the layers below show).
        wx, wy, ww, wh = self.window_rect(ctx)
        image = self._blank(ctx)
        if ww <= 0 or wh <= 0:
            return image

        tiled = tile_patch(
            content.pixels,
            rule,
            width=ww,
            height=wh,
            bit_depth=ctx.bit_depth,
            color_mode=ctx.color_mode,
            origin_x=origin_x,
            origin_y=origin_y,
        )
        image[wy : wy + wh, wx : wx + ww] = tiled
        return image

    def coverage_mask(
        self, ctx: PatternContext
    ) -> npt.NDArray[np.bool_] | None:
        """Restrict blending to the window when tiling only inside it."""
        if not bool(self.params.get("tile_enabled", False)):
            return None
        if self.tile_target() != "window_only":
            return None

        mask = np.zeros((ctx.height, ctx.width), dtype=bool)
        wx, wy, ww, wh = self.window_rect(ctx)
        if ww > 0 and wh > 0:
            mask[wy : wy + wh, wx : wx + ww] = True
        return mask

    # -- internals ---------------------------------------------------------

    def _blank(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        if ctx.is_rgb:
            return np.zeros((ctx.height, ctx.width, 3), dtype=np.uint16)
        return np.zeros((ctx.height, ctx.width), dtype=np.uint16)

    def _draw_blocks(
        self, ctx: PatternContext, content: npt.NDArray[np.uint16]
    ) -> npt.NDArray[np.uint16]:
        """Pre-V1.6 behaviour: paint the block(s) at their coordinates."""
        image = self._blank(ctx)

        # A zero-sized window painted nothing before V1.6.  The parameter
        # minimum is now 1 so that content blocks can exist, so the guard has
        # to live here to keep the old result byte-identical (AC-X13).
        if int(self.params.get("w", 0)) <= 0 or int(self.params.get("h", 0)) <= 0:
            return image

        block = _fit_mode(content, ctx.is_rgb)

        self._paste(ctx, image, block, int(self.params.get("x", 0)),
                    int(self.params.get("y", 0)))

        # Extra rectangles from the legacy ``windows`` list keep the old
        # behaviour: same content, painted at each listed position.
        for extra in self.params.get("windows") or ():
            if not isinstance(extra, list | tuple) or len(extra) < 4:
                continue
            try:
                ex, ey, ew, eh = (int(v) for v in extra[:4])
            except (TypeError, ValueError):
                continue
            cropped = block[: max(0, eh), : max(0, ew)]
            if cropped.size == 0:
                continue
            self._paste(ctx, image, cropped, ex, ey)

        return image.astype(np.uint16)

    @staticmethod
    def _paste(
        ctx: PatternContext,
        image: npt.NDArray[np.uint16],
        block: npt.NDArray[np.uint16],
        x: int,
        y: int,
    ) -> None:
        bh, bw = block.shape[:2]
        x0, y0 = max(0, x), max(0, y)
        x1 = min(ctx.width, x + bw)
        y1 = min(ctx.height, y + bh)
        if x1 <= x0 or y1 <= y0:
            return
        sx = slice(x0 - x, x1 - x)
        sy = slice(y0 - y, y1 - y)
        image[y0:y1, x0:x1] = block[sy, sx]


def _fit_mode(
    content: npt.NDArray[np.uint16], is_rgb: bool
) -> npt.NDArray[np.uint16]:
    """Promote grey content to RGB or collapse RGB to grey as needed."""
    if content.ndim == 2 and is_rgb:
        return np.repeat(content[:, :, None], 3, axis=2)
    if content.ndim == 3 and not is_rgb:
        weights = np.array([77, 150, 29], dtype=np.uint32)
        grey = (content.astype(np.uint32) * weights).sum(axis=2) // 256
        return grey.astype(np.uint16)
    return content


def parse_window_file(path: Any) -> list[tuple[int, int, int, int]]:
    """Read ``x,y,w,h`` windows from a text file (same format as coordinates)."""
    import csv
    import io
    from pathlib import Path

    text = Path(path).read_text(encoding="utf-8-sig")
    out: list[tuple[int, int, int, int]] = []
    for lineno, raw in enumerate(io.StringIO(text), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        delimiter = "," if "," in line else (";" if ";" in line else None)
        fields = (
            [f.strip() for f in next(csv.reader([line], delimiter=delimiter))]
            if delimiter
            else line.split()
        )
        if len(fields) < 4:
            raise ValueError(f"第 {lineno} 行：需要四列 (x, y, w, h)，实际为 {line!r}")
        if fields[0].lower() in ("x", "col"):
            continue
        try:
            out.append(tuple(int(float(f)) for f in fields[:4]))  # type: ignore[arg-type]
        except ValueError as exc:
            raise ValueError(f"第 {lineno} 行：数值非法，{line!r}") from exc
    return out
