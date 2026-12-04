"""Window-scoped tiling (V1.5, FR-W1 ~ FR-W6).

Implements **semantic A**: a window is a *scope*, deciding **where** the
tiling paints.  Semantic B — using the window as the tiling unit itself
("what gets painted") — is not implemented; see :class:`WindowSpec` for the
extension point.

The pipeline stays in the logical-pixel domain: this module returns a logical
image plus a coverage mask, which the compositor uses to leave the layers
below untouched outside the windows.  Nothing here knows about sub-pixels.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from app.core.bitmath import max_value
from app.core.patch import Patch
from app.core.patterns.rule_tile import TileRule, tile_patch
from app.utils.errors import PatternError

logger = logging.getLogger(__name__)

MAX_WINDOWS = 256


@dataclass(frozen=True)
class WindowRect:
    """One rectangular scope, already clipped to the canvas."""

    x: int
    y: int
    w: int
    h: int

    @property
    def empty(self) -> bool:
        return self.w <= 0 or self.h <= 0

    def clip(self, canvas_w: int, canvas_h: int) -> WindowRect:
        """Trim to the canvas; a fully-off-canvas rect becomes empty."""
        x0 = max(0, self.x)
        y0 = max(0, self.y)
        x1 = min(canvas_w, self.x + self.w)
        y1 = min(canvas_h, self.y + self.h)
        return WindowRect(x0, y0, max(0, x1 - x0), max(0, y1 - y0))

    def to_list(self) -> list[int]:
        return [self.x, self.y, self.w, self.h]


@dataclass
class WindowSpec:
    """Resolved window scopes for one layer.

    Extension point for semantic B: a future implementation would add a mode
    where the *window content* becomes the tiling unit.  Such a mode would
    produce a :class:`Patch` here and reuse :func:`render_window_scoped`
    unchanged, so the tiling machinery below does not need to change.
    """

    rects: list[WindowRect] = field(default_factory=list)
    #: Entries dropped during resolution (out of canvas, w/h <= 0, bad ref).
    dropped: int = 0

    def __len__(self) -> int:
        return len(self.rects)

    @property
    def empty(self) -> bool:
        return not any(not rect.empty for rect in self.rects)


def resolve_windows(
    raw: Iterable[Any], *, canvas_w: int, canvas_h: int
) -> WindowSpec:
    """Turn loose ``(x, y, w, h)`` values into clipped :class:`WindowRect`s."""
    spec = WindowSpec()
    for index, item in enumerate(raw):
        if index >= MAX_WINDOWS:
            spec.dropped += 1
            continue
        if not isinstance(item, list | tuple) or len(item) < 4:
            spec.dropped += 1
            continue
        try:
            x, y, w, h = (int(v) for v in item[:4])
        except (TypeError, ValueError):
            spec.dropped += 1
            continue
        if w <= 0 or h <= 0:
            logger.warning("window %d has non-positive size %dx%d; dropped", index, w, h)
            spec.dropped += 1
            continue

        clipped = WindowRect(x, y, w, h).clip(canvas_w, canvas_h)
        if clipped.empty:
            logger.warning(
                "window %d at (%d,%d) %dx%d lies outside the canvas; dropped",
                index, x, y, w, h,
            )
            spec.dropped += 1
            continue
        if (clipped.w, clipped.h) != (w, h):
            logger.info(
                "window %d clipped from %dx%d to %dx%d",
                index, w, h, clipped.w, clipped.h,
            )
        spec.rects.append(clipped)

    return spec


def union_mask(
    spec: WindowSpec, *, canvas_w: int, canvas_h: int
) -> npt.NDArray[np.bool_]:
    """Boolean canvas-sized mask that is True inside any window."""
    mask = np.zeros((canvas_h, canvas_w), dtype=bool)
    for rect in spec.rects:
        if rect.empty:
            continue
        mask[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w] = True
    return mask


def render_window_scoped(
    patch: Patch | npt.NDArray[np.uint16],
    rule: TileRule,
    windows: WindowSpec,
    *,
    width: int,
    height: int,
    bit_depth: int,
    color_mode: str,
    background: int | Sequence[int] = 0,
    seed: int = 0,
    salt: int = 0,
) -> tuple[npt.NDArray[np.uint16], npt.NDArray[np.bool_]]:
    """Tile *patch* inside each window and return ``(image, mask)``.

    Every window is tiled independently, which is what makes
    ``tile_origin="window"`` give each window its own phase anchored at that
    window's top-left corner.  With ``tile_origin="canvas"`` the absolute
    canvas position is passed through instead, so the pattern appears fixed to
    the frame and slides as the window moves (FR-W3).

    Pixels outside every window receive *background*; the returned mask tells
    the compositor to leave the layers underneath alone there (FR-W5).
    """
    if width <= 0 or height <= 0:
        raise PatternError(
            f"画布尺寸无效：{width}×{height}", "把分辨率调整为至少 1×1。"
        )

    image = _blank_image(width, height, bit_depth, color_mode, background)
    mask = union_mask(windows, canvas_w=width, canvas_h=height)

    if windows.empty:
        return image, mask

    for rect in windows.rects:
        if rect.empty:
            continue

        # The sub-image is generated in window-local coordinates, so its index
        # 0 is the window's top-left corner.  "window" wants exactly that —
        # the pattern restarts at the corner — which means a zero phase.
        # "canvas" keeps the global grid, so the window's absolute position
        # becomes the phase offset and the pattern appears to slide as the
        # window moves.
        if rule.tile_origin == "window":
            origin_x, origin_y = 0, 0
        else:
            origin_x, origin_y = rect.x, rect.y

        # Tile exactly the window's size: no wasted work, and wrap/clamp at the
        # window edge comes out of the same index folding used on the canvas.
        tile = tile_patch(
            patch,
            rule,
            width=rect.w,
            height=rect.h,
            bit_depth=bit_depth,
            color_mode=color_mode,
            seed=seed,
            salt=salt,
            origin_x=origin_x,
            origin_y=origin_y,
        )
        image[rect.y : rect.y + rect.h, rect.x : rect.x + rect.w] = tile

    return image, mask


def _blank_image(
    width: int,
    height: int,
    bit_depth: int,
    color_mode: str,
    background: int | Sequence[int],
) -> npt.NDArray[np.uint16]:
    """Canvas filled with the layer's background value."""
    top = max_value(bit_depth)
    if color_mode == "rgb":
        if isinstance(background, int):
            triple = (background, background, background)
        else:
            values = [*list(background), 0, 0, 0]
            triple = tuple(int(v) for v in values[:3])  # type: ignore[assignment]
        channels = tuple(min(top, max(0, int(c))) for c in triple)
        image = np.empty((height, width, 3), dtype=np.uint16)
        image[:, :, 0] = channels[0]
        image[:, :, 1] = channels[1]
        image[:, :, 2] = channels[2]
        return image

    value = background if isinstance(background, int) else int(next(iter(background)))
    return np.full((height, width), min(top, max(0, value)), dtype=np.uint16)


def describe_windows(spec: WindowSpec) -> str:
    """Short human-readable summary for logs and tooltips."""
    if spec.empty:
        return "0 个窗口"
    parts = [f"{r.w}×{r.h}@({r.x},{r.y})" for r in spec.rects[:3]]
    suffix = "…" if len(spec.rects) > 3 else ""
    return f"{len(spec.rects)} 个窗口：" + " ".join(parts) + suffix
