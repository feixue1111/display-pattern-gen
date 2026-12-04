"""Sub-pixel arrangement renderer — FR-3 / AC-03.

Geometry rule (user-confirmed, Q3): the supersample factor ``s`` is
authoritative.  The output bitmap is exactly ``logical × s``, and the DSL cell
is scaled uniformly onto that ``s×s`` output cell.  Therefore a declared
``cell_width_px`` of 3 with ``s = 3`` fills the output cell completely, and
the output width is always ``logical_width × s``.

Rendering is a single mask lookup, not a per-pixel loop:

1. Build a ``(s, s, 3)`` *weight table* once per (spec, s) pair.  Each output
   sub-pixel position inside the cell maps to R/G/B weights derived from the
   sub-pixels that cover it.
2. Index that table with ``(y % s, x % s)`` over the whole canvas, giving
   three weight planes of shape ``(H, W)``.
3. Expand the logical image by nearest-neighbour repetition (``s`` times each
   axis) and multiply by the weights.

The result is O(W·H) regardless of cell complexity.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

from app.core.arrangement.dsl import ArrangementSpec, Subpixel, get_preset
from app.utils.errors import ArrangementError

logger = logging.getLogger(__name__)

CHANNEL_INDEX: Final[dict[str, int]] = {"R": 0, "G": 1, "B": 2, "W": -1}


@dataclass(frozen=True)
class ArrangementGeometry:
    """Resolved geometry for one (spec, supersample) pair."""

    spec: ArrangementSpec
    supersample: int

    @property
    def output_cell(self) -> tuple[int, int]:
        """Output sub-pixels per logical pixel, per axis."""
        return self.supersample, self.supersample


def build_weight_table(
    spec: ArrangementSpec, supersample: int
) -> npt.NDArray[np.float32]:
    """Return an ``(s, s, 3)`` table of R/G/B coverage weights.

    Each output sub-pixel inside the cell receives the colour of the declared
    sub-pixels covering it.  Coverage is normalised so a fully covered
    position sums to 1.0 per channel; positions with no declared sub-pixel
    fall back to white (all channels 1.0), which keeps an under-specified cell
    visible rather than producing black holes.
    """
    if supersample <= 0:
        raise ArrangementError(
            f"超采样倍率必须为正，当前 {supersample}",
            "把超采样倍率设为 1、2 或 4。",
        )

    spec.validate()
    size = supersample
    table = np.zeros((size, size, 3), dtype=np.float32)

    cell_w = spec.cell_width_px
    cell_h = spec.cell_height_px

    # Map each output sub-pixel centre back into design-grid coordinates.
    positions_x = np.asarray(
        (np.arange(size, dtype=np.float64) + 0.5) / size * cell_w, dtype=np.float64
    )
    positions_y = np.asarray(
        (np.arange(size, dtype=np.float64) + 0.5) / size * cell_h, dtype=np.float64
    )

    covered = np.zeros((size, size), dtype=bool)

    for subpixel in spec.subpixels:
        mask = _subpixel_mask(subpixel, positions_x, positions_y)
        if not mask.any():
            continue
        covered |= mask

        colour_index = CHANNEL_INDEX.get(subpixel.color, -1)
        if colour_index == -1:
            # White sub-pixel contributes to all three channels.
            for channel in range(3):
                table[:, :, channel] = np.where(mask, 1.0, table[:, :, channel])
        else:
            table[:, :, colour_index] = np.where(
                mask, 1.0, table[:, :, colour_index]
            )

    if not covered.all():
        # Positions not claimed by any declared sub-pixel: show them white so
        # an incomplete declaration is visible rather than silently black.
        for channel in range(3):
            table[:, :, channel] = np.where(
                covered, table[:, :, channel], 1.0
            )

    return table


def _subpixel_mask(
    subpixel: Subpixel,
    positions_x: npt.NDArray[np.float64],
    positions_y: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool_]:
    """Boolean ``(s, s)`` mask of output positions covered by *subpixel*."""
    px = positions_x[None, :]  # (1, s)
    py = positions_y[:, None]  # (s, 1)

    if subpixel.shape == "rect":
        return (
            (px >= subpixel.x)
            & (px < subpixel.x + subpixel.w)
            & (py >= subpixel.y)
            & (py < subpixel.y + subpixel.h)
        )

    if subpixel.shape == "circle":
        centre_x = subpixel.x + subpixel.w / 2.0
        centre_y = subpixel.y + subpixel.h / 2.0
        radius_x = max(subpixel.w / 2.0, 0.5)
        radius_y = max(subpixel.h / 2.0, 0.5)
        normalised = (
            ((px - centre_x) / radius_x) ** 2 + ((py - centre_y) / radius_y) ** 2
        )
        return normalised <= 1.0

    if subpixel.shape == "poly":
        return _polygon_mask(subpixel, positions_x, positions_y)

    return np.zeros((len(positions_y), len(positions_x)), dtype=bool)


def _polygon_mask(
    subpixel: Subpixel,
    positions_x: npt.NDArray[np.float64],
    positions_y: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool_]:
    """Even-odd point-in-polygon test, vectorised over the cell grid."""
    points = subpixel.points
    if len(points) < 3:
        return np.zeros((len(positions_y), len(positions_x)), dtype=bool)

    px = positions_x[None, :]
    py = positions_y[:, None]
    inside = np.zeros((len(positions_y), len(positions_x)), dtype=bool)

    count = len(points)
    for index in range(count):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % count]
        # Shift the polygon into design-grid coordinates.
        x0 += subpixel.x
        x1 += subpixel.x
        y0 += subpixel.y
        y1 += subpixel.y

        crosses = (y0 > py) != (y1 > py)
        if y1 == y0:
            continue
        intersection = (x1 - x0) * (py - y0) / (y1 - y0) + x0
        inside ^= crosses & (px < intersection)

    return inside


def _row_offsets(spec: ArrangementSpec, height: int, supersample: int) -> npt.NDArray[np.int64]:
    """Per-logical-row horizontal offset, in output sub-pixels."""
    rows = np.arange(height, dtype=np.int64)

    if spec.offset_pattern == "none":
        return np.full(height, spec.col_offset_px * supersample, dtype=np.int64)
    if spec.offset_pattern in ("row_parity", "hex"):
        shift = spec.row_offset_px * supersample
        return np.where(rows % 2 == 1, shift, 0)
    raise ArrangementError(
        f"未知排布偏移方式 {spec.offset_pattern!r}",
        "可选 none / row_parity / hex。",
    )


def render_arrangement(
    logical: npt.NDArray[np.uint16],
    spec: ArrangementSpec,
    supersample: int,
    *,
    mono_channel: str = "r",
) -> npt.NDArray[np.uint16]:
    """Expand a logical image onto the sub-pixel grid.

    *logical* may be ``(H, W)`` or ``(H, W, 3)``; the result is always RGB
    ``(H·s, W·s, 3)`` because a sub-pixel layout only makes sense in colour.

    *mono_channel* selects which channel a monochrome (``W``-only) layout
    reads from a colour logical image: ``"r"``, ``"g"``, ``"b"`` or
    ``"luma"`` (BT.601).  Monochrome layouts have no per-channel structure, so
    without this rule an RGB patch would pass all three channels straight
    through and look identical to no layout at all.
    """
    if logical.ndim == 3 and logical.shape[2] != 3:
        raise ArrangementError(
            f"逻辑图像通道数为 {logical.shape[2]}，期望 1 或 3",
            "检查色彩模式设置。",
        )
    if logical.size == 0:
        raise ArrangementError("逻辑图像为空，无法展开子像素。", "检查分辨率设置。")

    height, width = logical.shape[:2]
    table = build_weight_table(spec, supersample)
    size = supersample

    # Treat a grey logical image as neutral grey in all three channels.
    if logical.ndim == 2:
        logical_rgb = np.repeat(logical[:, :, None], 3, axis=2)
    elif spec.is_monochrome:
        logical_rgb = np.repeat(
            _mono_plane(logical, mono_channel)[:, :, None], 3, axis=2
        )
    else:
        logical_rgb = logical

    # Nearest-neighbour expansion: each logical pixel becomes an s×s block.
    expanded = np.repeat(np.repeat(logical_rgb, size, axis=0), size, axis=1)

    # Row offset shifts the *whole cell* — content and mask together.  Shifting
    # only the weight index would recolour the pixels in place instead of
    # moving them, which is not what a staggered layout means.
    out_height, out_width = height * size, width * size
    ys = np.arange(out_height, dtype=np.int64)
    xs = np.arange(out_width, dtype=np.int64)

    offsets = _row_offsets(spec, height, size)
    per_output_row = np.repeat(offsets, size)  # one offset per output row

    # Horizontal shift of the content: gather from ``x - offset`` with wrap,
    # per output row.  Advanced indexing keeps this a single pass.
    source_x = np.mod(
        xs[None, :] - per_output_row[:, None], out_width
    )  # (out_h, out_w)
    row_index = np.arange(out_height, dtype=np.int64)[:, None]
    shifted = expanded[row_index, source_x]

    weight_x = np.mod(source_x, size)
    weight_y = np.mod(ys, size)[:, None]

    weights = table[weight_y, weight_x]  # (out_h, out_w, 3) float32
    return _shade(shifted, weights)


def _mono_plane(
    logical: npt.NDArray[np.uint16], mono_channel: str
) -> npt.NDArray[np.uint16]:
    """Collapse a colour image to the plane a monochrome layout should show."""
    if mono_channel in ("r", "g", "b"):
        index = {"r": 0, "g": 1, "b": 2}[mono_channel]
        return np.ascontiguousarray(logical[:, :, index])
    if mono_channel == "luma":
        # BT.601 integer weights, matching the compositor's grey conversion.
        weights = np.array([77, 150, 29], dtype=np.uint32)
        grey = (logical.astype(np.uint32) * weights).sum(axis=2) // 256
        return grey.astype(np.uint16)
    return np.ascontiguousarray(logical[:, :, 0])


def _shade(
    expanded: npt.NDArray[np.uint16], weights: npt.NDArray[np.float32]
) -> npt.NDArray[np.uint16]:
    """Multiply expanded sub-pixel values by their channel weights."""
    branch_weights = weights
    if branch_weights.shape[:2] != expanded.shape[:2]:
        raise ArrangementError(
            f"权重平面 {branch_weights.shape[:2]} 与图像 "
            f"{expanded.shape[:2]} 不匹配",
            "这是一个程序缺陷，请附上工程文件反馈。",
        )

    # One multiply-add per channel keeps the peak allocation to a single
    # float32 buffer the size of one plane.
    result = np.empty(expanded.shape, dtype=np.uint16)
    for channel in range(3):
        plane = expanded[:, :, channel].astype(np.float32)
        plane *= branch_weights[:, :, channel]
        np.rint(plane, out=plane)
        np.clip(plane, 0.0, 65535.0, out=plane)
        result[:, :, channel] = plane.astype(np.uint16)
    return result


class ArrangementRenderer:
    """High-level façade used by the pipeline and the UI."""

    def __init__(
        self,
        spec: ArrangementSpec,
        supersample: int = 1,
        *,
        enabled: bool = True,
    ) -> None:
        self.spec = spec
        self.supersample = max(1, int(supersample))
        self.enabled = enabled
        if self.enabled:
            # Fail early with a readable message rather than mid-render.
            spec.validate()

    @property
    def output_scale(self) -> int:
        return self.supersample if self.enabled else 1

    def output_size(self, width: int, height: int) -> tuple[int, int]:
        scale = self.output_scale
        return width * scale, height * scale

    def render(
        self, logical: npt.NDArray[np.uint16]
    ) -> npt.NDArray[np.uint16]:
        """Expand *logical*, or return it unchanged when disabled."""
        if not self.enabled:
            return logical
        return render_arrangement(logical, self.spec, self.supersample)

    @classmethod
    def from_config(cls, config) -> ArrangementRenderer:  # type: ignore[no-untyped-def]
        """Build from a :class:`~app.core.config.ProjectConfig`."""
        arrangement = config.arrangement
        base = get_preset(arrangement.preset)
        spec = base.with_overrides(arrangement.override)
        return cls(
            spec,
            supersample=arrangement.supersample,
            enabled=arrangement.enabled,
        )


def cell_patch(
    spec: ArrangementSpec,
    *,
    bit_depth: int = 8,
    amplitude: int = 255,
) -> npt.NDArray[np.uint16]:
    """Render one arrangement cell as an RGB patch (FR-13).

    Used by "generate patch from the current arrangement": the returned array
    is ``cell_height_px × cell_width_px × 3`` with each sub-pixel coloured at
    *amplitude*, so the user can start from a correct layout and tweak it.
    """
    spec.validate()
    top = (1 << bit_depth) - 1
    value = min(max(0, amplitude), top)

    if value == 255 and bit_depth != 8:
        value = top

    canvas = np.zeros((spec.cell_height_px, spec.cell_width_px, 3), dtype=np.uint16)

    for subpixel in spec.subpixels:
        channel = CHANNEL_INDEX.get(subpixel.color, -1)
        rows = slice(subpixel.y, subpixel.y + subpixel.h)
        cols = slice(subpixel.x, subpixel.x + subpixel.w)
        if channel == -1:
            canvas[rows, cols, :] = value
        else:
            canvas[rows, cols, channel] = value

    return canvas


def describe(spec: ArrangementSpec) -> str:
    """One-line summary for logs and tooltips."""
    colours = "".join(spec.color_set)
    return (
        f"{spec.name}: {spec.cell_width_px}×{spec.cell_height_px} cell, "
        f"{len(spec.subpixels)} sub-pixels ({colours})"
    )


def suggested_supersample(spec: ArrangementSpec) -> int:
    """Smallest factor in {1,2,4} that resolves every declared sub-pixel."""
    needed = max(
        spec.cell_width_px,
        spec.cell_height_px,
        len(spec.subpixels),
    )
    if needed <= 1:
        return 1
    if needed <= 2:
        return 2
    return 4


def is_representable(spec: ArrangementSpec, supersample: int) -> bool:
    """Whether *supersample* can resolve the declared cell distinctly."""
    return supersample >= math.ceil(
        max(spec.cell_width_px, spec.cell_height_px) ** 0.5
    )
