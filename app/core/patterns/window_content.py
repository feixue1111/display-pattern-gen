"""Window content model (V1.6, FR-X1).

A Window pattern's content is a small editable block — the same shape of data
a patch carries — sized by the window's ``w``/``h``.  Two sources produce it:

* ``const``       — one ``(r, g, b)`` fills the whole block;
* ``pixel_edit``  — per-pixel overrides on top of that constant base.

Coordinates in ``pixel_overrides`` are **window-relative** (confirmed as Q4),
because the content array itself is local: a 2×2 window's content is a 2×2
array regardless of where the window sits on the canvas.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from app.core.bitmath import max_value
from app.core.pixel_overrides import OverrideMap, parse_key
from app.utils.errors import PatternError

logger = logging.getLogger(__name__)

CONTENT_CONST = "const"
CONTENT_PIXEL_EDIT = "pixel_edit"
CONTENT_MODES = (CONTENT_CONST, CONTENT_PIXEL_EDIT)

MIN_SIZE = 1
MAX_SIZE = 8192


@dataclass
class WindowContent:
    """A window's editable content block."""

    width: int
    height: int
    pixels: npt.NDArray[np.uint16]
    mode: str = CONTENT_CONST

    def __post_init__(self) -> None:
        array = np.asarray(self.pixels)
        if array.ndim not in (2, 3):
            raise PatternError(
                f"窗口内容维度应为 2 或 3，实际为 {array.ndim}",
                "灰度内容为 (h, w)，RGB 为 (h, w, 3)。",
            )
        if array.ndim == 3 and array.shape[2] != 3:
            raise PatternError(
                f"窗口内容第三维必须为 3，实际为 {array.shape[2]}",
                "检查窗口内容数据。",
            )
        if array.shape[0] != self.height or array.shape[1] != self.width:
            raise PatternError(
                f"窗口内容尺寸声明为 {self.width}×{self.height}，"
                f"但数组为 {array.shape[1]}×{array.shape[0]}",
                "检查窗口内容是否与尺寸一致。",
            )
        if array.dtype != np.uint16:
            array = np.clip(array, 0, 0xFFFF).astype(np.uint16)
        self.pixels = np.ascontiguousarray(array)

    @property
    def channels(self) -> int:
        return 3 if self.pixels.ndim == 3 else 1

    @property
    def shape(self) -> tuple[int, int]:
        return self.height, self.width

    def to_array(self) -> npt.NDArray[np.uint16]:
        return self.pixels


def build_content(
    *,
    width: int,
    height: int,
    content_mode: str,
    solid: tuple[int, int, int] | int,
    overrides: OverrideMap | None,
    bit_depth: int,
    color_mode: str,
) -> WindowContent:
    """Materialise a window's content from its parameters."""
    if width < MIN_SIZE or height < MIN_SIZE:
        raise PatternError(
            f"窗口尺寸无效：{width}×{height}",
            "把窗口宽高设为至少 1×1。",
        )
    top = max_value(bit_depth)
    if isinstance(solid, int):
        base: tuple[int, ...] = (solid, solid, solid)
    else:
        base = tuple(int(v) for v in solid)
    channels: tuple[int, int, int] = (
        min(top, max(0, int(base[0]))),
        min(top, max(0, int(base[1]))),
        min(top, max(0, int(base[2]))),
    )

    pixels: npt.NDArray[np.uint16]
    if color_mode == "rgb":
        pixels = np.empty((height, width, 3), dtype=np.uint16)
        pixels[:, :, 0] = channels[0]
        pixels[:, :, 1] = channels[1]
        pixels[:, :, 2] = channels[2]
    else:
        # Grey canvases take the red channel, matching how the rest of the
        # pipeline collapses colour to luminance-free grey.
        pixels = np.full((height, width), channels[0], dtype=np.uint16)

    mode = content_mode if content_mode in CONTENT_MODES else CONTENT_CONST
    if mode == CONTENT_PIXEL_EDIT and overrides is not None and len(overrides):
        _apply_relative_overrides(pixels, overrides, top, color_mode)

    return WindowContent(width, height, pixels, mode=mode)


def _apply_relative_overrides(
    pixels: npt.NDArray[np.uint16],
    overrides: OverrideMap,
    top: int,
    color_mode: str,
) -> None:
    """Write window-relative overrides into the content array in place."""
    height, width = pixels.shape[:2]
    for key, value in overrides.entries.items():
        parsed = parse_key(key)
        if parsed is None:
            continue
        x, y = parsed
        if not (0 <= x < width and 0 <= y < height):
            # Out-of-window entries are kept in the project so that enlarging
            # the window restores them.
            continue
        channels = [min(top, max(0, int(c))) for c in value]
        if pixels.ndim == 3:
            padded = channels + [0] * (3 - len(channels))
            pixels[y, x] = padded[:3]
        else:
            pixels[y, x] = channels[0]


def content_from_params(
    params: Mapping[str, Any], *, bit_depth: int, color_mode: str
) -> WindowContent:
    """Build the content block described by a Window layer's parameters.

    When ``edit_w`` / ``edit_h`` are present and smaller than the window, they
    define the tiling unit: the edited block is that size, and tiling repeats
    it across the window.  Without them the block matches the window, which is
    the pre-V1.6.1 behaviour.
    """
    window_w = max(1, int(params.get("w", 1)))
    window_h = max(1, int(params.get("h", 1)))
    edit_w = int(params.get("edit_w", 0) or 0)
    edit_h = int(params.get("edit_h", 0) or 0)
    width = edit_w if 1 <= edit_w <= 256 else window_w
    height = edit_h if 1 <= edit_h <= 256 else window_h
    mode = str(params.get("content_mode", CONTENT_CONST))

    solid = (
        int(params.get("solid_r", 0)),
        int(params.get("solid_g", 0)),
        int(params.get("solid_b", 0)),
    )
    # Legacy single-value input remains authoritative when the channels were
    # never touched (Q5: keep the grey shortcut and map it to r=g=b).
    if bool(params.get("solid_link", True)):
        legacy = params.get("value")
        if legacy is not None:
            solid = (int(legacy),) * 3

    payload = params.get("pixel_overrides") or {}
    overrides = overrides_from_dict(payload, bit_depth=bit_depth)
    return build_content(
        width=width,
        height=height,
        content_mode=mode,
        solid=solid,
        overrides=overrides,
        bit_depth=bit_depth,
        color_mode=color_mode,
    )


def overrides_to_dict(overrides: OverrideMap) -> dict[str, Any]:
    """Serialise the override map for the project file (readable form)."""
    return {
        "encoding_version": 1,
        "count": len(overrides),
        "entries": {
            key: list(value) for key, value in overrides.entries.items()
        },
    }


def overrides_from_dict(data: Any, *, bit_depth: int) -> OverrideMap:
    """Read the readable override form, falling back to the compressed one."""
    if not isinstance(data, Mapping):
        return OverrideMap()

    entries = data.get("entries")
    if isinstance(entries, Mapping):
        parsed = OverrideMap.from_mapping(
            entries, bit_depth=bit_depth, channels=3
        )
        return parsed

    # Older files used the compressed envelope.
    return OverrideMap.from_dict(data, bit_depth=bit_depth, channels=3)


@dataclass
class WindowTileSettings:
    """Tiling knobs lifted straight out of a Window layer's parameters."""

    enabled: bool = False
    target: str = "window_only"
    origin: str = "window"
    background: tuple[int, int, int] = field(default=(0, 0, 0))
