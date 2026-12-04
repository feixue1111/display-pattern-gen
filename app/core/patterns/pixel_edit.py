"""Per-pixel edit layer (FR-2 d).

Holds a sparse set of painted pixels on top of a base fill.  Only the edited
coordinates are stored, compressed, so a canvas that is 99% untouched costs
almost nothing in the project file.

The layer is composited like every other layer: unedited pixels come from the
``background`` value, edited ones from the paint map.  Painted pixels are
always fully opaque, which is what "paint a value at this coordinate" means.
"""

from __future__ import annotations

import base64
import logging
import zlib
from typing import Any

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
from app.core.pixel_overrides import OverrideMap
from app.utils.errors import PatternError

logger = logging.getLogger(__name__)

EDIT_ENCODING_VERSION = 1


@register_pattern
class PixelEditPattern(PatternBase):
    type_id = "pixel_edit"
    display_name = "pattern.pixel_edit"
    custom_form = "rgb_brush_form"

    param_specs = (
        ParamSpec(
            "background",
            "param.pixel_background",
            ParamType.INT,
            0,
            0,
            max_is_bitdepth=True,
            tooltip="param.pixel_background.tooltip",
        ),
        ParamSpec(
            "paint",
            "param.pixel_paint",
            ParamType.TEXT,
            "",
            tooltip="param.pixel_paint.tooltip",
        ),
        ParamSpec(
            "enabled",
            "param.override_enabled",
            ParamType.BOOL,
            False,
            tooltip="param.override_enabled.tooltip",
        ),
        ParamSpec(
            "overrides",
            "param.overrides",
            ParamType.OVERRIDES,
            default={},
            tooltip="param.overrides.tooltip",
        ),
        ParamSpec(
            "brush_r", "param.brush_r", ParamType.INT, 255, 0, max_is_bitdepth=True
        ),
        ParamSpec(
            "brush_g", "param.brush_g", ParamType.INT, 255, 0, max_is_bitdepth=True
        ),
        ParamSpec(
            "brush_b", "param.brush_b", ParamType.INT, 255, 0, max_is_bitdepth=True
        ),
        ParamSpec(
            "brush_size", "param.brush_size", ParamType.INT, 1, 1, 64,
            tooltip="param.brush_size.tooltip",
        ),
    )

    # -- paint map encoding ------------------------------------------------

    @staticmethod
    def encode_paint(
        coords: npt.NDArray[np.int64],
        values: npt.NDArray[np.uint16],
    ) -> str:
        """Serialise ``(N, 2)`` coordinates plus ``(N,)`` values to base64.

        Two arrays are concatenated as little-endian 32-bit ints so a single
        decode yields everything.
        """
        if coords.size == 0:
            return ""
        coordinates = coords.astype("<i4").reshape(-1, 2)
        channel_values = values.astype("<u2").reshape(-1, 1)
        packed = np.concatenate(
            [
                coordinates.view(np.uint8).reshape(-1, 8),
                channel_values.view(np.uint8).reshape(-1, 2),
            ],
            axis=1,
        )
        raw = packed.tobytes()
        compressed = zlib.compress(raw, 9)
        return base64.b64encode(compressed).decode("ascii")

    @staticmethod
    def decode_paint(
        payload: str,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.uint16]]:
        """Inverse of :meth:`encode_paint`."""
        if not payload:
            return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.uint16)

        try:
            raw = zlib.decompress(base64.b64decode(payload.encode("ascii")))
        except (zlib.error, ValueError) as exc:
            raise PatternError(
                "逐像素编辑数据无法解码。",
                "工程文件可能已损坏，请从备份恢复。",
            ) from exc

        if len(raw) % 10 != 0:
            raise PatternError(
                f"逐像素编辑数据长度 {len(raw)} 不是 10 的整数倍。",
                "工程文件可能已损坏。",
            )

        count = len(raw) // 10
        array = np.frombuffer(raw, dtype=np.uint8).reshape(count, 10)
        coords = array[:, :8].copy().view("<i4").reshape(count, 2).astype(np.int64)
        values = array[:, 8:].copy().view("<u2").reshape(count).astype(np.uint16)
        return coords, values

    # -- generation --------------------------------------------------------

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        top = ctx.top_value
        background = min(int(self.params["background"]), top)

        image = ctx.empty()
        image[:, :] = background

        coords, values = self.decode_paint(str(self.params.get("paint") or ""))
        if coords.size == 0:
            return image

        inside = (
            (coords[:, 0] >= 0)
            & (coords[:, 0] < ctx.width)
            & (coords[:, 1] >= 0)
            & (coords[:, 1] < ctx.height)
        )
        if not inside.all():
            # Painted points outside the canvas are simply not drawn; the
            # project keeps them so resizing the canvas restores them.
            coords = coords[inside]
            values = values[inside]
        if coords.size == 0:
            return image

        # Last write wins for duplicate coordinates, matching the editor.
        xs = coords[:, 0]
        ys = coords[:, 1]
        clipped = np.clip(values.astype(np.int64), 0, top).astype(np.uint16)

        if image.ndim == 3:
            image[ys, xs, :] = clipped[:, None]
        else:
            image[ys, xs] = clipped

        return clamp_array(image, ctx.bit_depth)

    # -- RGB override map (V1.2) ------------------------------------------

    @classmethod
    def override_map(cls, params: dict[str, Any], ctx: PatternContext) -> OverrideMap:
        """Decode the stored per-pixel RGB map for this layer."""
        payload = params.get("overrides") or {}
        channels = 3 if ctx.is_rgb else 1
        return OverrideMap.from_dict(payload, bit_depth=ctx.bit_depth,
                                     channels=channels)
