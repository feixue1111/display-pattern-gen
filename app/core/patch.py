"""Patch: the user-defined repeating unit of a rule layer (FR-9, FR-14).

Storage policy (confirmed with the user): **pixels are authoritative**.  The
array is always serialised inline, compressed with zlib and base64-encoded.
``source`` and ``source_params`` are kept only so the UI can show how the
patch was originally produced and offer to regenerate it; they are never
needed to reproduce a render.
"""

from __future__ import annotations

import base64
import logging
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from app.core.bitmath import clamp_array, max_value
from app.utils.errors import AppError, PatternError

logger = logging.getLogger(__name__)

MIN_PATCH: Final[int] = 1
MAX_PATCH: Final[int] = 256

#: Bumped if the on-disk patch layout ever changes.
PATCH_ENCODING_VERSION: Final[int] = 2

#: Patches with at most this many cells are written as readable nested arrays.
#: Above it the plain form dominates the project file, so compression wins.
PLAIN_ENCODING_LIMIT: Final[int] = 4096     # 64×64


@dataclass
class Patch:
    """A small array of native pixel values plus provenance metadata."""

    width: int
    height: int
    pixels: npt.NDArray[np.uint16]
    source: str = "manual"  # blank|solid|pattern|manual|import|arrangement
    source_params: dict[str, Any] = field(default_factory=dict)

    # -- construction ------------------------------------------------------

    def __post_init__(self) -> None:
        self.width = int(self.width)
        self.height = int(self.height)
        if not (MIN_PATCH <= self.width <= MAX_PATCH):
            raise PatternError(
                f"Patch 宽度 {self.width} 超出 {MIN_PATCH}–{MAX_PATCH} 范围",
                "把 patch 宽度调整到 1–256 之间。",
            )
        if not (MIN_PATCH <= self.height <= MAX_PATCH):
            raise PatternError(
                f"Patch 高度 {self.height} 超出 {MIN_PATCH}–{MAX_PATCH} 范围",
                "把 patch 高度调整到 1–256 之间。",
            )

        array = np.asarray(self.pixels)
        if array.ndim not in (2, 3):
            raise PatternError(
                f"Patch 像素数组维度应为 2 或 3，实际为 {array.ndim}",
                "灰度 patch 为 (h, w)，RGB patch 为 (h, w, 3)。",
            )
        if array.ndim == 3 and array.shape[2] != 3:
            raise PatternError(
                f"Patch 第三维必须为 3（RGB），实际为 {array.shape[2]}",
                "检查 patch 数据是否损坏。",
            )
        if array.shape[0] != self.height or array.shape[1] != self.width:
            raise PatternError(
                f"Patch 尺寸声明为 {self.width}×{self.height}，"
                f"但像素数组为 {array.shape[1]}×{array.shape[0]}",
                "检查 patch 数据是否与尺寸声明一致。",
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

    # -- factories ---------------------------------------------------------

    @classmethod
    def blank(
        cls,
        width: int,
        height: int,
        *,
        value: int = 0,
        color_mode: str = "gray",
        bit_depth: int = 8,
        red: int | None = None,
        green: int | None = None,
        blue: int | None = None,
    ) -> Patch:
        """A uniformly filled patch (FR-9 source 'a').

        In RGB mode the three channels may be set independently via *red*,
        *green* and *blue*.  Any channel left as ``None`` falls back to
        *value*, which keeps the grey behaviour intact and makes the common
        "fill with one colour" case a single argument.
        """
        top = max_value(bit_depth)
        filled = min(max(0, int(value)), top)

        pixels: npt.NDArray[np.uint16]
        if color_mode == "rgb":
            channels = (
                filled if red is None else min(max(0, int(red)), top),
                filled if green is None else min(max(0, int(green)), top),
                filled if blue is None else min(max(0, int(blue)), top),
            )
            pixels = np.empty((height, width, 3), dtype=np.uint16)
            pixels[:, :, 0] = channels[0]
            pixels[:, :, 1] = channels[1]
            pixels[:, :, 2] = channels[2]
            params: dict[str, Any] = {
                "value": value,
                "r": channels[0],
                "g": channels[1],
                "b": channels[2],
            }
        else:
            pixels = np.full((height, width), filled, dtype=np.uint16)
            params = {"value": value}

        return cls(width, height, pixels, source="blank", source_params=params)

    @classmethod
    def from_pattern(
        cls,
        type_id: str,
        params: dict[str, Any],
        *,
        width: int,
        height: int,
        bit_depth: int,
        color_mode: str,
        seed: int = 0,
        salt: int = 0,
    ) -> Patch:
        """Render an existing pattern into a patch (FR-9 source 'b').

        Reuses the pattern registry: no pattern logic is duplicated here.
        """
        from app.core.patterns.base import PatternContext, get_pattern

        pattern_cls = get_pattern(type_id)
        if pattern_cls.type_id == "rule_tile":
            raise PatternError(
                "不能用规律层自身作为 patch 的内容来源。",
                "改选纯色、棋盘、噪声等其他图案，或使用手工编辑。",
            )

        ctx = PatternContext(
            width=width,
            height=height,
            bit_depth=bit_depth,
            color_mode=color_mode,
            rng=np.random.default_rng([int(seed) & 0xFFFFFFFF, int(salt)]),
            seed=seed,
        )
        image = pattern_cls(params).generate(ctx)
        return cls(
            width,
            height,
            np.ascontiguousarray(image, dtype=np.uint16),
            source="pattern",
            source_params={"type": type_id, "params": dict(params)},
        )

    @classmethod
    def from_image(
        cls,
        path: Path,
        *,
        width: int,
        height: int,
        bit_depth: int,
        color_mode: str,
        fit: str = "crop",
    ) -> Patch:
        """Import a PNG/BMP/JPG into a patch (FR-9 source 'd').

        *fit* selects the behaviour when the source size differs from the
        requested patch size: ``crop`` takes the top-left region (extra source
        pixels are ignored), ``scale`` resamples with nearest-neighbour so no
        new values are invented.  The UI asks the user which they want before
        calling this.
        """
        from PIL import Image

        if fit not in ("crop", "scale"):
            raise ValueError(f"unknown fit mode: {fit!r}")

        top = max_value(bit_depth)
        try:
            with Image.open(path) as handle:
                handle.load()
                converted = handle.convert("RGB" if color_mode == "rgb" else "L")
                array = np.asarray(converted)
        except (OSError, ValueError) as exc:
            raise AppError(
                f"无法读取图片：{path}\n{exc}",
                "确认文件是有效的 PNG/BMP/JPG，且未被其他程序占用。",
            ) from exc

        if color_mode == "rgb":
            if array.ndim == 2:
                array = np.repeat(array[:, :, None], 3, axis=2)
        else:
            if array.ndim == 3:
                weights = np.array([77, 150, 29], dtype=np.uint32)
                array = (array.astype(np.uint32) * weights).sum(axis=2) // 256

        source_h, source_w = array.shape[:2]
        array = _resize_or_crop(array, height, width, fit)
        del source_h, source_w

        # 8-bit source data maps onto the full target range with the same
        # exact linear rule used by the exporters.
        if top == 255:
            scaled = np.clip(array, 0, 255).astype(np.uint16)
        else:
            scaled = ((array.astype(np.uint32) * top + 127) // 255).astype(np.uint16)

        return cls(width, height, scaled, source="import",
                   source_params={"path": str(path), "fit": fit})

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialise with inline pixel data (FR-14, V1.4 FR-P7).

        Two encodings are produced:

        * ``plain`` — nested JSON arrays, used for small patches so a project
          file stays readable and hand-editable;
        * ``zlib+base64`` — used once the plain form would exceed
          :data:`PLAIN_ENCODING_LIMIT` cells, where readability costs more
          than it is worth (a 256×256 RGB patch would be ~790 KB of JSON).

        Both decode through :meth:`from_dict`.
        """
        cells = self.width * self.height
        payload: dict[str, Any] = {
            "encoding_version": PATCH_ENCODING_VERSION,
            "w": self.width,
            "h": self.height,
            "channels": self.channels,
            "dtype": "uint16-le",
            "source": self.source,
            "source_params": dict(self.source_params),
        }

        if cells <= PLAIN_ENCODING_LIMIT:
            payload["encoding"] = "plain"
            payload["pixels"] = self.pixels.astype(int).tolist()
            return payload

        raw = self.pixels.astype("<u2").tobytes()
        compressed = zlib.compress(raw, 9)
        if len(compressed) < len(raw):
            payload["encoding"] = "zlib+base64"
            payload["data"] = base64.b64encode(compressed).decode("ascii")
        else:
            payload["encoding"] = "base64"
            payload["data"] = base64.b64encode(raw).decode("ascii")
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Patch:
        """Reconstruct a patch from its serialised form."""
        if not isinstance(data, dict):
            raise PatternError("Patch 数据格式无效。", "重新选择或编辑 patch。")

        try:
            width = int(data["w"])
            height = int(data["h"])
            channels = int(data.get("channels", 1))
        except (KeyError, TypeError, ValueError) as exc:
            raise PatternError(
                "Patch 数据缺少必要字段（w/h）。",
                "工程文件可能已损坏，请重新创建 patch。",
            ) from exc

        if channels not in (1, 3):
            raise PatternError(
                f"Patch 通道数必须为 1 或 3，实际为 {channels}",
                "检查工程文件中的 patch 数据。",
            )

        encoding = str(data.get("encoding", "zlib+base64"))
        if encoding == "plain":
            return cls._from_plain(data, width, height, channels)

        try:
            payload = str(data["data"])
        except (KeyError, TypeError) as exc:
            raise PatternError(
                "Patch 数据缺少 data 字段。",
                "工程文件可能已损坏，请重新创建 patch。",
            ) from exc

        version = int(data.get("encoding_version", 0))
        if version > PATCH_ENCODING_VERSION:
            raise PatternError(
                f"Patch 编码版本 {version} 高于本程序支持的 "
                f"{PATCH_ENCODING_VERSION}。",
                "请升级程序后再打开该工程。",
            )

        try:
            raw_encoded = base64.b64decode(payload.encode("ascii"))
        except (ValueError, TypeError) as exc:
            raise PatternError(
                "Patch 像素数据不是合法的 base64。",
                "工程文件可能已损坏，请从备份恢复或重新创建 patch。",
            ) from exc

        encoding = str(data.get("encoding", "zlib+base64"))
        if encoding == "zlib+base64":
            try:
                raw = zlib.decompress(raw_encoded)
            except zlib.error as exc:
                raise PatternError(
                    "Patch 像素数据无法解压。",
                    "工程文件可能已损坏，请从备份恢复或重新创建 patch。",
                ) from exc
        elif encoding == "base64":
            raw = raw_encoded
        else:
            raise PatternError(
                f"未知的 patch 编码方式 {encoding!r}。",
                "工程文件可能由更新版本的程序生成，请升级程序。",
            )

        expected = width * height * channels * 2
        if len(raw) != expected:
            raise PatternError(
                f"Patch 像素数据长度不匹配：期望 {expected} 字节，实际 {len(raw)} 字节。",
                "工程文件可能已损坏。",
            )

        flat = np.frombuffer(raw, dtype="<u2").astype(np.uint16)
        pixels: npt.NDArray[np.uint16]
        if channels == 3:
            pixels = flat.reshape(height, width, 3)
        else:
            pixels = flat.reshape(height, width)

        return cls(
            width,
            height,
            np.ascontiguousarray(pixels),
            source=str(data.get("source", "manual")),
            source_params=dict(data.get("source_params") or {}),
        )

    @classmethod
    def _from_plain(
        cls, data: dict[str, Any], width: int, height: int, channels: int
    ) -> Patch:
        """Decode the nested-array form written for small patches."""
        raw_pixels = data.get("pixels")
        if not isinstance(raw_pixels, list):
            raise PatternError(
                "Patch 像素数据缺失或格式错误。",
                "工程文件可能已损坏，请重新创建 patch。",
            )
        try:
            array = np.array(raw_pixels, dtype=np.int64)
        except (TypeError, ValueError) as exc:
            raise PatternError(
                "Patch 像素数据包含非数值内容。",
                "工程文件可能已损坏。",
            ) from exc

        expected_shape = (height, width, 3) if channels == 3 else (height, width)
        if array.shape != expected_shape:
            raise PatternError(
                f"Patch 像素数组形状为 {array.shape}，期望 {expected_shape}。",
                "工程文件可能已损坏。",
            )

        return cls(
            width,
            height,
            np.clip(array, 0, 0xFFFF).astype(np.uint16),
            source=str(data.get("source", "manual")),
            source_params=dict(data.get("source_params") or {}),
        )

    # -- helpers -----------------------------------------------------------

    def clamped(self, bit_depth: int) -> npt.NDArray[np.uint16]:
        """Pixel data clipped onto the range of *bit_depth*."""
        return clamp_array(self.pixels.copy(), bit_depth)

    def resized(self, width: int, height: int) -> Patch:
        """Resample with nearest-neighbour (no new values invented)."""
        pixels = _resize_or_crop(self.pixels, height, width, "scale")
        return Patch(
            width,
            height,
            pixels,
            source=self.source,
            source_params=dict(self.source_params),
        )

    def to_gray(self) -> Patch:
        """Collapse an RGB patch to grey using the pipeline's BT.601 weights."""
        if self.pixels.ndim == 2:
            return self
        weights = np.array([77, 150, 29], dtype=np.uint32)
        grey = (self.pixels.astype(np.uint32) * weights).sum(axis=2) // 256
        return Patch(
            self.width,
            self.height,
            grey.astype(np.uint16),
            source=self.source,
            source_params=dict(self.source_params),
        )

    def promoted_to_rgb(self) -> Patch:
        """Return an RGB version of a grey patch (V1.4 Q3).

        Used on load so the editor and renderer see one array shape.  The
        values are replicated across the three channels, which keeps the
        rendered result identical for a grey canvas.
        """
        if self.pixels.ndim == 3:
            return self
        expanded = np.repeat(self.pixels[:, :, None], 3, axis=2)
        return Patch(
            self.width,
            self.height,
            expanded,
            source=self.source,
            source_params=dict(self.source_params),
        )

    def to_rgb(self) -> Patch:
        """Expand a grey patch to RGB by replicating the channel."""
        if self.pixels.ndim == 3:
            return self
        expanded = np.repeat(self.pixels[:, :, None], 3, axis=2)
        return Patch(
            self.width,
            self.height,
            expanded,
            source=self.source,
            source_params=dict(self.source_params),
        )


def _resize_or_crop(
    array: npt.NDArray[Any], height: int, width: int, fit: str
) -> npt.NDArray[Any]:
    """Bring *array* to ``(height, width)`` by nearest resize or top-left crop."""
    current_h, current_w = array.shape[:2]

    if fit == "scale":
        if current_h == 0 or current_w == 0:
            raise PatternError("源图片为空，无法导入。", "选择另一张图片。")
        ys = (np.arange(height, dtype=np.int64) * current_h) // height
        xs = (np.arange(width, dtype=np.int64) * current_w) // width
        return array[ys][:, xs]

    # crop: keep the top-left region, pad with zeros when the source is small.
    channels = (array.shape[2],) if array.ndim == 3 else ()
    canvas = np.zeros((height, width, *channels), dtype=array.dtype)
    copy_h = min(height, current_h)
    copy_w = min(width, current_w)
    canvas[:copy_h, :copy_w] = array[:copy_h, :copy_w]
    return canvas
