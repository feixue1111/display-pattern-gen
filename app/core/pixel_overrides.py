"""Per-pixel RGB override map (V1.2, FR-C / FR-E).

An override map is a sparse ``"x,y" -> (r, g, b)`` table applied **after** the
layer stack has been composited and **before** sub-pixel expansion.  It is
deliberately not a layer: as a layer it would be subject to blend modes, and
the requirement is an unconditional top-most replacement.

Encoding (confirmed with the user): base64 of a zlib stream holding

    coords  : int32[N, 2]  little-endian
    values  : uint16[N, C] little-endian, C = 1 (grey) or 3 (RGB)

Note this diverges from FR-E's "human-readable JSON" wording, which the user
explicitly overrode in favour of the smaller compressed form.  The trade-off is
documented in README's known-limitations section.
"""

from __future__ import annotations

import base64
import logging
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt

from app.core.bitmath import max_value
from app.utils.errors import PatternError

logger = logging.getLogger(__name__)

ENCODING_VERSION = 1
#: Hard ceiling on how many pixels a single map may hold.  Guards against a
#: hand-edited project trying to allocate gigabytes.
MAX_OVERRIDES = 4_000_000


def clamp_channel(value: Any, bit_depth: int) -> int:
    """Clamp one channel value onto ``0 .. 2**bit_depth - 1``."""
    top = max_value(bit_depth)
    try:
        number = int(value)
    except (TypeError, ValueError):
        return 0
    if isinstance(value, bool):
        return 0
    if number < 0:
        return 0
    if number > top:
        return top
    return number


def parse_key(key: str) -> tuple[int, int] | None:
    """Parse a ``"x,y"`` override key, returning ``None`` when malformed."""
    if not isinstance(key, str) or "," not in key:
        return None
    parts = key.split(",")
    if len(parts) < 2:
        return None
    left, right = parts[0], parts[1]
    try:
        x = int(left.strip())
        y = int(right.strip())
    except (TypeError, ValueError):
        return None
    if x < 0 or y < 0:
        return None
    return x, y


def make_key(x: int, y: int) -> str:
    return f"{int(x)},{int(y)}"


@dataclass
class OverrideMap:
    """Sparse per-pixel colour table."""

    #: ``"x,y" -> [r, g, b]`` (or ``[v]`` in grey mode).  Stored as given so
    #: that the project file and the in-memory form stay the same shape.
    entries: dict[str, list[int]] = field(default_factory=dict)

    # -- construction ------------------------------------------------------

    @classmethod
    def from_mapping(cls, raw: Any, *, bit_depth: int, channels: int) -> OverrideMap:
        """Build from a project-file dict, dropping malformed entries.

        Malformed keys and non-numeric values are skipped with a warning
        rather than raising: a single bad pixel must not make a project
        unloadable.
        """
        result = cls()
        if not isinstance(raw, Mapping):
            if raw not in (None, {}, ""):
                logger.warning("override payload is not a mapping; ignoring")
            return result

        dropped = 0
        for key, value in raw.items():
            parsed = parse_key(key)
            if parsed is None:
                dropped += 1
                continue
            values = _coerce_values(value, channels)
            if values is None:
                dropped += 1
                continue
            result.entries[make_key(*parsed)] = [
                clamp_channel(channel, bit_depth) for channel in values
            ]
            if len(result.entries) >= MAX_OVERRIDES:
                logger.warning("override map truncated at %d entries", MAX_OVERRIDES)
                break

        if dropped:
            logger.warning("dropped %d malformed override entries", dropped)
        return result

    def copy(self) -> OverrideMap:
        return OverrideMap({key: list(value) for key, value in self.entries.items()})

    # -- queries -----------------------------------------------------------

    def __len__(self) -> int:
        return len(self.entries)

    def __contains__(self, key: object) -> bool:
        return key in self.entries

    def get(self, x: int, y: int) -> list[int] | None:
        return self.entries.get(make_key(x, y))

    # -- mutation ----------------------------------------------------------

    def set(self, x: int, y: int, values: Sequence[int]) -> None:
        self.entries[make_key(x, y)] = [int(v) for v in values]

    def set_many(self, coords: Iterable[tuple[int, int]], values: Sequence[int]) -> None:
        stored = [int(v) for v in values]
        for x, y in coords:
            self.entries[make_key(x, y)] = list(stored)

    def remove(self, x: int, y: int) -> bool:
        return self.entries.pop(make_key(x, y), None) is not None

    def clear(self) -> None:
        self.entries.clear()

    def without(self, coords: Iterable[tuple[int, int]]) -> OverrideMap:
        result = self.copy()
        for x, y in coords:
            result.entries.pop(make_key(x, y), None)
        return result

    # -- codec -------------------------------------------------------------

    def encode(self) -> str:
        """Serialise to base64(zlib(...)).  Empty map encodes to ``""``."""
        if not self.entries:
            return ""

        channels = 1 if all(len(v) == 1 for v in self.entries.values()) else 3
        count = len(self.entries)
        coords = np.zeros((count, 2), dtype=np.int32)
        values = np.zeros((count, channels), dtype=np.uint16)

        for row, (key, value) in enumerate(self.entries.items()):
            parsed = parse_key(key)
            if parsed is None:
                continue
            coords[row, 0], coords[row, 1] = parsed
            padded = list(value) + [0] * (channels - len(value))
            values[row] = [min(65535, max(0, int(v))) for v in padded[:channels]]

        raw = coords.astype("<i4").tobytes() + values.astype("<u2").tobytes()
        return base64.b64encode(zlib.compress(raw, 9)).decode("ascii")

    @classmethod
    def decode(
        cls, payload: str, *, bit_depth: int, channels: int | None = None
    ) -> OverrideMap:
        """Inverse of :meth:`encode`."""
        if not payload:
            return cls()

        try:
            raw = zlib.decompress(base64.b64decode(payload.encode("ascii")))
        except (zlib.error, ValueError, UnicodeEncodeError) as exc:
            raise PatternError(
                "逐像素编辑数据无法解码。",
                "工程文件可能已损坏，请从备份恢复。",
            ) from exc

        # 10 bytes per record for grey (2 int32 + uint16), 14 for RGB.
        width = channels * 2 + 8 if channels else None
        if width is None:
            if len(raw) % 14 == 0 and len(raw) % 10 != 0:
                width = 14
            elif len(raw) % 10 == 0:
                width = 10
            else:
                raise PatternError(
                    f"逐像素编辑数据长度 {len(raw)} 无法识别。",
                    "工程文件可能已损坏。",
                )

        if width not in (10, 14) or len(raw) % width != 0:
            raise PatternError(
                f"逐像素编辑数据长度 {len(raw)} 不是 {width} 的整数倍。",
                "工程文件可能已损坏。",
            )

        stride_channels = 1 if width == 10 else 3
        count = len(raw) // width

        # Decode the two halves separately rather than slicing a (N, stride)
        # byte matrix: a row slice is not memory-contiguous, so ``view`` would
        # reinterpret across row boundaries and scramble the coordinates.
        coord_bytes = raw[: count * 8]
        value_bytes = raw[count * 8 :]

        coords = np.frombuffer(coord_bytes, dtype="<i4").reshape(count, 2)
        values = np.frombuffer(value_bytes, dtype="<u2").reshape(
            count, stride_channels
        )

        result = cls()
        top = max_value(bit_depth)
        for index in range(count):
            x = int(coords[index, 0])
            y = int(coords[index, 1])
            if x < 0 or y < 0:
                continue
            result.entries[make_key(x, y)] = [
                int(min(max(0, int(values[index, channel])), top))
                for channel in range(stride_channels)
            ]
        return result

    # -- project-file form -------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Project-file representation (base64 payload plus a count)."""
        return {
            "encoding_version": ENCODING_VERSION,
            "count": len(self.entries),
            "data": self.encode(),
        }

    @classmethod
    def from_dict(
        cls, data: Any, *, bit_depth: int, channels: int
    ) -> OverrideMap:
        if not isinstance(data, Mapping):
            return cls()
        version = data.get("encoding_version", 0)
        try:
            if int(version) > ENCODING_VERSION:
                raise PatternError(
                    f"逐像素编辑编码版本 {version} 高于本程序支持的 "
                    f"{ENCODING_VERSION}。",
                    "请升级程序后再打开该工程。",
                )
        except (TypeError, ValueError):
            pass
        return cls.decode(str(data.get("data", "")), bit_depth=bit_depth,
                          channels=channels)


def _coerce_values(value: Any, channels: int) -> list[int] | None:
    """Turn one override value into a list of *channels* integers."""
    if not isinstance(value, list | tuple):
        return None
    numbers: list[int] = []
    for item in value:
        try:
            numbers.append(int(item))
        except (TypeError, ValueError):
            return None
    if not numbers:
        return None
    if channels == 1:
        return [numbers[0]]
    if len(numbers) == 1:
        # A grey triple supplied for an RGB canvas: replicate.
        return [numbers[0]] * 3
    return numbers[:3]


# --------------------------------------------------------------------------
# Application
# --------------------------------------------------------------------------


def apply_overrides(
    image: npt.NDArray[np.uint16],
    overrides: OverrideMap,
    *,
    bit_depth: int,
    color_mode: str,
) -> tuple[npt.NDArray[np.uint16], int]:
    """Replace the pixels named by *overrides*.

    Returns the image (mutated in place for efficiency) and how many entries
    actually landed inside the canvas.  Out-of-bounds entries are kept in the
    map so that resizing the canvas restores them.
    """
    if len(overrides) == 0:
        return image, 0

    height, width = image.shape[:2]
    top = max_value(bit_depth)
    applied = 0

    coords: list[tuple[int, int]] = []
    values: list[list[int]] = []
    for key, value in overrides.entries.items():
        parsed = parse_key(key)
        if parsed is None:
            continue
        x, y = parsed
        if not (0 <= x < width and 0 <= y < height):
            continue
        coords.append((x, y))
        values.append(value)

    if not coords:
        return image, 0

    xs = np.fromiter((c[0] for c in coords), dtype=np.int64, count=len(coords))
    ys = np.fromiter((c[1] for c in coords), dtype=np.int64, count=len(coords))

    if image.ndim == 3:
        matrix = np.zeros((len(coords), 3), dtype=np.int64)
        for row, value in enumerate(values):
            channels = list(value) + [0] * (3 - len(value))
            matrix[row] = [clamp_channel(c, bit_depth) for c in channels[:3]]
        image[ys, xs] = np.clip(matrix, 0, top).astype(np.uint16)
    else:
        flat = np.fromiter(
            (clamp_channel(v[0], bit_depth) for v in values),
            dtype=np.int64,
            count=len(values),
        )
        image[ys, xs] = np.clip(flat, 0, top).astype(np.uint16)

    applied = len(coords)
    return image, applied


def count_overrides(layers: Iterable[Any]) -> tuple[bool, int]:
    """Summarise overrides across the layer stack for the manifest.

    Returns ``(enabled, total_entries)`` where *enabled* is true when at least
    one visible ``pixel_edit`` layer has overrides switched on and non-empty.
    """
    enabled = False
    total = 0
    for layer in layers:
        if getattr(layer, "type", "") != "pixel_edit":
            continue
        params = getattr(layer, "params", {}) or {}
        payload = params.get("overrides") or {}
        try:
            count = int(payload.get("count", 0)) if isinstance(payload, dict) else 0
        except (TypeError, ValueError):
            count = 0
        if not count:
            count = len(payload.get("entries", {})) if isinstance(payload, dict) else 0
        if count:
            total += count
            if params.get("enabled", False) and getattr(layer, "visible", True):
                enabled = True
    return enabled, total
