"""Bit-depth arithmetic: clamping, quantisation and 16-bit packing.

All pixel values flowing through the pipeline are *native* integers in the
range ``0 .. (2**bit_depth - 1)``.  No scaling happens until export.

Decision Q2 (confirmed with the user): 10/12-bit values are written into a
16-bit PNG **right-aligned**, i.e. a 10-bit value of 1023 is stored as 1023,
not 65472.  This makes read-back assertions unambiguous.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

SUPPORTED_BIT_DEPTHS: tuple[int, ...] = (8, 10, 12, 16)

#: Sample widths Pillow can write directly.
PIL_8BIT = 8


def max_value(bit_depth: int) -> int:
    """Largest representable value for *bit_depth* (inclusive)."""
    if bit_depth not in SUPPORTED_BIT_DEPTHS:
        raise ValueError(f"unsupported bit depth: {bit_depth!r}")
    return (1 << bit_depth) - 1


def clamp(value: int, bit_depth: int) -> int:
    """Clamp an integer into ``0 .. max_value(bit_depth)``."""
    top = max_value(bit_depth)
    if value < 0:
        return 0
    if value > top:
        return top
    return value


def clamp_array(
    array: npt.NDArray[np.uint16], bit_depth: int
) -> npt.NDArray[np.uint16]:
    """Clamp a uint16 array in place onto the representable range."""
    top = max_value(bit_depth)
    if top >= 0xFFFF:
        return array
    np.clip(array, 0, top, out=array)
    return array


def dtype_for(bit_depth: int) -> npt.DTypeLike:
    """Container dtype used while the image is in flight.

    8-bit data still travels as uint16 so that every pattern generator can
    write into the same array type and blend modes never wrap around.
    """
    if bit_depth not in SUPPORTED_BIT_DEPTHS:
        raise ValueError(f"unsupported bit depth: {bit_depth!r}")
    return np.uint16


def parse_value(text: str, bit_depth: int) -> tuple[int, bool]:
    """Parse a user-entered grey value, accepting decimal or ``0x`` hex.

    Returns ``(value, was_clamped)``.  Raises :class:`ValueError` with a
    human-readable message when the text is not a number at all.
    """
    raw = text.strip()
    if not raw:
        raise ValueError("数值不能为空")

    lowered = raw.lower()
    try:
        if lowered.startswith("0x") or lowered.startswith("-0x"):
            value = int(raw, 16)
        else:
            value = int(raw, 10)
    except ValueError as exc:
        raise ValueError(f"无法解析数值 {raw!r}，请输入十进制或 0x 开头的十六进制") from exc

    top = max_value(bit_depth)
    if value < 0:
        return 0, True
    if value > top:
        return top, True
    return value, False


def format_value(value: int, bit_depth: int) -> str:
    """Format a grey value for display, including its hex equivalent."""
    width = (bit_depth + 3) // 4
    return f"{value} (0x{value:0{width}X})"


def to_normalized(array: npt.NDArray[np.uint16], bit_depth: int) -> npt.NDArray[np.float32]:
    """Map native integers onto ``[0.0, 1.0]`` without integer division loss."""
    top = float(max_value(bit_depth))
    return (array.astype(np.float32) / top).astype(np.float32)


def from_normalized(
    floats: npt.NDArray[np.float32], bit_depth: int
) -> npt.NDArray[np.uint16]:
    """Inverse of :func:`to_normalized`, rounded and clamped."""
    top = float(max_value(bit_depth))
    scaled = np.rint(np.clip(floats, 0.0, 1.0) * top)
    return scaled.astype(np.uint16)


def quantise_for_8bit(
    array: npt.NDArray[np.uint16], bit_depth: int
) -> npt.NDArray[np.uint8]:
    """Convert native values down to 8-bit.

    Uses an exact linear mapping ``round(v * 255 / (2**depth - 1))`` rather
    than a right shift, so the full native range maps onto the full 8-bit
    range.  A 10-bit 1023 becomes 255 and a 10-bit 0 stays 0; a plain
    ``>> 2`` would leave the top 8-bit codes unreachable.

    The mapping is monotonic and integer-exact (round-half-up), which keeps
    exported files reproducible byte for byte.
    """
    if bit_depth == 8:
        return np.clip(array, 0, 255).astype(np.uint8)
    if bit_depth not in SUPPORTED_BIT_DEPTHS:
        raise ValueError(f"unsupported bit depth: {bit_depth!r}")

    top = max_value(bit_depth)
    widened = array.astype(np.uint32)
    # +top//2 implements round-half-up in integer arithmetic.
    scaled = (widened * 255 + top // 2) // top
    return np.clip(scaled, 0, 255).astype(np.uint8)
