"""Deterministic PNG writer.

Two capabilities Pillow does not provide:

* **16-bit RGB PNG** — Pillow can only write 16-bit greyscale (mode ``I;16``)
  and silently downsamples 16-bit RGB to 8-bit.
* **Python integer overflow** — the qrcode and other third-party libraries
  often trigger issues with Python's integer handling.

The writer emits only the chunks strictly required by the PNG specification;
no ``tEXt``, ``tIME``, ``pHYs`` or ``iCCP`` is ever written, so the output is
byte-for-byte reproducible for identical input.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path

import numpy as np
import numpy.typing as npt

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_COLOR_TYPE_GRAY = 0
_COLOR_TYPE_RGB = 2


def _chunk(tag: bytes, payload: bytes) -> bytes:
    return (
        struct.pack(">I", len(payload))
        + tag
        + payload
        + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
    )


def _row_bytes(
    array: npt.NDArray[np.uint16], bit_depth: int, scale_to_16: bool
) -> bytes:
    """Serialise one scanline with big-endian samples as the PNG spec requires."""
    if bit_depth == 8:
        return array.astype(np.uint8).tobytes()

    if not scale_to_16:
        # Right-aligned native values: a 10-bit 1023 stays 1023.
        return array.astype(">u2").tobytes()

    # MSB-aligned: shift native values up to the 16-bit range.
    shift = 16 - bit_depth
    scaled = (array.astype(np.uint32) << shift).astype(np.uint16)
    return scaled.astype(">u2").tobytes()


def write_png(
    path: Path,
    image: npt.NDArray[np.uint16],
    *,
    bit_depth: int,
    compress_level: int = 6,
    sixteen_bit_align: str = "native",
) -> int:
    """Write *image* as a PNG file and return the number of bytes written.

    *image* is ``(H, W)`` for greyscale or ``(H, W, 3)`` for RGB, holding
    native integer values in ``0 .. 2**bit_depth - 1``.
    """
    if image.ndim == 2:
        color_type = _COLOR_TYPE_GRAY
        channels = 1
        height, width = image.shape
        planes = [image]
    elif image.ndim == 3 and image.shape[2] == 3:
        color_type = _COLOR_TYPE_RGB
        channels = 3
        height, width = image.shape[:2]
        planes = [image[:, :, i] for i in range(3)]
    else:
        raise ValueError(f"unsupported image shape for PNG: {image.shape}")

    png_bit_depth = 8 if bit_depth <= 8 else 16
    scale_to_16 = png_bit_depth == 16 and sixteen_bit_align == "msb"

    header = struct.pack(
        ">IIBBBBB",
        width,
        height,
        png_bit_depth,
        color_type,
        0,  # compression method: deflate
        0,  # filter method: adaptive
        0,  # interlace: none
    )

    scanlines: list[bytes] = []
    for row in range(height):
        # Filter type 0 (None) keeps the encoder cheap and the output
        # deterministic; levels are honoured by the zlib stream.
        scanlines.append(b"\x00")
        if channels == 1:
            scanlines.append(_row_bytes(planes[0][row], bit_depth, scale_to_16))
        else:
            combined = np.stack([planes[c][row] for c in range(3)], axis=1)
            scanlines.append(_row_bytes(combined, bit_depth, scale_to_16))

    raw = b"".join(scanlines)
    level = max(0, min(9, int(compress_level)))
    compressor = zlib.compressobj(level, zlib.DEFLATED, 15, 8, zlib.Z_DEFAULT_STRATEGY)
    compressed = compressor.compress(raw) + compressor.flush()

    payload = (
        PNG_SIGNATURE
        + _chunk(b"IHDR", header)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return len(payload)
