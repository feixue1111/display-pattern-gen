"""Deterministic BMP writer.

Writes uncompressed 8-bit greyscale (with palette) or 24-bit BGR bottom-up
bitmaps — the two variants every driver board and image generator accepts.
No ICC profile, no colour-space block, no embedded thumbnail.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import numpy.typing as npt

from app.core.bitmath import quantise_for_8bit

FILE_HEADER_SIZE = 14
INFO_HEADER_SIZE = 40


def write_bmp(
    path: Path,
    image: npt.NDArray[np.uint16],
    *,
    bit_depth: int,
) -> int:
    """Write *image* as a BMP file and return the number of bytes written.

    8-bit greyscale input produces a palette-based BMP; RGB input produces
    24-bit BGR.
    """
    if bit_depth > 8:
        # Caller is expected to have confirmed the downgrade; we still
        # perform it safely here.
        eight = quantise_for_8bit(image, bit_depth)
    else:
        eight = np.clip(image, 0, 255).astype(np.uint8)

    if eight.ndim == 2:
        payload, header_extra = _grey_body(eight)
        bpp = 8
        palette_size = 256 * 4
    elif eight.ndim == 3 and eight.shape[2] == 3:
        payload, header_extra = _rgb_body(eight)
        bpp = 24
        palette_size = 0
    else:
        raise ValueError(f"unsupported image shape for BMP: {eight.shape}")

    height, width = eight.shape[:2]
    stride = (width + 3) // 4 * 4 if bpp == 8 else (width * 3 + 3) // 4 * 4

    pixel_bytes = stride * height
    offset = FILE_HEADER_SIZE + INFO_HEADER_SIZE + palette_size
    file_size = offset + pixel_bytes

    file_header = struct.pack(
        "<2sIHHI",
        b"BM",
        file_size,
        0,
        0,
        offset,
    )
    info_header = struct.pack(
        "<IiiHHIIiiII",
        INFO_HEADER_SIZE,
        width,
        height,  # positive height → bottom-up rows
        1,
        bpp,
        0,  # BI_RGB, no compression
        pixel_bytes,
        2835,  # 72 DPI horizontally (2835 pixels per metre)
        2835,  # 72 DPI vertically
        256 if bpp == 8 else 0,
        0,
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        handle.write(file_header)
        handle.write(info_header)
        handle.write(header_extra)
        handle.write(payload)
    return file_size


def _grey_body(image: npt.NDArray[np.uint8]) -> tuple[bytes, bytes]:
    """Return (pixel data, palette) for an 8-bit greyscale BMP."""
    height, width = image.shape
    stride = ((width + 3) // 4) * 4
    padding = stride - width

    # BMP rows are stored bottom-up.
    flipped = image[::-1]
    if padding:
        pad = np.zeros((height, padding), dtype=np.uint8)
        flipped = np.hstack([flipped, pad])
    payload = flipped.tobytes()

    # Greyscale palette: B, G, R, reserved for each of the 256 levels.
    palette = bytearray()
    for level in range(256):
        palette += bytes((level, level, level, 0))
    return payload, bytes(palette)


def _rgb_body(image: npt.NDArray[np.uint8]) -> tuple[bytes, bytes]:
    """Return (pixel data, empty) for a 24-bit BGR BMP."""
    height, width = image.shape[:2]
    stride = ((width * 3 + 3) // 4) * 4
    padding = stride - width * 3

    flipped = image[::-1]
    # BGR order, not RGB.
    bgr = flipped[:, :, ::-1]
    if padding:
        pad = np.zeros((height, padding), dtype=np.uint8)
        bgr = np.hstack([bgr.reshape(height, width * 3), pad])
    else:
        bgr = bgr.reshape(height, width * 3)
    return bgr.tobytes(), b""
