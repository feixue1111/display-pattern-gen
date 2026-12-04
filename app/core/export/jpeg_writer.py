"""JPEG writer (8-bit RGB only)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image

from app.core.bitmath import quantise_for_8bit


def to_rgb8(
    image: npt.NDArray[np.uint16], *, bit_depth: int, color_mode: str
) -> npt.NDArray[np.uint8]:
    """Convert any pipeline image to the 8-bit RGB array JPEG requires."""
    eight = quantise_for_8bit(image, bit_depth)
    if eight.ndim == 2:
        return np.repeat(eight[:, :, None], 3, axis=2)
    if eight.ndim == 3 and eight.shape[2] == 3:
        return eight
    raise ValueError(f"unsupported image shape for JPEG: {eight.shape}")


def write_jpeg(
    path: Path,
    image: npt.NDArray[np.uint16],
    *,
    bit_depth: int,
    quality: int = 95,
    subsampling_444: bool = True,
) -> int:
    """Write *image* as a JPEG file and return the number of bytes written.

    ``subsampling_444=True`` disables chroma subsampling, which matters for
    panels where colour fringing on test patterns would be mistaken for a
    defect.
    """
    rgb = to_rgb8(image, bit_depth=bit_depth, color_mode="rgb")

    buffer = io.BytesIO()
    pil_image = Image.fromarray(rgb, mode="RGB")
    pil_image.save(
        buffer,
        format="JPEG",
        quality=max(1, min(100, int(quality))),
        subsampling=0 if subsampling_444 else 2,
        optimize=False,
        progressive=False,
        # Neither comment nor EXIF is written: the encoder is given no
        # metadata argument and Pillow omits both by default.
    )
    payload = buffer.getvalue()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return len(payload)
