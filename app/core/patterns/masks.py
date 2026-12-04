"""Vectorised mask helpers shared by the pattern generators.

Every function here is O(H·W) with no Python-level per-pixel loop.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt


def coordinate_grids(
    width: int, height: int
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Return ``(x, y)`` index grids of shape ``(height, width)``.

    ``x`` varies along the horizontal axis and ``y`` along the vertical, both
    zero-based from the top-left.
    """
    xs = np.arange(width, dtype=np.int32)[None, :]
    ys = np.arange(height, dtype=np.int32)[:, None]
    return np.broadcast_to(xs, (height, width)), np.broadcast_to(
        ys, (height, width)
    )


def checker_mask(
    width: int, height: int, cell_w: int, cell_h: int, phase: int = 0
) -> npt.NDArray[np.bool_]:
    """Boolean mask that is True on alternating cells of a ``cell_w×cell_h`` grid."""
    if cell_w <= 0 or cell_h <= 0:
        raise ValueError("cell size must be positive")
    x, y = coordinate_grids(width, height)
    parity = ((x // cell_w) + (y // cell_h) + phase) & 1
    return (parity != 0).astype(np.bool_)


def bar_values(
    width: int,
    height: int,
    period: int,
    duty: float,
    phase: int,
    vertical: bool,
) -> npt.NDArray[np.bool_]:
    """Mask True on the "on" portion of a repeating bar pattern.

    *period* is the full cycle length in pixels, *duty* the fraction of the
    cycle that is "on" (0–1), *phase* a pixel offset, *vertical* selects
    vertical bars (varying along x) when True.
    """
    if period <= 0:
        raise ValueError("period must be positive")
    if not (0.0 <= duty <= 1.0):
        raise ValueError("duty must be within 0..1")
    x, y = coordinate_grids(width, height)
    axis = x if vertical else y
    on_length = max(1, int(round(period * duty)))
    return (((axis + phase) % period) < on_length).astype(np.bool_)


def coordinate_mask(
    width: int,
    height: int,
    xs: npt.ArrayLike,
    ys: npt.ArrayLike,
    cross: bool = False,
) -> npt.NDArray[np.bool_]:
    """Mask with True at the given pixel coordinates.

    When *cross* is True a 3×3 plus-shape is marked around each coordinate
    instead of a single pixel (FR-4.10 defect shape "cross").
    """
    xa: npt.NDArray[np.int64] = np.asarray(xs, dtype=np.int64).ravel()
    ya: npt.NDArray[np.int64] = np.asarray(ys, dtype=np.int64).ravel()
    mask = np.zeros((height, width), dtype=np.bool_)
    if xa.size == 0 or ya.size == 0:
        return mask
    count = min(xa.size, ya.size)
    xa, ya = xa[:count], ya[:count]

    valid = (xa >= 0) & (xa < width) & (ya >= 0) & (ya < height)
    xa, ya = xa[valid], ya[valid]
    if xa.size == 0:
        return mask

    mask[ya, xa] = True
    if cross:
        # Horizontal and vertical arms, one pixel each side, clipped.
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cx, cy = xa + dx, ya + dy
            keep = (cx >= 0) & (cx < width) & (cy >= 0) & (cy < height)
            mask[cy[keep], cx[keep]] = True
    return mask


def block_mask(
    width: int, height: int, x0: int, y0: int, w: int, h: int
) -> npt.NDArray[np.bool_]:
    """Rectangular region mask, clipped to the canvas."""
    mask = np.zeros((height, width), dtype=np.bool_)
    xa, xb = max(0, x0), min(width, x0 + max(0, w))
    ya, yb = max(0, y0), min(height, y0 + max(0, h))
    if xa < xb and ya < yb:
        mask[ya:yb, xa:xb] = True
    return mask


def ramp_axis(
    width: int, height: int, *, horizontal: bool, lo: float = 0.0, hi: float = 1.0
) -> npt.NDArray[np.float32]:
    """Linear ramp of shape ``(height, width)`` along one axis.

    The ramp spans ``[lo, hi]`` inclusive across the *entire* extent, so the
    first pixel is exactly ``lo`` and the last exactly ``hi``.  A one-pixel
    axis yields constant ``lo``.
    """
    if horizontal:
        n = width
        base = np.linspace(lo, hi, n, dtype=np.float32)[None, :]
        return np.broadcast_to(base, (height, width)).copy()
    n = height
    base = np.linspace(lo, hi, n, dtype=np.float32)[:, None]
    return np.broadcast_to(base, (height, width)).copy()


def radial_ramp(
    width: int, height: int, *, cx: float, cy: float, lo: float = 0.0, hi: float = 1.0
) -> npt.NDArray[np.float32]:
    """Distance ramp normalised to the farthest canvas corner from (cx, cy)."""
    x, y = coordinate_grids(width, height)
    dx = x.astype(np.float32) - np.float32(cx)
    dy = y.astype(np.float32) - np.float32(cy)
    dist = np.sqrt(dx * dx + dy * dy)

    corners_x = (0.0, float(width - 1))
    corners_y = (0.0, float(height - 1))
    max_dist = max(
        float(np.hypot(cx - cxx, cy - cyy))
        for cxx in corners_x
        for cyy in corners_y
    )
    if max_dist <= 0.0:
        return np.full((height, width), lo, dtype=np.float32)

    normalised = np.clip(dist / max_dist, 0.0, 1.0)
    return (lo + (hi - lo) * normalised).astype(np.float32)


def step_index(
    width: int, height: int, steps: int, *, horizontal: bool
) -> npt.NDArray[np.int32]:
    """Index of the grey step each pixel falls into (0 .. steps-1)."""
    if steps <= 0:
        raise ValueError("steps must be positive")
    n = width if horizontal else height
    positions = np.arange(n, dtype=np.int64)
    # Pixel p belongs to step floor(p * steps / n), bounded by steps-1.
    idx = (positions * steps) // max(1, n)
    idx = np.clip(idx, 0, steps - 1).astype(np.int32)
    if horizontal:
        return np.broadcast_to(idx[None, :], (height, width))
    return np.broadcast_to(idx[:, None], (height, width))


def step_values(
    start: float, stop: float, steps: int, distribution: str, gamma: float
) -> npt.NDArray[np.float32]:
    """Values for each grey step according to the requested distribution.

    *linear*  — evenly spaced from *start* to *stop*.
    *log*     — evenly spaced in the log domain; both ends must be > 0.
    *gamma*   — linear positions raised to *gamma*, scaled to the range.
    """
    if steps <= 0:
        raise ValueError("steps must be positive")
    if steps == 1:
        return np.array([start], dtype=np.float32)

    if distribution == "linear":
        return np.linspace(start, stop, steps, dtype=np.float32)

    if distribution == "log":
        lo = max(float(start), 1e-6)
        hi = max(float(stop), 1e-6)
        if lo <= 0.0 or hi <= 0.0:
            lo = max(lo, 1e-6)
        if hi < lo:
            lo, hi = hi, lo
        values = np.geomspace(lo, hi, steps, dtype=np.float32)
        if stop < start:
            values = values[::-1].copy()
        return values

    if distribution == "gamma":
        g = max(float(gamma), 1e-6)
        positions = np.linspace(0.0, 1.0, steps, dtype=np.float32) ** g
        return (start + (stop - start) * positions).astype(np.float32)

    raise ValueError(f"unknown distribution: {distribution!r}")
