"""Layer stack compositor (FR-4, layer stack requirement).

Layers are evaluated bottom-to-top.  Every blend mode operates on native
integer values; results are clamped to the bit-depth range after each step so
that no intermediate overflow can leak into the output.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from app.core.bitmath import clamp_array, max_value
from app.core.config import LayerConfig
from app.core.patterns.base import PatternContext, get_pattern

logger = logging.getLogger(__name__)


def composite(
    layers: Sequence[LayerConfig],
    *,
    width: int,
    height: int,
    bit_depth: int,
    color_mode: str,
    seed: int,
    progress: object | None = None,
    resolved_windows: dict[str, tuple[tuple[int, int, int, int], ...]] | None = None,
) -> npt.NDArray[np.uint16]:
    """Evaluate the layer stack and return the composited logical image.

    *resolved_windows* maps a rule layer's id to the rectangles it references,
    so window scope can be resolved without the pattern reaching into the
    stack (V1.5).
    """
    rng = np.random.default_rng(seed)
    base_ctx = PatternContext(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_mode=color_mode,
        rng=rng,
        seed=seed,
    )

    result: npt.NDArray[np.uint16]
    if color_mode == "rgb":
        result = np.zeros((height, width, 3), dtype=np.uint16)
    else:
        result = np.zeros((height, width), dtype=np.uint16)

    started = False
    for layer in layers:
        if not layer.visible:
            continue
        # A pixel_edit layer with overrides enabled is not a painter: its
        # content is an unconditional top-most replacement applied after the
        # stack is composited (V1.2, FR-C).  Skipping it here is what lets the
        # layers *below* show through everywhere it does not override.
        if _is_override_only(layer):
            continue
        pattern_cls = get_pattern(layer.type)
        rects = (resolved_windows or {}).get(layer.id, ())
        ctx = (
            base_ctx
            if not rects
            else PatternContext(
                width=width,
                height=height,
                bit_depth=bit_depth,
                color_mode=color_mode,
                rng=base_ctx.rng,
                seed=seed,
                resolved_windows=rects,
            )
        )
        instance = pattern_cls(layer.params)
        image = instance.generate(ctx)
        image = _fit_shape(image, height, width, color_mode, bit_depth)

        # Window scoping: a layer may expose a mask saying where it is allowed
        # to contribute.  Outside the mask the layer is skipped entirely, so
        # the layers beneath show through (V1.5, FR-W5).
        mask = instance.coverage_mask(ctx)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (height, width):
                logger.warning(
                    "coverage mask %s does not match canvas (%d, %d); ignoring",
                    mask.shape,
                    height,
                    width,
                )
                mask = None

        if not started:
            if mask is None:
                result = image.copy()
            else:
                result = np.zeros_like(image)
                result[mask] = image[mask]
            started = True
            continue

        if mask is None:
            result = _blend(result, image, layer.blend, bit_depth)
        else:
            blended = _blend(result, image, layer.blend, bit_depth)
            result[mask] = blended[mask]

    if not started:
        # Nothing visible: return black rather than an uninitialised buffer.
        return result

    return clamp_array(result, bit_depth)


def _is_override_only(layer: LayerConfig) -> bool:
    """True when a layer contributes solely through the override map.

    A ``pixel_edit`` layer either paints a sparse paint map (the grey-scale
    editor's output) or feeds the project-wide RGB override table.  In the
    latter case — and whenever the RGB editor is off — it must not paint
    anything, or its background fill would hide the layers beneath it.
    """
    if layer.type != "pixel_edit":
        return False
    params = layer.params or {}
    if bool(params.get("enabled", False)):
        payload = params.get("overrides") or {}
        try:
            if int(payload.get("count", 0)) > 0 or bool(payload.get("data")):
                return True
        except (TypeError, ValueError):
            return True
    # No overrides in play: skip when the grey paint map is also empty.
    return not bool(params.get("paint"))


def _fit_shape(
    image: npt.NDArray[np.uint16], height: int, width: int, color_mode: str, bit_depth: int
) -> npt.NDArray[np.uint16]:
    """Coerce a generator's output to the canvas shape and colour mode."""
    if image.ndim == 2 and color_mode == "rgb":
        image = np.repeat(image[:, :, None], 3, axis=2)
    elif image.ndim == 3 and color_mode == "gray":
        # Collapse to luminance using integer weights 77/150/29 (≈ BT.601).
        weights = np.array([77, 150, 29], dtype=np.uint32)
        grey = (image.astype(np.uint32) * weights).sum(axis=2) // 256
        image = grey.astype(np.uint16)

    if image.shape[0] != height or image.shape[1] != width:
        # Generators are contracted to fill the canvas; a mismatch is a bug,
        # but we degrade gracefully instead of crashing the UI.
        logger.warning(
            "pattern produced %s, expected (%d, %d); resizing",
            image.shape,
            height,
            width,
        )
        image = _resize_nearest(image, height, width)

    return clamp_array(image, bit_depth)


def _resize_nearest(
    image: npt.NDArray[np.uint16], height: int, width: int
) -> npt.NDArray[np.uint16]:
    src_h, src_w = image.shape[:2]
    if src_h == 0 or src_w == 0:
        if image.ndim == 3:
            return np.zeros((height, width, image.shape[2]), dtype=np.uint16)
        return np.zeros((height, width), dtype=np.uint16)
    ys = (np.arange(height, dtype=np.int64) * src_h) // max(1, height)
    xs = (np.arange(width, dtype=np.int64) * src_w) // max(1, width)
    return image[ys][:, xs].astype(np.uint16)


def _blend(
    base: npt.NDArray[np.uint16],
    top: npt.NDArray[np.uint16],
    mode: str,
    bit_depth: int,
) -> npt.NDArray[np.uint16]:
    """Combine two layers with the requested blend mode."""
    if mode == "over":
        # "over" means the top layer replaces the base wholesale.  Patterns
        # that should only paint part of the canvas express that by carrying
        # transparent pixels; since our pipeline has no alpha channel, a
        # pattern's own black is a real value.  Callers wanting additive
        # stacking use "add"/"max".
        return top
    if mode == "add":
        summed = base.astype(np.uint32) + top.astype(np.uint32)
        return np.clip(summed, 0, max_value(bit_depth)).astype(np.uint16)
    if mode == "max":
        return np.maximum(base, top)
    if mode == "min":
        return np.minimum(base, top)
    raise ValueError(f"unknown blend mode: {mode!r}")
