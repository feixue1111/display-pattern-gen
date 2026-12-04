"""End-to-end render pipeline shared by the GUI, the CLI and the tests.

The single entry point :func:`render_project` guarantees that what the
preview shows and what the exporter writes come from identical code.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from app.core.composite import composite
from app.core.config import ProjectConfig
from app.core.pixel_overrides import OverrideMap, apply_overrides
from app.utils.errors import AppError, ResourceLimitError

logger = logging.getLogger(__name__)

#: Hard ceiling on the estimated peak resident set for one render.
MEMORY_LIMIT_BYTES = 1536 * 1024 * 1024  # 1.5 GiB


@dataclass(frozen=True)
class RenderResult:
    image: npt.NDArray[np.uint16]
    logical_size: tuple[int, int]
    output_size: tuple[int, int]
    elapsed_s: float


def check_resource_limits(config: ProjectConfig) -> None:
    """Raise :class:`ResourceLimitError` before allocating anything huge."""
    estimated = config.estimated_memory_bytes()
    if estimated > MEMORY_LIMIT_BYTES:
        gib = estimated / (1024 ** 3)
        raise ResourceLimitError(
            f"该配置预计需要约 {gib:.2f} GB 内存，超过 1.5 GB 上限。"
        )
    ow, oh = config.output_size()
    if ow > 16384 or oh > 16384:
        raise ResourceLimitError(
            f"输出位图 {ow}×{oh} 超过单边 16384 像素上限。"
        )


def resolve_window_references(
    config: ProjectConfig,
) -> tuple[dict[str, tuple[tuple[int, int, int, int], ...]], list[str]]:
    """Resolve each rule layer's referenced Window layer into rectangles.

    ``window_ref`` points at another layer, which a pattern cannot see (it
    only receives a :class:`PatternContext`).  Resolving here keeps patterns
    headless-testable while letting the UI express "reuse that Window layer's
    box".

    Returns ``(by_layer_id, warnings)``.  A dangling reference resolves to an
    empty tuple, which makes the layer paint nothing — the confirmed behaviour
    for a broken reference (V1.5 Q3).
    """
    warnings: list[str] = []
    resolved: dict[str, tuple[tuple[int, int, int, int], ...]] = {}
    by_id = {layer.id: layer for layer in config.layers}

    for layer in config.layers:
        if layer.type != "rule_tile":
            continue
        params = layer.params or {}
        if str(params.get("window_source", "inline")) != "layer":
            continue

        reference = str(params.get("window_layer") or "").strip()
        if not reference:
            resolved[layer.id] = ()
            warnings.append(f"规律层 {layer.id}：未指定窗口图层引用。")
            continue

        target = by_id.get(reference)
        if target is None or target.type != "window":
            resolved[layer.id] = ()
            warnings.append(
                f"规律层 {layer.id}：引用的窗口图层 {reference!r} 不存在或不是窗口图案，"
                "本层将不绘制任何像素。"
            )
            continue
        # A referenced Window layer is a *template*: it supplies the rectangle
        # and is excluded from compositing, so it does not paint over the
        # tiled result.  Its own visibility is irrelevant.

        target_params = target.params or {}
        rects: list[tuple[int, int, int, int]] = [
            (
                int(target_params.get("x", 0)),
                int(target_params.get("y", 0)),
                int(target_params.get("w", 0)),
                int(target_params.get("h", 0)),
            )
        ]
        for extra in target_params.get("windows") or ():
            if isinstance(extra, list | tuple) and len(extra) >= 4:
                try:
                    x, y, w, h = (int(v) for v in extra[:4])
                    rects.append((x, y, w, h))
                except (TypeError, ValueError):
                    continue
        resolved[layer.id] = tuple(rects)

    return resolved, warnings


def referenced_window_layers(config: ProjectConfig) -> set[str]:
    """Layer ids used purely as window templates by a rule layer.

    These are skipped by the compositor: their job is to carry a rectangle,
    not to paint.
    """
    used: set[str] = set()
    for layer in config.layers:
        if layer.type != "rule_tile":
            continue
        params = layer.params or {}
        if str(params.get("window_source", "inline")) != "layer":
            continue
        reference = str(params.get("window_layer") or "").strip()
        if reference:
            used.add(reference)
    return used


def collect_overrides(
    config: ProjectConfig,
) -> tuple[OverrideMap, int]:
    """Merge every enabled ``pixel_edit`` layer's RGB override map.

    Overrides are an unconditional top-most replacement, so they are gathered
    here rather than participating in blending.  Layers are merged bottom-up,
    so an upper layer's entry wins for the same coordinate.
    """
    merged = OverrideMap()
    total = 0
    for layer in config.layers:
        if layer.type != "pixel_edit" or not layer.visible:
            continue
        params = layer.params or {}
        if not bool(params.get("enabled", False)):
            continue
        payload = params.get("overrides") or {}
        entries = OverrideMap.from_dict(
            payload,
            bit_depth=config.bit_depth,
            channels=3 if config.color_mode == "rgb" else 1,
        )
        if len(entries) == 0:
            continue
        merged.entries.update(entries.entries)
        total += len(entries)
    return merged, total


def render_logical(config: ProjectConfig) -> npt.NDArray[np.uint16]:
    """Render only the logical (pre-arrangement) image."""
    check_resource_limits(config)
    report = config.validate()
    if not report.ok:
        raise AppError(
            "工程配置存在错误，无法生成图像。",
            report.to_text(),
        )

    width = config.resolution.width
    height = config.resolution.height
    resolved_windows, warnings = resolve_window_references(config)
    for message in warnings:
        logger.warning("%s", message)

    # Window template layers carry rectangles; they must not paint.
    templates = referenced_window_layers(config)
    drawable = (
        [layer for layer in config.layers if layer.id not in templates]
        if templates
        else config.layers
    )

    started = time.perf_counter()
    image = composite(
        drawable,
        resolved_windows=resolved_windows,
        width=width,
        height=height,
        bit_depth=config.bit_depth,
        color_mode=config.color_mode,
        seed=config.random_seed,
    )
    logger.info(
        "rendered logical %dx%d bit_depth=%d mode=%s layers=%d seed=%d in %.3fs",
        width,
        height,
        config.bit_depth,
        config.color_mode,
        len(config.layers),
        config.random_seed,
        time.perf_counter() - started,
    )

    # Apply the per-pixel override map last: it is a top-most replacement,
    # deliberately outside the blend chain (V1.2, FR-C).
    overrides, declared = collect_overrides(config)
    if declared:
        image, applied = apply_overrides(
            image,
            overrides,
            bit_depth=config.bit_depth,
            color_mode=config.color_mode,
        )
        logger.info(
            "applied %d per-pixel overrides (%d declared)", applied, declared
        )

    return image


def render_project(config: ProjectConfig) -> RenderResult:
    """Render the full pipeline: logical image, then sub-pixel expansion.

    The arrangement step runs only when ``arrangement.enabled`` is set and the
    supersample factor is above 1.  With it disabled the output bitmap equals
    the logical resolution, which is the "pure pixel mode" of FR-3.
    """
    started = time.perf_counter()
    logical = render_logical(config)

    if config.arrangement.enabled and config.effective_supersample > 1:
        from app.core.arrangement.renderer import ArrangementRenderer, render_arrangement

        renderer = ArrangementRenderer.from_config(config)
        image = render_arrangement(
            logical,
            renderer.spec,
            renderer.supersample,
            mono_channel=config.arrangement.mono_channel,
        )
        logger.info(
            "arrangement applied: preset=%s s=%d -> %s",
            config.arrangement.preset,
            config.effective_supersample,
            (image.shape[1], image.shape[0]),
        )
    else:
        image = logical

    elapsed = time.perf_counter() - started
    return RenderResult(
        image=image,
        logical_size=(config.resolution.width, config.resolution.height),
        output_size=(image.shape[1], image.shape[0]),
        elapsed_s=elapsed,
    )
