"""manifest.csv generation and batch export orchestration (FR-5, M5).

A batch is a list of parameter variations; each variation produces its own
project configuration, which is rendered and exported through the normal
pipeline.  The manifest records every parameter needed to reproduce each file.
"""

from __future__ import annotations

import csv
import itertools
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import ProjectConfig
from app.core.export.filename import build_filename
from app.core.export.writer import ExportJob, ExportResult, export
from app.core.patch import Patch
from app.core.pipeline import render_project
from app.utils.errors import AppError, PipelineCancelled

logger = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]

MANIFEST_NAME = "manifest.csv"

#: Columns written for every exported file.  The rule-layer columns are
#: present for every row; they are empty when the project has no rule layer.
MANIFEST_COLUMNS: tuple[str, ...] = (
    "index",
    "filename",
    "format",
    "bytes",
    "elapsed_s",
    "pattern",
    "layers",
    "resolution_w",
    "resolution_h",
    "output_w",
    "output_h",
    "bit_depth",
    "color_mode",
    "random_seed",
    "schema_version",
    "rule_layer_name",
    "patch_w",
    "patch_h",
    "tile_mode",
    "offset_pattern",
    "offset_x",
    "offset_y",
    "scale",
    "rotation",
    "randomize",
    "jitter_amplitude",
    "jitter_position",
    "batch_parameter",
    "batch_value",
    "pixel_edit_enabled",
    "pixel_edit_count",
    "tile_scope",
    "window_ref",
    "window_count",
    "tile_origin",
    "patch_mode",
    "window_content_mode",
    "window_w",
    "window_h",
    "window_rgb",
    "window_pixel_count",
    "window_tile_enabled",
    "window_tile_target",
    "window_tile_origin",
    "window_tile_mode",
    "sha256",
)


@dataclass
class BatchVariant:
    """One point in the parameter sweep."""

    #: Human-readable label recorded in the manifest, e.g. "value=128".
    label: str
    #: Layer parameter overrides applied to the first matching layer.
    layer_params: dict[str, Any] = field(default_factory=dict)
    #: Full replacement config; when set, layer_params is ignored.
    config: ProjectConfig | None = None


@dataclass
class BatchResult:
    files: list[ExportResult] = field(default_factory=list)
    manifest_path: Path | None = None
    elapsed_s: float = 0.0
    errors: list[str] = field(default_factory=list)


def window_scope_summary(config: ProjectConfig) -> dict[str, Any]:
    """Window-scope columns for the manifest (V1.5, FR-W7)."""
    summary: dict[str, Any] = {
        "tile_scope": "",
        "window_ref": "",
        "window_count": 0,
        "tile_origin": "",
        "patch_mode": "",
    }
    for layer in config.layers:
        if layer.type != "rule_tile":
            continue
        params = layer.params or {}
        summary["tile_scope"] = str(params.get("tile_scope", "canvas"))
        summary["tile_origin"] = str(params.get("tile_origin", "window"))

        source = str(params.get("window_source", "inline"))
        if source == "layer":
            summary["window_ref"] = str(params.get("window_layer", ""))
            summary["window_count"] = 1
        else:
            count = 1
            extra = params.get("window_list") or ()
            if isinstance(extra, list | tuple):
                count += len(extra)
            summary["window_count"] = count if summary["tile_scope"] == "window" else 0
        if summary["tile_scope"] != "window":
            summary["window_count"] = 0

        payload = params.get("patch") or {}
        try:
            channels = int(payload.get("channels", 1))
        except (TypeError, ValueError):
            channels = 1
        summary["patch_mode"] = "rgb" if channels == 3 else "gray"
        break
    return summary


def window_content_summary(config: ProjectConfig) -> dict[str, Any]:
    """Window-pattern content and tiling columns (V1.6, FR-X6)."""
    summary: dict[str, Any] = {
        "window_content_mode": "",
        "window_w": "",
        "window_h": "",
        "window_rgb": "",
        "window_pixel_count": "",
        "window_tile_enabled": "",
        "window_tile_target": "",
        "window_tile_origin": "",
        "window_tile_mode": "",
    }
    for layer in config.layers:
        if layer.type != "window":
            continue
        params = layer.params or {}
        mode = str(params.get("content_mode", "const"))
        summary["window_content_mode"] = mode
        summary["window_w"] = int(params.get("w", 0)) if params.get("w") is not None else 0
        summary["window_h"] = int(params.get("h", 0)) if params.get("h") is not None else 0
        summary["window_rgb"] = (
            f"{params.get('solid_r', 0)},{params.get('solid_g', 0)},{params.get('solid_b', 0)}"
            if mode == "const" else ""
        )
        payload = params.get("pixel_overrides") or {}
        count = payload.get("count", 0) if isinstance(payload, dict) else 0
        summary["window_pixel_count"] = int(count) if mode == "pixel_edit" else ""
        summary["window_tile_enabled"] = int(bool(params.get("tile_enabled", False)))
        if params.get("tile_enabled"):
            summary["window_tile_target"] = str(params.get("tile_target", "window_only"))
            summary["window_tile_origin"] = str(params.get("tile_origin", "window"))
            summary["window_tile_mode"] = str(params.get("tile_mode", "repeat"))
        break
    return summary


def rule_layer_summary(config: ProjectConfig) -> dict[str, Any]:
    """Extract the rule-layer columns for the manifest."""
    summary: dict[str, Any] = {
        "rule_layer_name": "",
        "patch_w": "",
        "patch_h": "",
        "tile_mode": "",
        "offset_pattern": "",
        "offset_x": "",
        "offset_y": "",
        "scale": "",
        "rotation": "",
        "randomize": "",
        "jitter_amplitude": "",
        "jitter_position": "",
    }

    for layer in config.layers:
        if layer.type != "rule_tile":
            continue
        params = layer.params or {}
        summary["rule_layer_name"] = layer.id
        payload = params.get("patch") or {}
        try:
            summary["patch_w"] = int(payload.get("w", ""))
            summary["patch_h"] = int(payload.get("h", ""))
        except (TypeError, ValueError):
            pass
        for key in (
            "tile_mode",
            "offset_pattern",
            "offset_x",
            "offset_y",
            "scale",
            "rotation",
            "randomize",
            "jitter_amplitude",
            "jitter_position",
        ):
            value = params.get(key, "")
            summary[key] = value if not isinstance(value, bool) else int(value)
        break  # only the first rule layer is summarised
    return summary


def build_manifest_row(
    config: ProjectConfig,
    result: ExportResult,
    *,
    index: int,
    variant: BatchVariant | None = None,
    digest: str = "",
) -> dict[str, Any]:
    """Build one manifest row."""
    output_w, output_h = config.output_size()
    pattern_id = next(
        (layer.type for layer in config.layers if layer.visible), "solid"
    )
    row: dict[str, Any] = {
        "index": index,
        "filename": result.path.name,
        "format": result.format,
        "bytes": result.bytes_written,
        "elapsed_s": f"{result.elapsed_s:.4f}",
        "pattern": pattern_id,
        "layers": len(config.layers),
        "resolution_w": config.resolution.width,
        "resolution_h": config.resolution.height,
        "output_w": output_w,
        "output_h": output_h,
        "bit_depth": config.bit_depth,
        "color_mode": config.color_mode,
        "random_seed": config.random_seed,
        "schema_version": config.schema_version,
        "batch_parameter": variant.label if variant else "",
        "batch_value": "",
        "sha256": digest,
    }
    if variant and "=" in variant.label:
        name, _, value = variant.label.partition("=")
        row["batch_parameter"] = name
        row["batch_value"] = value
    row.update(rule_layer_summary(config))

    # V1.2: per-pixel RGB editing summary (FR-D).
    from app.core.pixel_overrides import count_overrides

    edit_enabled, edit_count = count_overrides(config.layers)
    row["pixel_edit_enabled"] = int(edit_enabled)
    row["pixel_edit_count"] = edit_count

    # V1.5: window-scope summary.
    row.update(window_scope_summary(config))
    # V1.6: Window pattern content/tiling summary.
    row.update(window_content_summary(config))
    return row


def write_manifest(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    """Write rows to a CSV file with a stable column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=list(MANIFEST_COLUMNS), extrasaction="ignore"
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def expand_variants(
    base: ProjectConfig, sweep: dict[str, Sequence[Any]]
) -> list[BatchVariant]:
    """Cartesian product of a parameter sweep into concrete variants."""
    if not sweep:
        return [BatchVariant(label="")]
    keys = list(sweep)
    variants: list[BatchVariant] = []
    for combination in itertools.product(*(sweep[key] for key in keys)):
        overrides = dict(zip(keys, combination, strict=True))
        label = ",".join(f"{key}={value}" for key, value in overrides.items())
        variants.append(
            BatchVariant(label=label, layer_params=overrides)
        )
    return variants


def _apply_variant(base: ProjectConfig, variant: BatchVariant) -> ProjectConfig:
    """Produce a concrete config for one variant."""
    if variant.config is not None:
        return variant.config.clone()

    config = base.clone()
    if variant.layer_params and config.layers:
        config.layers[0].params.update(variant.layer_params)
    return config


def run_batch(
    base: ProjectConfig,
    variants: Sequence[BatchVariant],
    out_dir: Path,
    *,
    progress: ProgressFn | None = None,
    cancel: CancelFn | None = None,
) -> BatchResult:
    """Render and export every variant, then write the manifest."""
    started = time.perf_counter()
    result = BatchResult()
    rows: list[dict[str, Any]] = []
    total = max(1, len(variants))
    written_index = 0

    for position, variant in enumerate(variants):
        if cancel is not None and cancel():
            raise PipelineCancelled()
        if progress is not None:
            progress(position / total, f"批量导出 {position + 1}/{total}…")

        config = _apply_variant(base, variant)
        try:
            rendered = render_project(config)
        except AppError as exc:
            message = f"[{variant.label or position}] {exc.message}"
            logger.warning("batch render failed: %s", message)
            result.errors.append(message)
            continue

        written_index += 1
        base_name = build_filename(
            config.export.filename_template,
            pattern=next(
                (layer.type for layer in config.layers if layer.visible), "solid"
            ),
            width=config.resolution.width,
            height=config.resolution.height,
            bit_depth=config.bit_depth,
            index=written_index,
            seed=config.random_seed,
        )

        job = ExportJob(
            image=rendered.image,
            out_dir=out_dir,
            base_name=base_name,
            bit_depth=config.bit_depth,
            color_mode=config.color_mode,
            formats=tuple(config.export.formats),
            jpeg_quality=config.export.jpeg_quality,
            png_compress=config.export.png_compress,
            sixteen_bit_align=config.export.sixteen_bit_align,
        )
        try:
            exported = export(job, cancel=cancel)
        except AppError as exc:
            logger.warning("batch export failed: %s", exc.message)
            result.errors.append(f"[{variant.label or position}] {exc.message}")
            continue

        for item in exported:
            result.files.append(item)
            digest = _digest(item.path)
            rows.append(
                build_manifest_row(
                    config, item, index=written_index, variant=variant, digest=digest
                )
            )

    if progress is not None:
        progress(1.0, "写入 manifest…")

    if rows:
        result.manifest_path = write_manifest(out_dir / MANIFEST_NAME, rows)

    result.elapsed_s = time.perf_counter() - started
    logger.info(
        "batch complete: %d files, %d errors, manifest=%s, %.3fs",
        len(result.files),
        len(result.errors),
        result.manifest_path,
        result.elapsed_s,
    )
    return result


def _digest(path: Path) -> str:
    import hashlib

    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return ""


def patch_summary(patch: Patch) -> str:
    """Short human-readable description used in logs and the UI."""
    return f"{patch.width}×{patch.height}×{patch.channels} ({patch.source})"
