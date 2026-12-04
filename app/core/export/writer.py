"""Export orchestration: format dispatch, downgrade planning, progress."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from app.core.bitmath import max_value
from app.core.export import bmp_writer, jpeg_writer, png_writer
from app.utils.errors import ExportError, PipelineCancelled

logger = logging.getLogger(__name__)

ProgressFn = Callable[[float, str], None]
CancelFn = Callable[[], bool]


@dataclass(frozen=True)
class ExportJob:
    image: npt.NDArray[np.uint16]
    out_dir: Path
    base_name: str
    bit_depth: int
    color_mode: str
    formats: tuple[str, ...]
    jpeg_quality: int = 95
    png_compress: int = 6
    sixteen_bit_align: str = "native"
    jpeg_444: bool = True


@dataclass(frozen=True)
class ExportResult:
    path: Path
    format: str
    bytes_written: int
    elapsed_s: float


def plan_downgrades(
    *, bit_depth: int, color_mode: str, formats: Sequence[str]
) -> list[str]:
    """Human-readable notices for conversions the chosen formats force.

    Returns an empty list when nothing needs confirming.
    """
    notices: list[str] = []
    for fmt in formats:
        if fmt == "bmp" and bit_depth > 8:
            notices.append(
                f"BMP 仅支持 8bit 灰度或 24bit RGB；"
                f"当前为 {bit_depth}bit，将线性降级到 8bit（或改用 PNG 保留高位深）。"
            )
        if fmt == "bmp" and color_mode == "rgb" and bit_depth > 8:
            notices.append("BMP 的 RGB 输出固定为 24bit（每通道 8bit）。")
        if fmt == "jpg":
            if bit_depth > 8:
                notices.append(
                    f"JPG 仅支持 8bit RGB；当前为 {bit_depth}bit，将转换为 8bit RGB。"
                )
            elif color_mode == "gray":
                notices.append("JPG 仅支持 RGB；灰度图将转换为 8bit RGB。")
    # De-duplicate while preserving order.
    seen: set[str] = set()
    unique: list[str] = []
    for notice in notices:
        if notice not in seen:
            seen.add(notice)
            unique.append(notice)
    return unique


def export(job: ExportJob, *, progress: ProgressFn | None = None,
           cancel: CancelFn | None = None) -> list[ExportResult]:
    """Write one image in every requested format.

    Raises :class:`~app.utils.errors.PipelineCancelled` when *cancel* returns
    True, and :class:`~app.utils.errors.ExportError` when a write fails.
    """
    if not job.formats:
        raise ExportError("没有选择导出格式。", "至少勾选 PNG、BMP 或 JPG 中的一项。")

    _validate_values(job.image, job.bit_depth)

    try:
        job.out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ExportError(
            f"无法创建输出目录：{job.out_dir}",
            "检查路径是否有写权限，或改选其他目录。",
        ) from exc

    results: list[ExportResult] = []
    total = len(job.formats)

    for position, fmt in enumerate(job.formats):
        if cancel is not None and cancel():
            raise PipelineCancelled()
        if progress is not None:
            progress(position / total, f"正在导出 {fmt.upper()}…")

        started = time.perf_counter()
        target = job.out_dir / f"{job.base_name}.{_extension(fmt)}"
        try:
            if fmt == "png":
                written = png_writer.write_png(
                    target,
                    job.image,
                    bit_depth=job.bit_depth,
                    compress_level=job.png_compress,
                    sixteen_bit_align=job.sixteen_bit_align,
                )
            elif fmt == "bmp":
                written = bmp_writer.write_bmp(
                    target, job.image, bit_depth=job.bit_depth
                )
            elif fmt == "jpg":
                written = jpeg_writer.write_jpeg(
                    target,
                    job.image,
                    bit_depth=job.bit_depth,
                    quality=job.jpeg_quality,
                    subsampling_444=job.jpeg_444,
                )
            else:
                raise ExportError(
                    f"不支持的导出格式：{fmt}",
                    "可选格式为 png、bmp、jpg。",
                )
        except OSError as exc:
            raise ExportError(
                f"写入文件失败：{target}\n{exc}",
                "检查磁盘空间和目录写权限，路径中不要包含非法字符。",
            ) from exc

        elapsed = time.perf_counter() - started
        logger.info(
            "exported %s format=%s bytes=%d elapsed=%.3fs bit_depth=%d",
            target,
            fmt,
            written,
            elapsed,
            job.bit_depth,
        )
        results.append(
            ExportResult(
                path=target,
                format=fmt,
                bytes_written=written,
                elapsed_s=elapsed,
            )
        )

    if progress is not None:
        progress(1.0, "导出完成")
    return results


def _extension(fmt: str) -> str:
    return {"jpg": "jpg"}.get(fmt, fmt)


def _validate_values(image: npt.NDArray[np.uint16], bit_depth: int) -> None:
    """Guard against silently exporting out-of-range values."""
    if image.size == 0:
        raise ExportError("图像为空，无法导出。", "检查分辨率设置是否有效。")
    top = max_value(bit_depth)
    if image.max() > top:
        # Clamp rather than fail: a pattern bug should not destroy an export,
        # but it must be visible in the log.
        logger.warning(
            "image max %d exceeds bit depth %d max %d; clamping",
            int(image.max()),
            bit_depth,
            top,
        )
        np.clip(image, 0, top, out=image)
