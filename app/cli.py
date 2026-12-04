"""Command line entry point.

Usage examples::

    python -m app --project proj.json --export
    python -m app --project proj.json --export --out D:\\out
    python -m app --check proj.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from app.core.config import ProjectConfig
from app.core.export.filename import build_filename
from app.core.export.writer import ExportJob, export, plan_downgrades
from app.core.pipeline import render_project
from app.io.project_io import load_project
from app.utils.errors import AppError
from app.utils.logging_setup import setup_logging


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app",
        description="Display Test Pattern Generator (headless / batch mode)",
    )
    parser.add_argument(
        "--project", "-p", type=Path, help="path to a .json project file"
    )
    parser.add_argument(
        "--export", "-e", action="store_true", help="render and export the project"
    )
    parser.add_argument(
        "--out", "-o", type=Path, help="override the project's output directory"
    )
    parser.add_argument(
        "--check", action="store_true", help="validate the project and exit"
    )
    parser.add_argument(
        "--dump", action="store_true", help="print the normalised project as JSON"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="enable debug logging"
    )
    parser.add_argument(
        "--version", action="version", version="display-pattern-gen 1.9.1"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    import logging

    setup_logging(level=logging.DEBUG if args.verbose else logging.INFO)

    if not args.project:
        parser.error("需要 --project 参数")

    try:
        config = load_project(args.project)
    except AppError as exc:
        print(f"错误：{exc.user_text()}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"错误：无法读取工程文件：{exc}", file=sys.stderr)
        return 2

    report = config.validate()
    if args.check or args.dump:
        if report.issues:
            print(report.to_text())
        if args.dump:
            import json

            print(json.dumps(config.to_dict(), ensure_ascii=False, indent=2))
        return 0 if report.ok else 1

    if not report.ok:
        print(f"工程校验失败：\n{report.to_text()}", file=sys.stderr)
        return 1

    if not args.export:
        parser.error("需要 --export、--check 或 --dump 之一")

    return _run_export(config, args.out)


def _run_export(config: ProjectConfig, out_override: Path | None) -> int:
    out_dir = out_override or Path(config.export.output_dir or ".")
    notices = plan_downgrades(
        bit_depth=config.bit_depth,
        color_mode=config.color_mode,
        formats=config.export.formats,
    )
    for notice in notices:
        print(f"提示：{notice}")

    try:
        result = render_project(config)
    except AppError as exc:
        print(f"错误：{exc.user_text()}", file=sys.stderr)
        return 3

    pattern_id = next(
        (layer.type for layer in config.layers if layer.visible), "solid"
    )
    base_name = build_filename(
        config.export.filename_template,
        pattern=pattern_id,
        width=config.resolution.width,
        height=config.resolution.height,
        bit_depth=config.bit_depth,
        index=1,
        seed=config.random_seed,
    )

    job = ExportJob(
        image=result.image,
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
        results = export(
            job,
            progress=lambda fraction, message: print(
                f"\r{message} {fraction * 100:5.1f}%", end="", flush=True
            ),
        )
    except AppError as exc:
        print(f"\n错误：{exc.user_text()}", file=sys.stderr)
        return 3

    print()
    for item in results:
        print(f"  {item.path}  {item.bytes_written:,} bytes  {item.elapsed_s:.3f}s")
    print(f"完成，共 {len(results)} 个文件，耗时 {result.elapsed_s:.3f}s")
    return 0
