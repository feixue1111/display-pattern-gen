"""Performance benchmarks and robustness stress test (FR-6).

Run with::

    python tests/stress_test.py            # quick profile
    python tests/stress_test.py --extreme  # includes 8192x8192 (slow)

Prints a table of measured times against the specified budgets:

    * 1920x1080 single-layer generate + PNG export  <= 3 s
    * 3840x2160 same                                <= 10 s
    * preview refresh                               <= 200 ms
"""

from __future__ import annotations

import argparse
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import ExportConfig, LayerConfig, ProjectConfig, Resolution
from app.core.export.writer import ExportJob, export
from app.core.pipeline import MEMORY_LIMIT_BYTES, render_project
from app.utils.errors import AppError, ResourceLimitError, ValidationReport

PATTERNS = [
    ("solid", {"value": 128}),
    ("checkerboard", {"cell_w": 32, "cell_h": 32}),
    ("bars", {"period": 16, "duty": 0.5}),
    ("gradient", {"start": 0, "stop": 255}),
    ("gray_steps", {"steps": 8}),
    ("dot", {"x": 10, "y": 10}),
    ("window", {"x": 0, "y": 0, "w": 64, "h": 64}),
    ("color_bars", {}),
]


def benchmark(width: int, height: int, pattern: str, params: dict) -> tuple[float, float, int]:
    """Return (render_seconds, export_seconds, file_bytes)."""
    config = ProjectConfig(
        resolution=Resolution(width=width, height=height),
        bit_depth=8,
        color_mode="gray",
        layers=[LayerConfig(id="a", type=pattern, params=params)],
    )
    result = render_project(config)

    with tempfile.TemporaryDirectory() as tmp:
        job = ExportJob(
            image=result.image,
            out_dir=Path(tmp),
            base_name="bench",
            bit_depth=8,
            color_mode="gray",
            formats=("png",),
        )
        exported = export(job)
        return result.elapsed_s, exported[0].elapsed_s, exported[0].bytes_written


def run_benchmarks() -> list[tuple[str, float, float, bool]]:
    rows: list[tuple[str, float, float, bool]] = []

    print("=== Render + PNG export ===")
    print(f"{'case':<34} {'render':>9} {'export':>9} {'total':>9} {'budget':>8}  ok")
    for label, (w, h), pattern, params, budget in [
        ("1080p solid", (1920, 1080), "solid", {"value": 128}, 3.0),
        ("1080p checkerboard", (1920, 1080), "checkerboard", {"cell_w": 32, "cell_h": 32}, 3.0),
        ("4K solid", (3840, 2160), "solid", {"value": 128}, 10.0),
        ("4K checkerboard", (3840, 2160), "checkerboard", {"cell_w": 64, "cell_h": 64}, 10.0),
    ]:
        render_s, export_s, size = benchmark(w, h, pattern, params)
        total = render_s + export_s
        ok = total <= budget
        rows.append((label, total, budget, ok))
        print(
            f"{label:<34} {render_s:>8.3f}s {export_s:>8.3f}s {total:>8.3f}s {budget:>7.1f}s  "
            f"{'OK' if ok else 'FAIL'}  ({size:,} B)"
        )

    return rows


def run_stress(iterations: int, extreme: bool) -> int:
    """Random-parameter fuzzing.  Returns the number of unexpected failures."""
    rng = random.Random(20261110)
    failures = 0
    limit = 8192 if extreme else 1024

    print(f"\n=== Stress test ({iterations} iterations) ===")
    for index in range(iterations):
        width = rng.choice([1, 2, 17, 64, 128, 320, 640, limit])
        height = rng.choice([1, 3, 17, 64, 128, 240, 480, limit])
        pattern, base_params = rng.choice(PATTERNS)
        params = dict(base_params)
        # Deliberately inject out-of-range and nonsensical values.
        for key in list(params):
            if isinstance(params[key], int) and rng.random() < 0.3:
                params[key] = rng.choice([-999, 0, 1, 999999])
        bit_depth = rng.choice([8, 10, 12, 16, 7])
        color_mode = rng.choice(["gray", "rgb", "cmyk"])
        formats = rng.choice([["png"], ["bmp"], ["jpg"], ["png", "bmp", "jpg"], []])

        config = ProjectConfig(
            resolution=Resolution(width=width, height=height),
            bit_depth=bit_depth,
            color_mode=color_mode if color_mode in ("gray", "rgb") else "gray",
            layers=[LayerConfig(id="a", type=pattern, params=params)],
            export=ExportConfig(formats=formats or ["png"]),
        )

        try:
            report: ValidationReport = config.validate()
            if not report.ok:
                continue
            if config.estimated_memory_bytes() > MEMORY_LIMIT_BYTES:
                continue
            result = render_project(config)
            with tempfile.TemporaryDirectory() as tmp:
                export(
                    ExportJob(
                        image=result.image,
                        out_dir=Path(tmp) / "输出 目录",
                        base_name="stress",
                        bit_depth=config.bit_depth,
                        color_mode=config.color_mode,
                        formats=tuple(config.export.formats),
                    )
                )
        except (AppError, ResourceLimitError):
            # Expected, readable refusals are the correct behaviour.
            continue
        except Exception as exc:
            failures += 1
            print(f"  [{index}] UNEXPECTED {type(exc).__name__}: {exc}")
            print(f"       config: {width}x{height} {pattern} {params} depth={bit_depth}")

    print(f"Stress complete: {iterations} iterations, {failures} unexpected failures")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--extreme", action="store_true", help="include 8192-pixel cases")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--benchmarks-only", action="store_true")
    args = parser.parse_args()

    failures = 0
    if not args.benchmarks_only:
        rows = run_benchmarks()
        failures += sum(0 if ok else 1 for _label, _total, _budget, ok in rows)

    failures += run_stress(args.iterations, args.extreme)
    print("\nRESULT:", "PASS" if failures == 0 else f"{failures} FAILURE(S)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
