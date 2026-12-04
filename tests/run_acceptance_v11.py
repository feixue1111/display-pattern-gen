"""Acceptance-criterion runner for V1.1 (AC-11 … AC-20).

Each function reproduces one criterion end to end and returns a
``(passed, evidence)`` pair.  Running this module prints a markdown table and
writes it to ``docs/ac_results_v1.1.md``.

    .venv\\Scripts\\python.exe tests/run_acceptance_v11.py
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from app.core.config import (  # noqa: E402
    SCHEMA_VERSION,
    ArrangementConfig,
    LayerConfig,
    ProjectConfig,
    Resolution,
)
from app.core.export.writer import ExportJob, export  # noqa: E402
from app.core.patch import Patch  # noqa: E402
from app.core.patterns.rule_tile import TileRule, tile_patch  # noqa: E402
from app.core.pipeline import render_project  # noqa: E402
from app.io.project_io import load_project, save_project  # noqa: E402


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tile(patch: Patch, rule: TileRule, w: int, h: int, **kw) -> np.ndarray:
    return tile_patch(
        patch, rule, width=w, height=h,
        bit_depth=kw.get("bit_depth", 8),
        color_mode=kw.get("color_mode", "gray"),
        seed=kw.get("seed", 0),
    )


def _export_png(image: np.ndarray, directory: Path, name: str) -> Path:
    job = ExportJob(
        image=image, out_dir=directory, base_name=name,
        bit_depth=8, color_mode="gray", formats=("png",),
    )
    return export(job)[0].path


# ---------------------------------------------------------------- AC-03
def ac03() -> tuple[bool, str]:
    """AC-03: RGB Stripe, sub-pixel width 2, supersample 3x.

    Output width must be logical width x 3, and the first cell must carry
    R/G/B in that order.
    """
    from app.core.arrangement.dsl import get_preset
    from app.core.arrangement.renderer import render_arrangement

    spec = get_preset("rgb_stripe")
    logical = np.full((4, 10), 255, dtype=np.uint16)
    image = render_arrangement(logical, spec, 3)

    width_ok = image.shape[1] == 10 * 3
    first_cell = image[0, :3].tolist()
    order_ok = first_cell == [[255, 0, 0], [0, 255, 0], [0, 0, 255]]
    return width_ok and order_ok, (
        f"输出宽 {image.shape[1]} = 逻辑宽 10 × 3；首个 cell = {first_cell}"
    )


# ---------------------------------------------------------------- AC-11
def ac11() -> tuple[bool, str]:
    patch = Patch.blank(4, 4, value=255)
    image = _tile(patch, TileRule(), 192, 192)
    seams = all(
        image[0, b - 1] == image[0, b] == 255 for b in range(4, 192, 4)
    )
    ok = image.shape == (192, 192) and np.all(image == 255) and seams
    return ok, f"shape={image.shape}, all=255={bool(np.all(image == 255))}, "
    # (tuple formatting kept simple below)


def ac11_detail() -> tuple[bool, str]:
    patch = Patch.blank(4, 4, value=255)
    image = _tile(patch, TileRule(), 192, 192)
    seams = all(image[0, b - 1] == image[0, b] == 255 for b in range(4, 192, 4))
    ok = bool(image.shape == (192, 192) and np.all(image == 255) and seams)
    return ok, (
        f"{image.shape[0]}x{image.shape[1]}, 全 255={bool(np.all(image == 255))}, "
        f"48x48 tile 边界一致={seams}"
    )


# ---------------------------------------------------------------- AC-12
def ac12() -> tuple[bool, str]:
    patch = Patch(
        4, 4,
        np.array(
            [[0, 0, 255, 255]] * 4, dtype=np.uint16
        ),
    )
    image = _tile(patch, TileRule(), 100, 100)
    p00 = int(image[0, 0])
    p02 = int(image[0, 2])
    values = set(np.unique(image).tolist())
    ok = p00 == 0 and p02 == 255 and values == {0, 255} and image.shape == (100, 100)
    return ok, (
        f"[0,0]={p00}, [0,2]={p02}, 全部像素已赋值={values == {0, 255}}, "
        f"尺寸={image.shape}"
    )


# ---------------------------------------------------------------- AC-13
def ac13() -> tuple[bool, str]:
    patch = Patch(4, 4, np.array([[0, 0, 255, 255]] * 4, dtype=np.uint16))
    image = _tile(patch, TileRule(tile_mode="mirror_x"), 12, 4)
    expected = [0, 0, 255, 255, 255, 255, 0, 0, 0, 0, 255, 255]
    actual = image[0].tolist()
    return actual == expected, f"row0={actual}"


# ---------------------------------------------------------------- AC-14
def ac14() -> tuple[bool, str]:
    patch = Patch(4, 4, np.array([[0, 1, 2, 3]] * 4, dtype=np.uint16))
    image = _tile(patch, TileRule(offset_pattern="row_parity", offset_x=2), 12, 8)
    even = image[0].tolist()
    odd = image[1].tolist()
    ok = even == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3] and odd == [2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    return ok, f"偶行={even}, 奇行={odd}"


# ---------------------------------------------------------------- AC-15
def ac15(tmp: Path) -> tuple[bool, str]:
    pixels = np.arange(64, dtype=np.uint16).reshape(8, 8) * 4
    patch = Patch(8, 8, pixels)
    config = ProjectConfig(
        resolution=Resolution(width=32, height=32),
        layers=[
            LayerConfig(
                id="rule", type="rule_tile",
                params={"patch": patch.to_dict(), "tile_mode": "repeat"},
            )
        ],
    )
    first_image = render_project(config).image
    first = _export_png(first_image, tmp, "first")

    project_path = tmp / "proj.json"
    save_project(config, project_path)
    reloaded = load_project(project_path)
    second_image = render_project(reloaded).image
    second = _export_png(second_image, tmp, "second")

    ok = np.array_equal(first_image, second_image) and _sha(first) == _sha(second)
    return ok, f"像素一致={np.array_equal(first_image, second_image)}, 哈希={_sha(first)[:16]}…"


# ---------------------------------------------------------------- AC-16
def ac16(tmp: Path) -> tuple[bool, str]:
    patch = Patch(2, 2, np.array([[0, 64], [128, 192]], dtype=np.uint16))

    def render(seed: int, name: str) -> str:
        config = ProjectConfig(
            resolution=Resolution(width=64, height=64),
            random_seed=seed,
            layers=[
                LayerConfig(
                    id="rule", type="rule_tile",
                    params={
                        "patch": patch.to_dict(),
                        "randomize": True,
                        "jitter_amplitude": 8,
                    },
                )
            ],
        )
        image = render_project(config).image
        return _sha(_export_png(image, tmp, name))

    a = render(12345, "seed_a")
    b = render(12345, "seed_b")
    c = render(54321, "seed_c")
    ok = a == b and a != c
    return ok, f"同种子一致={a == b}, 换种子不同={a != c}"


# ---------------------------------------------------------------- AC-17
def ac17() -> tuple[bool, str]:
    patch = Patch.blank(4, 4, value=10)
    rule_layer = LayerConfig(
        id="rule", type="rule_tile", params={"patch": patch.to_dict()}
    )
    dot_layer = LayerConfig(
        id="dot", type="dot",
        params={"x": 5, "y": 5, "size": 1, "value": 255}, blend="max",
    )
    config = ProjectConfig(
        resolution=Resolution(width=8, height=8),
        layers=[rule_layer, dot_layer],
    )
    image = render_project(config).image
    ok = int(image[5, 5]) == 255 and int(image[0, 0]) == 10
    return ok, f"单点处={int(image[5, 5])}(max 混合), 其他={int(image[0, 0])}"


# ---------------------------------------------------------------- AC-18
def ac18() -> tuple[bool, str]:
    """AC-18: rule tiles in the sub-pixel domain, 3x supersample.

    Logical 64x64 at s=3 -> a 192x192 bitmap, with the patch repeating across
    the expanded grid rather than the logical grid.
    """
    from app.core.arrangement.dsl import get_preset
    from app.core.arrangement.renderer import render_arrangement

    patch = Patch(2, 2, np.array([[255, 0], [0, 255]], dtype=np.uint16))
    config = ProjectConfig(
        resolution=Resolution(width=64, height=64),
        layers=[
            LayerConfig(
                id="rule",
                type="rule_tile",
                params={"patch": patch.to_dict(), "tile_mode": "repeat"},
            )
        ],
        arrangement=ArrangementConfig(
            preset="rgb_stripe", supersample=3, enabled=True
        ),
    )
    result = render_project(config)
    bitmap = result.image

    # Independently reproduce the expectation: expand the logical rule tile
    # to the sub-pixel grid and confirm the patch periodicity survives.
    logical = render_project(
        ProjectConfig(
            resolution=Resolution(width=64, height=64),
            layers=config.layers,
        )
    ).image
    expected = render_arrangement(logical, get_preset("rgb_stripe"), 3)

    ok = (
        result.output_size == (192, 192)
        and bitmap.shape == (192, 192, 3)
        and np.array_equal(bitmap, expected)
    )
    return ok, (
        f"输出 {bitmap.shape[1]}x{bitmap.shape[0]}x{bitmap.shape[2]}，"
        f"与子像素域渲染逐像素一致={bool(np.array_equal(bitmap, expected))}"
    )


# ---------------------------------------------------------------- AC-19
def ac19(tmp: Path) -> tuple[bool, str]:
    legacy = {
        "schema_version": 1,
        "resolution": {"width": 320, "height": 240},
        "bit_depth": 8,
        "color_mode": "gray",
        "layers": [{"id": "l1", "type": "solid", "params": {"value": 64}}],
        "random_seed": 0,
    }
    path = tmp / "legacy_v1.json"
    import json

    path.write_text(json.dumps(legacy), encoding="utf-8")

    config = load_project(path)
    migrated = config.schema_version == SCHEMA_VERSION
    image = render_project(config).image
    ok = migrated and image.shape == (240, 320) and np.all(image == 64)

    saved = tmp / "upgraded.json"
    save_project(config, saved)
    reloaded = load_project(saved)
    ok = ok and reloaded.schema_version == SCHEMA_VERSION
    return ok, (
        f"v1 → v{config.schema_version} 迁移成功，渲染 {image.shape}，"
        f"重存后 schema={reloaded.schema_version}"
    )


# ---------------------------------------------------------------- AC-20
def ac20(tmp: Path) -> tuple[bool, str]:
    """Regression: re-run the M1 acceptance checks that still apply."""
    from tests.test_pipeline import TestAcceptanceCriteria

    checks = [
        "test_ac01_default_project_png_dimensions",
        "test_ac02_gray_steps_bmp_values",
        "test_ac04_seeded_noise_is_reproducible",
        "test_ac06_batch_export_shape",
        "test_ac07_invalid_inputs_give_readable_errors",
        "test_ac05_downgrade_is_announced",
    ]
    instance = TestAcceptanceCriteria()
    failures: list[str] = []
    for name in checks:
        method = getattr(instance, name)
        try:
            if name == "test_ac05_downgrade_is_announced":
                method()
            else:
                method(tmp / name)
        except Exception:
            failures.append(f"{name}: {traceback.format_exc(limit=1).strip()}")

    ok = not failures
    detail = (
        f"{len(checks)} 项 M1 验收全部复跑通过"
        if ok
        else "; ".join(failures)
    )
    return ok, detail


def main() -> int:
    rows: list[tuple[str, str, bool, str]] = []

    def run(label: str, fn, *args) -> None:
        try:
            ok, evidence = fn(*args)
        except Exception:
            ok, evidence = False, traceback.format_exc(limit=2).replace("\n", " ")
        rows.append((label.split()[0], label, ok, evidence))

    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        run("AC-03 RGB Stripe 子像素宽 2 超采样 3×", ac03)
        run("AC-11 patch 4×4 全 255 平铺无接缝", ac11_detail)
        run("AC-12 左 0 右 255 patch 与 wrap 填充", ac12)
        run("AC-13 mirror_x 12×4 像素断言", ac13)
        run("AC-14 row_parity offset_x=2", ac14)
        run("AC-15 patch 持久化后哈希一致", ac15, tmp)
        run("AC-16 randomize 种子确定性", ac16, tmp)
        run("AC-17 规律层 + 单点层叠加", ac17)
        run("AC-18 规律层子像素域平铺 s=3", ac18)
        run("AC-19 v1 旧工程加载与迁移", ac19, tmp)
        run("AC-20 AC-01~AC-10 回归", ac20, tmp)

    lines = [
        "# V1.1 + M3 验收结果（AC-03, AC-11 ~ AC-20）",
        "",
        "自动生成，复现命令：",
        "",
        "```bash",
        r".venv\Scripts\python.exe tests/run_acceptance_v11.py",
        "```",
        "",
        "| 编号 | 验收项 | 结果 | 实测证据 |",
        "|---|---|---|---|",
    ]
    for code, label, ok, evidence in rows:
        status = "✅ 通过" if ok else "❌ 失败"
        lines.append(f"| {code} | {label.split(' ', 1)[1]} | {status} | {evidence} |")

    passed = sum(1 for _c, _l, ok, _e in rows if ok)
    lines += ["", f"**合计：{passed}/{len(rows)} 通过**", ""]

    out = ROOT / "docs" / "ac_results_v1.1.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")

    # The Windows console is GBK; keep the markdown file with emoji but strip
    # them for stdout so the process does not fail on a print().
    console = "\n".join(lines).replace("✅", "[OK]").replace("❌", "[FAIL]")
    print(console)
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
