"""Acceptance runner for V1.5 (AC-W1 … AC-W12)."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from app.core.config import LayerConfig, ProjectConfig, Resolution  # noqa: E402
from app.core.export.writer import ExportJob, export  # noqa: E402
from app.core.patch import Patch  # noqa: E402
from app.core.patterns.rule_tile import TileRule  # noqa: E402
from app.core.patterns.tiled_window import (  # noqa: E402
    render_window_scoped,
    resolve_windows,
)
from app.core.pipeline import render_project  # noqa: E402
from PIL import Image  # noqa: E402


def solid(value, size=2):
    pixels = np.zeros((size, size, 3), dtype=np.uint16)
    pixels[:, :] = value
    return Patch(size, size, pixels)


def layer(patch, **params):
    base = {"patch": patch.to_dict(), "tile_mode": "repeat"}
    base.update(params)
    return LayerConfig(id="rule", type="rule_tile", params=base)


def project(layers, size=(64, 64), mode="rgb"):
    return ProjectConfig(
        resolution=Resolution(width=size[0], height=size[1]),
        color_mode=mode,
        layers=layers,
    )


def dump(config, tmp, name):
    image = render_project(config).image
    job = ExportJob(
        image=image, out_dir=tmp, base_name=name,
        bit_depth=config.bit_depth, color_mode=config.color_mode, formats=("png",),
    )
    path = export(job)[0].path
    with Image.open(path) as handle:
        return np.array(handle), path


def ac_w1(tmp):
    config = project([layer(
        solid((25, 127, 200)),
        tile_scope="window", tile_origin="window", window_source="inline",
        window_x=4, window_y=4, window_w=8, window_h=8,
    )])
    arr, _ = dump(config, tmp, "w1")
    inside = bool(np.all(arr[4:12, 4:12] == [25, 127, 200]))
    outside = arr.copy()
    outside[4:12, 4:12] = 0
    outside_ok = bool(np.all(outside == 0))
    edges = arr[4, 3].tolist() == [0, 0, 0] and arr[4, 12].tolist() == [0, 0, 0]
    ok = inside and outside_ok and edges
    return ok, (
        f"窗口内 64 像素全对={inside}，窗口外全背景={outside_ok}，"
        f"边界(3,4)/(12,4)为背景={edges}"
    )


def _phase_patch():
    pixels = np.zeros((2, 2, 3), dtype=np.uint16)
    pixels[0, 0] = (10, 0, 0)
    pixels[0, 1] = (20, 0, 0)
    pixels[1, 0] = (30, 0, 0)
    pixels[1, 1] = (40, 0, 0)
    return Patch(2, 2, pixels)


def ac_w2(tmp):
    windows = resolve_windows([(4, 4, 10, 10)], canvas_w=64, canvas_h=64)
    image, _ = render_window_scoped(
        _phase_patch(), TileRule(tile_scope="window", tile_origin="window"),
        windows, width=64, height=64, bit_depth=8, color_mode="rgb",
    )
    checks = {
        "窗口(4,4)对应patch(0,0)": int(image[4, 4, 0]) == 10,
        "窗口(5,4)对应patch(1,0)": int(image[4, 5, 0]) == 20,
        "窗口(8,4)回到patch(0,0)": int(image[4, 8, 0]) == 10,
    }
    return all(checks.values()), "，".join(
        f"{name}={value}" for name, value in checks.items()
    )


def ac_w3(tmp):
    rule = TileRule(tile_scope="window", tile_origin="canvas")
    even_w = resolve_windows([(4, 4, 6, 6)], canvas_w=64, canvas_h=64)
    odd_w = resolve_windows([(5, 5, 6, 6)], canvas_w=64, canvas_h=64)
    even, _ = render_window_scoped(
        _phase_patch(), rule, even_w, width=64, height=64,
        bit_depth=8, color_mode="rgb",
    )
    odd, _ = render_window_scoped(
        _phase_patch(), rule, odd_w, width=64, height=64,
        bit_depth=8, color_mode="rgb",
    )
    row_even = even[4, 4:10, 0].tolist()
    row_odd = odd[5, 5:11, 0].tolist()
    ok = row_even != row_odd and int(even[4, 4, 0]) == 10 and int(odd[5, 5, 0]) == 40
    return ok, f"画布原点 偶窗口行={row_even}，奇窗口行={row_odd}"


def ac_w4(tmp):
    patch = Patch(4, 4, np.arange(16, dtype=np.uint16).reshape(4, 4))
    windows = resolve_windows([(0, 0, 7, 7)], canvas_w=16, canvas_h=16)
    image, mask = render_window_scoped(
        patch, TileRule(tile_scope="window", tile_origin="window"),
        windows, width=16, height=16, bit_depth=8, color_mode="gray",
    )
    # 无未初始化像素：mask 内每格都被写入
    covered = int(mask.sum())
    wrap_ok = (
        int(image[0, 4]) == int(image[0, 0])
        and int(image[4, 0]) == int(image[0, 0])
    )
    return covered == 49 and wrap_ok, (
        f"窗口 7×7 全部赋值={covered == 49}，边缘按 wrap 取模={wrap_ok}"
    )


def ac_w5(tmp):
    patch = Patch(4, 1, np.array([[0, 40, 80, 120]], dtype=np.uint16))
    windows = resolve_windows([(0, 0, 7, 1)], canvas_w=16, canvas_h=4)
    image, _ = render_window_scoped(
        patch, TileRule(tile_scope="window", tile_mode="clamp_edge"),
        windows, width=16, height=4, bit_depth=8, color_mode="gray",
    )
    row = image[0, 0:7].tolist()
    ok = row == [0, 40, 80, 120, 120, 120, 120]
    return ok, f"clamp_edge 边缘行={row}"


def ac_w6(tmp):
    config = project([layer(
        solid((11, 22, 33)),
        tile_scope="window", window_source="inline",
        window_x=2, window_y=2, window_w=6, window_h=6,
        window_list=[[20, 20, 6, 6]],
    )])
    image = render_project(config).image
    first = bool(np.all(image[2:8, 2:8] == [11, 22, 33]))
    second = bool(np.all(image[20:26, 20:26] == [11, 22, 33]))
    gap = image[12, 12].tolist() == [0, 0, 0]
    return first and second and gap, (
        f"窗口1={first}，窗口2={second}，中间区域为背景={gap}"
    )


def ac_w7(tmp):
    config = project([
        LayerConfig(id="bg", type="solid", params={"r": 200, "g": 100, "b": 50}),
        layer(
            solid((1, 2, 3)),
            tile_scope="window", window_source="inline",
            window_x=4, window_y=4, window_w=8, window_h=8,
        ),
    ])
    image = render_project(config).image
    inside = image[4, 4].tolist() == [1, 2, 3]
    outside = image[0, 0].tolist() == [200, 100, 50]
    return inside and outside, (
        f"窗口内={image[4, 4].tolist()}，窗口外显示下层={image[0, 0].tolist()}"
    )


def ac_w8(tmp):
    patch = solid((5, 6, 7), size=4)
    without = project([layer(patch)])
    with_defaults = project([layer(
        patch, tile_scope="canvas", tile_origin="window"
    )])
    first, path_a = dump(without, tmp, "w8a")
    second, path_b = dump(with_defaults, tmp, "w8b")
    same = np.array_equal(first, second)
    digest_a = hashlib.sha256(path_a.read_bytes()).hexdigest()
    digest_b = hashlib.sha256(path_b.read_bytes()).hexdigest()
    return same and digest_a == digest_b, (
        f"canvas 作用域与加默认字段后哈希一致={digest_a == digest_b}"
    )


def ac_w9(tmp):
    patch = solid((5, 6, 7), size=4)
    legacy = {
        "schema_version": 3,
        "resolution": {"width": 16, "height": 16},
        "color_mode": "rgb",
        "bit_depth": 8,
        "layers": [{
            "id": "rule", "type": "rule_tile",
            "params": {"patch": patch.to_dict(), "tile_mode": "repeat"},
        }],
    }
    config = ProjectConfig.from_dict(legacy)
    scope = config.layers[0].params.get("tile_scope", "canvas")
    image = render_project(config).image
    ok = scope == "canvas" and bool(np.all(image == [5, 6, 7]))
    return ok, (
        f"schema {legacy['schema_version']} → {config.schema_version}，"
        f"tile_scope 默认 {scope}"
    )


def ac_w10(tmp):
    config = project([layer(
        solid((25, 127, 200)),
        tile_scope="window", window_source="inline",
        window_x=2, window_y=2, window_w=4, window_h=4,
    )])
    arr, _ = dump(config, tmp, "w10")
    ok = (
        arr.ndim == 3 and arr.shape[2] == 3
        and arr[2, 2].tolist() == [25, 127, 200]
        and arr[0, 0].tolist() == [0, 0, 0]
    )
    return ok, f"RGB 导出 mode=RGB，窗口内={arr[2, 2].tolist()}"


def ac_w11(tmp):
    from app.io.project_io import load_project, save_project

    patch = solid((4, 5, 6))
    config = project([layer(
        patch, tile_scope="window", tile_origin="canvas",
        window_source="inline", window_x=3, window_y=4,
        window_w=5, window_h=6,
    )])
    before = render_project(config).image.copy()

    path = tmp / "p.json"
    save_project(config, path)
    reloaded = load_project(path)
    params = reloaded.layers[0].params

    after = render_project(reloaded).image
    fields = all([
        params["tile_scope"] == "window",
        params["tile_origin"] == "canvas",
        (params["window_x"], params["window_y"]) == (3, 4),
        (params["window_w"], params["window_h"]) == (5, 6),
    ])
    return fields and np.array_equal(before, after), (
        f"四字段完整还原={fields}，导出图像一致={np.array_equal(before, after)}"
    )


def ac_w12(tmp):
    spec = resolve_windows([(-2, -2, 8, 8)], canvas_w=32, canvas_h=32)
    clipped = len(spec) == 1 and (spec.rects[0].x, spec.rects[0].w) == (0, 6)

    config = project([layer(
        solid((9, 9, 9)),
        tile_scope="window", window_source="inline",
        window_x=-4, window_y=-4, window_w=10, window_h=10,
    )], size=(32, 32))
    image = render_project(config).image
    painted = bool(np.all(image[0:6, 0:6] == 9))

    return clipped and painted, (
        f"(-2,-2,8,8) 裁剪为 (0,0,6,6)={clipped}，窗口内完整赋值={painted}"
    )


def main() -> int:
    rows = []
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        for label, fn in [
            ("AC-W1", ac_w1), ("AC-W2", ac_w2), ("AC-W3", ac_w3),
            ("AC-W4", ac_w4), ("AC-W5", ac_w5), ("AC-W6", ac_w6),
            ("AC-W7", ac_w7), ("AC-W8", ac_w8), ("AC-W9", ac_w9),
            ("AC-W10", ac_w10), ("AC-W11", ac_w11), ("AC-W12", ac_w12),
        ]:
            try:
                ok, evidence = fn(tmp)
            except Exception:
                ok = False
                evidence = traceback.format_exc(limit=1).replace("\n", " ")
            rows.append((label, ok, evidence))

    lines = [
        "# V1.5 验收结果（AC-W1 ~ AC-W12）",
        "",
        r"自动生成，复现：`.venv\Scripts\python.exe tests/run_acceptance_v15.py`",
        "",
        "| 编号 | 结果 | 实测证据 |",
        "|---|---|---|",
    ]
    for label, ok, evidence in rows:
        lines.append(f"| {label} | {'✅ 通过' if ok else '❌ 失败'} | {evidence} |")
    passed = sum(1 for _l, ok, _e in rows if ok)
    lines += ["", f"**合计：{passed}/{len(rows)} 通过**", ""]

    out = ROOT / "docs" / "ac_results_v1.5.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")

    console = "\n".join(lines).replace("✅", "[OK]").replace("❌", "[FAIL]")
    print(console)
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
