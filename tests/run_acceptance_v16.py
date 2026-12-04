"""Acceptance runner for V1.6 (AC-X1 … AC-X13), including the equivalence and
regression items the request singles out.

    .venv\\Scripts\\python.exe tests/run_acceptance_v16.py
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
from app.core.config import LayerConfig, ProjectConfig, Resolution  # noqa: E402
from app.core.export.writer import ExportJob, export  # noqa: E402
from app.core.patterns.base import PatternContext  # noqa: E402
from app.core.patterns.rule_tile import TileRule, tile_patch  # noqa: E402
from app.core.patterns.window import WindowPattern  # noqa: E402
from app.core.pipeline import render_project  # noqa: E402
from PIL import Image  # noqa: E402


def ctx(w, h, depth=8, mode="rgb"):
    return PatternContext(
        width=w, height=h, bit_depth=depth, color_mode=mode,
        rng=np.random.default_rng(0), seed=0,
    )


def window(params, w=32, h=32, depth=8):
    pattern = WindowPattern(params)
    return pattern.generate(ctx(w, h, depth))


def project(params, size=(32, 32), mode="rgb", depth=8):
    return ProjectConfig(
        resolution=Resolution(width=size[0], height=size[1]),
        color_mode=mode, bit_depth=depth,
        layers=[LayerConfig(id="w", type="window", params=params)],
    )


def dump_png(config, tmp, name):
    image = render_project(config).image
    job = ExportJob(
        image=image, out_dir=tmp, base_name=name,
        bit_depth=config.bit_depth, color_mode=config.color_mode,
        formats=("png",),
    )
    path = export(job)[0].path
    with Image.open(path) as handle:
        return np.array(handle), hashlib.sha256(path.read_bytes()).hexdigest()


def ac_x1(tmp):
    """Core: 1x1 const (25,127,200) tiles the whole frame."""
    params = {
        "w": 1, "h": 1, "content_mode": "const",
        "solid_r": 25, "solid_g": 127, "solid_b": 200, "solid_link": False,
        "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
    }
    image = window(params, 1920, 1080)
    ok = (
        image.shape == (1080, 1920, 3)
        and bool(np.all(image[:, :, 0] == 25))
        and bool(np.all(image[:, :, 1] == 127))
        and bool(np.all(image[:, :, 2] == 200))
    )
    return ok, f"全图 {image.shape[0]*image.shape[1]} 像素均为 (25,127,200) = {ok}"


def _content_block():
    pixels = np.zeros((8, 8, 3), dtype=np.uint16)
    for y in range(8):
        for x in range(8):
            pixels[y, x] = ((x * 31) % 256, (y * 17) % 256, (x * y) % 256)
    return pixels


def _window_params_from_block(pixels, **extra):
    entries = {
        f"{x},{y}": [int(c) for c in pixels[y, x]]
        for y in range(pixels.shape[0]) for x in range(pixels.shape[1])
    }
    params = {
        "w": pixels.shape[1], "h": pixels.shape[0],
        "content_mode": "pixel_edit",
        "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
        "pixel_overrides": {"count": len(entries), "entries": entries},
        "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
    }
    params.update(extra)
    return params


def ac_x2(tmp):
    entries = {
        "0,0": [255, 0, 0], "1,0": [0, 255, 0],
        "0,1": [0, 0, 255], "1,1": [25, 127, 200],
    }
    image = window(_window_params_from_block(
        np.array([[[255,0,0],[0,255,0]],[[0,0,255],[25,127,200]]], dtype=np.uint16),
        w=8, h=8,
    ) if False else {
        "w": 2, "h": 2, "content_mode": "pixel_edit",
        "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
        "pixel_overrides": {"count": 4, "entries": entries},
        "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
    }, 8, 8)
    checks = {
        "(0,0)": image[0, 0].tolist() == [255, 0, 0],
        "(1,0)": image[0, 1].tolist() == [0, 255, 0],
        "(0,1)": image[1, 0].tolist() == [0, 0, 255],
        "(1,1)": image[1, 1].tolist() == [25, 127, 200],
        "(2,2)": image[2, 2].tolist() == [255, 0, 0],
        "(7,7)": image[7, 7].tolist() == [25, 127, 200],
    }
    return all(checks.values()), "，".join(f"{k}={v}" for k, v in checks.items())


def ac_x3(tmp):
    """Equivalence: Window tiling == Patch tiling for several rules."""
    content = _content_block()
    failures = []
    for rule_kwargs in (
        {"tile_mode": "repeat"},
        {"tile_mode": "mirror_x"},
        {"tile_mode": "mirror_xy"},
        {"tile_mode": "clamp_edge"},
        {"tile_mode": "repeat", "scale": 2},
        {"tile_mode": "repeat", "offset_pattern": "row_parity", "offset_x": 3},
    ):
        patch_image = tile_patch(
            content, TileRule(**rule_kwargs),
            width=48, height=40, bit_depth=8, color_mode="rgb",
        )
        win_image = window(_window_params_from_block(content, **rule_kwargs), 48, 40)
        if not np.array_equal(win_image, patch_image):
            failures.append(str(rule_kwargs))
    ok = not failures
    return ok, (
        "6 组规则逐像素一致 = " + ("True" if ok else f"FAIL: {failures}")
    )


def ac_x4(tmp):
    params = {
        "x": 0, "y": 0, "w": 8, "h": 8, "content_mode": "pixel_edit",
        "solid_r": 10, "solid_g": 20, "solid_b": 30, "solid_link": False,
        "pixel_overrides": {"count": 1, "entries": {"1,1": [200, 100, 50]}},
    }
    image = window(params)
    ok = (
        image[1, 1].tolist() == [200, 100, 50]
        and image[1, 2].tolist() == [10, 20, 30]
    )
    return ok, f"(1,1)={image[1, 1].tolist()}，相邻={image[1, 2].tolist()}"


def ac_x5(tmp):
    entries = {f"{x},{y}": [7, 8, 9] for y in range(2, 6) for x in range(2, 6)}
    params = {
        "w": 8, "h": 8, "content_mode": "pixel_edit",
        "solid_r": 1, "solid_g": 1, "solid_b": 1, "solid_link": False,
        "pixel_overrides": {"count": 16, "entries": entries},
    }
    image = window(params)
    ok = bool(np.all(image[2:6, 2:6] == [7, 8, 9])) and \
        image[0, 0].tolist() == [1, 1, 1]
    return ok, f"4×4 区域 16 像素均为 [7,8,9] = {ok}"


def ac_x6(tmp):
    import os

    from app.ui.patch_editor import PatchCanvas

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    app_ = QApplication.instance() or QApplication(["probe"])
    canvas = PatchCanvas()
    from app.core.patch import Patch

    patch = Patch(4, 4, np.zeros((4, 4, 3), dtype=np.uint16))
    canvas.set_patch(patch, 8, "rgb")
    canvas.pixels[2, 2] = (200, 100, 50)
    canvas._pick(2, 2)
    ok = canvas.rgb() == (200, 100, 50)
    del app_
    return ok, f"取色读回 brush={canvas.rgb()}"


def ac_x7(tmp):
    config = ProjectConfig(
        resolution=Resolution(width=32, height=32), color_mode="rgb",
        layers=[
            LayerConfig(id="bg", type="solid", params={"r": 200, "g": 100, "b": 50}),
            LayerConfig(id="w", type="window", params={
                "x": 4, "y": 4, "w": 8, "h": 8, "content_mode": "const",
                "solid_r": 25, "solid_g": 127, "solid_b": 200, "solid_link": False,
                "tile_enabled": True, "tile_target": "window_only",
            }),
        ],
    )
    image = render_project(config).image
    ok = (
        image[4, 4].tolist() == [25, 127, 200]
        and image[3, 4].tolist() == [200, 100, 50]
        and image[4, 12].tolist() == [200, 100, 50]
    )
    return ok, (
        f"窗口内={image[4, 4].tolist()}，边界外={image[3, 4].tolist()}（显示下层）"
    )


def ac_x8(tmp):
    entries = {
        "0,0": [10, 0, 0], "1,0": [20, 0, 0],
        "0,1": [30, 0, 0], "1,1": [40, 0, 0],
    }
    base = {
        "w": 2, "h": 2, "content_mode": "pixel_edit",
        "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
        "pixel_overrides": {"count": 4, "entries": entries},
        "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
        "x": 5, "y": 5,
    }
    by_window = window({**base, "tile_origin": "window"}, 16, 16)
    by_canvas = window({**base, "tile_origin": "canvas"}, 16, 16)
    ok = (
        int(by_window[0, 0, 0]) == 10
        and int(by_canvas[0, 0, 0]) == 40
        and not np.array_equal(by_window, by_canvas)
    )
    return ok, (
        f"origin=window 首像素={int(by_window[0, 0, 0])}，"
        f"origin=canvas 首像素={int(by_canvas[0, 0, 0])}"
    )


def ac_x9(tmp):
    pixels = np.zeros((4, 1, 3), dtype=np.uint16)
    pixels[:, 0] = [(0, 0, 0), (40, 0, 0), (80, 0, 0), (120, 0, 0)]
    entries = {f"0,{y}": [int(c) for c in pixels[y, 0]] for y in range(4)}
    wrap = window({
        "w": 1, "h": 4, "content_mode": "pixel_edit",
        "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
        "pixel_overrides": {"count": 4, "entries": entries},
        "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
    }, 1, 7)
    # Content is a vertical 4-row ramp; repeat wraps back to row 0 after row 3.
    wrap_ok = wrap[:, 0, 0].tolist() == [0, 40, 80, 120, 0, 40, 80]
    clamp = window({
        "w": 1, "h": 4, "content_mode": "pixel_edit",
        "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
        "pixel_overrides": {"count": 4, "entries": entries},
        "tile_enabled": True, "tile_target": "canvas", "tile_mode": "clamp_edge",
    }, 1, 7)
    clamp_ok = clamp[:, 0, 0].tolist() == [0, 40, 80, 120, 120, 120, 120]
    return wrap_ok and clamp_ok, (
        f"wrap 边缘正确={wrap_ok}，clamp_edge 拉伸={clamp_ok}"
    )


def ac_x10(tmp):
    image = window({
        "w": 1, "h": 1, "content_mode": "const",
        "solid_r": 1000, "solid_g": 500, "solid_b": 2000, "solid_link": False,
        "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
    }, 4, 4, depth=10)
    ok = image[0, 0].tolist() == [1000, 500, 1023]
    return ok, f"10bit (1000,500,2000) → {image[0, 0].tolist()}"


def ac_x11(tmp):
    from app.io.project_io import load_project, save_project

    entries = {"1,1": [200, 100, 50], "2,2": [1, 2, 3]}
    config = project({
        "x": 2, "y": 2, "w": 6, "h": 6, "content_mode": "pixel_edit",
        "solid_r": 9, "solid_g": 8, "solid_b": 7, "solid_link": False,
        "pixel_overrides": {"count": 2, "entries": entries},
        "tile_enabled": True, "tile_target": "canvas",
        "tile_mode": "mirror_x", "tile_origin": "canvas",
    })
    before = render_project(config).image.copy()
    path = tmp / "p.json"
    save_project(config, path)
    reloaded = load_project(path)
    after = render_project(reloaded).image
    fields = reloaded.layers[0].params
    ok = (
        fields["content_mode"] == "pixel_edit"
        and fields["pixel_overrides"]["entries"]["1,1"] == [200, 100, 50]
        and fields["tile_target"] == "canvas"
        and np.array_equal(before, after)
    )
    return ok, (
        f"字段还原+图像一致={ok}（overrides 明文可读）"
    )


def ac_x12(tmp):
    config = project({"x": 2, "y": 2, "w": 4, "h": 4, "value": 77})
    image = render_project(config).image
    ok = (
        image[2, 2].tolist() == [77, 77, 77]
        and image[0, 0].tolist() == [0, 0, 0]
    )
    return ok, f"旧参数渲染不变：窗口内 {image[2, 2].tolist()}，窗外 {image[0, 0].tolist()}"


def ac_x13(tmp):
    params = {"x": 2, "y": 2, "w": 4, "h": 4, "value": 77}
    before, _ = dump_png(project(params), tmp, "x13a")
    # Adding every new field at its default must not change a byte.
    augmented = dict(params)
    augmented.update({
        "content_mode": "const", "solid_link": True,
        "tile_enabled": False, "tile_target": "window_only",
        "tile_origin": "window",
    })
    after, digest_b = dump_png(project(augmented), tmp, "x13b")
    same = np.array_equal(before, after)
    return same, f"tile_enabled=False 时新旧参数输出一致 = {same}"


def main() -> int:
    rows = []
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        for label, fn in [
            ("AC-X1", ac_x1), ("AC-X2", ac_x2), ("AC-X3", ac_x3),
            ("AC-X4", ac_x4), ("AC-X5", ac_x5), ("AC-X6", ac_x6),
            ("AC-X7", ac_x7), ("AC-X8", ac_x8), ("AC-X9", ac_x9),
            ("AC-X10", ac_x10), ("AC-X11", ac_x11), ("AC-X12", ac_x12),
            ("AC-X13", ac_x13),
        ]:
            try:
                ok, evidence = fn(tmp)
            except Exception:
                ok = False
                evidence = traceback.format_exc(limit=1).replace("\n", " ")
            rows.append((label, ok, evidence))

    lines = [
        "# V1.6 验收结果（AC-X1 ~ AC-X13）",
        "",
        r"自动生成，复现：`.venv\Scripts\python.exe tests/run_acceptance_v16.py`",
        "",
        "| 编号 | 结果 | 实测证据 |",
        "|---|---|---|",
    ]
    for label, ok, evidence in rows:
        lines.append(f"| {label} | {'✅ 通过' if ok else '❌ 失败'} | {evidence} |")
    passed = sum(1 for _l, ok, _e in rows if ok)
    lines += ["", f"**合计：{passed}/{len(rows)} 通过**", ""]

    out = ROOT / "docs" / "ac_results_v1.6.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")

    console = "\n".join(lines).replace("✅", "[OK]").replace("❌", "[FAIL]")
    print(console)
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
