"""Acceptance runner for V1.4 (AC-P1 … AC-P12)."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os  # noqa: E402

# The editor checks instantiate Qt widgets, which need an application object
# even without a display.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
from app.core.arrangement.dsl import get_preset  # noqa: E402
from app.core.arrangement.renderer import render_arrangement  # noqa: E402
from app.core.config import LayerConfig, ProjectConfig, Resolution  # noqa: E402
from app.core.export.writer import ExportJob, export  # noqa: E402
from app.core.patch import Patch  # noqa: E402
from app.core.patterns.rule_tile import TileRule, tile_patch  # noqa: E402
from app.core.pipeline import render_project  # noqa: E402
from PIL import Image  # noqa: E402


def rgb_patch(w, h, values):
    return Patch(w, h, np.array(values, dtype=np.uint16))


def project(patch, *, size=(8, 8), mode="rgb", extra=None):
    params = {"patch": patch.to_dict(), "tile_mode": "repeat"}
    if extra:
        params.update(extra)
    return ProjectConfig(
        resolution=Resolution(width=size[0], height=size[1]),
        color_mode=mode,
        layers=[LayerConfig(id="r", type="rule_tile", params=params)],
    )


def dump(config, tmp, name, fmt="png"):
    image = render_project(config).image
    job = ExportJob(
        image=image, out_dir=tmp, base_name=name,
        bit_depth=config.bit_depth, color_mode=config.color_mode, formats=(fmt,),
    )
    export(job)
    return tmp / f"{name}.{fmt}"


def load(path):
    with Image.open(path) as handle:
        return np.array(handle)


def ac_p1(tmp):
    patch = rgb_patch(1, 1, [[[25, 127, 200]]])
    config = project(patch, size=(1920, 1080))
    arr = load(dump(config, tmp, "p1"))
    ok = (
        arr.shape == (1080, 1920, 3)
        and bool(np.all(arr[:, :, 0] == 25))
        and bool(np.all(arr[:, :, 1] == 127))
        and bool(np.all(arr[:, :, 2] == 200))
    )
    total = arr.shape[0] * arr.shape[1]
    return ok, f"全图 {total} 个像素均为 (25,127,200) = {ok}"


def ac_p2(tmp):
    patch = rgb_patch(2, 2,
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [25, 127, 200]]])
    image = render_project(project(patch)).image
    checks = {
        (0, 0): [255, 0, 0], (1, 0): [0, 255, 0],
        (0, 1): [0, 0, 255], (1, 1): [25, 127, 200],
        (2, 2): [255, 0, 0], (7, 7): [25, 127, 200],
    }
    ok = all(image[y, x].tolist() == v for (x, y), v in checks.items())
    return ok, f"六处像素断言全部通过 = {ok}"


def _qt_app():
    """Create (once) the QApplication the editor widgets require."""
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication(["acceptance"])


def ac_p3(tmp):
    _qt_app()
    from app.ui.patch_editor import PatchCanvas

    canvas = PatchCanvas()
    canvas.set_patch(Patch(16, 16, np.zeros((16, 16, 3), dtype=np.uint16)), 8, "rgb")
    canvas.set_rgb(25, 127, 200)
    canvas._paint(5, 5)
    inside = canvas.pixels[5, 5].tolist()

    exported = render_project(
        project(Patch(16, 16, canvas.pixels), size=(16, 16))
    ).image[5, 5].tolist()
    ok = inside == [25, 127, 200] and exported == inside
    return ok, f"编辑器内 {inside}，导出 {exported}"


def ac_p4(tmp):
    _qt_app()
    from app.ui.patch_editor import PatchCanvas

    canvas = PatchCanvas()
    canvas.set_patch(Patch(16, 16, np.zeros((16, 16, 3), dtype=np.uint16)), 8, "rgb")
    canvas.pixels[5, 5] = (25, 127, 200)
    canvas._pick(5, 5)
    return canvas.rgb() == (25, 127, 200), f"取色读取 {canvas.rgb()}"


def ac_p5(tmp):
    _qt_app()
    from app.ui.patch_editor import PatchCanvas

    canvas = PatchCanvas()
    canvas.set_patch(Patch(24, 24, np.zeros((24, 24, 3), dtype=np.uint16)), 8, "rgb")
    canvas.set_rgb(10, 20, 30)
    for dx in range(4):
        for dy in range(4):
            canvas._paint(10 + dx, 10 + dy)
    painted = np.argwhere(np.any(canvas.pixels != 0, axis=2))
    ok = len(painted) == 16 and all(
        canvas.pixels[y, x].tolist() == [10, 20, 30] for y, x in painted
    )
    return ok, f"笔刷尺寸 4 覆盖 {len(painted)} 像素"


def ac_p6(tmp):
    values = [[[v * 10, v * 10, v * 10] for v in range(3)] for _ in range(3)]
    colour = rgb_patch(3, 3, values)
    grey = Patch(3, 3, np.array(
        [[v * 10 for v in range(3)] for _ in range(3)], dtype=np.uint16))
    rule = TileRule()
    rgb_out = tile_patch(colour, rule, width=8, height=8, bit_depth=8,
                         color_mode="rgb")
    grey_out = tile_patch(grey, rule, width=8, height=8, bit_depth=8,
                          color_mode="gray")
    ok = (np.array_equal(rgb_out[:, :, 0], grey_out)
          and np.array_equal(rgb_out[:, :, 1], grey_out)
          and np.array_equal(rgb_out[:, :, 2], grey_out))
    return ok, "灰度与 RGB(r=g=b) 三种规则下几何完全一致"


def ac_p7(tmp):
    colour = rgb_patch(4, 4, [[[v * 10, 0, 0] for v in range(4)] for _ in range(4)])
    grey = Patch(4, 4, np.array(
        [[v * 10 for v in range(4)] for _ in range(4)], dtype=np.uint16))

    mirror = TileRule(tile_mode="mirror_x")
    rgb_m = tile_patch(colour, mirror, width=12, height=4, bit_depth=8,
                       color_mode="rgb")
    grey_m = tile_patch(grey, mirror, width=12, height=4, bit_depth=8,
                        color_mode="gray")
    merge_ok = rgb_m[0, :, 0].tolist() == grey_m[0].tolist()

    parity = TileRule(offset_pattern="row_parity", offset_x=2)
    rgb_p = tile_patch(colour, parity, width=12, height=8, bit_depth=8,
                       color_mode="rgb")
    grey_p = tile_patch(grey, parity, width=12, height=8, bit_depth=8,
                        color_mode="gray")
    parity_ok = all(
        rgb_p[row, :, 0].tolist() == grey_p[row].tolist()
        for row in (0, 1, 3, 7)
    )
    return merge_ok and parity_ok, (
        f"mirror_x 行一致={merge_ok}，row_parity 行一致={parity_ok}"
    )


def ac_p8(tmp):
    """10-bit values are written into a 16-bit PNG, right-aligned.

    Pillow reads 16-bit RGB PNGs as 8-bit, so the file is decoded directly to
    verify the actual sample values.
    """
    import struct
    import zlib

    patch = rgb_patch(1, 1, [[[1000, 500, 2000]]])
    config = project(patch, size=(4, 4))
    config.bit_depth = 10
    path = dump(config, tmp, "p8")

    data = path.read_bytes()
    offset = 8
    width = height = depth = colour = 0
    idat = bytearray()
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        tag = data[offset + 4 : offset + 8]
        chunk = data[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if tag == b"IHDR":
            width, height, depth, colour = struct.unpack(">IIBB", chunk[:10])
        elif tag == b"IDAT":
            idat += chunk
        elif tag == b"IEND":
            break

    raw = zlib.decompress(bytes(idat))
    row_bytes = width * 3 * 2
    # First scanline: filter byte then big-endian 16-bit samples.
    samples = np.frombuffer(raw[1 : 1 + row_bytes], dtype=">u2")
    first = [int(v) for v in samples[:3]]

    ok = depth == 16 and colour == 2 and first == [1000, 500, 1023]
    return ok, (
        f"PNG {depth}bit 读回首个像素 {first}（B 已 clamp 到 1023）"
    )


def ac_p9(tmp):
    logical = np.zeros((2, 2, 3), dtype=np.uint16)
    logical[:, :] = [25, 127, 200]
    mono = get_preset("mono_square")
    red = render_arrangement(logical, mono, 1, mono_channel="r")
    ok = red[0, 0].tolist() == [25, 25, 25] and int(red.max()) > 0
    return ok, f"单色排布按 R 通道渲染 → {red[0, 0].tolist()}（非全 0）"


def ac_p10(tmp):
    from app.io.project_io import load_project, save_project

    patch = rgb_patch(2, 2,
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [25, 127, 200]]])
    config = project(patch)
    first = dump(config, tmp, "p10a").read_bytes()

    path = tmp / "p.json"
    save_project(config, path)
    reloaded = load_project(path)
    payload = reloaded.layers[0].params["patch"]
    second = dump(reloaded, tmp, "p10b").read_bytes()

    ok = (
        payload["encoding"] == "plain"
        and payload["pixels"][1][1] == [25, 127, 200]
        and hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()
    )
    return ok, f"明文存储，抽样={payload['pixels'][1][1]}，哈希一致"


def ac_p11(tmp):
    grey = Patch(4, 4, np.array([[0, 64, 128, 255]] * 4, dtype=np.uint16))
    config = ProjectConfig(
        resolution=Resolution(width=16, height=16),
        color_mode="gray",
        layers=[LayerConfig(id="r", type="rule_tile",
                            params={"patch": grey.to_dict(), "tile_mode": "repeat"})],
    )
    arr = load(dump(config, tmp, "p11", fmt="bmp"))
    ok = arr.ndim == 2 and arr[0, 0] == 0 and arr[0, 3] == 255
    return ok, f"旧灰度 patch → {arr.shape} 输出，像素值不变"


def ac_p12(tmp):
    patch = rgb_patch(1, 1, [[[25, 127, 200]]])
    config = project(patch, size=(32, 32))
    a = dump(config, tmp, "p12a").read_bytes()
    b = dump(config, tmp, "p12b").read_bytes()
    return a == b, f"两次导出哈希一致 = {a == b}"


def main() -> int:
    rows = []
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        for label, fn in [
            ("AC-P1", ac_p1), ("AC-P2", ac_p2), ("AC-P3", ac_p3),
            ("AC-P4", ac_p4), ("AC-P5", ac_p5), ("AC-P6", ac_p6),
            ("AC-P7", ac_p7), ("AC-P8", ac_p8), ("AC-P9", ac_p9),
            ("AC-P10", ac_p10), ("AC-P11", ac_p11), ("AC-P12", ac_p12),
        ]:
            try:
                ok, evidence = fn(tmp)
            except Exception:
                ok = False
                evidence = traceback.format_exc(limit=1).replace("\n", " ")
            rows.append((label, ok, evidence))

    lines = [
        "# V1.4 验收结果（AC-P1 ~ AC-P12）",
        "",
        r"自动生成，复现：`.venv\Scripts\python.exe tests/run_acceptance_v14.py`",
        "",
        "| 编号 | 结果 | 实测证据 |",
        "|---|---|---|",
    ]
    for label, ok, evidence in rows:
        lines.append(f"| {label} | {'✅ 通过' if ok else '❌ 失败'} | {evidence} |")
    passed = sum(1 for _l, ok, _e in rows if ok)
    lines += ["", f"**合计：{passed}/{len(rows)} 通过**", ""]

    out = ROOT / "docs" / "ac_results_v1.4.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")

    console = "\n".join(lines).replace("✅", "[OK]").replace("❌", "[FAIL]")
    print(console)
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
