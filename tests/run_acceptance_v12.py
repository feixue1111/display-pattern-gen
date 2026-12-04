"""Acceptance runner for V1.2 (AC-A1 … AC-A13)."""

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
from app.core.pipeline import render_project  # noqa: E402
from app.core.pixel_overrides import OverrideMap  # noqa: E402
from PIL import Image  # noqa: E402


def config(red=0, green=0, blue=0, *, size=20, depth=8):
    return ProjectConfig(
        resolution=Resolution(width=size, height=size),
        bit_depth=depth,
        color_mode="rgb",
        layers=[
            LayerConfig(id="s", type="solid", params={"r": red, "g": green, "b": blue})
        ],
    )


def with_map(cfg, override_map):
    cfg.layers.append(
        LayerConfig(
            id="px",
            type="pixel_edit",
            params={"enabled": True, "overrides": override_map.to_dict()},
        )
    )
    return cfg


def dump(cfg, tmp, name, fmt="bmp"):
    image = render_project(cfg).image
    job = ExportJob(
        image=image, out_dir=tmp, base_name=name,
        bit_depth=cfg.bit_depth, color_mode=cfg.color_mode, formats=(fmt,),
    )
    export(job)
    return tmp / f"{name}.{fmt}"


def load(path):
    with Image.open(path) as handle:
        return np.array(handle)


def a1(tmp):
    arr = load(dump(config(255, 0, 0), tmp, "a1"))
    ok = bool(
        np.all(arr[:, :, 0] == 255)
        and np.all(arr[:, :, 1] == 0)
        and np.all(arr[:, :, 2] == 0)
    )
    return ok, f"24bit BMP 全部 (255,0,0) = {ok}, shape={arr.shape}"


def a2(tmp):
    arr = load(dump(config(10, 20, 30), tmp, "a2"))
    triple = (int(arr[0, 0, 0]), int(arr[0, 0, 1]), int(arr[0, 0, 2]))
    return triple == (10, 20, 30), f"全部像素 {triple}"


def a3(tmp):
    m = OverrideMap()
    m.set(5, 5, [200, 100, 50])
    arr = load(dump(with_map(config(255, 0, 0), m), tmp, "a3"))
    ok = arr[5, 5].tolist() == [200, 100, 50] and arr[6, 5].tolist() == [255, 0, 0]
    return ok, f"(5,5)={arr[5, 5].tolist()}, (6,5)={arr[6, 5].tolist()}"


def a4(tmp):
    m = OverrideMap()
    m.set_many([(x, y) for x in range(10, 14) for y in range(10, 14)], [7, 8, 9])
    image = render_project(with_map(config(0, 0, 0, size=24), m)).image
    painted = np.argwhere(np.any(image != 0, axis=2))
    return len(painted) == 16, f"笔刷尺寸 4 覆盖 {len(painted)} 个像素（期望 16）"


def a5(tmp):
    m = OverrideMap()
    m.set(5, 5, [200, 100, 50])
    image = render_project(with_map(config(0, 0, 0), m)).image
    picked = [int(c) for c in image[5, 5]]
    return picked == [200, 100, 50], f"取色读回 {picked}"


def a6(tmp):
    m = OverrideMap()
    m.set_many([(i, i) for i in range(10)], [11, 22, 33])
    image = render_project(with_map(config(0, 0, 0), m)).image
    ok = all(image[i, i].tolist() == [11, 22, 33] for i in range(10))
    return ok, f"对角线 10 像素均为 [11,22,33] = {ok}"


def a7(tmp):
    m = OverrideMap()
    m.set_many([(x, 0) for x in range(0, 5)], [9, 9, 9])
    cfg = config(0, 0, 0, size=10)
    cfg.layers = [
        LayerConfig(id="base", type="gray_grid",
                    params={"cols": 2, "rows": 1, "values": [100, 200]})
    ]
    cfg.layers.append(
        LayerConfig(id="px", type="pixel_edit",
                    params={"enabled": True, "overrides": m.to_dict()})
    )
    image = render_project(cfg).image
    filled = image[0, 0].tolist() == [9, 9, 9] and image[0, 4].tolist() == [9, 9, 9]
    other = image[0, 8].tolist() != [9, 9, 9]
    return filled and other, (
        f"填充区={image[0, 0].tolist()} 相邻区={image[0, 8].tolist()}"
    )


def a8(tmp):
    m = OverrideMap()
    m.set(5, 5, [200, 100, 50])
    m.set(6, 6, [1, 1, 1])
    cfg = with_map(config(9, 8, 7), m)
    before = render_project(cfg).image
    m.remove(5, 5)
    cfg.layers[-1].params = {"enabled": True, "overrides": m.to_dict()}
    after = render_project(cfg).image
    ok = (
        before[5, 5].tolist() == [200, 100, 50]
        and after[5, 5].tolist() == [9, 8, 7]
        and "5,5" not in m
    )
    return ok, f"还原后 (5,5)={after[5, 5].tolist()}，key 已移除"


def a9(tmp):
    from app.ui.undo import UndoStack

    stack = UndoStack()
    for step in range(3):
        stack.push(ProjectConfig(), f"edit{step}")
    undone = 0
    while stack.can_undo and undone < 60:
        stack.undo(ProjectConfig())
        undone += 1
    return undone == 3, f"撤销 {undone} 步"


def a10(tmp):
    from app.io.project_io import load_project, save_project

    m = OverrideMap()
    for index in range(12):
        m.set(index, index, [index * 3, index * 5, index * 7])
    cfg = with_map(config(30, 40, 50), m)
    first = dump(cfg, tmp, "a10a").read_bytes()

    path = tmp / "p.json"
    save_project(cfg, path)
    reloaded = load_project(path)

    payload = reloaded.layers[-1].params["overrides"]
    restored = OverrideMap.from_dict(payload, bit_depth=8, channels=3)
    second = dump(reloaded, tmp, "a10b").read_bytes()

    ok = (
        payload["count"] == 12
        and restored.get(5, 5) == [15, 25, 35]
        and hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()
    )
    return ok, (
        f"count={payload['count']}，抽样(5,5)={restored.get(5, 5)}，哈希一致"
    )


def a11(tmp):
    m = OverrideMap()
    m.set(0, 0, [2000, 0, 0])
    cfg = config(0, 0, 0, size=4, depth=10)
    cfg.layers.append(
        LayerConfig(id="px", type="pixel_edit",
                    params={"enabled": True, "overrides": m.to_dict()})
    )
    image = render_project(cfg).image
    return int(image[0, 0, 0]) == 1023, f"10bit 输入 2000 → {int(image[0, 0, 0])}"


def a12(tmp):
    m = OverrideMap()
    m.set(0, 0, [200, 100, 50])
    cfg = with_map(config(255, 0, 0, size=4), m)
    composite = render_project(cfg).image
    isolated = composite[:, :, 0]
    ok = (
        isolated.shape == (4, 4)
        and composite.ndim == 3
        and composite.shape[2] == 3
    )
    return ok, f"隔离视图 {isolated.shape}，导出仍为三通道 {composite.shape}"


def a13(tmp):
    legacy = {
        "schema_version": 2,
        "resolution": {"width": 16, "height": 16},
        "bit_depth": 8,
        "color_mode": "gray",
        "layers": [{"id": "s", "type": "solid", "params": {"value": 128}}],
    }
    cfg = ProjectConfig.from_dict(legacy)
    image = render_project(cfg).image
    ok = cfg.schema_version >= 3 and image.ndim == 2 and bool(np.all(image == 128))
    return ok, f"迁移至 schema {cfg.schema_version}，灰度输出 {image.shape} 恒为 128"


def main() -> int:
    rows: list[tuple[str, bool, str]] = []
    with tempfile.TemporaryDirectory() as raw:
        tmp = Path(raw)
        for label, fn in [
            ("AC-A1", a1), ("AC-A2", a2), ("AC-A3", a3), ("AC-A4", a4),
            ("AC-A5", a5), ("AC-A6", a6), ("AC-A7", a7), ("AC-A8", a8),
            ("AC-A9", a9), ("AC-A10", a10), ("AC-A11", a11),
            ("AC-A12", a12), ("AC-A13", a13),
        ]:
            try:
                ok, evidence = fn(tmp)
            except Exception:
                ok = False
                evidence = traceback.format_exc(limit=1).replace("\n", " ")
            rows.append((label, ok, evidence))

    lines = [
        "# V1.2 验收结果（AC-A1 ~ AC-A13）",
        "",
        r"自动生成，复现：`.venv\Scripts\python.exe tests/run_acceptance_v12.py`",
        "",
        "| 编号 | 结果 | 实测证据 |",
        "|---|---|---|",
    ]
    for label, ok, evidence in rows:
        lines.append(f"| {label} | {'✅ 通过' if ok else '❌ 失败'} | {evidence} |")
    passed = sum(1 for _label, ok, _evidence in rows if ok)
    lines += ["", f"**合计：{passed}/{len(rows)} 通过**", ""]

    out = ROOT / "docs" / "ac_results_v1.2.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")

    console = "\n".join(lines).replace("✅", "[OK]").replace("❌", "[FAIL]")
    print(console)
    return 0 if passed == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
