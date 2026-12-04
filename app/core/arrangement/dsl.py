"""Sub-pixel arrangement description (DSL) — FR-3.

An arrangement describes how one *logical pixel* is built from physical
sub-pixels.  It is pure data: no Qt, no rendering, so it can be validated and
round-tripped headlessly.

Renderer geometry decision (confirmed with the user as Q3): the supersample
factor ``s`` is authoritative.  The bitmap is always ``logical × s``, and the
DSL's ``cell_width_px`` / ``cell_height_px`` are a *design-grid* coordinate
system that is scaled uniformly onto that ``s×s`` output cell.  This keeps
AC-03 exactly true: a cell declared 3 sub-pixels wide with ``s = 3`` fills the
output cell, and the output width is ``logical_width × 3`` regardless of the
sub-pixels' declared sizes.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal

from app.utils.errors import ArrangementError, ValidationReport

logger = logging.getLogger(__name__)

SUB_PIXEL_COLORS: Final[tuple[str, ...]] = ("R", "G", "B", "W")
SHAPES: Final[tuple[str, ...]] = ("rect", "circle", "poly")
OFFSET_PATTERNS: Final[tuple[str, ...]] = ("none", "row_parity", "hex")
VALID_SUPERSAMPLE: Final[tuple[int, ...]] = (1, 2, 4)

MIN_CELL: Final[int] = 1
MAX_CELL: Final[int] = 64


@dataclass(frozen=True)
class Subpixel:
    """One physical sub-pixel inside a cell, in design-grid coordinates."""

    id: str
    color: Literal["R", "G", "B", "W"]
    shape: Literal["rect", "circle", "poly"] = "rect"
    x: int = 0
    y: int = 0
    w: int = 1
    h: int = 1
    points: tuple[tuple[int, int], ...] = ()

    def validate(self, cell_w: int, cell_h: int) -> list[str]:
        problems: list[str] = []
        if self.color not in SUB_PIXEL_COLORS:
            problems.append(f"子像素 {self.id} 颜色 {self.color!r} 无效")
        if self.shape not in SHAPES:
            problems.append(f"子像素 {self.id} 形状 {self.shape!r} 无效")
        if self.w <= 0 or self.h <= 0:
            problems.append(f"子像素 {self.id} 尺寸必须为正（{self.w}×{self.h}）")
        if self.x < 0 or self.y < 0:
            problems.append(f"子像素 {self.id} 坐标不能为负")
        if self.x + self.w > cell_w or self.y + self.h > cell_h:
            problems.append(
                f"子像素 {self.id} 超出 {cell_w}×{cell_h} 的 cell 范围"
            )
        if self.shape == "poly" and len(self.points) < 3:
            problems.append(f"子像素 {self.id} 为 poly 时至少需要 3 个顶点")
        return problems

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "color": self.color,
            "shape": self.shape,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
        }
        if self.points:
            payload["points"] = [list(point) for point in self.points]
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Subpixel:
        raw_points = data.get("points") or ()
        points: list[tuple[int, int]] = []
        if isinstance(raw_points, list | tuple):
            for item in raw_points:
                if isinstance(item, list | tuple) and len(item) >= 2:
                    try:
                        points.append((int(item[0]), int(item[1])))
                    except (TypeError, ValueError):
                        continue
        return cls(
            id=str(data.get("id", "")),
            color=str(data.get("color", "R")),  # type: ignore[arg-type]
            shape=str(data.get("shape", "rect")),  # type: ignore[arg-type]
            x=int(_as_int(data.get("x"), 0)),
            y=int(_as_int(data.get("y"), 0)),
            w=int(_as_int(data.get("w"), 1)),
            h=int(_as_int(data.get("h"), 1)),
            points=tuple(points),
        )


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class ArrangementSpec:
    """A complete sub-pixel layout for one cell."""

    name: str
    cell_width_px: int
    cell_height_px: int
    subpixels: tuple[Subpixel, ...]
    row_offset_px: int = 0
    col_offset_px: int = 0
    offset_pattern: Literal["none", "row_parity", "hex"] = "none"
    description: str = ""

    # -- validation --------------------------------------------------------

    def issues(self) -> ValidationReport:
        report = ValidationReport()
        if not self.name:
            report.error("arrangement.name", "排布名称不能为空")
        if not (MIN_CELL <= self.cell_width_px <= MAX_CELL):
            report.error(
                "arrangement.cell_width_px",
                f"cell 宽度必须在 {MIN_CELL}–{MAX_CELL}，当前 {self.cell_width_px}",
                "调整排布描述中的 cell_width_px。",
            )
        if not (MIN_CELL <= self.cell_height_px <= MAX_CELL):
            report.error(
                "arrangement.cell_height_px",
                f"cell 高度必须在 {MIN_CELL}–{MAX_CELL}，当前 {self.cell_height_px}",
                "调整排布描述中的 cell_height_px。",
            )
        if not self.subpixels:
            report.error(
                "arrangement.subpixels",
                "排布中没有任何子像素",
                "至少定义一个子像素。",
            )
        if self.offset_pattern not in OFFSET_PATTERNS:
            report.error(
                "arrangement.offset_pattern",
                f"未知偏移方式 {self.offset_pattern!r}",
                f"可选：{', '.join(OFFSET_PATTERNS)}。",
            )

        seen: set[str] = set()
        for subpixel in self.subpixels:
            for problem in subpixel.validate(self.cell_width_px, self.cell_height_px):
                report.error("arrangement.subpixels", problem)
            if subpixel.id in seen:
                report.error(
                    "arrangement.subpixels",
                    f"子像素 id {subpixel.id!r} 重复",
                )
            seen.add(subpixel.id)
        return report

    def validate(self) -> None:
        """Raise :class:`ArrangementError` if the spec is unusable."""
        report = self.issues()
        if not report.ok:
            raise ArrangementError(
                "排布描述无效：" + "；".join(str(i) for i in report.errors),
                "检查排布 JSON 的字段与取值范围。",
            )

    # -- helpers -----------------------------------------------------------

    @property
    def color_set(self) -> tuple[str, ...]:
        """Distinct colours present, in declaration order."""
        seen: list[str] = []
        for subpixel in self.subpixels:
            if subpixel.color not in seen:
                seen.append(subpixel.color)
        return tuple(seen)

    @property
    def is_monochrome(self) -> bool:
        return len(self.color_set) <= 1

    def with_overrides(self, override: dict[str, Any]) -> ArrangementSpec:
        """Apply a project's field overrides to this spec.

        Recognised keys: ``cell_width_px``, ``cell_height_px``,
        ``row_offset_px``, ``col_offset_px``, ``offset_pattern``,
        ``subpixels`` (a full replacement list).
        """
        if not override:
            return self

        data = self.to_dict()
        for key in (
            "cell_width_px",
            "cell_height_px",
            "row_offset_px",
            "col_offset_px",
            "offset_pattern",
        ):
            if key in override:
                data[key] = override[key]
        if "subpixels" in override:
            data["subpixels"] = override["subpixels"]
        return ArrangementSpec.from_dict(data)

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "cell_width_px": self.cell_width_px,
            "cell_height_px": self.cell_height_px,
            "subpixels": [subpixel.to_dict() for subpixel in self.subpixels],
            "row_offset_px": self.row_offset_px,
            "col_offset_px": self.col_offset_px,
            "offset_pattern": self.offset_pattern,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArrangementSpec:
        if not isinstance(data, dict):
            raise ArrangementError(
                "排布描述必须是 JSON 对象。",
                "检查排布文件的顶层结构。",
            )
        raw_subpixels = data.get("subpixels") or ()
        subpixels: list[Subpixel] = []
        if isinstance(raw_subpixels, list | tuple):
            for item in raw_subpixels:
                if isinstance(item, dict):
                    subpixels.append(Subpixel.from_dict(item))
        return cls(
            name=str(data.get("name", "unnamed")),
            cell_width_px=_as_int(data.get("cell_width_px"), 3),
            cell_height_px=_as_int(data.get("cell_height_px"), 1),
            subpixels=tuple(subpixels),
            row_offset_px=_as_int(data.get("row_offset_px"), 0),
            col_offset_px=_as_int(data.get("col_offset_px"), 0),
            offset_pattern=str(data.get("offset_pattern", "none")),  # type: ignore[arg-type]
            description=str(data.get("description", "")),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, text: str) -> ArrangementSpec:
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ArrangementError(
                f"排布 JSON 解析失败：第 {exc.lineno} 行第 {exc.colno} 列",
                "检查文件是否为合法 JSON。",
            ) from exc
        return cls.from_dict(data)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json() + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ArrangementSpec:
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            raise ArrangementError(
                f"无法读取排布文件：{path}\n{exc}",
                "确认路径正确且有读取权限。",
            ) from exc
        return cls.from_json(text)


# --------------------------------------------------------------------------
# Built-in presets (FR-3 requires >= 6)
# --------------------------------------------------------------------------

BUILTIN_PRESETS: Final[dict[str, dict[str, Any]]] = {
    "rgb_stripe": {
        "name": "RGB 条状",
        "description": "标准条状排布，R/G/B 水平三次像素",
        "cell_width_px": 3,
        "cell_height_px": 1,
        "subpixels": [
            {"id": "r", "color": "R", "shape": "rect", "x": 0, "y": 0, "w": 1, "h": 1},
            {"id": "g", "color": "G", "shape": "rect", "x": 1, "y": 0, "w": 1, "h": 1},
            {"id": "b", "color": "B", "shape": "rect", "x": 2, "y": 0, "w": 1, "h": 1},
        ],
    },
    "bgr_stripe": {
        "name": "BGR 条状（反序）",
        "description": "R/G/B 顺序反转的条状排布",
        "cell_width_px": 3,
        "cell_height_px": 1,
        "subpixels": [
            {"id": "b", "color": "B", "shape": "rect", "x": 0, "y": 0, "w": 1, "h": 1},
            {"id": "g", "color": "G", "shape": "rect", "x": 1, "y": 0, "w": 1, "h": 1},
            {"id": "r", "color": "R", "shape": "rect", "x": 2, "y": 0, "w": 1, "h": 1},
        ],
    },
    "rgbw_stripe": {
        "name": "RGBW 条状",
        "description": "四色条状排布，含白色子像素",
        "cell_width_px": 4,
        "cell_height_px": 1,
        "subpixels": [
            {"id": "r", "color": "R", "shape": "rect", "x": 0, "y": 0, "w": 1, "h": 1},
            {"id": "g", "color": "G", "shape": "rect", "x": 1, "y": 0, "w": 1, "h": 1},
            {"id": "b", "color": "B", "shape": "rect", "x": 2, "y": 0, "w": 1, "h": 1},
            {"id": "w", "color": "W", "shape": "rect", "x": 3, "y": 0, "w": 1, "h": 1},
        ],
    },
    "pentile": {
        "name": "PenTile（菱形近似）",
        "description": "2×2 cell，绿色对角双点、红蓝各一，模拟 PenTile 子像素稀疏",
        "cell_width_px": 2,
        "cell_height_px": 2,
        "subpixels": [
            {"id": "g1", "color": "G", "shape": "circle", "x": 0, "y": 0, "w": 1, "h": 1},
            {"id": "r", "color": "R", "shape": "circle", "x": 1, "y": 0, "w": 1, "h": 1},
            {"id": "b", "color": "B", "shape": "circle", "x": 0, "y": 1, "w": 1, "h": 1},
            {"id": "g2", "color": "G", "shape": "circle", "x": 1, "y": 1, "w": 1, "h": 1},
        ],
    },
    "diamond": {
        "name": "菱形（Diamond）",
        "description": "3×2 cell，红蓝上下错位、绿色居中，菱形子像素轮廓",
        "cell_width_px": 3,
        "cell_height_px": 2,
        "subpixels": [
            {
                "id": "b",
                "color": "B",
                "shape": "poly",
                "x": 0,
                "y": 0,
                "w": 2,
                "h": 2,
                "points": [[1, 0], [2, 1], [1, 2], [0, 1]],
            },
            {"id": "g", "color": "G", "shape": "rect", "x": 1, "y": 0, "w": 1, "h": 2},
            {
                "id": "r",
                "color": "R",
                "shape": "poly",
                "x": 1,
                "y": 0,
                "w": 2,
                "h": 2,
                "points": [[2, 0], [3, 1], [2, 2], [1, 1]],
            },
        ],
        "row_offset_px": 1,
        "offset_pattern": "row_parity",
    },
    "delta_triad": {
        "name": "Delta / Triad（三角形）",
        "description": "3×2 cell，R/G/B 呈三角排列，奇数行偏移半个 cell",
        "cell_width_px": 3,
        "cell_height_px": 2,
        "subpixels": [
            {"id": "r", "color": "R", "shape": "circle", "x": 0, "y": 0, "w": 1, "h": 1},
            {"id": "g", "color": "G", "shape": "circle", "x": 2, "y": 0, "w": 1, "h": 1},
            {"id": "b", "color": "B", "shape": "circle", "x": 1, "y": 1, "w": 1, "h": 1},
        ],
        "col_offset_px": 1,
        "offset_pattern": "row_parity",
    },
    "hex_honeycomb": {
        "name": "六边形蜂窝",
        "description": "4×4 cell，子像素呈蜂窝状交错，奇数行整行偏移",
        "cell_width_px": 4,
        "cell_height_px": 4,
        "subpixels": [
            {
                "id": "r", "color": "R", "shape": "poly", "x": 0, "y": 0, "w": 2, "h": 2,
                "points": [[1, 0], [2, 1], [1, 2], [0, 1]],
            },
            {
                "id": "g", "color": "G", "shape": "poly", "x": 2, "y": 0, "w": 2, "h": 2,
                "points": [[3, 0], [4, 1], [3, 2], [2, 1]],
            },
            {
                "id": "b", "color": "B", "shape": "poly", "x": 2, "y": 2, "w": 2, "h": 2,
                "points": [[3, 2], [4, 3], [3, 4], [2, 3]],
            },
            {
                "id": "r2", "color": "R", "shape": "poly", "x": 0, "y": 2, "w": 2, "h": 2,
                "points": [[1, 2], [2, 3], [1, 4], [0, 3]],
            },
        ],
        "row_offset_px": 2,
        "offset_pattern": "hex",
    },
    "mono_square": {
        "name": "方形单色像素",
        "description": "无子像素拆分，一个逻辑像素对应一个物理像素",
        "cell_width_px": 1,
        "cell_height_px": 1,
        "subpixels": [
            {"id": "w", "color": "W", "shape": "rect", "x": 0, "y": 0, "w": 1, "h": 1},
        ],
    },
}


def preset_names() -> tuple[str, ...]:
    return tuple(BUILTIN_PRESETS)


def get_preset(name: str) -> ArrangementSpec:
    """Materialise a built-in preset, raising a readable error if unknown."""
    try:
        data = BUILTIN_PRESETS[name]
    except KeyError:
        raise ArrangementError(
            f"未知的排布预设 {name!r}",
            f"可用预设：{', '.join(preset_names())}。",
        ) from None
    return ArrangementSpec.from_dict(data)


def all_presets() -> list[ArrangementSpec]:
    return [get_preset(name) for name in preset_names()]


def _load_presets_dir() -> None:
    """Merge user preset JSON files found in ``assets/presets/arrangement``."""
    from app.utils import paths

    directory = paths.assets_dir() / "presets" / "arrangement"
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.json")):
        try:
            spec = ArrangementSpec.load(path)
        except ArrangementError:
            logger.warning("skipping invalid arrangement preset %s", path)
            continue
        if spec.issues().ok:
            BUILTIN_PRESETS.setdefault(path.stem, spec.to_dict())


_load_presets_dir()
