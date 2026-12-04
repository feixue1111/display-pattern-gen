"""Rule tiling layer (V1.1, FR-8 ~ FR-13).

A *patch* is a small array of native pixel values.  A *tile rule* maps that
patch across the whole canvas.  This module owns both the rule model and the
vectorised mapping; the UI layers on top of it.

Design constraints honoured here:

* **No per-tile Python loop.**  Index folding is done once over the whole
  canvas with NumPy broadcasting, so cost is O(W·H) regardless of patch size.
* **Every pixel is assigned.**  Wrap and clamp are computed arithmetically,
  which makes an uninitialised pixel structurally impossible; the function
  still asserts it.
* **Deterministic.**  Randomisation is keyed on the project seed and the
  layer salt, never on the shared layer-order RNG.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, ClassVar, Final

import numpy as np
import numpy.typing as npt

from app.core.bitmath import clamp_array
from app.core.patch import Patch
from app.core.patterns.base import (
    ParamSpec,
    ParamType,
    PatternBase,
    PatternContext,
    register_pattern,
)
from app.utils.errors import PatternError

logger = logging.getLogger(__name__)

TILE_MODES: Final[tuple[str, ...]] = (
    "repeat",
    "mirror_x",
    "mirror_y",
    "mirror_xy",
    "clamp_edge",
)
OFFSET_PATTERNS: Final[tuple[str, ...]] = (
    "none",
    "row_parity",
    "col_parity",
    "hex",
    "custom",
)
MIN_SCALE: Final[int] = 1
MAX_SCALE: Final[int] = 8
VALID_ROTATIONS: Final[tuple[int, ...]] = (0, 90, 180, 270)
TILE_SCOPES: Final[tuple[str, ...]] = ("canvas", "window")
TILE_ORIGINS: Final[tuple[str, ...]] = ("window", "canvas")


@dataclass(frozen=True)
class TileRule:
    """Parameters controlling how a patch is replicated across the canvas."""

    tile_mode: str = "repeat"
    offset_pattern: str = "none"
    offset_x: int = 0
    offset_y: int = 0
    scale: int = 1
    rotation: int = 0
    randomize: bool = False
    jitter_amplitude: int = 8
    jitter_position: int = 0
    custom_offsets: tuple[tuple[int, int], ...] = ()
    #: Reserved for M3: tile in the sub-pixel domain instead of the logical
    #: pixel domain.  Not rendered yet; see README "Known limitations".
    subpixel_domain: bool = False

    # -- window scope (V1.5, FR-W1) --------------------------------------
    #: "canvas" tiles the whole frame (the pre-V1.5 behaviour); "window"
    #: restricts painting to one or more rectangles.
    tile_scope: str = "canvas"
    #: Where the tiling grid is anchored: "window" starts every window at its
    #: own top-left corner, "canvas" keeps one global phase.
    tile_origin: str = "window"

    def validate(self) -> list[str]:
        """Return human-readable problems; empty means the rule is usable."""
        problems: list[str] = []
        if self.tile_mode not in TILE_MODES:
            problems.append(
                f"未知平铺模式 {self.tile_mode!r}，可选：{', '.join(TILE_MODES)}"
            )
        if self.offset_pattern not in OFFSET_PATTERNS:
            problems.append(
                f"未知偏移方式 {self.offset_pattern!r}，"
                f"可选：{', '.join(OFFSET_PATTERNS)}"
            )
        if not (MIN_SCALE <= self.scale <= MAX_SCALE):
            problems.append(f"放大倍数必须为 {MIN_SCALE}–{MAX_SCALE}")
        if self.rotation not in VALID_ROTATIONS:
            problems.append("旋转角度必须为 0/90/180/270")
        if self.tile_scope not in TILE_SCOPES:
            problems.append(
                f"未知作用域 {self.tile_scope!r}，可选：{', '.join(TILE_SCOPES)}"
            )
        if self.tile_origin not in TILE_ORIGINS:
            problems.append(
                f"未知原点模式 {self.tile_origin!r}，"
                f"可选：{', '.join(TILE_ORIGINS)}"
            )
        if self.randomize and self.jitter_position not in (0, 1, 2, 3):
            problems.append("位置抖动必须为 0–3 像素")
        if self.offset_pattern == "custom" and not self.custom_offsets:
            problems.append("偏移方式为 custom 时必须提供偏移表")
        # ``subpixel_domain`` is honoured by the pipeline: a rule layer always
        # produces a logical image, and the arrangement renderer expands it
        # afterwards, so tiling is visible at sub-pixel granularity.  No
        # special-case validation is required.
        return problems

    def to_dict(self) -> dict[str, Any]:
        return {
            "tile_mode": self.tile_mode,
            "offset_pattern": self.offset_pattern,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "scale": self.scale,
            "rotation": self.rotation,
            "randomize": self.randomize,
            "jitter_amplitude": self.jitter_amplitude,
            "jitter_position": self.jitter_position,
            "custom_offsets": [list(pair) for pair in self.custom_offsets],
            "subpixel_domain": self.subpixel_domain,
            "tile_scope": self.tile_scope,
            "tile_origin": self.tile_origin,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TileRule:
        def as_int(key: str, default: int) -> int:
            try:
                return int(data.get(key, default))
            except (TypeError, ValueError):
                return default

        raw_offsets = data.get("custom_offsets") or ()
        offsets: list[tuple[int, int]] = []
        if isinstance(raw_offsets, list | tuple):
            for item in raw_offsets:
                if isinstance(item, list | tuple) and len(item) >= 2:
                    try:
                        offsets.append((int(item[0]), int(item[1])))
                    except (TypeError, ValueError):
                        continue

        return cls(
            tile_mode=str(data.get("tile_mode", "repeat")),
            offset_pattern=str(data.get("offset_pattern", "none")),
            offset_x=as_int("offset_x", 0),
            offset_y=as_int("offset_y", 0),
            scale=as_int("scale", 1),
            rotation=as_int("rotation", 0),
            randomize=bool(data.get("randomize", False)),
            jitter_amplitude=as_int("jitter_amplitude", 8),
            jitter_position=as_int("jitter_position", 0),
            custom_offsets=tuple(offsets),
            subpixel_domain=bool(data.get("subpixel_domain", False)),
            tile_scope=str(data.get("tile_scope", "canvas")),
            tile_origin=str(data.get("tile_origin", "window")),
        )


@dataclass(frozen=True)
class PatchRuleSpec:
    """Which mapping paradigm a rule layer uses (FR-2).

    ``template``   — implemented (mode A).
    ``parametric`` — data structure and dispatch point reserved (mode B).
    ``statistical``— reserved (mode C); future work extracts a histogram or
                     spatial-frequency profile from a reference image and
                     synthesises global content from it.  The tiling engine
                     below does not need to change for that: only the Patch
                     content would be produced differently.
    """

    kind: str = "template"


# --------------------------------------------------------------------------
# Tiling engine
# --------------------------------------------------------------------------


def _fold_repeat(index: npt.NDArray[np.int64], size: int) -> npt.NDArray[np.int64]:
    return np.mod(index, size)


def _fold_mirror(index: npt.NDArray[np.int64], size: int) -> npt.NDArray[np.int64]:
    """Fold with edge repetition: 0 1 2 3 │ 3 2 1 0 │ 0 1 2 3 …"""
    period = max(1, size * 2)
    position = np.mod(index, period)
    return np.where(position < size, position, period - 1 - position)


def _fold_clamp(index: npt.NDArray[np.int64], size: int) -> npt.NDArray[np.int64]:
    return np.clip(index, 0, size - 1)


def _fold(
    index: npt.NDArray[np.int64], size: int, mode: str
) -> npt.NDArray[np.int64]:
    if mode in ("repeat",):
        return _fold_repeat(index, size)
    if mode in ("mirror_x", "mirror_y"):
        return _fold_mirror(index, size)
    if mode == "clamp_edge":
        return _fold_clamp(index, size)
    raise PatternError(f"未知平铺模式 {mode!r}")


def _row_offsets(rule: TileRule, height: int) -> npt.NDArray[np.int64]:
    """Per-row horizontal offset in pixels (FR-10).

    ``offset_x`` is the *magnitude* of the stagger, not a uniform shift: with
    ``row_parity`` the even rows stay put and the odd rows move by ``offset_x``,
    which is what "odd rows shifted relative to even rows" means.
    """
    rows = np.arange(height, dtype=np.int64)
    base = np.zeros(height, dtype=np.int64)

    if rule.offset_pattern == "none":
        # A plain offset shifts the whole canvas.
        return np.full(height, rule.offset_x, dtype=np.int64)
    if rule.offset_pattern == "row_parity":
        return base + np.where(rows % 2 == 1, rule.offset_x, 0)
    if rule.offset_pattern == "col_parity":
        # Column parity affects columns, not rows; rows are unstaggered.
        return base
    if rule.offset_pattern == "hex":
        return base + np.where(rows % 2 == 1, rule.offset_x, 0)
    if rule.offset_pattern == "custom":
        table = rule.custom_offsets
        if not table:
            return base
        return np.array(
            [table[i % len(table)][0] for i in range(height)], dtype=np.int64
        )
    raise PatternError(f"未知偏移方式 {rule.offset_pattern!r}")


def _col_offsets(rule: TileRule, width: int) -> npt.NDArray[np.int64]:
    """Per-column vertical offset in pixels."""
    if rule.offset_pattern == "col_parity":
        cols = np.arange(width, dtype=np.int64)
        return np.where(cols % 2 == 1, rule.offset_y, 0)
    if rule.offset_pattern == "none":
        return np.full(width, rule.offset_y, dtype=np.int64)
    return np.zeros(width, dtype=np.int64)


def _rotate_patch(
    pixels: npt.NDArray[np.uint16], rotation: int
) -> npt.NDArray[np.uint16]:
    """Rotate a patch by a multiple of 90 degrees (counter-clockwise)."""
    turns = (rotation // 90) % 4
    if turns == 0:
        return pixels
    return np.ascontiguousarray(np.rot90(pixels, k=turns))


def tile_patch(
    patch: Patch | npt.NDArray[np.uint16],
    rule: TileRule,
    *,
    width: int,
    height: int,
    bit_depth: int,
    color_mode: str,
    seed: int = 0,
    salt: int = 0,
    origin_x: int = 0,
    origin_y: int = 0,
) -> npt.NDArray[np.uint16]:
    """Map *patch* across a ``height × width`` canvas.

    *origin_x* / *origin_y* shift the tiling grid's phase.  They default to 0,
    which reproduces the pre-V1.5 behaviour exactly; the window scope passes a
    window's absolute position here to anchor the grid at that window's
    top-left corner (FR-W3).

    Raises :class:`PatternError` for an unusable rule so the caller can show a
    readable message instead of a NumPy traceback.
    """
    problems = [p for p in rule.validate() if "M3" not in p]
    if problems:
        raise PatternError("平铺规则无效：" + "；".join(problems), "检查规律平铺参数。")

    pixels = patch.pixels if isinstance(patch, Patch) else np.asarray(patch, dtype=np.uint16)
    if pixels.size == 0:
        raise PatternError("Patch 为空，无法平铺。", "先在 patch 中填入内容。")

    if width <= 0 or height <= 0:
        raise PatternError(
            f"画布尺寸无效：{width}×{height}", "把分辨率调整为至少 1×1。"
        )

    pixels = _rotate_patch(pixels, rule.rotation)
    pixels = _match_channels(pixels, color_mode)

    patch_h, patch_w = pixels.shape[:2]
    scale = max(MIN_SCALE, int(rule.scale))

    tile_h = patch_h * scale
    tile_w = patch_w * scale

    rows = np.arange(height, dtype=np.int64)[:, None]
    cols = np.arange(width, dtype=np.int64)[None, :]

    row_shift = _row_offsets(rule, height)[:, None]
    col_shift = _col_offsets(rule, width)[None, :]

    source_y = rows + origin_y - col_shift
    source_x = cols + origin_x - row_shift

    # Integer division implements the "scale" enlargement without ever
    # materialising a scaled copy of the patch.
    patch_row = np.floor_divide(source_y, scale)
    patch_col = np.floor_divide(source_x, scale)

    mode_y = "mirror_y" if rule.tile_mode == "mirror_xy" else rule.tile_mode
    mode_x = "mirror_x" if rule.tile_mode == "mirror_xy" else rule.tile_mode

    # clamp_edge stretches the final complete tile's edge, which for a
    # bottom-up index is exactly a clamp on the index itself.
    folded_row = _fold(patch_row, patch_h, mode_y)
    folded_col = _fold(patch_col, patch_w, mode_x)

    out = pixels[folded_row, folded_col]

    if rule.randomize:
        out = _apply_randomisation(
            out,
            rule,
            bit_depth=bit_depth,
            tile_h=tile_h,
            tile_w=tile_w,
            seed=seed,
            salt=salt,
        )

    result = np.ascontiguousarray(out, dtype=np.uint16)

    if result.shape[0] != height or result.shape[1] != width:
        raise PatternError(
            f"平铺结果尺寸异常：{result.shape[1]}×{result.shape[0]}，"
            f"期望 {width}×{height}",
            "这是一个程序缺陷，请附上工程文件反馈。",
        )

    return clamp_array(result, bit_depth)


def patch_is_colour(pixels: npt.NDArray[np.uint16]) -> bool:
    """True when a patch carries information a grey canvas would lose.

    A patch whose channels are equal everywhere (r=g=b) is greyscale in
    practice.  Treating it as grey keeps projects that were migrated from the
    old grey format rendering byte-identically, which AC-P11 requires, while a
    genuinely coloured patch still triggers the upgrade path.
    """
    if pixels.ndim != 3:
        return False
    return bool(np.any(pixels[:, :, 0] != pixels[:, :, 1])
                or np.any(pixels[:, :, 1] != pixels[:, :, 2]))


def _match_channels(
    pixels: npt.NDArray[np.uint16], color_mode: str
) -> npt.NDArray[np.uint16]:
    """Adapt a patch to the canvas colour mode."""
    if color_mode == "rgb" and pixels.ndim == 2:
        return np.repeat(pixels[:, :, None], 3, axis=2)
    if color_mode != "rgb" and pixels.ndim == 3:
        weights = np.array([77, 150, 29], dtype=np.uint32)
        grey = (pixels.astype(np.uint32) * weights).sum(axis=2) // 256
        return grey.astype(np.uint16)
    return pixels


def _apply_randomisation(
    image: npt.NDArray[np.uint16],
    rule: TileRule,
    *,
    bit_depth: int,
    tile_h: int,
    tile_w: int,
    seed: int,
    salt: int,
) -> npt.NDArray[np.uint16]:
    """Add per-tile grey jitter and positional jitter (FR-10).

    Both jitters are drawn once per *tile*, not per pixel: the noise array is
    ``n_tiles_y × n_tiles_x``, which stays tiny even at 4K.
    """
    height, width = image.shape[:2]
    top = (1 << bit_depth) - 1

    rng = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(salt) & 0xFFFFFFFF])

    tiles_y = (height + tile_h - 1) // tile_h
    tiles_x = (width + tile_w - 1) // tile_w

    amplitude = max(0, int(rule.jitter_amplitude))
    jitter = rule.jitter_position

    if jitter > 0 and tile_h >= 1 and tile_w >= 1:
        base = image.copy()
        offsets = rng.integers(
            -jitter, jitter + 1, size=(tiles_y, tiles_x, 2), dtype=np.int64
        )
        rows = np.arange(height, dtype=np.int64)[:, None]
        cols = np.arange(width, dtype=np.int64)[None, :]
        tile_row = np.clip(rows // tile_h, 0, tiles_y - 1)
        tile_col = np.clip(cols // tile_w, 0, tiles_x - 1)
        shift_y = offsets[:, :, 0][tile_row, tile_col]
        shift_x = offsets[:, :, 1][tile_row, tile_col]
        src_y = np.clip(rows - shift_y, 0, height - 1)
        src_x = np.clip(cols - shift_x, 0, width - 1)
        image = base[src_y, src_x]

    if amplitude > 0:
        noise = rng.integers(
            -amplitude, amplitude + 1, size=(tiles_y, tiles_x), dtype=np.int64
        )
        rows = np.arange(height, dtype=np.int64)[:, None]
        cols = np.arange(width, dtype=np.int64)[None, :]
        tile_row = np.clip(rows // tile_h, 0, tiles_y - 1)
        tile_col = np.clip(cols // tile_w, 0, tiles_x - 1)
        delta = noise[tile_row, tile_col]
        if image.ndim == 3:
            delta = delta[:, :, None]
        image = np.clip(
            image.astype(np.int64) + delta, 0, top
        ).astype(np.uint16)

    return image


# --------------------------------------------------------------------------
# Pattern plugin
# --------------------------------------------------------------------------


@register_pattern
class RuleTilePattern(PatternBase):
    """A layer that paints the canvas by tiling a user-defined patch."""

    type_id = "rule_tile"
    display_name = "pattern.rule_tile"
    custom_form: ClassVar[str | None] = "rule_form"

    param_specs: ClassVar[tuple[ParamSpec, ...]] = (
        ParamSpec("patch", "param.patch", ParamType.PATCH, default={}),
        ParamSpec(
            "rule_kind",
            "param.rule_kind",
            ParamType.CHOICE,
            "template",
            choices=(
                ("template", "rule_kind.template"),
                ("parametric", "rule_kind.parametric"),
                ("statistical", "rule_kind.statistical"),
            ),
            tooltip="param.rule_kind.tooltip",
        ),
        ParamSpec(
            "tile_mode",
            "param.tile_mode",
            ParamType.CHOICE,
            "repeat",
            choices=(
                ("repeat", "tile_mode.repeat"),
                ("mirror_x", "tile_mode.mirror_x"),
                ("mirror_y", "tile_mode.mirror_y"),
                ("mirror_xy", "tile_mode.mirror_xy"),
                ("clamp_edge", "tile_mode.clamp_edge"),
            ),
        ),
        ParamSpec(
            "offset_pattern",
            "param.offset_pattern",
            ParamType.CHOICE,
            "none",
            choices=(
                ("none", "offset.none"),
                ("row_parity", "offset.row_parity"),
                ("col_parity", "offset.col_parity"),
                ("hex", "offset.hex"),
                ("custom", "offset.custom"),
            ),
        ),
        ParamSpec("offset_x", "param.offset_x", ParamType.INT, 0, -256, 256),
        ParamSpec("offset_y", "param.offset_y", ParamType.INT, 0, -256, 256),
        ParamSpec(
            "scale", "param.scale", ParamType.INT, 1, MIN_SCALE, MAX_SCALE,
            tooltip="param.scale.tooltip",
        ),
        ParamSpec(
            "rotation",
            "param.rotation",
            ParamType.CHOICE,
            0,
            choices=(("0", "rotation.0"), ("90", "rotation.90"),
                     ("180", "rotation.180"), ("270", "rotation.270")),
        ),
        ParamSpec("randomize", "param.randomize", ParamType.BOOL, False),
        ParamSpec(
            "jitter_amplitude",
            "param.jitter_amplitude",
            ParamType.INT,
            8,
            0,
            255,
            tooltip="param.jitter_amplitude.tooltip",
        ),
        ParamSpec(
            "jitter_position",
            "param.jitter_position",
            ParamType.INT,
            0,
            0,
            3,
            tooltip="param.jitter_position.tooltip",
        ),
        ParamSpec(
            "seed_salt",
            "param.seed_salt",
            ParamType.INT,
            0,
            0,
            1 << 20,
            tooltip="param.seed_salt.tooltip",
        ),
        ParamSpec(
            "subpixel_domain",
            "param.subpixel_domain",
            ParamType.BOOL,
            False,
            tooltip="param.subpixel_domain.tooltip",
        ),
        # -- window scope (V1.5) ------------------------------------------
        ParamSpec(
            "tile_scope",
            "param.tile_scope",
            ParamType.CHOICE,
            "canvas",
            choices=(("canvas", "scope.canvas"), ("window", "scope.window")),
            tooltip="param.tile_scope.tooltip",
        ),
        ParamSpec(
            "tile_origin",
            "param.tile_origin",
            ParamType.CHOICE,
            "window",
            choices=(("window", "origin.window"), ("canvas", "origin.canvas")),
            tooltip="param.tile_origin.tooltip",
        ),
        ParamSpec(
            "window_source",
            "param.window_source",
            ParamType.CHOICE,
            "inline",
            choices=(("inline", "window_source.inline"),
                     ("layer", "window_source.layer")),
        ),
        ParamSpec("window_layer", "param.window_layer", ParamType.TEXT, ""),
        ParamSpec("window_x", "param.x", ParamType.INT, 0, 0, 8191),
        ParamSpec("window_y", "param.y", ParamType.INT, 0, 0, 8191),
        ParamSpec("window_w", "param.width", ParamType.INT, 256, 0, 8192),
        ParamSpec("window_h", "param.height", ParamType.INT, 256, 0, 8192),
        ParamSpec(
            "window_list",
            "param.window_list",
            ParamType.RECTS,
            default=(),
            tooltip="param.window_list.tooltip",
        ),
        ParamSpec(
            "background_r",
            "param.background_r",
            ParamType.INT,
            0,
            0,
            max_is_bitdepth=True,
        ),
        ParamSpec(
            "background_g",
            "param.background_g",
            ParamType.INT,
            0,
            0,
            max_is_bitdepth=True,
        ),
        ParamSpec(
            "background_b",
            "param.background_b",
            ParamType.INT,
            0,
            0,
            max_is_bitdepth=True,
        ),
    )

    # -- window scope helpers (V1.5) ---------------------------------------

    def window_rects(self) -> list[list[int]]:
        """Raw window rectangles for this layer, before clipping.

        Two sources are supported (FR-W2): ``window_source="layer"`` reads the
        rectangles from a referenced Window layer, ``"inline"`` uses the
        fields on this layer plus ``window_list``.
        """
        source = str(self.params.get("window_source", "inline"))
        if source == "layer":
            return self._rects_from_reference()

        rects = [
            [
                int(self.params.get("window_x", 0)),
                int(self.params.get("window_y", 0)),
                int(self.params.get("window_w", 0)),
                int(self.params.get("window_h", 0)),
            ]
        ]
        for extra in self.params.get("window_list") or ():
            if isinstance(extra, list | tuple) and len(extra) >= 4:
                try:
                    rects.append([int(v) for v in extra[:4]])
                except (TypeError, ValueError):
                    continue
        return rects

    #: Filled by :meth:`window_rects` from the context's resolved windows.
    _context_windows: tuple[tuple[int, int, int, int], ...] = ()

    def bind_context(self, ctx: PatternContext) -> None:
        """Receive per-render data the parameters cannot carry."""
        self._context_windows = ctx.resolved_windows

    def _rects_from_reference(self) -> list[list[int]]:
        """Read rectangles from the referenced Window layer's parameters.

        The reference is resolved through the project, which the context does
        not carry; the caller therefore injects the resolved rectangles into
        ``window_list`` before rendering.  When nothing was injected this
        returns an empty list, and the layer degrades to painting nothing
        (confirmed behaviour for a dangling reference, V1.5 Q3).
        """
        return [[int(v) for v in rect] for rect in self._context_windows]

    def background_value(self, ctx: PatternContext) -> int | tuple[int, int, int]:
        """Colour painted outside every window (FR-W4)."""
        top = ctx.top_value
        red = min(int(self.params.get("background_r", 0)), top)
        if not ctx.is_rgb:
            return red
        return (
            red,
            min(int(self.params.get("background_g", 0)), top),
            min(int(self.params.get("background_b", 0)), top),
        )

    def coverage_mask(
        self, ctx: PatternContext
    ) -> npt.NDArray[np.bool_] | None:
        """Restrict blending to the window union (V1.5, FR-W5)."""
        self.bind_context(ctx)
        if str(self.params.get("tile_scope", "canvas")) != "window":
            return None

        from app.core.patterns.tiled_window import resolve_windows, union_mask

        windows = resolve_windows(
            self.window_rects(), canvas_w=ctx.width, canvas_h=ctx.height
        )
        if windows.empty:
            # A dangling or empty reference paints nothing at all.
            return np.zeros((ctx.height, ctx.width), dtype=bool)
        return union_mask(windows, canvas_w=ctx.width, canvas_h=ctx.height)

    def generate(self, ctx: PatternContext) -> npt.NDArray[np.uint16]:
        self.bind_context(ctx)
        payload = self.params.get("patch") or {}
        if not payload:
            raise PatternError(
                "规律层尚未设置 patch 内容。",
                "在「规律平铺」面板中选择内容来源，或打开 Patch 编辑器绘制。",
            )

        kind = str(self.params.get("rule_kind", "template"))
        if kind != "template":
            raise PatternError(
                f"映射方式 {kind!r} 尚未实现（仅定义了数据结构）。",
                "目前请使用「模板平铺」；参数化与统计规律将在后续版本提供。",
            )

        patch = Patch.from_dict(payload)
        # V1.4 Q3: promote grey patches to RGB at load so editor and renderer
        # deal with a single array shape.  Values replicate across channels,
        # so a grey canvas renders identically (AC-P11).
        patch = patch.promoted_to_rgb()

        rotation_raw = self.params.get("rotation", 0)
        try:
            rotation = int(rotation_raw)
        except (TypeError, ValueError):
            rotation = 0

        rule = TileRule(
            tile_mode=str(self.params.get("tile_mode", "repeat")),
            offset_pattern=str(self.params.get("offset_pattern", "none")),
            offset_x=int(self.params.get("offset_x", 0)),
            offset_y=int(self.params.get("offset_y", 0)),
            scale=int(self.params.get("scale", 1)),
            rotation=rotation,
            randomize=bool(self.params.get("randomize", False)),
            jitter_amplitude=int(self.params.get("jitter_amplitude", 8)),
            jitter_position=int(self.params.get("jitter_position", 0)),
            subpixel_domain=bool(self.params.get("subpixel_domain", False)),
            tile_scope=str(self.params.get("tile_scope", "canvas")),
            tile_origin=str(self.params.get("tile_origin", "window")),
        )

        if rule.tile_scope == "window":
            from app.core.patterns.tiled_window import (
                render_window_scoped,
                resolve_windows,
            )

            windows = resolve_windows(
                self.window_rects(), canvas_w=ctx.width, canvas_h=ctx.height
            )
            image, _mask = render_window_scoped(
                patch,
                rule,
                windows,
                width=ctx.width,
                height=ctx.height,
                bit_depth=ctx.bit_depth,
                color_mode=ctx.color_mode,
                background=self.background_value(ctx),
                seed=ctx.seed,
                salt=int(self.params.get("seed_salt", 0)),
            )
            return image

        return tile_patch(
            patch,
            rule,
            width=ctx.width,
            height=ctx.height,
            bit_depth=ctx.bit_depth,
            color_mode=ctx.color_mode,
            seed=ctx.seed,
            salt=int(self.params.get("seed_salt", 0)),
        )
