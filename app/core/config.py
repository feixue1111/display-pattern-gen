"""Project configuration model.

Field names follow the specification in the task document exactly:

    ProjectConfig:
      resolution: {width, height, keep_aspect}
      bit_depth: int
      color_mode: "gray" | "rgb"
      arrangement: {preset, override, supersample}
      layers: [{id, type, params, blend, visible}]
      export: {formats, jpeg_quality, png_compress,
               filename_template, output_dir}
      random_seed: int
      schema_version: int

The model is a plain dataclass tree so it can be constructed, compared and
round-tripped without Qt or pydantic.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Final, Literal

from app.core.bitmath import SUPPORTED_BIT_DEPTHS
from app.utils.errors import ValidationReport

SCHEMA_VERSION: Final[int] = 5

#: Version history:
#:   1 — initial release
#:   2 — ``rule_tile`` layer type added
#:   3 — per-pixel RGB overrides on ``pixel_edit``; grey projects are
#:       unaffected because the new parameters default to disabled/empty.
#:   4 — window-scoped tiling on ``rule_tile``; ``tile_scope`` defaults to
#:       "canvas", so a v3 project tiles exactly as before.
#:   5 — the Window pattern gained content/tiling parameters.  They all
#:       default to the pre-V1.6 behaviour, so an old Window layer renders
#:       identically.
#:
#: Only the version number changed on disk; layer parameters live in the
#: free-form ``params`` dict, so older files load unchanged.  The bump lets an
#: older build refuse a newer file with a readable message instead of failing
#: on an unknown parameter.

MIN_DIMENSION: Final[int] = 1
MAX_DIMENSION: Final[int] = 8192

#: Sub-pixel supersampling bounds.  The UI offers 1x/2x/4x as quick picks but
#: the model is generic so that a 3x cell (as used by AC-03) is expressible.
MIN_SUPERSAMPLE: Final[int] = 1
MAX_SUPERSAMPLE: Final[int] = 8

ColorMode = Literal["gray", "rgb"]
BlendMode = Literal["over", "add", "max", "min"]

BLEND_MODES: Final[tuple[str, ...]] = ("over", "add", "max", "min")
COLOR_MODES: Final[tuple[str, ...]] = ("gray", "rgb")
SUPPORTED_FORMATS: Final[tuple[str, ...]] = ("png", "bmp", "jpg")

RESOLUTION_PRESETS: Final[tuple[tuple[int, int], ...]] = (
    (64, 64),
    (128, 128),
    (320, 240),
    (640, 480),
    (800, 480),
    (1024, 768),
    (1280, 720),
    (1920, 1080),
    (2560, 1440),
    (3840, 2160),
)

DEFAULT_FILENAME_TEMPLATE: Final[str] = (
    "{pattern}_{resolution}_{bitdepth}_{date}_{time}_{index}"
)

#: Placeholders understood by :mod:`app.core.export.filename`.
FILENAME_PLACEHOLDERS: Final[tuple[str, ...]] = (
    "{pattern}",
    "{resolution}",
    "{bitdepth}",
    "{date}",
    "{time}",
    "{index}",
    "{pag}",
    "{seed}",
)


# --------------------------------------------------------------------------
# Sub-structures
# --------------------------------------------------------------------------


@dataclass
class Resolution:
    width: int = 1920
    height: int = 1080
    keep_aspect: bool = False

    def validate(self, report: ValidationReport) -> None:
        for name, value in (("width", self.width), ("height", self.height)):
            if not isinstance(value, int) or isinstance(value, bool):
                report.error(
                    f"resolution.{name}",
                    f"必须为整数，当前为 {value!r}",
                    "请输入 1–8192 之间的整数。",
                )
            elif not (MIN_DIMENSION <= value <= MAX_DIMENSION):
                report.error(
                    f"resolution.{name}",
                    f"{value} 超出允许范围 {MIN_DIMENSION}–{MAX_DIMENSION}",
                    f"请把{('宽' if name == 'width' else '高')}度改为 "
                    f"{MIN_DIMENSION}–{MAX_DIMENSION} 之间的值。",
                )

    @property
    def pixels(self) -> int:
        return self.width * self.height

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "keep_aspect": self.keep_aspect,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Resolution:
        return cls(
            width=_as_int(data.get("width"), 1920),
            height=_as_int(data.get("height"), 1080),
            keep_aspect=bool(data.get("keep_aspect", False)),
        )


@dataclass
class ArrangementConfig:
    preset: str = "rgb_stripe"
    override: dict[str, Any] = field(default_factory=dict)
    supersample: int = 1
    #: When False the arrangement is bypassed entirely and the output bitmap
    #: equals the logical resolution ("pure pixel mode", FR-3).
    enabled: bool = True
    #: Which channel a monochrome (W-only) layout reads (V1.4 FR-P4).
    #: "r" | "g" | "b" | "luma".
    mono_channel: str = "r"

    def validate(self, report: ValidationReport) -> None:
        if not isinstance(self.preset, str) or not self.preset:
            report.error(
                "arrangement.preset",
                "必须指定一个排布预设名称",
                "请在内置预设列表中选择，或导入自定义排布 JSON。",
            )
        # FR-3 offers 1x/2x/4x in the UI, but the renderer is generic and the
        # acceptance criteria use 3x, so the model accepts any factor from 1
        # to 8.  The UI keeps its three quick-pick buttons and allows a custom
        # value.
        if not isinstance(self.supersample, int) or isinstance(self.supersample, bool):
            report.error(
                "arrangement.supersample",
                f"超采样倍率必须为整数，当前为 {self.supersample!r}",
                "选择 1×–8× 之间的整数。",
            )
        elif not (MIN_SUPERSAMPLE <= self.supersample <= MAX_SUPERSAMPLE):
            report.error(
                "arrangement.supersample",
                f"超采样倍率必须为 {MIN_SUPERSAMPLE}–{MAX_SUPERSAMPLE}，"
                f"当前为 {self.supersample}",
                f"选择 {MIN_SUPERSAMPLE}×–{MAX_SUPERSAMPLE}× 之间的整数。",
            )
        if self.mono_channel not in ("r", "g", "b", "luma"):
            report.error(
                "arrangement.mono_channel",
                f"单色排布通道必须为 r/g/b/luma，当前为 {self.mono_channel!r}",
                "在像素排列面板中重新选择通道。",
            )
        if not isinstance(self.override, dict):
            report.error(
                "arrangement.override",
                "override 必须为对象",
                "检查工程的 arrangement.override 字段。",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset,
            "override": copy.deepcopy(self.override),
            "supersample": self.supersample,
            "enabled": self.enabled,
            "mono_channel": self.mono_channel,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArrangementConfig:
        override = data.get("override")
        return cls(
            preset=str(data.get("preset", "rgb_stripe")),
            override=dict(override) if isinstance(override, dict) else {},
            supersample=_as_int(data.get("supersample"), 1),
            enabled=bool(data.get("enabled", True)),
            mono_channel=str(data.get("mono_channel", "r")),
        )


@dataclass
class LayerConfig:
    id: str
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    blend: str = "over"
    visible: bool = True

    def validate(self, report: ValidationReport, index: int) -> None:
        prefix = f"layers[{index}]"
        if not isinstance(self.id, str) or not self.id:
            report.error(f"{prefix}.id", "图层 id 不能为空", "为图层指定唯一 id。")
        if not isinstance(self.type, str) or not self.type:
            report.error(
                f"{prefix}.type",
                "图层类型不能为空",
                "选择一种图案类型。",
            )
        if self.blend not in BLEND_MODES:
            report.error(
                f"{prefix}.blend",
                f"未知混合模式 {self.blend!r}",
                f"可选值：{', '.join(BLEND_MODES)}。",
            )
        if not isinstance(self.params, dict):
            report.error(
                f"{prefix}.params",
                "params 必须为对象",
                "检查工程文件中该图层的 params 字段。",
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "params": copy.deepcopy(self.params),
            "blend": self.blend,
            "visible": self.visible,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LayerConfig:
        return cls(
            id=str(data.get("id", "")),
            type=str(data.get("type", "")),
            params=dict(data.get("params") or {}),
            blend=str(data.get("blend", "over")),
            visible=bool(data.get("visible", True)),
        )


@dataclass
class ExportConfig:
    formats: list[str] = field(default_factory=lambda: ["png"])
    jpeg_quality: int = 95
    png_compress: int = 6
    filename_template: str = DEFAULT_FILENAME_TEMPLATE
    output_dir: str = ""
    #: "native" (default) or "msb".  Resolved in Q2: native is authoritative.
    sixteen_bit_align: str = "native"

    def validate(self, report: ValidationReport) -> None:
        if not self.formats:
            report.error(
                "export.formats",
                "至少需要选择一种导出格式",
                f"从 {', '.join(SUPPORTED_FORMATS)} 中至少勾选一项。",
            )
            return
        unknown = [f for f in self.formats if f not in SUPPORTED_FORMATS]
        if unknown:
            report.error(
                "export.formats",
                f"不支持的格式：{', '.join(unknown)}",
                f"可选格式：{', '.join(SUPPORTED_FORMATS)}。",
            )
        if not (1 <= self.jpeg_quality <= 100):
            report.error(
                "export.jpeg_quality",
                f"JPEG 质量必须为 1–100，当前为 {self.jpeg_quality}",
                "把质量调整到 1–100。",
            )
        if not (0 <= self.png_compress <= 9):
            report.error(
                "export.png_compress",
                f"PNG 压缩级别必须为 0–9，当前为 {self.png_compress}",
                "把压缩级别调整到 0–9。",
            )
        if self.sixteen_bit_align not in ("native", "msb"):
            report.error(
                "export.sixteen_bit_align",
                f"未知对齐方式 {self.sixteen_bit_align!r}",
                "可选 native 或 msb。",
            )
        for placeholder in _iter_placeholders(self.filename_template):
            if placeholder not in FILENAME_PLACEHOLDERS:
                report.error(
                    "export.filename_template",
                    f"未知占位符 {placeholder}",
                    f"可用占位符：{', '.join(FILENAME_PLACEHOLDERS)}。",
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "formats": list(self.formats),
            "jpeg_quality": self.jpeg_quality,
            "png_compress": self.png_compress,
            "filename_template": self.filename_template,
            "output_dir": self.output_dir,
            "sixteen_bit_align": self.sixteen_bit_align,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExportConfig:
        formats = data.get("formats")
        if not isinstance(formats, list):
            formats = ["png"]
        return cls(
            formats=[str(f).lower() for f in formats],
            jpeg_quality=_as_int(data.get("jpeg_quality"), 95),
            png_compress=_as_int(data.get("png_compress"), 6),
            filename_template=str(
                data.get("filename_template", DEFAULT_FILENAME_TEMPLATE)
            ),
            output_dir=str(data.get("output_dir", "")),
            sixteen_bit_align=str(data.get("sixteen_bit_align", "native")),
        )


def _as_int(value: Any, default: int) -> int:
    """Coerce *value* to int, returning *default* when it is not numeric.

    Project files come from disk and may be hand-edited or corrupted; a bad
    field must degrade to a sane default rather than crash the loader.
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if math.isfinite(value) else default
    if isinstance(value, str):
        try:
            return int(value.strip(), 0)  # accepts 0x prefixed values too
        except (TypeError, ValueError):
            return default
    return default


def _as_float(value: Any, default: float) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, int | float):
        result = float(value)
        return result if math.isfinite(result) else default
    if isinstance(value, str):
        try:
            result = float(value.strip())
        except (TypeError, ValueError):
            return default
        return result if math.isfinite(result) else default
    return default


def _iter_placeholders(template: str) -> list[str]:
    """Return the ``{name}`` tokens present in *template*."""
    found: list[str] = []
    i = 0
    length = len(template)
    while i < length:
        if template[i] == "{":
            end = template.find("}", i + 1)
            if end == -1:
                break
            found.append(template[i : end + 1])
            i = end + 1
        else:
            i += 1
    return found


# --------------------------------------------------------------------------
# Root configuration
# --------------------------------------------------------------------------


@dataclass
class ProjectConfig:
    schema_version: int = SCHEMA_VERSION
    resolution: Resolution = field(default_factory=Resolution)
    bit_depth: int = 8
    color_mode: str = "gray"
    arrangement: ArrangementConfig = field(default_factory=ArrangementConfig)
    layers: list[LayerConfig] = field(
        default_factory=lambda: [
            LayerConfig(id="layer-1", type="solid", params={"value": 128})
        ]
    )
    export: ExportConfig = field(default_factory=ExportConfig)
    random_seed: int = 0

    # -- validation --------------------------------------------------------

    def validate(self) -> ValidationReport:
        report = ValidationReport()

        self.resolution.validate(report)

        if self.bit_depth not in SUPPORTED_BIT_DEPTHS:
            report.error(
                "bit_depth",
                f"不支持的位深 {self.bit_depth!r}",
                f"可选值：{', '.join(str(b) for b in SUPPORTED_BIT_DEPTHS)}。",
            )
        if self.color_mode not in COLOR_MODES:
            report.error(
                "color_mode",
                f"未知色彩模式 {self.color_mode!r}",
                f"可选值：{', '.join(COLOR_MODES)}。",
            )
        if not isinstance(self.random_seed, int) or isinstance(self.random_seed, bool):
            report.error(
                "random_seed",
                "随机种子必须为整数",
                "输入一个整数，例如 0 或 12345。",
            )

        self.arrangement.validate(report)
        self.export.validate(report)

        if not self.layers:
            report.warn(
                "layers",
                "图层栈为空，将输出全黑图像",
                "添加一个图案图层。",
            )
        seen_ids: set[str] = set()
        for index, layer in enumerate(self.layers):
            layer.validate(report, index)
            if layer.id in seen_ids:
                report.error(
                    f"layers[{index}].id",
                    f"图层 id {layer.id!r} 重复",
                    "每个图层必须使用唯一 id。",
                )
            seen_ids.add(layer.id)

        output_w, output_h = self.output_size()
        if output_w > 16384 or output_h > 16384:
            report.error(
                "resolution",
                f"输出位图 {output_w}×{output_h} 超过 16384 单边上限",
                "降低分辨率或超采样倍率，或关闭子像素渲染。",
            )

        return report

    # -- derived values ----------------------------------------------------

    def ensure_layer_ids(self) -> None:
        """Give every layer a stable unique id if it lacks one."""
        used = {layer.id for layer in self.layers if layer.id}
        counter = 1
        for layer in self.layers:
            if layer.id:
                continue
            while f"layer-{counter}" in used:
                counter += 1
            layer.id = f"layer-{counter}"
            used.add(layer.id)

    @property
    def effective_supersample(self) -> int:
        """Supersample factor actually used, always a sane positive integer.

        A malformed project file can carry a non-numeric or out-of-range
        value; rather than letting ``output_size()`` raise, the factor falls
        back to 1 and validation reports the real problem separately.
        """
        if not self.arrangement.enabled:
            return 1
        raw = self.arrangement.supersample
        if not isinstance(raw, int) or isinstance(raw, bool):
            return 1
        if not (MIN_SUPERSAMPLE <= raw <= MAX_SUPERSAMPLE):
            return 1
        return raw

    def output_size(self) -> tuple[int, int]:
        """Bitmap dimensions after sub-pixel expansion (FR-3 semantics).

        Per the confirmed decision Q3, the supersample factor ``s`` is
        authoritative: output = logical resolution × s.
        """
        s = self.effective_supersample
        return self.resolution.width * s, self.resolution.height * s

    def estimated_memory_bytes(self) -> int:
        """Peak resident estimate for one full pipeline run.

        Accounts for the logical image, the expanded bitmap, and the
        temporary float buffers the arrangement renderer needs.
        """
        w, h = self.resolution.width, self.resolution.height
        channels = 3 if self.color_mode == "rgb" else 1
        logical = w * h * channels * 2  # uint16
        ow, oh = self.output_size()
        bitmap = ow * oh * channels * 2
        # Renderer keeps a float32 coverage buffer plus a uint16 output copy.
        renderer_extra = ow * oh * channels * (4 + 2)
        return logical + bitmap + renderer_extra

    def estimated_file_bytes(self, fmt: str) -> int:
        """Rough on-disk size estimate shown in the status bar."""
        ow, oh = self.output_size()
        channels = 3 if self.color_mode == "rgb" else 1
        if fmt == "bmp":
            depth = 24 if channels == 3 else 8
            row = ((ow * depth + 31) // 32) * 4
            palette = 0 if channels == 3 else 256 * 4
            return 54 + palette + row * oh
        if fmt == "jpg":
            # Empirical: ~1.2 bits per pixel for high-quality 4:4:4 content.
            return int(ow * oh * 3 * 0.15) + 1024
        # PNG: strongly content-dependent; use 40% of raw for a realistic hint.
        depth_bytes = 2 if self.bit_depth > 8 else 1
        return int(ow * oh * channels * depth_bytes * 0.4)

    # -- serialisation -----------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "resolution": self.resolution.to_dict(),
            "bit_depth": self.bit_depth,
            "color_mode": self.color_mode,
            "arrangement": self.arrangement.to_dict(),
            "layers": [layer.to_dict() for layer in self.layers],
            "export": self.export.to_dict(),
            "random_seed": self.random_seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProjectConfig:
        """Build a config, migrating older schemas where possible.

        Raises :class:`~app.utils.errors.ConfigError` only for a *newer*
        schema, which this build cannot understand.
        """
        version = int(data.get("schema_version", 0))
        migrated = _migrate(dict(data), version)

        layers_raw = migrated.get("layers")
        if not isinstance(layers_raw, list):
            layers = [LayerConfig(id="layer-1", type="solid", params={"value": 128})]
        else:
            layers = [LayerConfig.from_dict(item) for item in layers_raw]

        config = cls(
            schema_version=SCHEMA_VERSION,
            resolution=Resolution.from_dict(migrated.get("resolution") or {}),
            bit_depth=_as_int(migrated.get("bit_depth"), 8),
            color_mode=str(migrated.get("color_mode", "gray")),
            arrangement=ArrangementConfig.from_dict(migrated.get("arrangement") or {}),
            layers=layers,
            export=ExportConfig.from_dict(migrated.get("export") or {}),
            random_seed=_as_int(migrated.get("random_seed"), 0),
        )
        config.ensure_layer_ids()
        return config

    def clone(self) -> ProjectConfig:
        return ProjectConfig.from_dict(self.to_dict())


def _migrate(data: dict[str, Any], version: int) -> dict[str, Any]:
    """Upgrade older project files to the current schema."""
    from app.utils.errors import ConfigError

    if version > SCHEMA_VERSION:
        raise ConfigError(
            f"工程文件的 schema 版本为 {version}，高于本程序支持的 {SCHEMA_VERSION}。",
            "请升级程序后再打开该工程。",
        )
    if version == SCHEMA_VERSION:
        return data

    migrated_from = version

    # version 0 (or missing): pre-release files had no schema_version, no
    # arrangement block and no colour mode.
    if version < 1:
        if "arrangement" not in data:
            data["arrangement"] = {
                "preset": "rgb_stripe",
                "override": {},
                "supersample": 1,
            }
        if "color_mode" not in data:
            data["color_mode"] = "gray"
        version = 1

    # version 1 -> 2: the rule-tile layer arrived.  Nothing needs reshaping:
    # existing layer params are untouched and new fields default themselves.
    # Records are kept here so the migration chain stays explicit.
    if version < 2:
        version = 2

    # version 2 -> 3: per-pixel RGB editing.  Existing projects need no
    # rewriting: the new pixel_edit parameters default to disabled, so a grey
    # project renders exactly as before.  The solid layer's value is carried
    # into r/g/b by the pattern itself (see SolidPattern), which is why no
    # data migration is required here either.
    if version < 3:
        version = 3

    # version 3 -> 4: window-scoped tiling.  Nothing to rewrite: tile_scope
    # defaults to "canvas" and tile_origin to "window", and neither has any
    # effect while the scope is canvas.
    if version < 4:
        version = 4

    # version 4 -> 5: Window content and tiling.  Old Window layers carry
    # only x/y/w/h/value; the new parameters self-default (content_mode =
    # "const", tile_enabled = False) and the untiled path is byte-identical.
    if version < 5:
        version = 5

    if "export" not in data:
        data["export"] = {}
    if "random_seed" not in data:
        data["random_seed"] = 0
    data["schema_version"] = SCHEMA_VERSION
    data.setdefault("_migrated_from", migrated_from)
    return data
