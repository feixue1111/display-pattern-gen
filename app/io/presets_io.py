"""Preset library: pattern and arrangement parameter presets (M5).

Two kinds of preset live side by side:

* **pattern presets** — a pattern type plus its parameter dict, e.g. an 8-step
  grey wedge or a 32-pixel checkerboard;
* **arrangement presets** — a sub-pixel layout description (already handled by
  :class:`~app.core.arrangement.dsl.ArrangementSpec`, this module only adds
  discovery and user-directory lookup).

Built-in presets ship inside the bundle read-only; user presets live under the
per-user application data directory so they survive a reinstall.
"""

from __future__ import annotations

import json
import logging
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import LayerConfig
from app.core.patterns.base import get_pattern, pattern_ids
from app.utils import paths
from app.utils.errors import AppError

logger = logging.getLogger(__name__)

PRESET_SUFFIX = ".json"
PATTERN_KIND = "pattern"
ARRANGEMENT_KIND = "arrangement"


@dataclass
class Preset:
    """One named, loadable parameter set."""

    name: str
    kind: str  # "pattern" | "arrangement"
    path: Path | None
    payload: dict[str, Any] = field(default_factory=dict)
    builtin: bool = False

    @property
    def type_id(self) -> str:
        """Pattern type the preset applies to (empty for arrangements)."""
        return str(self.payload.get("type", ""))

    @property
    def params(self) -> dict[str, Any]:
        raw = self.payload.get("params")
        return dict(raw) if isinstance(raw, dict) else {}

    def describe(self) -> str:
        """One-line summary for the list widget."""
        if self.kind == ARRANGEMENT_KIND:
            width = self.payload.get("cell_width_px", "?")
            height = self.payload.get("cell_height_px", "?")
            return f"{width}×{height} cell"
        return self.type_id or "?"


# --------------------------------------------------------------------------
# Directories
# --------------------------------------------------------------------------


def builtin_preset_dir(kind: str) -> Path:
    return paths.assets_dir() / "presets" / kind


def user_preset_dir(kind: str) -> Path:
    """Per-user preset directory, created on first use."""
    return paths.app_data_dir() / "presets" / kind


# --------------------------------------------------------------------------
# Reading
# --------------------------------------------------------------------------


def _load_file(path: Path, kind: str, *, builtin: bool) -> Preset | None:
    try:
        raw = path.read_text(encoding="utf-8-sig")
        payload = json.loads(raw)
    except (OSError, json.JSONDecodeError):
        logger.warning("skipping unreadable preset %s", path)
        return None
    if not isinstance(payload, dict):
        logger.warning("skipping non-object preset %s", path)
        return None

    name = str(payload.get("name") or path.stem)
    return Preset(name=name, kind=kind, path=path, payload=payload, builtin=builtin)


def list_presets(kind: str, *, include_builtin: bool = True) -> list[Preset]:
    """Every preset of *kind*, user presets shadowing built-ins by name."""
    found: dict[str, Preset] = {}

    if include_builtin:
        for path in sorted(builtin_preset_dir(kind).glob(f"*{PRESET_SUFFIX}")):
            preset = _load_file(path, kind, builtin=True)
            if preset is not None:
                found[preset.name] = preset

    user_dir = user_preset_dir(kind)
    if user_dir.is_dir():
        for path in sorted(user_dir.glob(f"*{PRESET_SUFFIX}")):
            preset = _load_file(path, kind, builtin=False)
            if preset is not None:
                found[preset.name] = preset

    return sorted(found.values(), key=lambda item: (not item.builtin, item.name))


def load_preset(path: Path, kind: str = PATTERN_KIND) -> Preset:
    """Read one preset file, raising a readable error if unusable."""
    preset = _load_file(path, kind, builtin=False)
    if preset is None:
        raise AppError(
            f"无法读取预设文件：{path}",
            "确认文件是合法的 JSON 且包含 name 与 type 字段。",
        )
    return preset


# --------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------


def _sanitise(name: str) -> str:
    illegal = '<>:"/\\|?*'
    cleaned = "".join("_" if ch in illegal or ord(ch) < 32 else ch for ch in name)
    return cleaned.strip().rstrip(".") or "preset"


def save_preset(preset: Preset, *, overwrite: bool = True) -> Path:
    """Write *preset* into the user preset directory."""
    directory = user_preset_dir(preset.kind)
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"{_sanitise(preset.name)}{PRESET_SUFFIX}"

    if target.exists() and not overwrite:
        raise AppError(
            f"预设 {preset.name!r} 已存在。",
            "换一个名称，或选择覆盖。",
        )

    payload = dict(preset.payload)
    payload["name"] = preset.name
    try:
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise AppError(
            f"无法保存预设：{target}\n{exc}",
            "检查用户数据目录的写权限。",
        ) from exc
    return target


def delete_preset(preset: Preset) -> None:
    """Remove a user preset.  Built-ins cannot be deleted."""
    if preset.builtin:
        raise AppError(
            "内置预设不能删除。",
            "可以「另存为」一个自定义预设后再修改它。",
        )
    if preset.path is None or not preset.path.exists():
        return
    try:
        preset.path.unlink()
    except OSError as exc:
        raise AppError(f"无法删除预设：{preset.path}\n{exc}") from exc


def export_preset(preset: Preset, target: Path) -> Path:
    """Copy a preset to an arbitrary path chosen by the user."""
    payload = dict(preset.payload)
    payload["name"] = preset.name
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError as exc:
        raise AppError(f"无法导出预设：{target}\n{exc}") from exc
    return target


def import_preset(source: Path, kind: str = PATTERN_KIND) -> Preset:
    """Validate and copy an external preset file into the user library."""
    preset = load_preset(source, kind)
    save_preset(preset, overwrite=True)
    logger.info("imported preset %s from %s", preset.name, source)
    return preset


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------


def validate_pattern_preset(preset: Preset) -> list[str]:
    """Return human-readable problems with a pattern preset."""
    problems: list[str] = []
    type_id = preset.type_id
    if not type_id:
        problems.append("缺少 type 字段")
        return problems
    if type_id not in pattern_ids():
        problems.append(f"未知图案类型 {type_id!r}")
        return problems

    pattern_cls = get_pattern(type_id)
    known = set(pattern_cls.default_params())
    unknown = sorted(set(preset.params) - known)
    if unknown:
        problems.append(f"未知参数：{', '.join(unknown)}")
    return problems


def apply_preset_to_layer(preset: Preset, layer: LayerConfig) -> LayerConfig:
    """Return *layer* with the preset's type and parameters applied."""
    if preset.kind != PATTERN_KIND:
        raise AppError(
            f"预设 {preset.name!r} 不是图案预设。",
            "选择图案类预设。",
        )
    pattern_cls = get_pattern(preset.type_id)
    return LayerConfig(
        id=layer.id,
        type=preset.type_id,
        params=pattern_cls.coerce_params(preset.params),
        blend=layer.blend,
        visible=layer.visible,
    )


def preset_from_layer(layer: LayerConfig, name: str) -> Preset:
    """Capture a layer's current type and parameters as a new preset."""
    return Preset(
        name=name,
        kind=PATTERN_KIND,
        path=None,
        payload={"name": name, "type": layer.type, "params": dict(layer.params)},
        builtin=False,
    )


def copy_builtin_presets_to_user(kind: str) -> int:
    """Materialise every built-in preset into the user directory.

    Offered as a convenience so users can start editing from a built-in
    without hunting for the read-only bundle path.
    """
    directory = user_preset_dir(kind)
    directory.mkdir(parents=True, exist_ok=True)
    count = 0
    for preset in list_presets(kind, include_builtin=True):
        if not preset.builtin or preset.path is None:
            continue
        target = directory / preset.path.name
        if target.exists():
            continue
        shutil.copyfile(preset.path, target)
        count += 1
    return count


def iter_presets(kinds: Iterable[str] = (PATTERN_KIND, ARRANGEMENT_KIND)) -> list[Preset]:
    out: list[Preset] = []
    for kind in kinds:
        out.extend(list_presets(kind))
    return out
