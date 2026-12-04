"""Project file and preset persistence (milestone M5, project I/O part here)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from app.core.config import SCHEMA_VERSION, ProjectConfig
from app.utils.errors import AppError, ConfigError

logger = logging.getLogger(__name__)


def load_project(path: Path, *, report: list[str] | None = None) -> ProjectConfig:
    """Read a ``.json`` project file, migrating if necessary.

    If *report* is given, human-readable notices about the migration are
    appended to it so the caller can surface them (FR-14 / AC-19).
    """
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise AppError(
            f"工程文件不存在：{path}",
            "确认路径拼写，或从「文件 → 最近打开」中重新选择。",
        ) from exc
    except OSError as exc:
        raise AppError(
            f"无法读取工程文件：{path}\n{exc}",
            "检查文件是否被其他程序占用，以及当前用户是否有读取权限。",
        ) from exc

    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ConfigError(
            f"工程文件不是合法的 JSON：第 {exc.lineno} 行第 {exc.colno} 列",
            "文件可能已损坏；如有自动恢复草稿，可从缓存目录找回。",
        ) from exc

    if not isinstance(data, dict):
        raise ConfigError(
            "工程文件顶层必须是一个 JSON 对象。",
            "确认选择的是本程序生成的 .json 工程文件。",
        )

    config = ProjectConfig.from_dict(data)
    version = int(data.get("schema_version", 0))
    if version < SCHEMA_VERSION:
        message = f"工程文件的 schema 版本为 {version}，已自动升级到 {SCHEMA_VERSION}。"
        logger.info("migrated project schema %d -> %d", version, SCHEMA_VERSION)
        if report is not None:
            report.append(
                message + "保存后将以新版本格式写入，旧版程序将无法再打开该文件。"
            )
    return config


def save_project(config: ProjectConfig, path: Path) -> None:
    """Write *config* to *path* atomically.

    Accepts a :class:`str` as well as a :class:`Path` so that callers in the
    CLI and in tests cannot trip over the difference.
    """
    path = Path(path)
    payload = json.dumps(
        config.to_dict(), ensure_ascii=False, indent=2, sort_keys=False
    )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(payload + "\n", encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        raise AppError(
            f"无法保存工程文件：{path}\n{exc}",
            "检查目录写权限，或另存到其他位置。",
        ) from exc


def loads_project(text: str) -> ProjectConfig:
    """Parse a project from a JSON string (used by tests and autosave)."""
    data: Any = json.loads(text)
    if not isinstance(data, dict):
        raise ConfigError("工程内容必须是 JSON 对象。")
    return ProjectConfig.from_dict(data)
