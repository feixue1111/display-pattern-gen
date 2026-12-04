"""Tests for project file persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.core.config import SCHEMA_VERSION, LayerConfig, ProjectConfig, Resolution
from app.io.project_io import load_project, loads_project, save_project
from app.utils.errors import AppError, ConfigError


class TestSaveLoad:
    def test_roundtrip(self, tmp_path: Path) -> None:
        original = ProjectConfig(
            resolution=Resolution(width=800, height=480),
            bit_depth=10,
            color_mode="rgb",
            random_seed=4242,
            layers=[LayerConfig(id="a", type="gradient", params={"gamma": 2.2})],
        )
        path = tmp_path / "proj.json"
        save_project(original, path)
        restored = load_project(path)
        assert restored.to_dict() == original.to_dict()

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        path = tmp_path / "nested" / "deep" / "proj.json"
        save_project(ProjectConfig(), path)
        assert path.exists()

    def test_atomic_write_leaves_no_temp_file(self, tmp_path: Path) -> None:
        path = tmp_path / "atomic.json"
        save_project(ProjectConfig(), path)
        assert not list(tmp_path.glob("*.tmp"))

    def test_utf8_chinese_path_content(self, tmp_path: Path) -> None:
        config = ProjectConfig()
        config.export.output_dir = "D:/输出 目录"
        path = tmp_path / "工程.json"
        save_project(config, path)
        text = path.read_text(encoding="utf-8")
        assert "输出 目录" in text
        assert load_project(path).export.output_dir == "D:/输出 目录"

    def test_output_is_pretty_printed(self, tmp_path: Path) -> None:
        path = tmp_path / "pretty.json"
        save_project(ProjectConfig(), path)
        text = path.read_text(encoding="utf-8")
        assert "\n  " in text
        assert json.loads(text)["schema_version"] == SCHEMA_VERSION


class TestLoadErrors:
    def test_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(AppError, match="不存在"):
            load_project(tmp_path / "nope.json")

    def test_invalid_json_reports_position(self, tmp_path: Path) -> None:
        path = tmp_path / "broken.json"
        path.write_text('{"a": 1,,}', encoding="utf-8")
        with pytest.raises(ConfigError, match="不是合法的 JSON"):
            load_project(path)

    def test_non_object_top_level(self, tmp_path: Path) -> None:
        path = tmp_path / "array.json"
        path.write_text("[1, 2, 3]", encoding="utf-8")
        with pytest.raises(ConfigError, match="JSON 对象"):
            load_project(path)

    def test_utf8_bom_accepted(self, tmp_path: Path) -> None:
        path = tmp_path / "bom.json"
        payload = json.dumps(ProjectConfig().to_dict(), ensure_ascii=False)
        path.write_text(payload, encoding="utf-8-sig")
        assert load_project(path).schema_version == SCHEMA_VERSION


class TestLoadsProject:
    def test_string_roundtrip(self) -> None:
        text = json.dumps(ProjectConfig(random_seed=7).to_dict())
        assert loads_project(text).random_seed == 7

    def test_non_object_rejected(self) -> None:
        with pytest.raises(ConfigError, match="JSON 对象"):
            loads_project("[]")

    def test_legacy_schema_migrates_silently(self) -> None:
        legacy = {
            "resolution": {"width": 320, "height": 240},
            "bit_depth": 8,
            "layers": [{"id": "l", "type": "solid", "params": {"value": 3}}],
        }
        config = loads_project(json.dumps(legacy))
        assert config.schema_version == SCHEMA_VERSION
        assert config.resolution.width == 320


class TestMigrationReporting:
    """AC-19: the UI must be told when a project was upgraded."""

    def test_old_schema_produces_a_notice(self, tmp_path: Path) -> None:
        legacy = {
            "schema_version": 1,
            "resolution": {"width": 64, "height": 64},
            "bit_depth": 8,
            "layers": [{"id": "l", "type": "solid", "params": {"value": 5}}],
        }
        path = tmp_path / "v1.json"
        path.write_text(json.dumps(legacy), encoding="utf-8")

        notes: list[str] = []
        config = load_project(path, report=notes)
        assert config.schema_version == SCHEMA_VERSION
        assert len(notes) == 1
        assert "已自动升级" in notes[0]

    def test_current_schema_produces_no_notice(self, tmp_path: Path) -> None:
        path = tmp_path / "v2.json"
        save_project(ProjectConfig(), path)

        notes: list[str] = []
        load_project(path, report=notes)
        assert notes == []

    def test_no_report_argument_still_works(self, tmp_path: Path) -> None:
        path = tmp_path / "plain.json"
        save_project(ProjectConfig(), path)
        assert load_project(path).schema_version == SCHEMA_VERSION
