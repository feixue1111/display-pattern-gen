"""Tests for the preset library, autosave recovery and bilingual catalogue."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.io import presets_io
from app.io.presets_io import Preset
from app.ui import i18n
from app.ui.i18n import ZH_CN
from app.ui.i18n_en import EN
from app.utils import autosave
from app.utils.errors import AppError


@pytest.fixture
def user_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirect preset and cache directories into a temporary tree."""
    data = tmp_path / "appdata"
    cache = tmp_path / "cache"
    data.mkdir(parents=True)
    cache.mkdir(parents=True)
    monkeypatch.setattr(presets_io.paths, "app_data_dir", lambda: data)
    monkeypatch.setattr(autosave.paths, "cache_dir", lambda: cache)
    return tmp_path


class TestPresetListing:
    def test_builtin_pattern_presets_are_found(self, user_dirs: Path) -> None:
        presets = presets_io.list_presets(presets_io.PATTERN_KIND)
        assert len(presets) >= 10
        assert all(preset.builtin for preset in presets)

    def test_builtin_arrangement_presets_are_found(self, user_dirs: Path) -> None:
        presets = presets_io.list_presets(presets_io.ARRANGEMENT_KIND)
        assert len(presets) >= 6

    def test_builtin_presets_are_valid(self, user_dirs: Path) -> None:
        for preset in presets_io.list_presets(presets_io.PATTERN_KIND):
            problems = presets_io.validate_pattern_preset(preset)
            assert problems == [], f"{preset.name}: {problems}"

    def test_user_preset_shadows_builtin(self, user_dirs: Path) -> None:
        builtin = presets_io.list_presets(presets_io.PATTERN_KIND)[0]
        clone = Preset(
            name=builtin.name,
            kind=presets_io.PATTERN_KIND,
            path=None,
            payload={"name": builtin.name, "type": "solid", "params": {"value": 7}},
        )
        presets_io.save_preset(clone)

        presets = presets_io.list_presets(presets_io.PATTERN_KIND)
        matching = [p for p in presets if p.name == builtin.name]
        assert len(matching) == 1
        assert not matching[0].builtin

    def test_empty_kind_returns_empty_list(self, user_dirs: Path, monkeypatch) -> None:
        monkeypatch.setattr(
            presets_io, "builtin_preset_dir", lambda kind: Path("/nonexistent")
        )
        assert presets_io.list_presets("bogus") == []


class TestPresetSaveLoad:
    def test_save_then_load(self, user_dirs: Path) -> None:
        preset = Preset(
            name="我的预设",
            kind=presets_io.PATTERN_KIND,
            path=None,
            payload={"name": "我的预设", "type": "solid", "params": {"value": 42}},
        )
        path = presets_io.save_preset(preset)
        assert path.exists()

        loaded = presets_io.load_preset(path, presets_io.PATTERN_KIND)
        assert loaded.name == "我的预设"
        assert loaded.params["value"] == 42
        assert not loaded.builtin

    def test_illegal_characters_sanitised(self, user_dirs: Path) -> None:
        preset = Preset(
            name='bad/name:with*chars',
            kind=presets_io.PATTERN_KIND,
            path=None,
            payload={"name": "bad", "type": "solid", "params": {}},
        )
        path = presets_io.save_preset(preset)
        assert path.exists()
        assert "/" not in path.name
        assert ":" not in path.name

    def test_no_overwrite_raises(self, user_dirs: Path) -> None:
        preset = Preset(
            name="dup", kind=presets_io.PATTERN_KIND, path=None,
            payload={"name": "dup", "type": "solid", "params": {}},
        )
        presets_io.save_preset(preset)
        with pytest.raises(AppError, match="已存在"):
            presets_io.save_preset(preset, overwrite=False)

    def test_load_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(AppError, match="无法读取预设"):
            presets_io.load_preset(tmp_path / "nope.json")

    def test_export_to_arbitrary_path(self, user_dirs: Path, tmp_path: Path) -> None:
        preset = presets_io.list_presets(presets_io.PATTERN_KIND)[0]
        target = tmp_path / "exported" / "p.json"
        presets_io.export_preset(preset, target)
        assert target.exists()
        data = json.loads(target.read_text(encoding="utf-8"))
        assert data["name"]

    def test_import_from_external_file(self, user_dirs: Path, tmp_path: Path) -> None:
        source = tmp_path / "incoming.json"
        source.write_text(
            json.dumps(
                {"name": "外来预设", "type": "checkerboard", "params": {"cell_w": 4}},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        preset = presets_io.import_preset(source, presets_io.PATTERN_KIND)
        assert preset.name == "外来预设"
        names = {p.name for p in presets_io.list_presets(presets_io.PATTERN_KIND)}
        assert "外来预设" in names


class TestPresetDelete:
    def test_delete_user_preset(self, user_dirs: Path) -> None:
        preset = Preset(
            name="temp", kind=presets_io.PATTERN_KIND, path=None,
            payload={"name": "temp", "type": "solid", "params": {}},
        )
        path = presets_io.save_preset(preset)
        loaded = presets_io.load_preset(path, presets_io.PATTERN_KIND)
        presets_io.delete_preset(loaded)
        assert not path.exists()

    def test_builtin_cannot_be_deleted(self, user_dirs: Path) -> None:
        builtin = presets_io.list_presets(presets_io.PATTERN_KIND)[0]
        with pytest.raises(AppError, match="内置预设不能删除"):
            presets_io.delete_preset(builtin)


class TestPresetValidation:
    def test_missing_type_rejected(self) -> None:
        preset = Preset("x", presets_io.PATTERN_KIND, None, payload={"name": "x"})
        assert "缺少 type 字段" in presets_io.validate_pattern_preset(preset)

    def test_unknown_type_rejected(self) -> None:
        preset = Preset(
            "x", presets_io.PATTERN_KIND, None,
            payload={"name": "x", "type": "nope", "params": {}},
        )
        problems = presets_io.validate_pattern_preset(preset)
        assert any("未知图案类型" in p for p in problems)

    def test_unknown_params_reported(self) -> None:
        preset = Preset(
            "x", presets_io.PATTERN_KIND, None,
            payload={"name": "x", "type": "solid", "params": {"bogus": 1}},
        )
        problems = presets_io.validate_pattern_preset(preset)
        assert any("未知参数" in p for p in problems)


class TestPresetApplication:
    def test_apply_to_layer(self, user_dirs: Path) -> None:
        preset = Preset(
            "p", presets_io.PATTERN_KIND, None,
            payload={
                "name": "p", "type": "checkerboard",
                "params": {"cell_w": 16, "cell_h": 16},
            },
        )
        layer = LayerConfig(id="l", type="solid", params={"value": 1})
        updated = presets_io.apply_preset_to_layer(preset, layer)
        assert updated.type == "checkerboard"
        assert updated.params["cell_w"] == 16
        assert updated.id == "l"

    def test_apply_preserves_blend_and_visibility(self) -> None:
        preset = Preset(
            "p", presets_io.PATTERN_KIND, None,
            payload={"name": "p", "type": "solid", "params": {}},
        )
        layer = LayerConfig(id="l", type="noise", blend="max", visible=False)
        updated = presets_io.apply_preset_to_layer(preset, layer)
        assert updated.blend == "max"
        assert updated.visible is False

    def test_wrong_kind_raises(self) -> None:
        preset = Preset("a", presets_io.ARRANGEMENT_KIND, None, payload={})
        with pytest.raises(AppError, match="不是图案预设"):
            presets_io.apply_preset_to_layer(preset, LayerConfig(id="l", type="solid"))

    def test_preset_from_layer(self) -> None:
        layer = LayerConfig(
            id="l", type="gradient", params={"gamma": 2.2}, blend="add"
        )
        preset = presets_io.preset_from_layer(layer, "my-gradient")
        assert preset.name == "my-gradient"
        assert preset.type_id == "gradient"
        assert preset.params["gamma"] == 2.2


class TestCopyBuiltins:
    def test_copy_creates_user_copies(self, user_dirs: Path) -> None:
        count = presets_io.copy_builtin_presets_to_user(presets_io.PATTERN_KIND)
        assert count > 0
        user_dir = presets_io.user_preset_dir(presets_io.PATTERN_KIND)
        assert len(list(user_dir.glob("*.json"))) == count

    def test_copy_is_idempotent(self, user_dirs: Path) -> None:
        presets_io.copy_builtin_presets_to_user(presets_io.PATTERN_KIND)
        assert presets_io.copy_builtin_presets_to_user(presets_io.PATTERN_KIND) == 0


class TestAutosave:
    def make_config(self) -> ProjectConfig:
        return ProjectConfig(
            resolution=Resolution(width=64, height=32),
            layers=[LayerConfig(id="a", type="solid", params={"value": 77})],
        )

    def test_save_and_load_draft(self, user_dirs: Path) -> None:
        config = self.make_config()
        autosave.save_draft(config, "我的工程")

        loaded = autosave.load_draft()
        assert loaded is not None
        recovered, info = loaded
        assert recovered.to_dict() == config.to_dict()
        assert info.project_name == "我的工程"
        assert info.resolution == (64, 32)
        assert info.layer_count == 1

    def test_no_draft_returns_none(self, user_dirs: Path) -> None:
        assert autosave.load_draft() is None
        assert not autosave.has_draft()

    def test_discard_removes_files(self, user_dirs: Path) -> None:
        autosave.save_draft(self.make_config())
        assert autosave.has_draft()
        autosave.discard_draft()
        assert not autosave.has_draft()

    def test_stale_draft_ignored(self, user_dirs: Path) -> None:
        autosave.save_draft(self.make_config())
        meta_path = user_dirs / "cache" / autosave.META_NAME
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["saved_at"] = time.time() - autosave.MAX_DRAFT_AGE_S - 60
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        assert autosave.load_draft() is None

    def test_corrupt_draft_returns_none(self, user_dirs: Path) -> None:
        autosave.save_draft(self.make_config())
        (user_dirs / "cache" / autosave.DRAFT_NAME).write_text(
            "not json", encoding="utf-8"
        )
        assert autosave.load_draft() is None

    def test_interval_matches_specification(self) -> None:
        assert autosave.AUTOSAVE_INTERVAL_MS == 60_000

    def test_describe_is_readable(self, user_dirs: Path) -> None:
        autosave.save_draft(self.make_config(), "工程A")
        loaded = autosave.load_draft()
        assert loaded is not None
        text = loaded[1].describe()
        assert "工程A" in text
        assert "64×32" in text


class TestCatalogues:
    def test_both_catalogues_have_identical_keys(self) -> None:
        assert set(ZH_CN) == set(EN), (
            f"ZH only: {sorted(set(ZH_CN) - set(EN))}\n"
            f"EN only: {sorted(set(EN) - set(ZH_CN))}"
        )

    def test_no_key_maps_to_empty_string(self) -> None:
        for key, value in ZH_CN.items():
            assert value.strip(), f"empty Chinese value for {key}"
        for key, value in EN.items():
            assert value.strip(), f"empty English value for {key}"

    def test_switch_to_english(self) -> None:
        original = i18n.current_language()
        try:
            i18n.set_language("en")
            assert i18n.current_language() == "en"
            assert i18n.tr("pattern.solid") == "Solid"
        finally:
            i18n.set_language(original)

    def test_switch_to_chinese(self) -> None:
        original = i18n.current_language()
        try:
            i18n.set_language("zh_CN")
            assert i18n.tr("pattern.solid") == "纯色"
        finally:
            i18n.set_language(original)

    def test_unknown_language_falls_back_to_chinese(self) -> None:
        original = i18n.current_language()
        try:
            i18n.set_language("xx_YY")
            assert i18n.current_language() == "zh_CN"
        finally:
            i18n.set_language(original)

    def test_unknown_key_returns_key(self) -> None:
        assert i18n.tr("no.such.key") == "no.such.key"

    def test_english_has_no_chinese_characters(self) -> None:
        """A stray Chinese string in the English catalogue is a bug.

        ``lang.zh`` is exempt: a language menu conventionally shows each
        language in its own script rather than translated.
        """
        exempt = {"lang.zh"}
        offenders = [
            key
            for key, value in EN.items()
            if key not in exempt
            and any("一" <= ch <= "鿿" for ch in value)
        ]
        assert offenders == [], f"Chinese text left in EN: {offenders}"
