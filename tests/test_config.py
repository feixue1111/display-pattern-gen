"""Tests for the project configuration model."""

from __future__ import annotations

import json

import pytest
from app.core.config import (
    MAX_DIMENSION,
    RESOLUTION_PRESETS,
    SCHEMA_VERSION,
    ArrangementConfig,
    ExportConfig,
    LayerConfig,
    ProjectConfig,
    Resolution,
)
from app.io.project_io import loads_project


class TestResolutionValidation:
    @pytest.mark.parametrize("width", [0, -1, MAX_DIMENSION + 1])
    def test_out_of_range_width_rejected(self, width: int) -> None:
        config = ProjectConfig(resolution=Resolution(width=width, height=64))
        report = config.validate()
        assert not report.ok
        assert any(issue.field == "resolution.width" for issue in report.errors)

    def test_valid_sizes_accepted(self) -> None:
        for width, height in RESOLUTION_PRESETS:
            config = ProjectConfig(resolution=Resolution(width=width, height=height))
            assert config.validate().ok, f"{width}x{height} rejected"

    def test_one_by_one_accepted(self) -> None:
        config = ProjectConfig(resolution=Resolution(width=1, height=1))
        assert config.validate().ok

    def test_8192_accepted(self) -> None:
        config = ProjectConfig(resolution=Resolution(width=8192, height=8192))
        report = config.validate()
        # Accepted by the dimension check; the output-size guard may still
        # complain if the supersample factor is raised, but it is 1 here.
        assert report.ok


class TestBitDepthAndMode:
    @pytest.mark.parametrize("depth", [8, 10, 12, 16])
    def test_supported_depths(self, depth: int) -> None:
        assert ProjectConfig(bit_depth=depth).validate().ok

    def test_unsupported_depth_rejected(self) -> None:
        config = ProjectConfig(bit_depth=7)
        report = config.validate()
        assert not report.ok
        assert any(issue.field == "bit_depth" for issue in report.errors)

    def test_unsupported_color_mode_rejected(self) -> None:
        config = ProjectConfig(color_mode="cmyk")
        assert not config.validate().ok


class TestExportValidation:
    def test_no_formats_rejected(self) -> None:
        config = ProjectConfig(export=ExportConfig(formats=[]))
        assert not config.validate().ok

    def test_unknown_format_rejected(self) -> None:
        config = ProjectConfig(export=ExportConfig(formats=["tiff"]))
        assert not config.validate().ok

    @pytest.mark.parametrize("quality", [0, 101, -5])
    def test_jpeg_quality_bounds(self, quality: int) -> None:
        config = ProjectConfig(export=ExportConfig(jpeg_quality=quality))
        assert not config.validate().ok

    @pytest.mark.parametrize("level", [0, 9])
    def test_png_compress_bounds_ok(self, level: int) -> None:
        config = ProjectConfig(export=ExportConfig(png_compress=level))
        assert config.validate().ok

    @pytest.mark.parametrize("level", [-1, 10])
    def test_png_compress_out_of_bounds(self, level: int) -> None:
        config = ProjectConfig(export=ExportConfig(png_compress=level))
        assert not config.validate().ok

    def test_unknown_placeholder_rejected(self) -> None:
        config = ProjectConfig(
            export=ExportConfig(filename_template="{bogus}_{resolution}")
        )
        assert not config.validate().ok

    def test_known_placeholders_accepted(self) -> None:
        config = ProjectConfig(
            export=ExportConfig(
                filename_template="{pattern}_{resolution}_{bitdepth}_{date}"
            )
        )
        assert config.validate().ok


class TestArrangement:
    @pytest.mark.parametrize("factor", [1, 2, 3, 4, 8])
    def test_valid_supersample(self, factor: int) -> None:
        # The UI offers 1x/2x/4x, but the model accepts 1-8 so that a 3x cell
        # (required by AC-03) is expressible.
        config = ProjectConfig(
            arrangement=ArrangementConfig(supersample=factor)
        )
        assert config.validate().ok

    @pytest.mark.parametrize("factor", [0, -1, 9, 99])
    def test_invalid_supersample(self, factor: int) -> None:
        config = ProjectConfig(arrangement=ArrangementConfig(supersample=factor))
        assert not config.validate().ok

    def test_non_integer_supersample_rejected(self) -> None:
        config = ProjectConfig(
            arrangement=ArrangementConfig(supersample="three")  # type: ignore[arg-type]
        )
        assert not config.validate().ok

    def test_output_size_multiplies_by_supersample(self) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=100, height=50),
            arrangement=ArrangementConfig(supersample=4, enabled=True),
        )
        assert config.output_size() == (400, 200)

    def test_output_size_unchanged_when_disabled(self) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=100, height=50),
            arrangement=ArrangementConfig(supersample=4, enabled=False),
        )
        assert config.output_size() == (100, 50)


class TestLayers:
    def test_empty_stack_warns_not_errors(self) -> None:
        config = ProjectConfig(layers=[])
        report = config.validate()
        assert report.ok
        assert len(report.warnings) == 1

    def test_duplicate_layer_ids_rejected(self) -> None:
        config = ProjectConfig(
            layers=[
                LayerConfig(id="same", type="solid"),
                LayerConfig(id="same", type="solid"),
            ]
        )
        assert not config.validate().ok

    def test_bad_blend_mode_rejected(self) -> None:
        config = ProjectConfig(
            layers=[LayerConfig(id="a", type="solid", blend="multiply")]
        )
        assert not config.validate().ok

    def test_ensure_layer_ids_fills_blanks(self) -> None:
        config = ProjectConfig(
            layers=[LayerConfig(id="", type="solid"), LayerConfig(id="", type="solid")]
        )
        config.ensure_layer_ids()
        ids = [layer.id for layer in config.layers]
        assert all(ids)
        assert len(set(ids)) == 2


class TestSerialisation:
    def test_roundtrip_preserves_everything(self) -> None:
        original = ProjectConfig(
            resolution=Resolution(width=800, height=480, keep_aspect=True),
            bit_depth=12,
            color_mode="rgb",
            arrangement=ArrangementConfig(
                preset="pentile", override={"gap": 1}, supersample=2, enabled=True
            ),
            layers=[
                LayerConfig(
                    id="a", type="checkerboard", params={"cell_w": 4}, blend="max"
                )
            ],
            export=ExportConfig(
                formats=["png", "bmp"], jpeg_quality=88, png_compress=3
            ),
            random_seed=99,
        )
        restored = ProjectConfig.from_dict(original.to_dict())
        assert restored.to_dict() == original.to_dict()

    def test_schema_version_written(self) -> None:
        data = ProjectConfig().to_dict()
        assert data["schema_version"] == SCHEMA_VERSION

    def test_json_serialisable_with_chinese_paths(self) -> None:
        config = ProjectConfig(
            export=ExportConfig(output_dir="D:/测试 目录/输出")
        )
        text = json.dumps(config.to_dict(), ensure_ascii=False)
        assert "测试 目录" in text
        assert loads_project(text).export.output_dir == "D:/测试 目录/输出"

    def test_clone_is_independent(self) -> None:
        original = ProjectConfig()
        clone = original.clone()
        clone.layers[0].params["value"] = 42
        assert original.layers[0].params["value"] != 42


class TestMigration:
    def test_version_zero_migrates(self) -> None:
        legacy = {
            "resolution": {"width": 640, "height": 480},
            "bit_depth": 8,
            "layers": [{"id": "l1", "type": "solid", "params": {"value": 10}}],
        }
        config = ProjectConfig.from_dict(legacy)
        assert config.schema_version == SCHEMA_VERSION
        assert config.arrangement.preset == "rgb_stripe"
        assert config.color_mode == "gray"

    def test_newer_version_rejected_with_readable_error(self) -> None:
        from app.utils.errors import ConfigError

        with pytest.raises(ConfigError, match="高于本程序支持"):
            ProjectConfig.from_dict({"schema_version": SCHEMA_VERSION + 1})

    def test_missing_layers_gets_default(self) -> None:
        config = ProjectConfig.from_dict({"schema_version": SCHEMA_VERSION})
        assert len(config.layers) == 1

    def test_garbage_types_fall_back(self) -> None:
        config = ProjectConfig.from_dict(
            {
                "schema_version": SCHEMA_VERSION,
                "resolution": {"width": "wide", "height": None},
            }
        )
        # int("wide") raises; from_dict must not crash.
        assert config.resolution.width >= 1


class TestEstimates:
    def test_memory_estimate_scales_with_size(self) -> None:
        small = ProjectConfig(resolution=Resolution(width=64, height=64))
        large = ProjectConfig(resolution=Resolution(width=1920, height=1080))
        assert large.estimated_memory_bytes() > small.estimated_memory_bytes()

    def test_rgb_costs_more_than_gray(self) -> None:
        gray = ProjectConfig(color_mode="gray")
        rgb = ProjectConfig(color_mode="rgb")
        assert rgb.estimated_memory_bytes() > gray.estimated_memory_bytes()

    def test_bmp_estimate_matches_actual_size_closely(self) -> None:
        config = ProjectConfig(resolution=Resolution(width=100, height=50))
        estimate = config.estimated_file_bytes("bmp")
        # 8-bit row padded to 4-byte boundary: 100 -> 100 bytes.
        actual = 54 + 256 * 4 + 100 * 50
        assert estimate == actual
