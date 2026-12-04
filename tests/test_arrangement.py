"""Tests for the sub-pixel arrangement DSL and renderer (FR-3, AC-03)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from app.core.arrangement.dsl import (
    BUILTIN_PRESETS,
    ArrangementSpec,
    Subpixel,
    all_presets,
    get_preset,
    preset_names,
)
from app.core.arrangement.renderer import (
    ArrangementRenderer,
    build_weight_table,
    cell_patch,
    render_arrangement,
    suggested_supersample,
)
from app.utils.errors import ArrangementError


def uniform_logical(size: int = 4, value: int = 255) -> np.ndarray:
    return np.full((size, size), value, dtype=np.uint16)


class TestPresets:
    def test_at_least_six_built_in(self) -> None:
        assert len(preset_names()) >= 6

    def test_expected_presets_present(self) -> None:
        required = {
            "rgb_stripe",
            "bgr_stripe",
            "pentile",
            "diamond",
            "delta_triad",
            "hex_honeycomb",
            "mono_square",
        }
        assert required <= set(preset_names())

    @pytest.mark.parametrize("name", preset_names())
    def test_every_preset_is_valid(self, name: str) -> None:
        spec = get_preset(name)
        assert spec.issues().ok, f"{name}: {spec.issues().to_text()}"

    @pytest.mark.parametrize("name", preset_names())
    def test_every_preset_has_subpixels(self, name: str) -> None:
        spec = get_preset(name)
        assert spec.subpixels
        assert all(sub.w > 0 and sub.h > 0 for sub in spec.subpixels)

    def test_unknown_preset_raises(self) -> None:
        with pytest.raises(ArrangementError, match="未知的排布预设"):
            get_preset("does_not_exist")

    def test_all_presets_returns_specs(self) -> None:
        presets = all_presets()
        assert len(presets) == len(BUILTIN_PRESETS)
        assert all(isinstance(p, ArrangementSpec) for p in presets)


class TestSpecValidation:
    def test_empty_name_rejected(self) -> None:
        spec = ArrangementSpec("", 3, 1, (Subpixel("r", "R"),))
        assert not spec.issues().ok

    @pytest.mark.parametrize("cell", [0, -1, 65])
    def test_bad_cell_width_rejected(self, cell: int) -> None:
        spec = ArrangementSpec("x", cell, 1, (Subpixel("r", "R"),))
        assert not spec.issues().ok

    def test_no_subpixels_rejected(self) -> None:
        spec = ArrangementSpec("x", 3, 1, ())
        assert any("没有任何子像素" in str(i) for i in spec.issues().errors)

    def test_subpixel_outside_cell_rejected(self) -> None:
        spec = ArrangementSpec(
            "x", 2, 1, (Subpixel("r", "R", x=1, y=0, w=3, h=1),)
        )
        assert any("超出" in str(i) for i in spec.issues().errors)

    def test_duplicate_subpixel_ids_rejected(self) -> None:
        spec = ArrangementSpec(
            "x", 2, 1, (Subpixel("a", "R"), Subpixel("a", "G"))
        )
        assert any("重复" in str(i) for i in spec.issues().errors)

    def test_bad_colour_rejected(self) -> None:
        spec = ArrangementSpec("x", 1, 1, (Subpixel("a", "X"),))  # type: ignore[arg-type]
        assert not spec.issues().ok

    def test_poly_needs_three_points(self) -> None:
        spec = ArrangementSpec(
            "x", 2, 2,
            (Subpixel("a", "R", shape="poly", w=2, h=2, points=((0, 0),)),),
        )
        assert any("顶点" in str(i) for i in spec.issues().errors)

    def test_validate_raises_on_bad_spec(self) -> None:
        spec = ArrangementSpec("x", 0, 1, ())
        with pytest.raises(ArrangementError, match="排布描述无效"):
            spec.validate()

    def test_colour_set_preserves_order(self) -> None:
        spec = ArrangementSpec(
            "x", 3, 1,
            (Subpixel("b", "B"), Subpixel("r", "R"), Subpixel("g", "G")),
        )
        assert spec.color_set == ("B", "R", "G")

    def test_mono_detection(self) -> None:
        spec = get_preset("mono_square")
        assert spec.is_monochrome


class TestSerialisation:
    def test_roundtrip(self) -> None:
        spec = get_preset("pentile")
        restored = ArrangementSpec.from_dict(spec.to_dict())
        assert restored.to_dict() == spec.to_dict()

    def test_json_roundtrip(self) -> None:
        spec = get_preset("diamond")
        restored = ArrangementSpec.from_json(spec.to_json())
        assert restored.to_dict() == spec.to_dict()

    def test_invalid_json_raises(self) -> None:
        with pytest.raises(ArrangementError, match="解析失败"):
            ArrangementSpec.from_json("{not json}")

    def test_non_object_rejected(self) -> None:
        with pytest.raises(ArrangementError, match="JSON 对象"):
            ArrangementSpec.from_dict([])  # type: ignore[arg-type]

    def test_save_and_load(self, tmp_path: Path) -> None:
        spec = get_preset("rgbw_stripe")
        path = tmp_path / "arr.json"
        spec.save(path)
        assert ArrangementSpec.load(path).to_dict() == spec.to_dict()

    def test_load_missing_file(self, tmp_path: Path) -> None:
        with pytest.raises(ArrangementError, match="无法读取"):
            ArrangementSpec.load(tmp_path / "nope.json")

    def test_garbage_values_fall_back(self) -> None:
        spec = ArrangementSpec.from_dict(
            {"name": "x", "cell_width_px": None, "subpixels": "nope"}
        )
        assert spec.cell_width_px >= 1
        assert spec.subpixels == ()

    def test_chinese_preset_file_is_preserved(self, tmp_path: Path) -> None:
        spec = get_preset("rgb_stripe")
        path = tmp_path / "中文排布.json"
        spec.save(path)
        text = path.read_text(encoding="utf-8")
        assert "RGB 条状" in text


class TestOverrides:
    def test_override_cell_size(self) -> None:
        spec = get_preset("rgb_stripe")
        changed = spec.with_overrides({"cell_width_px": 6})
        assert changed.cell_width_px == 6

    def test_override_subpixels(self) -> None:
        spec = get_preset("rgb_stripe")
        changed = spec.with_overrides(
            {"subpixels": [{"id": "w", "color": "W", "x": 0, "y": 0, "w": 3, "h": 1}]}
        )
        assert len(changed.subpixels) == 1
        assert changed.subpixels[0].color == "W"

    def test_empty_override_is_identity(self) -> None:
        spec = get_preset("pentile")
        assert spec.with_overrides({}) is spec


class TestWeightTable:
    def test_rgb_stripe_at_s3(self) -> None:
        table = build_weight_table(get_preset("rgb_stripe"), 3)
        assert table.shape == (3, 3, 3)
        assert table[0, 0].tolist() == [1.0, 0.0, 0.0]
        assert table[0, 1].tolist() == [0.0, 1.0, 0.0]
        assert table[0, 2].tolist() == [0.0, 0.0, 1.0]

    def test_mono_square_is_white(self) -> None:
        table = build_weight_table(get_preset("mono_square"), 2)
        assert np.all(table == 1.0)

    def test_bgr_reverses_order(self) -> None:
        table = build_weight_table(get_preset("bgr_stripe"), 3)
        assert table[0, 0].tolist() == [0.0, 0.0, 1.0]  # blue first
        assert table[0, 2].tolist() == [1.0, 0.0, 0.0]  # red last

    def test_white_subpixel_lights_all_channels(self) -> None:
        table = build_weight_table(get_preset("rgbw_stripe"), 4)
        assert table[0, 3].tolist() == [1.0, 1.0, 1.0]

    def test_zero_supersample_rejected(self) -> None:
        with pytest.raises(ArrangementError, match="超采样倍率"):
            build_weight_table(get_preset("rgb_stripe"), 0)

    def test_circle_mask_covers_centre(self) -> None:
        spec = ArrangementSpec(
            "c", 1, 1, (Subpixel("r", "R", shape="circle", w=1, h=1),)
        )
        table = build_weight_table(spec, 4)
        assert table[2, 2, 0] == 1.0

    def test_polygon_mask_fills_diamond(self) -> None:
        spec = ArrangementSpec(
            "d", 1, 1,
            (
                Subpixel(
                    "r", "R", shape="poly", w=1, h=1,
                    points=((0.5, 0), (1, 0.5), (0.5, 1), (0, 0.5)),
                ),
            ),
        )
        table = build_weight_table(spec, 4)
        assert table[2, 2, 0] == 1.0  # centre covered


class TestAC03:
    """AC-03: RGB Stripe, sub-pixel width 2, supersample 3x.

    Output width must equal logical width x 3, and the first cell must carry
    R/G/B in that order.
    """

    def test_output_width_is_logical_times_three(self) -> None:
        spec = get_preset("rgb_stripe")
        logical = uniform_logical(10, 255)
        image = render_arrangement(logical, spec, 3)
        assert image.shape[1] == 10 * 3
        assert image.shape[0] == 10 * 3

    def test_first_cell_subpixel_order(self) -> None:
        spec = get_preset("rgb_stripe")
        logical = uniform_logical(1, 255)
        image = render_arrangement(logical, spec, 3)
        first_row = image[0].tolist()
        assert first_row == [[255, 0, 0], [0, 255, 0], [0, 0, 255]]

    def test_two_hundred_fifty_six_doubles_correctly(self) -> None:
        spec = get_preset("rgb_stripe")
        image = render_arrangement(uniform_logical(8, 128), spec, 3)
        assert image[0, 0].tolist() == [128, 0, 0]
        assert image[0, 1].tolist() == [0, 128, 0]
        assert image[0, 2].tolist() == [0, 0, 128]

    def test_supersample_two(self) -> None:
        spec = get_preset("rgb_stripe")
        image = render_arrangement(uniform_logical(5, 255), spec, 2)
        assert image.shape == (10, 10, 3)

    def test_supersample_four(self) -> None:
        spec = get_preset("rgb_stripe")
        image = render_arrangement(uniform_logical(3, 255), spec, 4)
        assert image.shape == (12, 12, 3)


class TestRendering:
    def test_grey_input_expands_to_rgb(self) -> None:
        image = render_arrangement(
            uniform_logical(2, 100), get_preset("rgb_stripe"), 3
        )
        assert image.ndim == 3
        assert image.shape[2] == 3

    def test_rgb_input_preserved(self) -> None:
        logical = np.zeros((2, 2, 3), dtype=np.uint16)
        logical[:, :, 0] = 255
        image = render_arrangement(logical, get_preset("rgb_stripe"), 3)
        assert image.shape == (6, 6, 3)

    def test_zero_logical_stays_black(self) -> None:
        image = render_arrangement(
            uniform_logical(3, 0), get_preset("rgb_stripe"), 3
        )
        assert int(image.max()) == 0

    def test_nearest_expansion_blocks(self) -> None:
        logical = np.array([[10, 20]], dtype=np.uint16)
        image = render_arrangement(logical, get_preset("mono_square"), 2)
        # Each logical pixel becomes a 2x2 block.
        assert image[0, 0].tolist() == [10, 10, 10]
        assert image[0, 1].tolist() == [10, 10, 10]
        assert image[0, 2].tolist() == [20, 20, 20]

    def test_row_offset_shifts_odd_rows(self) -> None:
        spec = ArrangementSpec(
            "shift",
            3,
            1,
            (
                Subpixel("r", "R", x=0, y=0, w=1, h=1),
                Subpixel("g", "G", x=1, y=0, w=1, h=1),
                Subpixel("b", "B", x=2, y=0, w=1, h=1),
            ),
            row_offset_px=1,
            offset_pattern="row_parity",
        )
        # A horizontally varying logical image so that a shift is visible: a
        # uniform fill would look identical after any translation.
        logical = np.tile(
            np.arange(1, 5, dtype=np.uint16) * 60, (4, 1)
        )
        image = render_arrangement(logical, spec, 3)
        # Output row 0 is logical row 0 (even, no offset); row 3 is logical
        # row 1 (odd, shifted by one logical pixel = 3 sub-pixels).
        even_row = image[0].tolist()
        odd_row = image[3].tolist()
        assert even_row != odd_row
        # Shifted right by one logical pixel (3 sub-pixels), so what the even
        # row shows at x=6 appears at x=9 on the odd row.
        assert odd_row[6:9] == even_row[3:6]

    def test_bad_channel_count_rejected(self) -> None:
        logical = np.zeros((2, 2, 4), dtype=np.uint16)
        with pytest.raises(ArrangementError, match="通道数"):
            render_arrangement(logical, get_preset("rgb_stripe"), 2)

    def test_empty_image_rejected(self) -> None:
        empty = np.zeros((0, 0), dtype=np.uint16)
        with pytest.raises(ArrangementError, match="为空"):
            render_arrangement(empty, get_preset("rgb_stripe"), 2)

    @pytest.mark.parametrize("name", preset_names())
    def test_every_preset_renders(self, name: str) -> None:
        image = render_arrangement(uniform_logical(4, 200), get_preset(name), 4)
        assert image.shape == (16, 16, 3)
        assert image.dtype == np.uint16

    def test_deterministic(self) -> None:
        logical = np.arange(16, dtype=np.uint16).reshape(4, 4)
        first = render_arrangement(logical, get_preset("diamond"), 4)
        second = render_arrangement(logical, get_preset("diamond"), 4)
        assert np.array_equal(first, second)


class TestRendererFacade:
    def test_disabled_returns_input_unchanged(self) -> None:
        renderer = ArrangementRenderer(get_preset("rgb_stripe"), 4, enabled=False)
        logical = uniform_logical(3, 50)
        assert renderer.render(logical) is logical
        assert renderer.output_size(3, 3) == (3, 3)

    def test_enabled_scales_output(self) -> None:
        renderer = ArrangementRenderer(get_preset("rgb_stripe"), 4)
        assert renderer.output_size(3, 3) == (12, 12)

    def test_from_config(self) -> None:
        from app.core.config import ArrangementConfig, ProjectConfig

        config = ProjectConfig(
            arrangement=ArrangementConfig(
                preset="pentile", supersample=2, enabled=True
            )
        )
        renderer = ArrangementRenderer.from_config(config)
        assert renderer.spec.name == "PenTile（菱形近似）"
        assert renderer.supersample == 2

    def test_from_config_applies_override(self) -> None:
        from app.core.config import ArrangementConfig, ProjectConfig

        config = ProjectConfig(
            arrangement=ArrangementConfig(
                preset="rgb_stripe",
                override={"cell_width_px": 9},
                supersample=2,
                enabled=True,
            )
        )
        renderer = ArrangementRenderer.from_config(config)
        assert renderer.spec.cell_width_px == 9


class TestCellPatch:
    """FR-13: generate a patch from the current arrangement."""

    def test_rgb_stripe_cell_patch(self) -> None:
        patch = cell_patch(get_preset("rgb_stripe"), bit_depth=8, amplitude=255)
        assert patch.shape == (1, 3, 3)
        assert patch[0, 0].tolist() == [255, 0, 0]
        assert patch[0, 1].tolist() == [0, 255, 0]
        assert patch[0, 2].tolist() == [0, 0, 255]

    def test_pentile_cell_patch_shape(self) -> None:
        patch = cell_patch(get_preset("pentile"), bit_depth=8)
        assert patch.shape == (2, 2, 3)

    def test_amplitude_scaled_to_bit_depth(self) -> None:
        patch = cell_patch(get_preset("mono_square"), bit_depth=16)
        assert int(patch.max()) == 65535

    def test_custom_amplitude(self) -> None:
        patch = cell_patch(get_preset("rgb_stripe"), bit_depth=8, amplitude=100)
        assert int(patch.max()) == 100


class TestHelpers:
    def test_suggested_supersample(self) -> None:
        assert suggested_supersample(get_preset("mono_square")) == 1
        assert suggested_supersample(get_preset("pentile")) == 4
        assert suggested_supersample(get_preset("rgb_stripe")) == 4

    def test_preset_count_matches_dict(self) -> None:
        assert len(preset_names()) == len(BUILTIN_PRESETS)


class TestPipelineIntegration:
    def test_render_project_applies_arrangement(self) -> None:
        from app.core.config import (
            ArrangementConfig,
            LayerConfig,
            ProjectConfig,
            Resolution,
        )
        from app.core.pipeline import render_project

        config = ProjectConfig(
            resolution=Resolution(width=64, height=64),
            color_mode="rgb",
            arrangement=ArrangementConfig(
                preset="rgb_stripe", supersample=3, enabled=True
            ),
            layers=[LayerConfig(id="s", type="solid", params={"r": 255, "g": 255, "b": 255})],
        )
        result = render_project(config)
        assert result.output_size == (192, 192)
        assert result.image.shape == (192, 192, 3)

    def test_disabled_arrangement_keeps_size(self) -> None:
        from app.core.config import (
            ArrangementConfig,
            LayerConfig,
            ProjectConfig,
            Resolution,
        )
        from app.core.pipeline import render_project

        config = ProjectConfig(
            resolution=Resolution(width=64, height=64),
            arrangement=ArrangementConfig(supersample=4, enabled=False),
            layers=[LayerConfig(id="s", type="solid", params={"value": 100})],
        )
        result = render_project(config)
        assert result.output_size == (64, 64)
