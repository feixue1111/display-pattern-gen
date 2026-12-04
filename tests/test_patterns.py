"""Tests for the pattern generators.

Every assertion reads the actual pixel values, because the whole point of
this tool is that those values are predictable.
"""

from __future__ import annotations

import numpy as np
import pytest
from app.core.patterns.base import (
    ParamSpec,
    PatternContext,
    all_patterns,
    get_pattern,
    pattern_ids,
)
from app.core.patterns.dot import parse_coordinate_file
from app.core.patterns.window import parse_window_file


def make_context(
    width: int = 16,
    height: int = 16,
    bit_depth: int = 8,
    color_mode: str = "gray",
    seed: int = 0,
) -> PatternContext:
    return PatternContext(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_mode=color_mode,
        rng=np.random.default_rng(seed),
    )


def generate(type_id: str, params: dict, **ctx_kwargs) -> np.ndarray:
    pattern = get_pattern(type_id)(params)
    return pattern.generate(make_context(**ctx_kwargs))


class TestRegistry:
    def test_expected_patterns_registered(self) -> None:
        expected = {
            "solid",
            "gray_steps",
            "checkerboard",
            "bars",
            "dot",
            "window",
            "color_bars",
            "gradient",
        }
        assert expected <= set(pattern_ids())

    def test_unknown_type_raises(self) -> None:
        from app.utils.errors import PatternError

        with pytest.raises(PatternError, match="未知图案类型"):
            get_pattern("does-not-exist")

    def test_every_pattern_has_specs_and_defaults(self) -> None:
        for pattern_cls in all_patterns():
            defaults = pattern_cls.default_params()
            assert isinstance(defaults, dict)
            for spec in pattern_cls.param_specs:
                assert isinstance(spec, ParamSpec)
                assert spec.key in defaults


class TestSolid:
    def test_gray_fill(self) -> None:
        image = generate("solid", {"value": 77}, width=8, height=4)
        assert image.shape == (4, 8)
        assert np.all(image == 77)

    def test_rgb_fill(self) -> None:
        image = generate(
            "solid", {"r": 10, "g": 20, "b": 30}, color_mode="rgb", width=2, height=2
        )
        assert image.shape == (2, 2, 3)
        assert image[0, 0].tolist() == [10, 20, 30]

    def test_value_clamped_to_bit_depth(self) -> None:
        image = generate("solid", {"value": 9999}, bit_depth=10, width=2, height=2)
        assert np.all(image == 1023)

    def test_16bit_range(self) -> None:
        image = generate("solid", {"value": 40000}, bit_depth=16, width=2, height=2)
        assert np.all(image == 40000)


class TestGraySteps:
    def test_horizontal_eight_steps_linear(self) -> None:
        """The AC-02 fixture: 0-255, 8 steps, horizontal bands."""
        image = generate(
            "gray_steps",
            {"start": 0, "stop": 255, "steps": 8, "layout": "horizontal"},
            width=64,
            height=8,
        )
        expected = [round(v) for v in np.linspace(0, 255, 8)]
        # Each step occupies 8 columns of the 64-wide canvas.
        for step, value in enumerate(expected):
            band = image[:, step * 8 : (step + 1) * 8]
            assert np.all(band == value), f"step {step} expected {value}"

    def test_vertical_layout(self) -> None:
        image = generate(
            "gray_steps",
            {"start": 0, "stop": 255, "steps": 4, "layout": "vertical"},
            width=8,
            height=40,
        )
        assert image[0, 0] == 0
        assert image[-1, 0] == 255

    def test_checker_layout_uses_all_steps(self) -> None:
        image = generate(
            "gray_steps",
            {"start": 0, "stop": 255, "steps": 4, "layout": "checker"},
            width=64,
            height=64,
        )
        assert len(np.unique(image)) == 4

    def test_log_distribution_is_increasing(self) -> None:
        image = generate(
            "gray_steps",
            {"start": 1, "stop": 255, "steps": 6, "distribution": "log"},
            width=60,
            height=4,
        )
        bands = [image[0, i * 10] for i in range(6)]
        assert bands == sorted(bands)

    def test_gamma_distribution(self) -> None:
        image = generate(
            "gray_steps",
            {"start": 0, "stop": 255, "steps": 5, "distribution": "gamma", "gamma": 2.0},
            width=50,
            height=4,
        )
        bands = [int(image[0, i * 10]) for i in range(5)]
        assert bands[0] == 0
        assert bands[-1] == 255
        assert bands == sorted(bands)

    def test_single_step(self) -> None:
        image = generate(
            "gray_steps",
            {"start": 100, "stop": 200, "steps": 1, "layout": "horizontal"},
            width=8,
            height=4,
        )
        assert np.all(image == 100)


class TestCheckerboard:
    def test_two_values_alternate(self) -> None:
        image = generate(
            "checkerboard",
            {"cell_w": 2, "cell_h": 2, "value_a": 0, "value_b": 255},
            width=8,
            height=8,
        )
        assert image[0, 0] == 0
        assert image[0, 2] == 255
        assert image[2, 0] == 255
        assert image[2, 2] == 0

    def test_phase_swaps(self) -> None:
        params = {"cell_w": 4, "cell_h": 4, "value_a": 1, "value_b": 2}
        normal = generate("checkerboard", {**params, "phase": 0}, width=8, height=8)
        flipped = generate("checkerboard", {**params, "phase": 1}, width=8, height=8)
        assert normal[0, 0] != flipped[0, 0]

    def test_only_two_unique_values(self) -> None:
        image = generate(
            "checkerboard", {"cell_w": 3, "cell_h": 5}, width=31, height=17
        )
        assert set(np.unique(image).tolist()) <= {0, 255}


class TestBars:
    def test_vertical_duty_cycle(self) -> None:
        image = generate(
            "bars",
            {
                "orientation": "vertical",
                "period": 4,
                "duty": 0.5,
                "phase": 0,
                "value_a": 0,
                "value_b": 255,
            },
            width=8,
            height=2,
        )
        assert image[0].tolist() == [0, 0, 255, 255, 0, 0, 255, 255]

    def test_horizontal_orientation(self) -> None:
        image = generate(
            "bars",
            {"orientation": "horizontal", "period": 4, "duty": 0.5},
            width=2,
            height=8,
        )
        assert image[:, 0].tolist() == [0, 0, 255, 255, 0, 0, 255, 255]

    @pytest.mark.parametrize("orientation", ["diag45", "diag135"])
    def test_diagonal_produces_both_values(self, orientation: str) -> None:
        image = generate(
            "bars",
            {"orientation": orientation, "period": 4, "duty": 0.5},
            width=16,
            height=16,
        )
        assert set(np.unique(image).tolist()) == {0, 255}

    def test_phase_shifts_pattern(self) -> None:
        base = {"orientation": "vertical", "period": 4, "duty": 0.5}
        a = generate("bars", {**base, "phase": 0}, width=8, height=1)
        b = generate("bars", {**base, "phase": 2}, width=8, height=1)
        assert not np.array_equal(a, b)


class TestDot:
    def test_single_pixel(self) -> None:
        image = generate(
            "dot", {"x": 3, "y": 5, "size": 1, "value": 200}, width=8, height=8
        )
        assert image[5, 3] == 200
        assert np.count_nonzero(image) == 1

    def test_size_block_centred(self) -> None:
        image = generate(
            "dot", {"x": 4, "y": 4, "size": 3, "value": 255}, width=9, height=9
        )
        # size 3, offset 1 -> block covers x 3..5, y 3..5
        assert np.count_nonzero(image) == 9
        assert image[3, 3] == 255
        assert image[5, 5] == 255

    def test_out_of_bounds_is_clipped_not_crashing(self) -> None:
        image = generate(
            "dot", {"x": 100, "y": -5, "size": 1, "value": 255}, width=8, height=8
        )
        assert np.count_nonzero(image) == 0

    def test_coordinate_list(self) -> None:
        image = generate(
            "dot",
            {"x": 0, "y": 0, "size": 1, "value": 255, "coords": [(1, 1), (2, 2)]},
            width=8,
            height=8,
        )
        assert image[0, 0] == 255
        assert image[1, 1] == 255
        assert image[2, 2] == 255


class TestWindow:
    def test_block_position(self) -> None:
        image = generate(
            "window", {"x": 2, "y": 3, "w": 4, "h": 2, "value": 255}, width=16, height=16
        )
        assert np.count_nonzero(image) == 8
        assert image[3, 2] == 255
        assert image[2, 2] == 0
        assert image[4, 5] == 255
        assert image[4, 6] == 0

    def test_clipped_to_canvas(self) -> None:
        image = generate(
            "window", {"x": 6, "y": 6, "w": 10, "h": 10, "value": 255},
            width=8,
            height=8,
        )
        assert np.count_nonzero(image) == 4

    def test_zero_size(self) -> None:
        image = generate(
            "window", {"x": 1, "y": 1, "w": 0, "h": 0, "value": 255},
            width=8,
            height=8,
        )
        assert np.count_nonzero(image) == 0


class TestColorBars:
    def test_eight_standard_bars(self) -> None:
        image = generate(
            "color_bars", {"mode": "standard"}, width=80, height=4, color_mode="rgb"
        )
        assert image.shape == (4, 80, 3)
        # First bar is 75% white.
        assert image[0, 0].tolist() == [191, 191, 191]
        # Last bar is black.
        assert image[0, -1].tolist() == [0, 0, 0]
        # Eight bars, each 10 px wide, with the documented bilinear order.
        expected_bars = [
            (191, 191, 191),
            (191, 191, 0),
            (0, 191, 191),
            (0, 191, 0),
            (191, 0, 191),
            (191, 0, 0),
            (0, 0, 191),
            (0, 0, 0),
        ]
        for index, colour in enumerate(expected_bars):
            sample = image[0, index * 10 + 5].tolist()
            assert sample == list(colour), f"bar {index} was {sample}"

    def test_custom_colours(self) -> None:
        image = generate(
            "color_bars",
            {"mode": "custom", "count": 2, "colors": "FF0000,00FF00"},
            width=4,
            height=2,
            color_mode="rgb",
        )
        assert image[0, 0].tolist() == [255, 0, 0]
        assert image[0, -1].tolist() == [0, 255, 0]

    def test_horizontal_bars(self) -> None:
        image = generate(
            "color_bars",
            {"mode": "standard", "vertical": False},
            width=4,
            height=80,
            color_mode="rgb",
        )
        assert image[0, 0].tolist() == [191, 191, 191]
        assert image[-1, 0].tolist() == [0, 0, 0]


class TestGradient:
    def test_horizontal_endpoints(self) -> None:
        image = generate(
            "gradient",
            {"direction": "horizontal", "start": 0, "stop": 255},
            width=16,
            height=4,
        )
        assert image[0, 0] == 0
        assert image[0, -1] == 255
        assert np.all(np.diff(image[0].astype(np.int16)) >= 0)

    def test_vertical_endpoints(self) -> None:
        image = generate(
            "gradient", {"direction": "vertical", "start": 0, "stop": 255},
            width=4, height=16,
        )
        assert image[0, 0] == 0
        assert image[-1, 0] == 255

    def test_radial_brightest_at_centre(self) -> None:
        image = generate(
            "gradient",
            {"direction": "radial", "start": 0, "stop": 255},
            width=33,
            height=33,
        )
        centre = image[16, 16]
        corner = image[0, 0]
        assert centre < corner
        assert corner == 255

    def test_gamma_darkens_midtones(self) -> None:
        linear = generate(
            "gradient", {"direction": "horizontal", "start": 0, "stop": 255, "gamma": 1.0},
            width=16, height=2,
        )
        curved = generate(
            "gradient", {"direction": "horizontal", "start": 0, "stop": 255, "gamma": 2.2},
            width=16, height=2,
        )
        assert curved[0, 8] < linear[0, 8]
        # Endpoints stay anchored.
        assert curved[0, 0] == 0
        assert curved[0, -1] == 255


class TestParamCoercion:
    def test_unknown_keys_dropped(self) -> None:
        coerced = get_pattern("solid").coerce_params({"value": 5, "bogus": 1})
        assert "bogus" not in coerced
        assert coerced["value"] == 5

    def test_bad_type_falls_back_to_default(self) -> None:
        coerced = get_pattern("solid").coerce_params({"value": "not a number"})
        assert coerced["value"] == 128

    def test_range_clamped(self) -> None:
        coerced = get_pattern("checkerboard").coerce_params(
            {"cell_w": -10, "cell_h": 99999}
        )
        assert coerced["cell_w"] == 1
        assert coerced["cell_h"] == 4096

    def test_choice_validated(self) -> None:
        coerced = get_pattern("bars").coerce_params({"orientation": "diagonal"})
        assert coerced["orientation"] == "vertical"


class TestCoordinateFileParsing:
    def test_csv(self, tmp_path) -> None:
        path = tmp_path / "coords.csv"
        path.write_text("x,y\n10,20\n30,40\n", encoding="utf-8")
        assert parse_coordinate_file(path) == [(10, 20), (30, 40)]

    def test_space_delimited(self, tmp_path) -> None:
        path = tmp_path / "coords.txt"
        path.write_text("1 2\n3 4\n", encoding="utf-8")
        assert parse_coordinate_file(path) == [(1, 2), (3, 4)]

    def test_comments_and_blanks_ignored(self, tmp_path) -> None:
        path = tmp_path / "coords.txt"
        path.write_text("# comment\n\n5,6\n\n", encoding="utf-8")
        assert parse_coordinate_file(path) == [(5, 6)]

    def test_invalid_row_reports_line_number(self, tmp_path) -> None:
        path = tmp_path / "bad.txt"
        path.write_text("1,2\nnope\n", encoding="utf-8")
        with pytest.raises(ValueError, match="第 2 行"):
            parse_coordinate_file(path)

    def test_utf8_bom_handled(self, tmp_path) -> None:
        path = tmp_path / "bom.csv"
        path.write_text("﻿7,8\n", encoding="utf-8")
        assert parse_coordinate_file(path) == [(7, 8)]


class TestWindowFileParsing:
    """``parse_window_file`` feeds the multi-window layer (FR-4.6)."""

    def test_csv_four_columns(self, tmp_path) -> None:
        path = tmp_path / "wins.csv"
        path.write_text("x,y,w,h\n10,20,30,40\n1,2,3,4\n", encoding="utf-8")
        assert parse_window_file(path) == [(10, 20, 30, 40), (1, 2, 3, 4)]

    def test_whitespace_delimited(self, tmp_path) -> None:
        path = tmp_path / "wins.txt"
        path.write_text("5 6 7 8\n", encoding="utf-8")
        assert parse_window_file(path) == [(5, 6, 7, 8)]

    def test_comments_skipped(self, tmp_path) -> None:
        path = tmp_path / "wins.txt"
        path.write_text("# header\n\n9 10 11 12\n", encoding="utf-8")
        assert parse_window_file(path) == [(9, 10, 11, 12)]

    def test_too_few_columns_reports_line(self, tmp_path) -> None:
        path = tmp_path / "bad.txt"
        path.write_text("1 2 3\n", encoding="utf-8")
        with pytest.raises(ValueError, match="第 1 行"):
            parse_window_file(path)

    def test_non_numeric_reports_line(self, tmp_path) -> None:
        path = tmp_path / "bad2.txt"
        # "q" is not a header token (headers are x/col), so this must fail.
        path.write_text("1 2 3 4\nq 2 3 4\n", encoding="utf-8")
        with pytest.raises(ValueError, match="第 2 行"):
            parse_window_file(path)

    def test_multi_window_layer_uses_extra_windows(self) -> None:
        image = generate(
            "window",
            {
                "x": 0,
                "y": 0,
                "w": 2,
                "h": 2,
                "value": 255,
                "windows": [(4, 4, 2, 2), "garbage", (1, 1)],
            },
            width=8,
            height=8,
        )
        # Primary 2x2 plus the one valid extra 2x2; malformed entries skipped.
        assert np.count_nonzero(image) == 8
        assert image[0, 0] == 255
        assert image[4, 4] == 255
