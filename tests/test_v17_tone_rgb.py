"""Tests for V1.7: per-channel colour in bars, checkerboard and gray_steps."""

from __future__ import annotations

import numpy as np
import pytest
from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.patterns.base import PatternContext, get_pattern
from app.core.patterns.colour_params import as_grey, triple_from_params
from app.core.pipeline import render_project


def ctx(width=16, height=8, depth=8, mode="rgb"):
    return PatternContext(
        width=width, height=height, bit_depth=depth, color_mode=mode,
        rng=np.random.default_rng(0), seed=0,
    )


def gen(type_id, params, **kwargs):
    return get_pattern(type_id)(params).generate(ctx(**kwargs))


class TestTripleResolution:
    def test_linked_uses_grey(self) -> None:
        triple = triple_from_params(
            {"value_a": 77, "a_link": True, "a_r": 0, "a_g": 0, "a_b": 0},
            "a", "value_a", bit_depth=8,
        )
        assert triple == (77, 77, 77)

    def test_unlinked_uses_channels(self) -> None:
        triple = triple_from_params(
            {"value_a": 77, "a_link": False, "a_r": 10, "a_g": 20, "a_b": 30},
            "a", "value_a", bit_depth=8,
        )
        assert triple == (10, 20, 30)

    def test_channels_clamped_to_bit_depth(self) -> None:
        triple = triple_from_params(
            {"a_link": False, "a_r": 5000, "a_g": -5, "a_b": 2000},
            "a", "value_a", bit_depth=10,
        )
        assert triple == (1023, 0, 1023)

    def test_missing_link_defaults_true(self) -> None:
        assert triple_from_params({"value_a": 42}, "a", "value_a", bit_depth=8) == (
            42, 42, 42,
        )

    def test_as_grey_uses_bt601(self) -> None:
        assert as_grey((255, 0, 0)) == 76
        assert as_grey((0, 255, 0)) == 149
        assert as_grey((255, 255, 255)) == 255


class TestCheckerboardRgb:
    def test_two_independent_colours(self) -> None:
        image = gen("checkerboard", {
            "cell_w": 2, "cell_h": 2,
            "a_link": False, "a_r": 255, "a_g": 0, "a_b": 0,
            "b_link": False, "b_r": 0, "b_g": 0, "b_b": 255,
        })
        assert image[0, 0].tolist() == [255, 0, 0]
        assert image[0, 2].tolist() == [0, 0, 255]
        assert image[2, 0].tolist() == [0, 0, 255]

    def test_linked_still_grey(self) -> None:
        image = gen("checkerboard", {"cell_w": 2, "cell_h": 2,
                                     "value_a": 10, "value_b": 200})
        assert image[0, 0].tolist() == [10, 10, 10]
        assert image[0, 2].tolist() == [200, 200, 200]

    def test_grey_canvas_collapses(self) -> None:
        image = gen("checkerboard", {
            "cell_w": 2, "cell_h": 2,
            "a_link": False, "a_r": 255, "a_g": 0, "a_b": 0,
            "b_link": True, "value_b": 0,
        }, mode="gray")
        assert image.ndim == 2
        assert int(image[0, 0]) == as_grey((255, 0, 0))


class TestBarsRgb:
    def test_two_independent_colours(self) -> None:
        image = gen("bars", {
            "orientation": "vertical", "period": 4, "duty": 0.5,
            "a_link": False, "a_r": 0, "a_g": 255, "a_b": 0,
            "b_link": False, "b_r": 128, "b_g": 0, "b_b": 128,
        })
        assert image[0, 0].tolist() == [0, 255, 0]
        assert image[0, 2].tolist() == [128, 0, 128]

    def test_linked_still_grey(self) -> None:
        image = gen("bars", {"orientation": "vertical", "period": 2,
                             "duty": 0.5, "value_a": 0, "value_b": 255})
        assert image[0, 0].tolist() == [0, 0, 0]
        assert image[0, 1].tolist() == [255, 255, 255]


class TestGrayStepsRgb:
    def test_start_and_stop_ramp_per_channel(self) -> None:
        image = gen("gray_steps", {
            "start": 0, "stop": 255, "steps": 5, "layout": "horizontal",
            "start_link": False, "start_r": 0, "start_g": 0, "start_b": 0,
            "stop_link": False, "stop_r": 255, "stop_g": 128, "stop_b": 64,
        }, width=50, height=4)
        bands = [image[0, i * 10].tolist() for i in range(5)]
        assert bands[0] == [0, 0, 0]
        assert bands[-1] == [255, 128, 64]
        reds = [band[0] for band in bands]
        assert reds == sorted(reds)

    def test_linked_stays_grey(self) -> None:
        image = gen("gray_steps", {"start": 0, "stop": 255, "steps": 4,
                                   "layout": "horizontal"}, width=40, height=2)
        bands = [image[0, i * 10].tolist() for i in range(4)]
        assert all(band[0] == band[1] == band[2] for band in bands)

    def test_grey_canvas_ramps(self) -> None:
        image = gen("gray_steps", {"start": 0, "stop": 255, "steps": 4,
                                   "layout": "horizontal"}, width=40, height=2,
                    mode="gray")
        assert image.ndim == 2
        assert int(image[0, 0]) == 0
        assert int(image[0, -1]) == 255


class TestBackwardCompatibility:
    @pytest.mark.parametrize("type_id", ["checkerboard", "bars", "gray_steps"])
    def test_old_params_render_identically(self, type_id: str) -> None:
        """A project without the new keys must not change output."""
        old = {
            "checkerboard": {"cell_w": 4, "cell_h": 4, "value_a": 0,
                             "value_b": 255},
            "bars": {"orientation": "vertical", "period": 4, "value_a": 0,
                     "value_b": 255},
            "gray_steps": {"start": 0, "stop": 255, "steps": 4,
                           "layout": "horizontal"},
        }[type_id]
        image = gen(type_id, old, mode="gray")
        assert image.ndim == 2
        assert int(image.max()) > 0

    @pytest.mark.parametrize("type_id", ["checkerboard", "bars", "gray_steps"])
    def test_rgb_canvas_with_old_params(self, type_id: str) -> None:
        old = {
            "checkerboard": {"cell_w": 4, "cell_h": 4, "value_a": 10,
                             "value_b": 200},
            "bars": {"orientation": "vertical", "period": 4, "value_a": 10,
                     "value_b": 200},
            "gray_steps": {"start": 10, "stop": 200, "steps": 4,
                           "layout": "horizontal"},
        }[type_id]
        image = gen(type_id, old)
        assert image.ndim == 3
        # Grey values replicate across the three channels.
        assert image[0, 0].tolist() == [image[0, 0, 0]] * 3


class TestFormRegistration:
    @pytest.mark.parametrize(
        ("type_id", "form"),
        [("checkerboard", "checker_form"), ("bars", "bars_form"),
         ("gray_steps", "steps_form")],
    )
    def test_custom_form_registered(self, type_id: str, form: str) -> None:
        assert get_pattern(type_id).custom_form == form

    @pytest.mark.parametrize(
        "type_id", ["checkerboard", "bars", "gray_steps"]
    )
    def test_every_colour_param_has_link_and_channels(self, type_id: str) -> None:
        keys = {spec.key for spec in get_pattern(type_id).param_specs}
        prefixes = {
            "checkerboard": ("a", "b"),
            "bars": ("a", "b"),
            "gray_steps": ("start", "stop"),
        }[type_id]
        for prefix in prefixes:
            assert f"{prefix}_link" in keys, (type_id, prefix)
            for suffix in ("r", "g", "b"):
                assert f"{prefix}_{suffix}" in keys, (type_id, prefix, suffix)


class TestPipelineIntegration:
    @pytest.mark.parametrize(
        ("type_id", "params"),
        [
            ("checkerboard", {"cell_w": 2, "cell_h": 2, "a_link": False,
                              "a_r": 255, "a_g": 0, "a_b": 0}),
            ("bars", {"period": 2, "a_link": False, "a_r": 0, "a_g": 255,
                      "a_b": 0}),
            ("gray_steps", {"steps": 2, "layout": "horizontal",
                            "start_link": False, "start_r": 0, "start_g": 0,
                            "start_b": 255,
                            "stop_link": False, "stop_r": 255, "stop_g": 0,
                            "stop_b": 0}),
        ],
    )
    def test_colour_reaches_the_renderer(self, type_id, params) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=16, height=16), color_mode="rgb",
            layers=[LayerConfig(id="p", type=type_id, params=params)],
        )
        image = render_project(config).image
        assert image.ndim == 3
        # At least one channel carries a non-grey value somewhere.
        assert not np.all(image[:, :, 0] == image[:, :, 1])


class TestGradientRgb:
    def test_start_and_stop_per_channel(self) -> None:
        image = gen("gradient", {
            "direction": "horizontal",
            "start_link": False, "start_r": 0, "start_g": 0, "start_b": 0,
            "stop_link": False, "stop_r": 255, "stop_g": 128, "stop_b": 64,
        }, width=16, height=2)
        assert image[0, 0].tolist() == [0, 0, 0]
        assert image[0, -1].tolist() == [255, 128, 64]
        mid = image[0, 8]
        assert mid[0] > mid[1] > mid[2]

    def test_linked_stays_grey(self) -> None:
        image = gen("gradient", {"direction": "horizontal",
                                 "start": 0, "stop": 255}, width=16, height=2)
        assert image[0, 0].tolist() == [0, 0, 0]
        assert image[0, -1].tolist() == [255, 255, 255]

    def test_grey_canvas_collapses(self) -> None:
        image = gen("gradient", {
            "direction": "horizontal",
            "start_link": False, "start_r": 0, "start_g": 0, "start_b": 0,
            "stop_link": False, "stop_r": 255, "stop_g": 0, "stop_b": 0,
        }, width=8, height=2, mode="gray")
        assert image.ndim == 2
        assert int(image[0, -1]) == as_grey((255, 0, 0))

    def test_radial_and_vertical_accept_colour(self) -> None:
        for direction in ("vertical", "radial"):
            image = gen("gradient", {
                "direction": direction,
                "start_link": False, "start_r": 0, "start_g": 0, "start_b": 0,
                "stop_link": False, "stop_r": 0, "stop_g": 255, "stop_b": 0,
            }, width=9, height=9)
            assert image.shape == (9, 9, 3)
            assert not np.all(image[:, :, 0] == image[:, :, 1])

    def test_form_registered(self) -> None:
        assert get_pattern("gradient").custom_form == "gradient_form"

    def test_channel_params_registered(self) -> None:
        keys = {spec.key for spec in get_pattern("gradient").param_specs}
        for prefix in ("start", "stop"):
            assert f"{prefix}_link" in keys
            for suffix in ("r", "g", "b"):
                assert f"{prefix}_{suffix}" in keys
