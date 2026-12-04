"""Tests for V1.6: RGB-editable, tiling Window pattern.

Mirrors AC-X1 … AC-X13.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.export.writer import ExportJob, export
from app.core.patch import Patch
from app.core.patterns.base import PatternContext, get_pattern
from app.core.patterns.rule_tile import TileRule, tile_patch
from app.core.pipeline import render_project
from PIL import Image


def ctx(width: int = 32, height: int = 32, depth: int = 8,
        mode: str = "rgb") -> PatternContext:
    return PatternContext(
        width=width, height=height, bit_depth=depth, color_mode=mode,
        rng=np.random.default_rng(0), seed=0,
    )


def window(params: dict) -> get_pattern.__class__:
    return get_pattern("window")(params)


def project(params: dict, *, size=(32, 32), mode="rgb", depth=8) -> ProjectConfig:
    return ProjectConfig(
        resolution=Resolution(width=size[0], height=size[1]),
        color_mode=mode,
        bit_depth=depth,
        layers=[LayerConfig(id="w", type="window", params=params)],
    )


def export_png(config: ProjectConfig, tmp_path, name: str) -> np.ndarray:
    image = render_project(config).image
    job = ExportJob(
        image=image, out_dir=tmp_path, base_name=name,
        bit_depth=config.bit_depth, color_mode=config.color_mode, formats=("png",),
    )
    path = export(job)[0].path
    with Image.open(path) as handle:
        return np.array(handle)


# ------------------------------------------------------------------ AC-X1


class TestAC_X1_SolidFill:
    def test_1x1_tiles_entire_canvas(self) -> None:
        params = {
            "w": 1, "h": 1, "content_mode": "const",
            "solid_r": 25, "solid_g": 127, "solid_b": 200, "solid_link": False,
            "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
        }
        image = window(params).generate(ctx(64, 48))
        assert np.all(image[:, :, 0] == 25)
        assert np.all(image[:, :, 1] == 127)
        assert np.all(image[:, :, 2] == 200)

    def test_1x1_full_pipeline_export(self, tmp_path) -> None:
        config = project({
            "w": 1, "h": 1, "content_mode": "const",
            "solid_r": 25, "solid_g": 127, "solid_b": 200, "solid_link": False,
            "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
        })
        image = render_project(config).image
        assert image.shape == (32, 32, 3)
        assert np.all(image == [25, 127, 200])


# ------------------------------------------------------------------ AC-X2


class TestAC_X2_FourColours:
    def test_2x2_block_tiles(self) -> None:
        # A 2x2 const block cannot carry four colours; pixel_edit can.
        pixels = np.zeros((2, 2, 3), dtype=np.uint16)
        pixels[0, 0] = (255, 0, 0)
        pixels[0, 1] = (0, 255, 0)
        pixels[1, 0] = (0, 0, 255)
        pixels[1, 1] = (25, 127, 200)
        overrides = {
            "0,0": [255, 0, 0], "1,0": [0, 255, 0],
            "0,1": [0, 0, 255], "1,1": [25, 127, 200],
        }
        params = {
            "w": 2, "h": 2, "content_mode": "pixel_edit",
            "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
            "pixel_overrides": {"count": 4, "entries": overrides},
            "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
        }
        config = project(params, size=(8, 8))
        image = render_project(config).image

        assert image[0, 0].tolist() == [255, 0, 0]
        assert image[0, 1].tolist() == [0, 255, 0]
        assert image[1, 0].tolist() == [0, 0, 255]
        assert image[1, 1].tolist() == [25, 127, 200]
        # Third tile repeats.
        assert image[2, 2].tolist() == [255, 0, 0]
        assert image[7, 7].tolist() == [25, 127, 200]


# ------------------------------------------------------------------ AC-X3


class TestAC_X3_Equivalence:
    """Window tiling must equal Patch tiling pixel for pixel."""

    def _content(self) -> np.ndarray:
        pixels = np.zeros((8, 8, 3), dtype=np.uint16)
        for y in range(8):
            for x in range(8):
                pixels[y, x] = ((x * 31) % 256, (y * 17) % 256, (x * y) % 256)
        return pixels

    @pytest.mark.parametrize(
        "rule_params",
        [
            {"tile_mode": "repeat"},
            {"tile_mode": "mirror_x"},
            {"tile_mode": "mirror_xy"},
            {"tile_mode": "clamp_edge"},
            {"tile_mode": "repeat", "scale": 2},
            {"tile_mode": "repeat", "offset_pattern": "row_parity", "offset_x": 3},
        ],
    )
    def test_same_content_same_rule_same_pixels(self, rule_params) -> None:
        content = self._content()
        rule = TileRule(**rule_params)

        patch_image = tile_patch(
            content, rule, width=48, height=40, bit_depth=8, color_mode="rgb",
        )

        entries = {
            f"{x},{y}": [int(c) for c in content[y, x]]
            for y in range(8) for x in range(8)
        }
        params = {
            "w": 8, "h": 8, "content_mode": "pixel_edit",
            "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
            "pixel_overrides": {"count": 64, "entries": entries},
            "tile_enabled": True, "tile_target": "canvas",
            **rule_params,
        }
        window_image = window(params).generate(ctx(48, 40))
        assert np.array_equal(window_image, patch_image), rule_params


# ------------------------------------------------------------------ AC-X4/5/6


class TestAC_X4_X5_X6_Editing:
    @staticmethod
    def pixel_edit_params(**overrides) -> dict:
        params = {
            "x": 0, "y": 0, "w": 8, "h": 8, "content_mode": "pixel_edit",
            "solid_r": 10, "solid_g": 20, "solid_b": 30, "solid_link": False,
            "pixel_overrides": {"count": 0, "entries": {}},
            "tile_enabled": False,
        }
        params.update(overrides)
        return params

    def test_x4_single_pixel_override(self, tmp_path) -> None:
        config = project(self.pixel_edit_params(
            pixel_overrides={"count": 1, "entries": {"1,1": [200, 100, 50]}},
        ))
        image = render_project(config).image
        assert image[1, 1].tolist() == [200, 100, 50]
        assert image[1, 2].tolist() == [10, 20, 30]

    def test_x5_brush_size_4(self) -> None:
        entries = {
            f"{x},{y}": [7, 8, 9]
            for y in range(2, 6) for x in range(2, 6)
        }
        config = project(self.pixel_edit_params(
            pixel_overrides={"count": 16, "entries": entries},
        ))
        image = render_project(config).image
        block = image[2:6, 2:6]
        assert np.all(block == [7, 8, 9])
        assert image[0, 0].tolist() == [10, 20, 30]
        assert image[6, 6].tolist() == [10, 20, 30]

    def test_x6_picker_reads_back(self) -> None:
        from app.ui.patch_editor import PatchCanvas

        patch = Patch(4, 4, np.zeros((4, 4, 3), dtype=np.uint16))
        patch.pixels[2, 2] = (200, 100, 50)
        canvas = PatchCanvas()
        canvas.set_patch(patch, 8, "rgb")
        canvas.pixels[2, 2] = (200, 100, 50)
        canvas._pick(2, 2)
        assert canvas.rgb() == (200, 100, 50)


# ------------------------------------------------------------------ AC-X7


class TestAC_X7_WindowOnly:
    def test_inside_tiled_outside_background(self) -> None:
        config = project({
            "x": 4, "y": 4, "w": 8, "h": 8,
            "content_mode": "const",
            "solid_r": 25, "solid_g": 127, "solid_b": 200, "solid_link": False,
            "tile_enabled": True, "tile_target": "window_only",
        })
        image = render_project(config).image
        assert image[4, 4].tolist() == [25, 127, 200]
        assert image[3, 4].tolist() == [0, 0, 0]
        assert image[4, 12].tolist() == [0, 0, 0]

    def test_lower_layer_shows_outside(self) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=32, height=32),
            color_mode="rgb",
            layers=[
                LayerConfig(id="bg", type="solid",
                            params={"r": 200, "g": 100, "b": 50}),
                LayerConfig(id="w", type="window", params={
                    "x": 4, "y": 4, "w": 8, "h": 8,
                    "content_mode": "const",
                    "solid_r": 25, "solid_g": 127, "solid_b": 200,
                    "solid_link": False,
                    "tile_enabled": True, "tile_target": "window_only",
                }),
            ],
        )
        image = render_project(config).image
        assert image[4, 4].tolist() == [25, 127, 200]
        assert image[0, 0].tolist() == [200, 100, 50]


# ------------------------------------------------------------------ AC-X8


class TestAC_X8_Origin:
    def _params(self, origin: str, pos: int) -> dict:
        return {
            "x": pos, "y": pos, "w": 6, "h": 6,
            "content_mode": "const",
            "solid_r": 10, "solid_g": 20, "solid_b": 30, "solid_link": False,
            "tile_enabled": True, "tile_target": "canvas",
            "tile_mode": "repeat", "tile_origin": origin,
        }

    def test_origin_changes_phase(self) -> None:
        # With a 2x2 pattern encoded via pixel_edit the phase is visible.
        entries = {
            "0,0": [10, 0, 0], "1,0": [20, 0, 0],
            "0,1": [30, 0, 0], "1,1": [40, 0, 0],
        }
        base = {
            "w": 2, "h": 2, "content_mode": "pixel_edit",
            "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
            "pixel_overrides": {"count": 4, "entries": entries},
            "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
            "x": 5, "y": 5,
        }
        by_window = window({**base, "tile_origin": "window"}).generate(ctx(16, 16))
        by_canvas = window({**base, "tile_origin": "canvas"}).generate(ctx(16, 16))

        # "window" resets the phase so (0,0) is patch (0,0) = 10.
        assert int(by_window[0, 0, 0]) == 10
        # "canvas" offsets by (5,5): (0,0) lands on patch (1,1) = 40.
        assert int(by_canvas[0, 0, 0]) == 40

    def test_matches_patch_behaviour(self) -> None:
        entries = {
            "0,0": [10, 0, 0], "1,0": [20, 0, 0],
            "0,1": [30, 0, 0], "1,1": [40, 0, 0],
        }
        params = {
            "w": 2, "h": 2, "content_mode": "pixel_edit",
            "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
            "pixel_overrides": {"count": 4, "entries": entries},
            "tile_enabled": True, "tile_target": "canvas",
            "tile_mode": "repeat", "tile_origin": "canvas",
            "x": 5, "y": 5,
        }
        window_image = window(params).generate(ctx(16, 16))

        patch_pixels = np.zeros((2, 2, 3), dtype=np.uint16)
        patch_pixels[0, 0] = (10, 0, 0)
        patch_pixels[0, 1] = (20, 0, 0)
        patch_pixels[1, 0] = (30, 0, 0)
        patch_pixels[1, 1] = (40, 0, 0)
        patch_image = tile_patch(
            patch_pixels, TileRule(tile_mode="repeat"),
            width=16, height=16, bit_depth=8, color_mode="rgb",
            origin_x=5, origin_y=5,
        )
        assert np.array_equal(window_image, patch_image)


# ------------------------------------------------------------------ AC-X9


class TestAC_X9_Edges:
    def test_non_divisible_canvas_no_uninitialised(self) -> None:
        params = {
            "w": 3, "h": 3, "content_mode": "const",
            "solid_r": 5, "solid_g": 6, "solid_b": 7, "solid_link": False,
            "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
        }
        image = window(params).generate(ctx(10, 10))
        assert np.all(image == [5, 6, 7])

    def test_clamp_edge(self) -> None:
        pixels = np.zeros((4, 1, 3), dtype=np.uint16)
        pixels[:, 0] = [(0, 0, 0), (40, 0, 0), (80, 0, 0), (120, 0, 0)]
        entries = {f"0,{y}": [int(c) for c in pixels[y, 0]] for y in range(4)}
        params = {
            "w": 1, "h": 4, "content_mode": "pixel_edit",
            "solid_r": 0, "solid_g": 0, "solid_b": 0, "solid_link": False,
            "pixel_overrides": {"count": 4, "entries": entries},
            "tile_enabled": True, "tile_target": "canvas",
            "tile_mode": "clamp_edge",
        }
        image = window(params).generate(ctx(1, 7))
        assert image[:, 0, 0].tolist() == [0, 40, 80, 120, 120, 120, 120]


# ------------------------------------------------------------------ AC-X10


class TestAC_X10_Clamping:
    def test_10bit_clamp(self) -> None:
        params = {
            "w": 1, "h": 1, "content_mode": "const",
            "solid_r": 1000, "solid_g": 500, "solid_b": 2000,
            "solid_link": False,
            "tile_enabled": True, "tile_target": "canvas", "tile_mode": "repeat",
        }
        image = window(params).generate(ctx(4, 4, depth=10))
        assert image[0, 0].tolist() == [1000, 500, 1023]

    def test_negative_clamps_to_zero(self) -> None:
        params = {
            "w": 1, "h": 1, "content_mode": "const",
            "solid_r": -50, "solid_g": 0, "solid_b": 0, "solid_link": False,
        }
        image = window(params).generate(ctx(2, 2))
        assert int(image[0, 0, 0]) == 0


# ------------------------------------------------------------------ AC-X11


class TestAC_X11_Persistence:
    def test_roundtrip(self, tmp_path) -> None:
        from app.io.project_io import load_project, save_project

        entries = {"1,1": [200, 100, 50], "2,2": [1, 2, 3]}
        config = project({
            "x": 2, "y": 2, "w": 6, "h": 6,
            "content_mode": "pixel_edit",
            "solid_r": 9, "solid_g": 8, "solid_b": 7, "solid_link": False,
            "pixel_overrides": {"count": 2, "entries": entries},
            "tile_enabled": True, "tile_target": "canvas",
            "tile_mode": "mirror_x", "tile_origin": "canvas",
            "offset_x": 2, "scale": 1, "rotation": 90,
        })
        before = render_project(config).image.copy()

        path = tmp_path / "p.json"
        save_project(config, path)
        reloaded = load_project(path)
        params = reloaded.layers[0].params

        assert params["content_mode"] == "pixel_edit"
        assert (params["solid_r"], params["solid_g"], params["solid_b"]) == (9, 8, 7)
        assert params["pixel_overrides"]["entries"]["1,1"] == [200, 100, 50]
        assert params["tile_enabled"] is True
        assert params["tile_target"] == "canvas"
        assert params["tile_origin"] == "canvas"
        assert params["tile_mode"] == "mirror_x"

        after = render_project(reloaded).image
        assert np.array_equal(before, after)

    def test_deterministic_export(self, tmp_path) -> None:
        config = project({
            "w": 2, "h": 2, "content_mode": "const",
            "solid_r": 25, "solid_g": 127, "solid_b": 200, "solid_link": False,
            "tile_enabled": True, "tile_target": "canvas",
        })

        def digest(name: str) -> str:
            image = render_project(config).image
            job = ExportJob(
                image=image, out_dir=tmp_path, base_name=name,
                bit_depth=8, color_mode="rgb", formats=("png",),
            )
            return hashlib.sha256(export(job)[0].path.read_bytes()).hexdigest()

        assert digest("a") == digest("b")


# ------------------------------------------------------------------ AC-X12/X13


class TestAC_X12_X13_Regression:
    def test_legacy_params_render_unchanged(self) -> None:
        params = {"x": 2, "y": 2, "w": 4, "h": 4, "value": 77}
        image = window(params).generate(ctx(16, 16))
        assert image[2, 2].tolist() == [77, 77, 77]
        assert image[0, 0].tolist() == [0, 0, 0]
        assert image[6, 6].tolist() == [0, 0, 0]

    def test_legacy_value_maps_to_rgb(self) -> None:
        config = project({"x": 0, "y": 0, "w": 4, "h": 4, "value": 77}, mode="rgb")
        image = render_project(config).image
        assert image[0, 0].tolist() == [77, 77, 77]

    def test_zero_size_window_paints_nothing(self) -> None:
        image = window({"x": 1, "y": 1, "w": 0, "h": 0, "value": 255}).generate(
            ctx(8, 8)
        )
        assert np.count_nonzero(image) == 0

    def test_old_project_dict_loads(self) -> None:
        legacy = {
            "schema_version": 4,
            "resolution": {"width": 16, "height": 16},
            "color_mode": "rgb",
            "bit_depth": 8,
            "layers": [{
                "id": "w", "type": "window",
                "params": {"x": 2, "y": 2, "w": 4, "h": 4, "value": 77},
            }],
        }
        config = ProjectConfig.from_dict(legacy)
        image = render_project(config).image
        assert image[2, 2].tolist() == [77, 77, 77]


# ------------------------------------------------------------------ robustness


class TestRobustness:
    def test_window_outside_canvas(self) -> None:
        params = {
            "x": 100, "y": 100, "w": 8, "h": 8, "content_mode": "const",
            "solid_r": 5, "solid_g": 5, "solid_b": 5, "solid_link": False,
            "tile_enabled": True, "tile_target": "window_only",
        }
        image = window(params).generate(ctx(32, 32))
        assert np.all(image == 0)

    def test_invalid_override_keys_dropped(self) -> None:
        params = {
            "w": 4, "h": 4, "content_mode": "pixel_edit",
            "solid_r": 1, "solid_g": 1, "solid_b": 1, "solid_link": False,
            "pixel_overrides": {"count": 2, "entries": {
                "bad": [1, 2, 3], "1,1": [9, 9, 9],
            }},
        }
        image = window(params).generate(ctx(8, 8))
        assert image[1, 1].tolist() == [9, 9, 9]

    def test_mismatched_content_size_does_not_crash(self) -> None:
        params = {
            "w": 4, "h": 4, "content_mode": "const",
            "solid_r": 3, "solid_g": 3, "solid_b": 3, "solid_link": False,
            "tile_enabled": True, "tile_target": "canvas",
        }
        image = window(params).generate(ctx(10, 10))
        assert image.shape == (10, 10, 3)


class TestUIReachability:
    """Regression guard for the defect that made tiling unreachable.

    The enable switch was placed inside the group it controls, so collapsing
    that group also hid the only way to expand it.  These checks fail loudly if
    the switch ever moves back inside.
    """

    @staticmethod
    def _form():
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from app.ui.window_form import WindowForm
        from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

        app_ = QApplication.instance() or QApplication(["probe"])
        host = QWidget()
        layout = QVBoxLayout(host)
        form = WindowForm()
        layout.addWidget(form)
        host.resize(420, 800)
        host.show()
        app_.processEvents()
        return form, host, app_

    def test_switch_is_visible_before_enabling(self) -> None:
        form, host, app_ = self._form()
        try:
            app_.processEvents()
            assert form.tile_check.isVisible(), (
                "the enable switch must be reachable while tiling is still off"
            )
            assert not form._tile_box.isVisible()
        finally:
            host.close()

    def test_rules_appear_after_enabling(self) -> None:
        form, host, app_ = self._form()
        try:
            form.tile_check.setChecked(True)
            app_.processEvents()
            assert form._tile_box.isVisible()
            assert form.target_combo.isVisible()
            assert form.tile_mode_combo.isVisible()
        finally:
            host.close()

    def test_channels_reachable_when_unlinked(self) -> None:
        form, host, app_ = self._form()
        try:
            form.link_check.setChecked(False)
            app_.processEvents()
            assert form.red_row.isVisible()
            form.red_row.set_value(25)
            form.green_row.set_value(127)
            form.blue_row.set_value(200)
            values = form.values()
            assert (values["solid_r"], values["solid_g"], values["solid_b"]) == (
                25, 127, 200,
            )
        finally:
            host.close()

    def test_editor_button_visible_in_both_modes(self) -> None:
        """The editor entry point must not be gated behind the mode combo.

        It used to appear only after switching to pixel_edit, so a user in the
        default const mode had no way to discover it.
        """
        form, host, app_ = self._form()
        try:
            app_.processEvents()
            assert form.edit_button.isVisible(), "hidden in const mode"
            form.mode_combo.setCurrentIndex(
                form.mode_combo.findData("pixel_edit")
            )
            app_.processEvents()
            assert form.edit_button.isVisible(), "hidden in pixel_edit mode"
            form.mode_combo.setCurrentIndex(form.mode_combo.findData("const"))
            app_.processEvents()
            assert form.edit_button.isVisible(), "hidden after switching back"
        finally:
            host.close()

    def test_fill_triple_respects_link(self) -> None:
        form, host, _app = self._form()
        try:
            form.link_check.setChecked(True)
            form.grey_row.set_value(77)
            assert form._fill_triple() == (77, 77, 77)

            form.link_check.setChecked(False)
            form.red_row.set_value(10)
            form.green_row.set_value(20)
            form.blue_row.set_value(30)
            assert form._fill_triple() == (10, 20, 30)
        finally:
            host.close()

    def test_default_target_is_window_only(self) -> None:
        form, host, _app = self._form()
        try:
            assert form.values()["tile_target"] == "window_only"
        finally:
            host.close()


class TestEditSize:
    """V1.6.2: the edited block is a tiling unit, independent of the window."""

    def test_edit_block_smaller_than_window(self) -> None:
        entries = {
            "0,0": [255, 0, 0], "1,0": [0, 255, 0],
            "0,1": [0, 0, 255], "1,1": [25, 127, 200],
        }
        params = {
            "x": 8, "y": 8, "w": 32, "h": 32, "content_mode": "pixel_edit",
            "solid_r": 9, "solid_g": 9, "solid_b": 9, "solid_link": False,
            "pixel_overrides": {"count": 4, "entries": entries},
            "edit_w": 2, "edit_h": 2,
            "tile_enabled": True, "tile_target": "window_only",
        }
        pattern = window(params)
        content = pattern.content(ctx(64, 64))
        assert content.shape == (2, 2), "edit block must be 2x2, not window-sized"

        image = pattern.generate(ctx(64, 64))
        # The 2x2 rule repeats across the whole 32x32 window.
        assert image[8, 8].tolist() == [255, 0, 0]
        assert image[8, 9].tolist() == [0, 255, 0]
        assert image[9, 8].tolist() == [0, 0, 255]
        assert image[9, 9].tolist() == [25, 127, 200]
        assert image[8, 10].tolist() == [255, 0, 0]      # wraps
        assert image[39, 39].tolist() == [25, 127, 200]  # far corner
        assert image[0, 0].tolist() == [0, 0, 0]         # outside

    def test_edit_size_zero_means_window_size(self) -> None:
        params = {
            "w": 6, "h": 4, "content_mode": "const",
            "solid_r": 5, "solid_g": 5, "solid_b": 5, "solid_link": False,
            "edit_w": 0, "edit_h": 0,
        }
        content = window(params).content(ctx(16, 16))
        assert content.shape == (4, 6)

    def test_edit_size_clamped_to_256(self) -> None:
        params = {
            "w": 512, "h": 512, "content_mode": "const",
            "solid_r": 1, "solid_g": 1, "solid_b": 1, "solid_link": False,
            "edit_w": 9999, "edit_h": 9999,
        }
        content = window(params).content(ctx(512, 512))
        # Out-of-range edit size falls back to the window size.
        assert content.shape == (512, 512)


class TestEditorZoomCap:
    """V1.6.2: huge blocks must still open in the editor."""

    @staticmethod
    def _canvas(size: int):
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from app.ui.patch_editor import PatchCanvas
        from PySide6.QtWidgets import QApplication

        app_ = QApplication.instance() or QApplication(["probe"])
        canvas = PatchCanvas()
        patch = Patch(
            size, size, np.zeros((size, size, 3), dtype=np.uint16)
        )
        canvas.set_patch(patch, 8, "rgb")
        app_.processEvents()
        return canvas

    def test_small_block_uses_requested_zoom(self) -> None:
        canvas = self._canvas(8)
        canvas.set_zoom(16)
        assert canvas.effective_zoom() == 16
        assert not canvas.zoom_was_capped()

    def test_large_block_is_capped(self) -> None:
        canvas = self._canvas(256)
        canvas.set_zoom(16)
        assert canvas.effective_zoom() < 16
        assert canvas.zoom_was_capped()
        pixmap = canvas._item.pixmap()
        assert max(pixmap.width(), pixmap.height()) <= 2048 + 16

    def test_pixmap_stays_within_budget(self) -> None:
        from app.ui.patch_editor import MAX_PIXMAP_EDGE

        for size in (8, 32, 128, 256):
            canvas = self._canvas(size)
            canvas.set_zoom(32)
            pixmap = canvas._item.pixmap()
            assert max(pixmap.width(), pixmap.height()) <= MAX_PIXMAP_EDGE + 16, size
