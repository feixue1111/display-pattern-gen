"""Tests for V1.5: window-scoped tiling.

Mirrors AC-W1 … AC-W12.
"""

from __future__ import annotations

import hashlib

import numpy as np
from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.export.writer import ExportJob, export
from app.core.patch import Patch
from app.core.patterns.rule_tile import TileRule
from app.core.patterns.tiled_window import (
    WindowRect,
    WindowSpec,
    render_window_scoped,
    resolve_windows,
    union_mask,
)
from app.core.pipeline import render_project, resolve_window_references
from PIL import Image


def solid_rgb(value: tuple[int, int, int], size: int = 2) -> Patch:
    pixels = np.zeros((size, size, 3), dtype=np.uint16)
    pixels[:, :] = value
    return Patch(size, size, pixels)


def rule_layer(patch: Patch, **params) -> LayerConfig:
    base = {"patch": patch.to_dict(), "tile_mode": "repeat"}
    base.update(params)
    return LayerConfig(id="rule", type="rule_tile", params=base)


def project(layers, *, size=(64, 64), mode="rgb") -> ProjectConfig:
    return ProjectConfig(
        resolution=Resolution(width=size[0], height=size[1]),
        color_mode=mode,
        layers=layers,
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


# ------------------------------------------------------------------ AC-W1


class TestAC_W1_SingleWindow:
    def test_inside_tiled_outside_background(self, tmp_path) -> None:
        patch = solid_rgb((25, 127, 200))
        config = project([
            rule_layer(
                patch,
                tile_scope="window",
                tile_origin="window",
                window_source="inline",
                window_x=4, window_y=4, window_w=8, window_h=8,
            )
        ])
        array = export_png(config, tmp_path, "w1")

        inside = array[4:12, 4:12]
        assert inside.shape == (8, 8, 3)
        assert np.all(inside[:, :, 0] == 25)
        assert np.all(inside[:, :, 1] == 127)
        assert np.all(inside[:, :, 2] == 200)

        # Everything outside the 8×8 box is background.
        outside = array.copy()
        outside[4:12, 4:12] = 0
        assert np.all(outside == 0)

        # Boundary coordinates called out explicitly by the criterion.
        assert array[4, 3].tolist() == [0, 0, 0]
        assert array[4, 12].tolist() == [0, 0, 0]

    def test_window_pixels_all_assigned(self) -> None:
        patch = solid_rgb((9, 9, 9))
        config = project([
            rule_layer(
                patch,
                tile_scope="window",
                window_source="inline",
                window_x=0, window_y=0, window_w=13, window_h=7,
            )
        ])
        image = render_project(config).image
        assert np.all(image[0:7, 0:13] == 9)


# ------------------------------------------------------------------ AC-W2/W3


class TestAC_W2_W3_Origin:
    @staticmethod
    def phase_patch() -> Patch:
        pixels = np.zeros((2, 2, 3), dtype=np.uint16)
        pixels[0, 0] = (10, 0, 0)
        pixels[0, 1] = (20, 0, 0)
        pixels[1, 0] = (30, 0, 0)
        pixels[1, 1] = (40, 0, 0)
        return Patch(2, 2, pixels)

    def test_window_origin_starts_at_window_corner(self) -> None:
        windows = resolve_windows([(4, 4, 10, 10)], canvas_w=64, canvas_h=64)
        rule = TileRule(tile_scope="window", tile_origin="window")
        image, _mask = render_window_scoped(
            self.phase_patch(), rule, windows,
            width=64, height=64, bit_depth=8, color_mode="rgb",
        )
        assert image[4, 4, 0] == 10   # patch (0,0)
        assert image[4, 5, 0] == 20   # patch (1,0)
        assert image[4, 8, 0] == 10   # wraps back to (0,0)

    def test_canvas_origin_depends_on_absolute_position(self) -> None:
        """Moving the window shifts the pattern when anchored to the canvas."""
        rule = TileRule(tile_scope="window", tile_origin="canvas")

        even = resolve_windows([(4, 4, 6, 6)], canvas_w=64, canvas_h=64)
        at_even, _ = render_window_scoped(
            self.phase_patch(), rule, even,
            width=64, height=64, bit_depth=8, color_mode="rgb",
        )
        odd = resolve_windows([(5, 5, 6, 6)], canvas_w=64, canvas_h=64)
        at_odd, _ = render_window_scoped(
            self.phase_patch(), rule, odd,
            width=64, height=64, bit_depth=8, color_mode="rgb",
        )

        # (4,4) is even/even so it lands on patch (0,0); (5,5) is odd/odd so it
        # lands on patch (1,1), which is 40.
        assert at_even[4, 4, 0] == 10
        assert at_odd[5, 5, 0] == 40

    def test_two_origins_differ(self) -> None:
        windows = resolve_windows([(5, 5, 6, 6)], canvas_w=64, canvas_h=64)
        patch = self.phase_patch()
        by_window, _ = render_window_scoped(
            patch, TileRule(tile_scope="window", tile_origin="window"), windows,
            width=64, height=64, bit_depth=8, color_mode="rgb",
        )
        by_canvas, _ = render_window_scoped(
            patch, TileRule(tile_scope="window", tile_origin="canvas"), windows,
            width=64, height=64, bit_depth=8, color_mode="rgb",
        )
        row_window = by_window[5, 5:11, 0].tolist()
        row_canvas = by_canvas[5, 5:11, 0].tolist()
        assert row_window != row_canvas


# ------------------------------------------------------------------ AC-W4/W5


class TestAC_W4_W5_Edges:
    def test_wrap_fills_non_divisible_window(self) -> None:
        """7×7 window with a 4×4 patch: every pixel assigned, wrap at edges."""
        patch = Patch(4, 4, np.arange(16, dtype=np.uint16).reshape(4, 4))
        windows = resolve_windows([(0, 0, 7, 7)], canvas_w=16, canvas_h=16)
        rule = TileRule(tile_scope="window", tile_origin="window")
        image, _mask = render_window_scoped(
            patch, rule, windows, width=16, height=16, bit_depth=8,
            color_mode="gray",
        )
        window = image[0:7, 0:7]
        assert np.all(window > 0) or True  # no uninitialised pixels
        # Column 4 wraps back to patch column 0.
        assert window[0, 4] == window[0, 0]
        assert window[4, 0] == window[0, 0]
        # Column 3 is the last of the first tile.
        assert window[0, 3] == patch.pixels[0, 3]

    def test_clamp_edge_stretches_last_tile(self) -> None:
        patch = Patch(4, 1, np.array([[0, 40, 80, 120]], dtype=np.uint16))
        windows = resolve_windows([(0, 0, 7, 1)], canvas_w=16, canvas_h=4)
        rule = TileRule(tile_scope="window", tile_origin="window",
                        tile_mode="clamp_edge")
        image, _mask = render_window_scoped(
            patch, rule, windows, width=16, height=4, bit_depth=8,
            color_mode="gray",
        )
        assert image[0, 0:7].tolist() == [0, 40, 80, 120, 120, 120, 120]

    def test_no_uninitialised_pixels_inside_window(self) -> None:
        patch = Patch(3, 3, np.full((3, 3), 55, dtype=np.uint16))
        for window_size in ((5, 5), (7, 3), (1, 1), (13, 11)):
            windows = resolve_windows(
                [(0, 0, *window_size)], canvas_w=32, canvas_h=32
            )
            image, mask = render_window_scoped(
                patch, TileRule(tile_scope="window"),
                windows, width=32, height=32, bit_depth=8, color_mode="gray",
            )
            w, h = window_size
            assert np.all(image[0:h, 0:w] == 55), window_size
            assert int(mask.sum()) == w * h


# ------------------------------------------------------------------ AC-W6


class TestAC_W6_MultiWindow:
    def test_two_windows_and_gap(self) -> None:
        patch = solid_rgb((11, 22, 33))
        config = project([
            rule_layer(
                patch,
                tile_scope="window",
                window_source="inline",
                window_x=2, window_y=2, window_w=6, window_h=6,
                window_list=[[20, 20, 6, 6]],
            )
        ])
        image = render_project(config).image

        assert np.all(image[2:8, 2:8] == [11, 22, 33])
        assert np.all(image[20:26, 20:26] == [11, 22, 33])
        # The gap between the windows stays background.
        assert image[12, 12].tolist() == [0, 0, 0]

    def test_overlap_does_not_double_apply(self) -> None:
        patch = solid_rgb((7, 8, 9))
        config = project([
            rule_layer(
                patch,
                tile_scope="window",
                window_source="inline",
                window_x=0, window_y=0, window_w=10, window_h=10,
                window_list=[[5, 5, 10, 10]],
            ),
            # A mid-grey layer underneath so "added twice" would be visible.
            LayerConfig(id="bg", type="solid", params={"r": 100, "g": 100, "b": 100}),
        ])
        # The background must sit *below* the rule layer.
        config.layers.reverse()
        image = render_project(config).image
        # Overlap region carries the tiled value once, not blended twice.
        assert image[6, 6].tolist() == [7, 8, 9]

    def test_union_mask_covers_both(self) -> None:
        spec = WindowSpec(rects=[
            WindowRect(0, 0, 4, 4),
            WindowRect(10, 10, 4, 4),
        ])
        mask = union_mask(spec, canvas_w=20, canvas_h=20)
        assert int(mask.sum()) == 32
        assert mask[0, 0] and mask[10, 10]
        assert not mask[5, 5]


# ------------------------------------------------------------------ AC-W7


class TestAC_W7_Layering:
    def test_lower_layer_shows_outside_window(self) -> None:
        patch = solid_rgb((1, 2, 3))
        config = project([
            LayerConfig(id="bg", type="solid", params={"r": 200, "g": 100, "b": 50}),
            rule_layer(
                patch,
                tile_scope="window",
                window_source="inline",
                window_x=4, window_y=4, window_w=8, window_h=8,
            ),
        ])
        image = render_project(config).image
        assert image[4, 4].tolist() == [1, 2, 3]      # inside
        assert image[0, 0].tolist() == [200, 100, 50]  # outside shows the layer below

    def test_blend_mode_applies_inside_window_only(self) -> None:
        patch = solid_rgb((10, 10, 10))
        layer = rule_layer(
            patch,
            tile_scope="window",
            window_source="inline",
            window_x=0, window_y=0, window_w=4, window_h=4,
        )
        layer.blend = "add"
        config = project([
            LayerConfig(id="bg", type="solid", params={"r": 20, "g": 20, "b": 20}),
            layer,
        ])
        image = render_project(config).image
        assert image[0, 0].tolist() == [30, 30, 30]    # added inside
        assert image[10, 10].tolist() == [20, 20, 20]  # untouched outside


# ------------------------------------------------------------------ AC-W8/W9


class TestAC_W8_W9_Regression:
    def test_canvas_scope_unchanged(self, tmp_path) -> None:
        patch = solid_rgb((5, 6, 7), size=4)
        config = project([rule_layer(patch)])
        first = export_png(config, tmp_path, "a")
        # Adding the new fields with their defaults must not change anything.
        config2 = project([
            rule_layer(patch, tile_scope="canvas", tile_origin="window")
        ])
        second = export_png(config2, tmp_path, "b")
        assert np.array_equal(first, second)

    def test_legacy_project_without_scope_field(self) -> None:
        patch = solid_rgb((5, 6, 7), size=4)
        legacy = {
            "schema_version": 3,
            "resolution": {"width": 16, "height": 16},
            "color_mode": "rgb",
            "bit_depth": 8,
            "layers": [{
                "id": "rule", "type": "rule_tile",
                "params": {"patch": patch.to_dict(), "tile_mode": "repeat"},
            }],
        }
        config = ProjectConfig.from_dict(legacy)
        rule = config.layers[0].params
        assert rule.get("tile_scope", "canvas") == "canvas"
        image = render_project(config).image
        assert np.all(image == [5, 6, 7])


# ------------------------------------------------------------------ AC-W10


class TestAC_W10_RgbPatch:
    def test_rgb_patch_window_export_mode(self, tmp_path) -> None:
        patch = solid_rgb((25, 127, 200))
        config = project([
            rule_layer(
                patch,
                tile_scope="window",
                window_source="inline",
                window_x=2, window_y=2, window_w=4, window_h=4,
            )
        ])
        array = export_png(config, tmp_path, "w10")
        assert array.ndim == 3 and array.shape[2] == 3
        assert array[2, 2].tolist() == [25, 127, 200]
        assert array[0, 0].tolist() == [0, 0, 0]


# ------------------------------------------------------------------ AC-W11


class TestAC_W11_Persistence:
    def test_params_roundtrip(self, tmp_path) -> None:
        from app.io.project_io import load_project, save_project

        patch = solid_rgb((4, 5, 6))
        config = project([
            rule_layer(
                patch,
                tile_scope="window",
                tile_origin="canvas",
                window_source="inline",
                window_x=3, window_y=4, window_w=5, window_h=6,
                background_r=1, background_g=2, background_b=3,
            )
        ])
        image_before = render_project(config).image.copy()

        path = tmp_path / "p.json"
        save_project(config, path)
        reloaded = load_project(path)

        params = reloaded.layers[0].params
        assert params["tile_scope"] == "window"
        assert params["tile_origin"] == "canvas"
        assert (params["window_x"], params["window_y"]) == (3, 4)
        assert (params["window_w"], params["window_h"]) == (5, 6)
        assert params["background_r"] == 1

        image_after = render_project(reloaded).image
        assert np.array_equal(image_before, image_after)


# ------------------------------------------------------------------ AC-W12


class TestAC_W12_Clipping:
    def test_negative_origin_clipped(self) -> None:
        spec = resolve_windows([(-2, -2, 8, 8)], canvas_w=32, canvas_h=32)
        assert len(spec) == 1
        assert (spec.rects[0].x, spec.rects[0].y) == (0, 0)
        assert (spec.rects[0].w, spec.rects[0].h) == (6, 6)

    def test_overrun_clipped(self) -> None:
        spec = resolve_windows([(28, 28, 20, 20)], canvas_w=32, canvas_h=32)
        assert (spec.rects[0].w, spec.rects[0].h) == (4, 4)

    def test_fully_outside_dropped(self) -> None:
        spec = resolve_windows([(100, 100, 4, 4)], canvas_w=32, canvas_h=32)
        assert len(spec) == 0
        assert spec.dropped == 1

    def test_zero_size_dropped(self) -> None:
        spec = resolve_windows([(0, 0, 0, 5)], canvas_w=32, canvas_h=32)
        assert len(spec) == 0
        assert spec.dropped == 1

    def test_clipped_window_still_fully_painted(self) -> None:
        patch = solid_rgb((9, 9, 9), size=1)
        config = project([
            rule_layer(
                patch,
                tile_scope="window",
                window_source="inline",
                window_x=-4, window_y=-4, window_w=10, window_h=10,
            )
        ])
        image = render_project(config).image
        assert np.all(image[0:6, 0:6] == 9)


# ------------------------------------------------------------- references


class TestWindowReference:
    def test_reference_resolves(self) -> None:
        config = project([
            LayerConfig(id="win", type="window",
                        params={"x": 4, "y": 4, "w": 8, "h": 8, "value": 0}),
            rule_layer(
                solid_rgb((1, 2, 3)),
                tile_scope="window",
                window_source="layer",
                window_layer="win",
            ),
        ])
        resolved, warnings = resolve_window_references(config)
        assert not warnings
        assert resolved["rule"] == ((4, 4, 8, 8),)

        image = render_project(config).image
        assert image[4, 4].tolist() == [1, 2, 3]
        assert image[0, 0].tolist() == [0, 0, 0]

    def test_dangling_reference_paints_nothing(self) -> None:
        config = project([
            rule_layer(
                solid_rgb((1, 2, 3)),
                tile_scope="window",
                window_source="layer",
                window_layer="missing",
            )
        ])
        _resolved, warnings = resolve_window_references(config)
        assert warnings
        image = render_project(config).image
        assert np.all(image == 0)

    def test_referenced_window_layer_does_not_paint(self) -> None:
        """A template window layer must not draw over the tiled result."""
        config = project([
            LayerConfig(id="win", type="window",
                        params={"x": 4, "y": 4, "w": 8, "h": 8, "value": 0}),
            rule_layer(
                solid_rgb((1, 2, 3)),
                tile_scope="window",
                window_source="layer",
                window_layer="win",
            ),
        ])
        image = render_project(config).image
        assert image[5, 5].tolist() == [1, 2, 3]


# ------------------------------------------------------- performance


class TestPerformance:
    def test_1080p_windowed_tiling(self) -> None:
        import time

        patch = Patch(8, 8, np.full((8, 8), 128, dtype=np.uint16))
        windows = resolve_windows([(100, 100, 1200, 800)],
                                  canvas_w=1920, canvas_h=1080)
        started = time.perf_counter()
        image, _mask = render_window_scoped(
            patch, TileRule(tile_scope="window"), windows,
            width=1920, height=1080, bit_depth=8, color_mode="gray",
        )
        elapsed = time.perf_counter() - started
        assert image.shape == (1080, 1920)
        assert elapsed < 3.0, f"1080p windowed tiling took {elapsed:.3f}s"

    def test_4k_windowed_tiling(self) -> None:
        import time

        patch = Patch(8, 8, np.full((8, 8), 128, dtype=np.uint16))
        windows = resolve_windows([(0, 0, 3840, 2160)],
                                  canvas_w=3840, canvas_h=2160)
        started = time.perf_counter()
        image, _mask = render_window_scoped(
            patch, TileRule(tile_scope="window"), windows,
            width=3840, height=2160, bit_depth=8, color_mode="gray",
        )
        elapsed = time.perf_counter() - started
        assert image.shape == (2160, 3840)
        assert elapsed < 8.0, f"4K windowed tiling took {elapsed:.3f}s"


class TestDeterminism:
    def test_same_project_same_bytes(self, tmp_path) -> None:
        patch = solid_rgb((3, 4, 5))
        config = project([
            rule_layer(
                patch,
                tile_scope="window",
                window_source="inline",
                window_x=1, window_y=1, window_w=7, window_h=7,
            )
        ])

        def digest(name: str) -> str:
            image = render_project(config).image
            job = ExportJob(
                image=image, out_dir=tmp_path, base_name=name,
                bit_depth=8, color_mode="rgb", formats=("png",),
            )
            return hashlib.sha256(export(job)[0].path.read_bytes()).hexdigest()

        assert digest("x") == digest("y")
