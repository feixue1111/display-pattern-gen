"""Tests for V1.4: RGB-editable patches.

Mirrors AC-P1 … AC-P13 from the request.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from app.core.arrangement.dsl import get_preset
from app.core.arrangement.renderer import render_arrangement
from app.core.config import (
    SCHEMA_VERSION,
    ArrangementConfig,
    LayerConfig,
    ProjectConfig,
    Resolution,
)
from app.core.export.writer import ExportJob, export
from app.core.patch import PLAIN_ENCODING_LIMIT, Patch
from app.core.patterns.rule_tile import TileRule, patch_is_colour, tile_patch
from app.core.pipeline import render_project
from PIL import Image


def rgb_patch(width: int, height: int, values: list[list[list[int]]]) -> Patch:
    return Patch(width, height, np.array(values, dtype=np.uint16))


def project_with_patch(patch: Patch, *, size=(8, 8), color_mode="rgb", extra=None):
    params = {"patch": patch.to_dict(), "tile_mode": "repeat"}
    if extra:
        params.update(extra)
    return ProjectConfig(
        resolution=Resolution(width=size[0], height=size[1]),
        color_mode=color_mode,
        layers=[LayerConfig(id="rule", type="rule_tile", params=params)],
    )


def export_bytes(config: ProjectConfig, tmp_path, name: str, fmt="png") -> bytes:
    image = render_project(config).image
    job = ExportJob(
        image=image, out_dir=tmp_path, base_name=name,
        bit_depth=config.bit_depth, color_mode=config.color_mode, formats=(fmt,),
    )
    return export(job)[0].path.read_bytes()


# ------------------------------------------------------------------ AC-P1


class TestAC_P1_OneByOne:
    def test_1x1_patch_fills_entire_canvas(self, tmp_path) -> None:
        """The headline case: 1×1 (25,127,200) + repeat fills everything."""
        patch = rgb_patch(1, 1, [[[25, 127, 200]]])
        config = project_with_patch(patch, size=(1920, 1080))

        image = render_project(config).image
        assert image.shape == (1080, 1920, 3)
        # Full-image assertion, not a sample (AC-P1 requires it).
        assert np.all(image[:, :, 0] == 25)
        assert np.all(image[:, :, 1] == 127)
        assert np.all(image[:, :, 2] == 200)

        data = export_bytes(config, tmp_path, "ac_p1")
        with Image.open(tmp_path / "ac_p1.png") as loaded:
            array = np.array(loaded)
        assert array.shape == (1080, 1920, 3)
        assert np.all(array[:, :, 0] == 25)
        assert np.all(array[:, :, 1] == 127)
        assert np.all(array[:, :, 2] == 200)
        del data

    def test_1x1_patch_is_not_rejected_by_validation(self) -> None:
        patch = Patch(1, 1, np.array([[[1, 2, 3]]], dtype=np.uint16))
        assert patch.width == 1
        assert patch.height == 1

    def test_1x1_tiles_to_every_size(self) -> None:
        patch = rgb_patch(1, 1, [[[7, 8, 9]]])
        for width, height in ((1, 1), (3, 5), (64, 48)):
            image = tile_patch(
                patch, TileRule(), width=width, height=height,
                bit_depth=8, color_mode="rgb",
            )
            assert image.shape == (height, width, 3)
            assert np.all(image == [7, 8, 9])


# ------------------------------------------------------------------ AC-P2


class TestAC_P2_TwoByTwo:
    def test_four_colours_tile_correctly(self) -> None:
        patch = rgb_patch(
            2, 2,
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [25, 127, 200]],
            ],
        )
        image = tile_patch(
            patch, TileRule(), width=8, height=8, bit_depth=8, color_mode="rgb"
        )
        assert image[0, 0].tolist() == [255, 0, 0]
        assert image[0, 1].tolist() == [0, 255, 0]
        assert image[1, 0].tolist() == [0, 0, 255]
        assert image[1, 1].tolist() == [25, 127, 200]
        # Third tile repeats the first.
        assert image[2, 2].tolist() == [255, 0, 0]
        assert image[7, 7].tolist() == [25, 127, 200]


# ------------------------------------------------------------------ AC-P6/P7


class TestAC_P6_GeometryParity:
    """RGB and grey patches must map source→target identically."""

    @staticmethod
    def grey_of(patch: Patch) -> Patch:
        """Flatten an RGB patch to the R channel for the comparison."""
        return Patch(patch.width, patch.height,
                     patch.pixels[:, :, 0].copy())

    @pytest.mark.parametrize(
        "rule",
        [
            TileRule(),
            TileRule(tile_mode="mirror_x"),
            TileRule(tile_mode="mirror_y"),
            TileRule(tile_mode="mirror_xy"),
            TileRule(tile_mode="clamp_edge"),
            TileRule(scale=2),
            TileRule(rotation=90),
            TileRule(offset_pattern="row_parity", offset_x=1),
        ],
    )
    def test_same_layout(self, rule: TileRule) -> None:
        colour = rgb_patch(
            3, 3,
            [
                [[10, 0, 0], [20, 0, 0], [30, 0, 0]],
                [[40, 0, 0], [50, 0, 0], [60, 0, 0]],
                [[70, 0, 0], [80, 0, 0], [90, 0, 0]],
            ],
        )
        grey = self.grey_of(colour)

        rgb_out = tile_patch(
            colour, rule, width=13, height=11, bit_depth=8, color_mode="rgb"
        )
        grey_out = tile_patch(
            grey, rule, width=13, height=11, bit_depth=8, color_mode="gray"
        )

        # Geometry parity: the R channel must land exactly where the grey
        # image lands.  G and B were zero in the source, so they stay zero.
        assert np.array_equal(rgb_out[:, :, 0], grey_out)
        assert np.all(rgb_out[:, :, 1] == 0)
        assert np.all(rgb_out[:, :, 2] == 0)


class TestAC_P7_MirrorAndOffset:
    def test_mirror_x_row_matches_grey(self) -> None:
        colour = rgb_patch(
            2, 1,
            [[[0, 0, 0], [255, 0, 0]]],
        )
        grey = Patch(2, 1, np.array([[0, 255]], dtype=np.uint16))
        rule = TileRule(tile_mode="mirror_x")

        rgb_row = tile_patch(
            colour, rule, width=12, height=4, bit_depth=8, color_mode="rgb"
        )[0]
        grey_row = tile_patch(
            grey, rule, width=12, height=4, bit_depth=8, color_mode="gray"
        )[0]
        assert rgb_row[:, 0].tolist() == grey_row.tolist()

    def test_row_parity_rows_match_grey(self) -> None:
        colour = rgb_patch(
            4, 4,
            [[[v * 10, 0, 0] for v in range(4)] for _ in range(4)],
        )
        grey = Patch(4, 4, np.array(
            [[v * 10 for v in range(4)] for _ in range(4)], dtype=np.uint16
        ))
        rule = TileRule(offset_pattern="row_parity", offset_x=2)

        rgb_out = tile_patch(
            colour, rule, width=12, height=8, bit_depth=8, color_mode="rgb"
        )
        grey_out = tile_patch(
            grey, rule, width=12, height=8, bit_depth=8, color_mode="gray"
        )
        for row in (0, 1, 3, 7):
            assert rgb_out[row, :, 0].tolist() == grey_out[row].tolist()


# ------------------------------------------------------------------ AC-P8


class TestAC_P8_BitDepth:
    def test_10bit_channels_clamped(self, tmp_path) -> None:
        patch = rgb_patch(1, 1, [[[1000, 500, 2000]]])
        config = project_with_patch(patch, size=(4, 4))
        config.bit_depth = 10

        image = render_project(config).image
        assert image[0, 0].tolist() == [1000, 500, 1023]

        job = ExportJob(
            image=image, out_dir=tmp_path, base_name="p8",
            bit_depth=10, color_mode="rgb", formats=("png",),
        )
        export(job)
        assert (tmp_path / "p8.png").exists()

    def test_16bit_channels_survive(self) -> None:
        patch = rgb_patch(1, 1, [[[60000, 0, 65535]]])
        config = project_with_patch(patch, size=(4, 4))
        config.bit_depth = 16
        image = render_project(config).image
        assert image[0, 0].tolist() == [60000, 0, 65535]


# ------------------------------------------------------------------ AC-P9


class TestAC_P9_Monochrome:
    def test_mono_layout_uses_selected_channel(self) -> None:
        logical = np.zeros((2, 2, 3), dtype=np.uint16)
        logical[:, :] = [25, 127, 200]
        mono = get_preset("mono_square")

        red = render_arrangement(logical, mono, 1, mono_channel="r")
        green = render_arrangement(logical, mono, 1, mono_channel="g")
        blue = render_arrangement(logical, mono, 1, mono_channel="b")

        assert red[0, 0].tolist() == [25, 25, 25]
        assert green[0, 0].tolist() == [127, 127, 127]
        assert blue[0, 0].tolist() == [200, 200, 200]

    def test_mono_layout_never_outputs_black(self) -> None:
        logical = np.zeros((2, 2, 3), dtype=np.uint16)
        logical[:, :] = [10, 20, 30]
        image = render_arrangement(logical, get_preset("mono_square"), 1)
        assert int(image.max()) > 0

    def test_luma_option(self) -> None:
        logical = np.zeros((1, 1, 3), dtype=np.uint16)
        logical[0, 0] = [25, 127, 200]
        image = render_arrangement(
            logical, get_preset("mono_square"), 1, mono_channel="luma"
        )
        expected = (25 * 77 + 127 * 150 + 200 * 29) // 256
        assert int(image[0, 0, 0]) == expected

    def test_colour_layout_ignores_mono_channel(self) -> None:
        """A colour layout must keep its own channel mapping."""
        logical = np.zeros((1, 1, 3), dtype=np.uint16)
        logical[0, 0] = [255, 0, 0]
        image = render_arrangement(logical, get_preset("rgb_stripe"), 3)
        assert image[0, 0].tolist() == [255, 0, 0]
        assert image[0, 1].tolist() == [0, 0, 0]


# ------------------------------------------------------------------ AC-P10


class TestAC_P10_Persistence:
    def test_patch_array_survives_roundtrip(self, tmp_path) -> None:
        patch = rgb_patch(
            2, 2,
            [
                [[255, 0, 0], [0, 255, 0]],
                [[0, 0, 255], [25, 127, 200]],
            ],
        )
        config = project_with_patch(patch, size=(8, 8))

        first = export_bytes(config, tmp_path, "before")
        restored = ProjectConfig.from_dict(config.to_dict())
        second = export_bytes(restored, tmp_path, "after")

        payload = restored.layers[0].params["patch"]
        assert payload["encoding"] == "plain"
        assert payload["pixels"][1][1] == [25, 127, 200]
        assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()

    def test_small_patch_is_human_readable(self) -> None:
        patch = rgb_patch(1, 1, [[[25, 127, 200]]])
        payload = patch.to_dict()
        assert payload["encoding"] == "plain"
        assert payload["pixels"] == [[[25, 127, 200]]]

    def test_large_patch_is_compressed(self) -> None:
        side = 128
        assert side * side > PLAIN_ENCODING_LIMIT
        patch = Patch(side, side, np.zeros((side, side, 3), dtype=np.uint16))
        assert patch.to_dict()["encoding"] in ("zlib+base64", "base64")


# ------------------------------------------------------------------ AC-P11


class TestAC_P11_LegacyGrey:
    def test_legacy_grey_patch_still_renders_grey(self, tmp_path) -> None:
        """A v1.x grey patch must render exactly as before."""
        grey = Patch(4, 4, np.array(
            [[0, 64, 128, 255]] * 4, dtype=np.uint16
        ))
        payload = grey.to_dict()
        config = ProjectConfig(
            resolution=Resolution(width=16, height=16),
            color_mode="gray",
            layers=[
                LayerConfig(
                    id="r", type="rule_tile",
                    params={"patch": payload, "tile_mode": "repeat"},
                )
            ],
        )
        image = render_project(config).image
        assert image.ndim == 2
        assert image[0, 0] == 0
        assert image[0, 1] == 64
        assert image[0, 3] == 255

        data = export_bytes(config, tmp_path, "legacy", fmt="bmp")
        assert len(data) > 0

    def test_grey_patch_promotes_to_rgb_equivalently(self) -> None:
        grey = Patch(2, 2, np.array([[10, 20], [30, 40]], dtype=np.uint16))
        promoted = grey.promoted_to_rgb()
        assert promoted.channels == 3
        assert promoted.pixels[0, 0].tolist() == [10, 10, 10]
        # Promotion is idempotent.
        assert promoted.promoted_to_rgb() is promoted

    def test_all_equal_patch_is_not_treated_as_colour(self) -> None:
        patch = Patch(2, 2, np.full((2, 2, 3), 7, dtype=np.uint16))
        assert patch_is_colour(patch.pixels) is False

    def test_coloured_patch_is_detected(self) -> None:
        patch = rgb_patch(2, 2, [[[1, 2, 3], [1, 2, 3]], [[1, 2, 3], [1, 2, 3]]])
        assert patch_is_colour(patch.pixels) is True


# ------------------------------------------------------------------ AC-P12


class TestAC_P12_Determinism:
    def test_repeated_export_is_identical(self, tmp_path) -> None:
        patch = rgb_patch(1, 1, [[[25, 127, 200]]])
        config = project_with_patch(patch, size=(32, 32))
        first = export_bytes(config, tmp_path, "one")
        second = export_bytes(config, tmp_path, "two")
        assert first == second


# ------------------------------------------------------------------ editor


class TestPatchEditorRgb:
    """Headless checks of the editing primitives (AC-P3 … AC-P5)."""

    @staticmethod
    def canvas(width=16, height=16, colour=True):
        from app.ui.patch_editor import PatchCanvas

        patch = Patch(
            width, height,
            np.zeros((height, width, 3), dtype=np.uint16)
            if colour else np.zeros((height, width), dtype=np.uint16),
        )
        widget = PatchCanvas()
        widget.set_patch(patch, 8, "rgb" if colour else "gray")
        return widget

    def test_acp3_brush_writes_three_channels(self) -> None:
        widget = self.canvas()
        widget.set_rgb(25, 127, 200)
        widget._paint(5, 5)
        assert widget.pixels[5, 5].tolist() == [25, 127, 200]

    def test_acp4_picker_reads_all_channels(self) -> None:
        widget = self.canvas()
        widget.pixels[5, 5] = (25, 127, 200)
        widget._pick(5, 5)
        assert widget.rgb() == (25, 127, 200)

    def test_acp5_brush_size_4_covers_16_pixels(self) -> None:
        widget = self.canvas(width=24, height=24)
        widget.set_rgb(10, 20, 30)
        # A size-4 brush is applied by the dialog; emulate its cell list.
        coords = [
            (10 + dx, 10 + dy) for dx in range(4) for dy in range(4)
        ]
        for x, y in coords:
            widget._paint(x, y)
        painted = np.argwhere(np.any(widget.pixels != 0, axis=2))
        assert len(painted) == 16
        for y, x in painted:
            assert widget.pixels[y, x].tolist() == [10, 20, 30]

    def test_grey_mode_brush_unchanged(self) -> None:
        widget = self.canvas(colour=False)
        widget.set_value(123)
        widget._paint(2, 2)
        assert int(widget.pixels[2, 2]) == 123

    def test_flood_fill_matches_on_all_channels(self) -> None:
        widget = self.canvas(width=8, height=8)
        widget.pixels[:, :] = (5, 5, 5)
        widget.pixels[0:2, 0:2] = (9, 9, 9)
        widget.set_rgb(1, 2, 3)
        widget._flood_fill(0, 0)
        assert widget.pixels[0, 0].tolist() == [1, 2, 3]
        assert widget.pixels[1, 1].tolist() == [1, 2, 3]
        assert widget.pixels[4, 4].tolist() == [5, 5, 5]

    def test_line_writes_brush_colour(self) -> None:
        widget = self.canvas(width=12, height=12)
        widget.set_rgb(7, 8, 9)
        widget._draw_line((0, 0), (9, 9))
        for index in range(10):
            assert widget.pixels[index, index].tolist() == [7, 8, 9]


# ------------------------------------------------------------------ misc


class TestSchema:
    def test_schema_version(self) -> None:
        assert SCHEMA_VERSION >= 4

    def test_mono_channel_defaults(self) -> None:
        assert ArrangementConfig().mono_channel == "r"

    def test_mono_channel_invalid_rejected(self) -> None:
        config = ProjectConfig(
            arrangement=ArrangementConfig(mono_channel="magenta")
        )
        assert not config.validate().ok

    def test_mono_channel_serialised(self) -> None:
        config = ProjectConfig(
            arrangement=ArrangementConfig(mono_channel="luma")
        )
        restored = ProjectConfig.from_dict(config.to_dict())
        assert restored.arrangement.mono_channel == "luma"
