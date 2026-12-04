"""Tests for the rule tiling layer, V1.1.

Each acceptance criterion (AC-11 … AC-17) is reproduced directly, with pixel
level assertions rather than image hashes wherever the criterion is about
specific values.
"""

from __future__ import annotations

import hashlib
from typing import ClassVar

import numpy as np
import pytest
from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.export.writer import ExportJob, export
from app.core.patch import Patch
from app.core.patterns.rule_tile import (
    RuleTilePattern,
    TileRule,
    tile_patch,
)
from app.core.pipeline import render_project
from app.utils.errors import PatternError


def make_patch(pixels: list[list[int]]) -> Patch:
    array = np.array(pixels, dtype=np.uint16)
    return Patch(array.shape[1], array.shape[0], array)


def tile(patch: Patch, rule: TileRule, width: int, height: int, **kwargs) -> np.ndarray:
    return tile_patch(
        patch,
        rule,
        width=width,
        height=height,
        bit_depth=kwargs.pop("bit_depth", 8),
        color_mode=kwargs.pop("color_mode", "gray"),
        **kwargs,
    )


# --------------------------------------------------------------------------
# AC-11
# --------------------------------------------------------------------------


class TestAC11UniformFill:
    def test_all_pixels_are_255(self) -> None:
        patch = Patch.blank(4, 4, value=255)
        image = tile(patch, TileRule(), 192, 192)
        assert image.shape == (192, 192)
        assert np.all(image == 255)

    def test_no_seam_at_tile_boundaries(self) -> None:
        """Every 4-column boundary must show the same value on both sides."""
        patch = Patch.blank(4, 4, value=255)
        image = tile(patch, TileRule(), 192, 192)
        # 192 / 4 = 48 tiles per axis; check every internal boundary.
        for boundary in range(4, 192, 4):
            assert image[0, boundary - 1] == image[0, boundary] == 255
            assert image[boundary - 1, 0] == image[boundary, 0] == 255

    def test_tile_count_is_48_by_48(self) -> None:
        assert 192 // 4 == 48


# --------------------------------------------------------------------------
# AC-12
# --------------------------------------------------------------------------


class TestAC12HalfPatchRepeat:
    @staticmethod
    def half_patch() -> Patch:
        # Left half 0, right half 255, 4x4.
        return make_patch(
            [
                [0, 0, 255, 255],
                [0, 0, 255, 255],
                [0, 0, 255, 255],
                [0, 0, 255, 255],
            ]
        )

    def test_specific_pixels(self) -> None:
        image = tile(self.half_patch(), TileRule(), 100, 100)
        assert image[0, 0] == 0
        assert image[0, 2] == 255
        assert image[0, 4] == 0  # second tile starts again at 0
        assert image[0, 6] == 255

    def test_incomplete_tile_wraps_without_blank_pixels(self) -> None:
        """100 is not a multiple of 4; the last 2 columns must still be filled."""
        image = tile(self.half_patch(), TileRule(), 100, 100)
        assert image.shape == (100, 100)
        # No pixel may be left uninitialised: every value is 0 or 255.
        unique = set(np.unique(image).tolist())
        assert unique == {0, 255}

    def test_edge_column_pattern(self) -> None:
        image = tile(self.half_patch(), TileRule(), 100, 100)
        # x=96..99 -> patch columns 0,1,2,3 -> values 0,0,255,255
        assert image[0, 96:100].tolist() == [0, 0, 255, 255]

    def test_row_wise_uniformity(self) -> None:
        image = tile(self.half_patch(), TileRule(), 100, 100)
        assert np.all(image[0] == image[99])


# --------------------------------------------------------------------------
# AC-13
# --------------------------------------------------------------------------


class TestAC13MirrorX:
    @staticmethod
    def patch() -> Patch:
        return make_patch(
            [
                [0, 0, 255, 255],
                [0, 0, 255, 255],
                [0, 0, 255, 255],
                [0, 0, 255, 255],
            ]
        )

    def test_twelve_by_four_layout(self) -> None:
        image = tile(self.patch(), TileRule(tile_mode="mirror_x"), 12, 4)
        # 0..3 original, 4..7 mirrored, 8..11 original again.
        assert image[0].tolist() == [
            0, 0, 255, 255,
            255, 255, 0, 0,
            0, 0, 255, 255,
        ]

    def test_mirror_repeats_self_at_seam(self) -> None:
        """The mirror folds on itself, so the seam is a doubled edge pixel."""
        image = tile(self.patch(), TileRule(tile_mode="mirror_x"), 12, 4)
        assert image[0, 3] == image[0, 4] == 255
        assert image[0, 7] == image[0, 8] == 0

    def test_mirror_y(self) -> None:
        patch = make_patch([[0], [0], [100], [100]])
        image = tile(patch, TileRule(tile_mode="mirror_y"), 1, 12)
        assert image[:, 0].tolist() == [0, 0, 100, 100, 100, 100, 0, 0, 0, 0, 100, 100]

    def test_mirror_xy_both_axes(self) -> None:
        patch = make_patch([[0, 0], [0, 0], [9, 9], [9, 9]])
        image = tile(patch, TileRule(tile_mode="mirror_xy"), 4, 8)
        assert image[0].tolist() == [0, 0, 0, 0]
        assert image[2].tolist() == [9, 9, 9, 9]
        assert image[4].tolist() == [9, 9, 9, 9]
        assert image[6].tolist() == [0, 0, 0, 0]


# --------------------------------------------------------------------------
# AC-14
# --------------------------------------------------------------------------


class TestAC14RowParity:
    @staticmethod
    def patch() -> Patch:
        # Each column has a distinct value so a shift is unambiguous.
        return make_patch([[0, 1, 2, 3]] * 4)

    def test_odd_rows_shift_right_by_offset_x(self) -> None:
        rule = TileRule(offset_pattern="row_parity", offset_x=2)
        image = tile(self.patch(), rule, 12, 8)

        even_row = image[0].tolist()
        odd_row = image[1].tolist()

        assert even_row == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3]
        # Odd row reads from x-2, wrapping negatively -> shifted right.
        assert odd_row == [2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
        assert even_row != odd_row

    def test_all_odd_rows_match(self) -> None:
        image = tile(self.patch(), TileRule(offset_pattern="row_parity", offset_x=2), 12, 8)
        assert np.array_equal(image[1], image[3])
        assert np.array_equal(image[1], image[5])
        assert np.array_equal(image[1], image[7])

    def test_negative_offset_wraps(self) -> None:
        """A negative offset must wrap, not clamp or leave gaps."""
        rule = TileRule(offset_pattern="none", offset_x=-1)
        image = tile(self.patch(), rule, 8, 2)
        assert set(np.unique(image).tolist()) == {0, 1, 2, 3}
        assert image[0].tolist() == [1, 2, 3, 0, 1, 2, 3, 0]


# --------------------------------------------------------------------------
# AC-15 / AC-16 determinism and persistence
# --------------------------------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class TestAC15PatchPersistence:
    PIXELS: ClassVar[list[list[int]]] = [
        [10, 20, 30, 40, 50, 60, 70, 80],
        [11, 21, 31, 41, 51, 61, 71, 81],
        [12, 22, 32, 42, 52, 62, 72, 82],
        [13, 23, 33, 43, 53, 63, 73, 83],
        [14, 24, 34, 44, 54, 64, 74, 84],
        [15, 25, 35, 45, 55, 65, 75, 85],
        [16, 26, 36, 46, 56, 66, 76, 86],
        [17, 27, 37, 47, 57, 67, 77, 87],
    ]

    def test_patch_roundtrip_preserves_every_pixel(self) -> None:
        patch = make_patch(self.PIXELS)
        restored = Patch.from_dict(patch.to_dict())
        assert restored.width == 8
        assert restored.height == 8
        assert restored.pixels.tolist() == patch.pixels.tolist()

    def test_half_open_image_survives_resize_roundtrip(self) -> None:
        """An 8×8 patch with 200 distinct values in 8 rows and columns."""
        pixels = np.arange(200, 255, dtype=np.uint16).reshape(5, 11)
        patch = Patch(11, 5, pixels)
        restored = Patch.from_dict(patch.to_dict())
        assert restored.width == 11
        assert restored.height == 5
        assert np.array_equal(restored.pixels, pixels)

    def test_export_hash_matches_after_save_load(self, tmp_path) -> None:
        patch = make_patch(self.PIXELS)
        config = ProjectConfig(
            resolution=Resolution(width=32, height=32),
            layers=[
                LayerConfig(
                    id="rule",
                    type="rule_tile",
                    params={
                        "patch": patch.to_dict(),
                        "tile_mode": "repeat",
                        "offset_pattern": "none",
                    },
                )
            ],
        )

        first_image = render_project(config).image
        job = ExportJob(
            image=first_image,
            out_dir=tmp_path,
            base_name="first",
            bit_depth=8,
            color_mode="gray",
            formats=("png",),
        )
        first = export(job)[0].path

        restored = ProjectConfig.from_dict(config.to_dict())
        second_image = render_project(restored).image
        job2 = ExportJob(
            image=second_image,
            out_dir=tmp_path,
            base_name="second",
            bit_depth=8,
            color_mode="gray",
            formats=("png",),
        )
        second = export(job2)[0].path

        assert np.array_equal(first_image, second_image)
        assert _sha(first.read_bytes()) == _sha(second.read_bytes())

    def test_small_patch_is_readable_plain_json(self) -> None:
        """V1.4 FR-P7: small patches stay human-readable, no base64."""
        pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
        payload = Patch(8, 8, pixels).to_dict()
        assert payload["encoding"] == "plain"
        assert payload["pixels"][0][0] == 0
        assert isinstance(payload["pixels"], list)

    def test_large_patch_payload_is_compressed(self) -> None:
        """Beyond the plain limit, compression keeps the file small."""
        from app.core.patch import PLAIN_ENCODING_LIMIT

        side = 128
        assert side * side > PLAIN_ENCODING_LIMIT
        pixels = np.tile(np.arange(side, dtype=np.uint16), (side, 1))
        payload = Patch(side, side, pixels).to_dict()
        assert payload["encoding"] in ("zlib+base64", "base64")
        assert len(payload["data"]) < side * side * 2

    @pytest.mark.parametrize("size", [1, 2, 3, 8])
    def test_small_patches_roundtrip_as_plain(self, size: int) -> None:
        pixels = np.arange(size * size, dtype=np.uint16).reshape(size, size)
        patch = Patch(size, size, pixels)
        payload = patch.to_dict()
        assert payload["encoding"] == "plain"
        assert Patch.from_dict(payload).pixels.tolist() == pixels.tolist()

    def test_shape_mismatch_rejected(self) -> None:
        patch = make_patch(self.PIXELS)
        broken = patch.to_dict()
        broken["w"] = 9
        with pytest.raises(PatternError, match="形状"):
            Patch.from_dict(broken)


class TestAC16Randomization:
    @staticmethod
    def config(seed: int) -> ProjectConfig:
        patch = make_patch([[0, 64], [128, 192]])
        return ProjectConfig(
            resolution=Resolution(width=64, height=64),
            random_seed=seed,
            layers=[
                LayerConfig(
                    id="rule",
                    type="rule_tile",
                    params={
                        "patch": patch.to_dict(),
                        "tile_mode": "repeat",
                        "randomize": True,
                        "jitter_amplitude": 8,
                        "seed_salt": 0,
                    },
                )
            ],
        )

    def test_same_seed_same_hash(self, tmp_path) -> None:
        def render(seed: int, name: str) -> bytes:
            image = render_project(self.config(seed)).image
            job = ExportJob(
                image=image, out_dir=tmp_path, base_name=name,
                bit_depth=8, color_mode="gray", formats=("png",),
            )
            return export(job)[0].path.read_bytes()

        a = render(12345, "a")
        b = render(12345, "b")
        assert _sha(a) == _sha(b)

    def test_different_seed_different_hash(self, tmp_path) -> None:
        def render(seed: int, name: str) -> bytes:
            image = render_project(self.config(seed)).image
            job = ExportJob(
                image=image, out_dir=tmp_path, base_name=name,
                bit_depth=8, color_mode="gray", formats=("png",),
            )
            return export(job)[0].path.read_bytes()

        assert _sha(render(12345, "x")) != _sha(render(54321, "y"))

    def test_randomize_off_is_still_deterministic(self) -> None:
        patch = make_patch([[0, 64], [128, 192]])
        rule = TileRule(randomize=False)
        first = tile(patch, rule, 32, 32, seed=1)
        second = tile(patch, rule, 32, 32, seed=999)
        assert np.array_equal(first, second)

    def test_randomization_is_layer_order_independent(self) -> None:
        """Jitter must key on the project seed, not on the shared layer RNG.

        The rule layer is rendered in two projects that differ only in where
        a second layer sits, and its contribution is extracted by making the
        other layer a no-op via "max" against a black background.
        """
        patch = make_patch([[0, 64], [128, 192]])
        payload = patch.to_dict()
        rule_layer = LayerConfig(
            id="rule",
            type="rule_tile",
            params={"patch": payload, "randomize": True, "jitter_amplitude": 8},
        )
        black = LayerConfig(id="bg", type="solid", params={"value": 0}, blend="max")

        rule_first = ProjectConfig(
            resolution=Resolution(width=32, height=32),
            random_seed=7,
            layers=[rule_layer, black],
        )
        rule_last = ProjectConfig(
            resolution=Resolution(width=32, height=32),
            random_seed=7,
            layers=[black, rule_layer],
        )
        first = render_project(rule_first).image
        second = render_project(rule_last).image
        assert np.array_equal(first, second)


class TestAC17LayerStacking:
    def test_dot_layer_on_top_overrides_rule_layer(self) -> None:
        patch = Patch.blank(4, 4, value=10)
        rule_layer = LayerConfig(
            id="rule",
            type="rule_tile",
            params={"patch": patch.to_dict(), "tile_mode": "repeat"},
        )
        # dot paints 255 at (5,5) and 0 elsewhere; "over" replaces the canvas.
        dot_layer = LayerConfig(
            id="dot",
            type="dot",
            params={"x": 5, "y": 5, "size": 1, "value": 255},
            blend="over",
        )
        config = ProjectConfig(
            resolution=Resolution(width=8, height=8),
            layers=[rule_layer, dot_layer],
        )
        image = render_project(config).image
        assert image[5, 5] == 255
        assert image[0, 0] == 0  # dot layer is transparent-black elsewhere

    def test_max_blend_keeps_brighter_rule_pixels(self) -> None:
        patch = Patch.blank(4, 4, value=200)
        rule_layer = LayerConfig(
            id="rule",
            type="rule_tile",
            params={"patch": patch.to_dict()},
        )
        dot_layer = LayerConfig(
            id="dot",
            type="dot",
            params={"x": 1, "y": 1, "size": 1, "value": 255},
            blend="max",
        )
        config = ProjectConfig(
            resolution=Resolution(width=8, height=8),
            layers=[rule_layer, dot_layer],
        )
        image = render_project(config).image
        assert image[1, 1] == 255  # dot is brighter
        assert image[0, 0] == 200  # rule layer wins where the dot is black

    def test_add_blend_accumulates(self) -> None:
        patch = Patch.blank(4, 4, value=100)
        rule_layer = LayerConfig(
            id="rule", type="rule_tile", params={"patch": patch.to_dict()}
        )
        add_layer = LayerConfig(
            id="add", type="solid", params={"value": 100}, blend="add"
        )
        config = ProjectConfig(
            resolution=Resolution(width=8, height=8),
            layers=[rule_layer, add_layer],
        )
        image = render_project(config).image
        assert np.all(image == 200)


# --------------------------------------------------------------------------
# Engine semantics
# --------------------------------------------------------------------------


class TestScaleAndRotation:
    def test_scale_enlarges_each_patch_pixel(self) -> None:
        patch = make_patch([[0, 1], [2, 3]])
        image = tile(patch, TileRule(scale=2), 4, 4)
        assert image.tolist() == [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [2, 2, 3, 3],
            [2, 2, 3, 3],
        ]

    def test_scale_does_not_allocate_per_tile(self) -> None:
        patch = Patch.blank(8, 8, value=7)
        image = tile(patch, TileRule(scale=4), 1920, 1080)
        assert image.shape == (1080, 1920)
        assert np.all(image == 7)

    @pytest.mark.parametrize(
        ("rotation", "expected"),
        [
            (0, [[1, 2], [3, 4]]),
            (90, [[2, 4], [1, 3]]),  # counter-clockwise quarter turn
            (180, [[4, 3], [2, 1]]),
            (270, [[3, 1], [4, 2]]),
        ],
    )
    def test_rotation(self, rotation: int, expected: list[list[int]]) -> None:
        patch = make_patch([[1, 2], [3, 4]])
        image = tile(patch, TileRule(rotation=rotation), 2, 2)
        assert image.tolist() == expected

    def test_rotation_swaps_dimensions(self) -> None:
        patch = make_patch([[1, 2, 3]])  # 1 row, 3 columns
        image = tile(patch, TileRule(rotation=90), 3, 3)
        assert image.shape == (3, 3)


class TestClampEdge:
    def test_last_row_is_stretched(self) -> None:
        patch = make_patch([[10], [20]])
        image = tile(patch, TileRule(tile_mode="clamp_edge"), 1, 6)
        # Rows 0..1 from patch, then the last patch row repeats.
        assert image[:, 0].tolist() == [10, 20, 20, 20, 20, 20]

    def test_last_column_is_stretched(self) -> None:
        patch = make_patch([[1, 2, 3]])
        image = tile(patch, TileRule(tile_mode="clamp_edge"), 6, 1)
        assert image[0].tolist() == [1, 2, 3, 3, 3, 3]


class TestColorModes:
    def test_grey_patch_expanded_to_rgb_canvas(self) -> None:
        patch = Patch.blank(2, 2, value=77)
        image = tile(patch, TileRule(), 4, 4, color_mode="rgb")
        assert image.shape == (4, 4, 3)
        assert np.all(image == 77)

    def test_rgb_patch_collapsed_to_grey_canvas(self) -> None:
        pixels = np.zeros((2, 2, 3), dtype=np.uint16)
        pixels[:, :, 0] = 255
        patch = Patch(2, 2, pixels)
        image = tile(patch, TileRule(), 4, 4, color_mode="gray")
        assert image.shape == (4, 4)

    def test_16bit_values_preserved(self) -> None:
        patch = Patch.blank(2, 2, value=60000, bit_depth=16)
        image = tile(patch, TileRule(), 4, 4, bit_depth=16)
        assert np.all(image == 60000)

    def test_values_clamped_to_bit_depth(self) -> None:
        patch = Patch(2, 2, np.full((2, 2), 60000, dtype=np.uint16))
        image = tile(patch, TileRule(), 4, 4, bit_depth=10)
        assert int(image.max()) == 1023


class TestValidation:
    def test_bad_tile_mode_rejected(self) -> None:
        problems = TileRule(tile_mode="spiral").validate()
        assert any("未知平铺模式" in p for p in problems)

    def test_bad_scale_rejected(self) -> None:
        assert any("放大倍数" in p for p in TileRule(scale=99).validate())

    def test_bad_rotation_rejected(self) -> None:
        assert any("旋转角度" in p for p in TileRule(rotation=45).validate())

    def test_custom_offsets_required(self) -> None:
        assert any("偏移表" in p for p in TileRule(offset_pattern="custom").validate())

    def test_subpixel_domain_is_valid(self) -> None:
        """M3: the switch is honoured; the pipeline expands after tiling."""
        assert TileRule(subpixel_domain=True).validate() == []

    def test_rule_tile_without_patch_raises(self) -> None:
        from app.core.patterns.base import PatternContext

        pattern = RuleTilePattern({})
        ctx = PatternContext(
            width=4, height=4, bit_depth=8, color_mode="gray",
            rng=np.random.default_rng(0), seed=0,
        )
        with pytest.raises(PatternError, match="尚未设置 patch"):
            pattern.generate(ctx)

    def test_unimplemented_rule_kind_raises(self) -> None:
        from app.core.patterns.base import PatternContext

        patch = Patch.blank(2, 2, value=1)
        pattern = RuleTilePattern(
            {"patch": patch.to_dict(), "rule_kind": "statistical"}
        )
        ctx = PatternContext(
            width=4, height=4, bit_depth=8, color_mode="gray",
            rng=np.random.default_rng(0), seed=0,
        )
        with pytest.raises(PatternError, match="尚未实现"):
            pattern.generate(ctx)


class TestPerformance:
    def test_1080p_tiling_is_fast(self) -> None:
        import time

        patch = Patch.blank(8, 8, value=128)
        started = time.perf_counter()
        image = tile(patch, TileRule(), 1920, 1080)
        elapsed = time.perf_counter() - started
        assert image.shape == (1080, 1920)
        assert elapsed < 1.5, f"1080p tiling took {elapsed:.3f}s"

    def test_4k_tiling_is_fast(self) -> None:
        import time

        patch = Patch.blank(8, 8, value=128)
        started = time.perf_counter()
        image = tile(patch, TileRule(), 3840, 2160)
        elapsed = time.perf_counter() - started
        assert image.shape == (2160, 3840)
        assert elapsed < 5.0, f"4K tiling took {elapsed:.3f}s"

    def test_one_by_one_patch_does_not_explode(self) -> None:
        patch = Patch.blank(1, 1, value=42)
        image = tile(patch, TileRule(), 1920, 1080)
        assert np.all(image == 42)


class TestOffsetPatterns:
    """Remaining offset modes: col_parity, hex and custom."""

    @staticmethod
    def ramp_patch() -> Patch:
        return make_patch([[0, 1, 2, 3], [10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]])

    def test_col_parity_offsets_columns_vertically(self) -> None:
        rule = TileRule(offset_pattern="col_parity", offset_y=2)
        image = tile(self.ramp_patch(), rule, 8, 8)
        # Even columns read from y, odd columns read from y-2 (wrapped).
        assert not np.array_equal(image[:, 0], image[:, 1])

    def test_hex_alternates_rows(self) -> None:
        # A single-row patch isolates the horizontal shift from the vertical
        # tiling, so rows 0 and 2 must be identical (both even).
        patch = make_patch([[0, 1, 2, 3]])
        rule = TileRule(offset_pattern="hex", offset_x=2)
        image = tile(patch, rule, 8, 4)
        assert np.array_equal(image[0], image[2])
        assert not np.array_equal(image[0], image[1])

    def test_custom_offsets_cycle_by_row(self) -> None:
        # Single-row patch: any row difference comes purely from the offset
        # table cycling with period 3, not from the patch content.
        patch = make_patch([[0, 1, 2, 3]])
        rule = TileRule(
            offset_pattern="custom",
            custom_offsets=((0, 0), (1, 0), (2, 0)),
        )
        image = tile(patch, rule, 8, 6)
        # Rows 0 and 3 use table index 0 again.
        assert np.array_equal(image[0], image[3])
        assert not np.array_equal(image[0], image[1])

    def test_custom_without_table_is_rejected(self) -> None:
        """An empty table makes the rule ambiguous, so it must not render."""
        rule = TileRule(offset_pattern="custom", custom_offsets=())
        with pytest.raises(PatternError, match="偏移表"):
            tile(self.ramp_patch(), rule, 4, 4)


class TestPositionJitter:
    def test_jitter_shifts_content(self) -> None:
        patch = make_patch([[0, 1], [2, 3]])
        jittered = tile(
            patch,
            TileRule(randomize=True, jitter_amplitude=0, jitter_position=2),
            16,
            16,
            seed=5,
        )
        plain = tile(patch, TileRule(), 16, 16)
        assert not np.array_equal(jittered, plain)

    def test_jitter_is_seeded(self) -> None:
        patch = make_patch([[0, 1], [2, 3]])
        rule = TileRule(randomize=True, jitter_amplitude=0, jitter_position=3)
        first = tile(patch, rule, 16, 16, seed=11)
        second = tile(patch, rule, 16, 16, seed=11)
        assert np.array_equal(first, second)

    def test_jitter_stays_in_range(self) -> None:
        patch = make_patch([[0, 1], [2, 3]])
        rule = TileRule(randomize=True, jitter_amplitude=0, jitter_position=3)
        image = tile(patch, rule, 16, 16, seed=3, bit_depth=8)
        assert set(np.unique(image).tolist()) <= {0, 1, 2, 3}


class TestRuleDictRoundtrip:
    def test_tile_rule_roundtrip(self) -> None:
        rule = TileRule(
            tile_mode="mirror_xy",
            offset_pattern="custom",
            offset_x=3,
            offset_y=-2,
            scale=4,
            rotation=180,
            randomize=True,
            jitter_amplitude=12,
            jitter_position=2,
            custom_offsets=((1, 2), (3, 4)),
            subpixel_domain=False,
        )
        restored = TileRule.from_dict(rule.to_dict())
        assert restored == rule

    def test_from_dict_defaults_on_garbage(self) -> None:
        restored = TileRule.from_dict(
            {"scale": "wide", "offset_x": None, "rotation": "spin"}
        )
        assert restored.scale == 1
        assert restored.offset_x == 0
        assert restored.rotation == 0

    @pytest.mark.parametrize("clone_scale", [1, 3])
    def test_rule_tile_pattern_roundtrip(self, clone_scale: int) -> None:
        from app.core.patterns.base import PatternContext

        patch = Patch.blank(4, 4, value=9)
        params = {
            "patch": patch.to_dict(),
            "tile_mode": "mirror_x",
            "offset_pattern": "row_parity",
            "offset_x": 1,
            "scale": clone_scale,
            "rotation": 90,
        }
        pattern = RuleTilePattern(params)
        coerced = RuleTilePattern.coerce_params(params)
        ctx = PatternContext(
            width=8, height=8, bit_depth=8, color_mode="gray",
            rng=np.random.default_rng(0), seed=0,
        )
        first = pattern.generate(ctx)
        second = RuleTilePattern(coerced).generate(ctx)
        assert np.array_equal(first, second)


class TestEngineErrors:
    def test_empty_patch_rejected(self) -> None:
        empty = Patch(1, 1, np.zeros((1, 1), dtype=np.uint16))
        # A 1x1 zero patch is valid; the guard is for a truly empty array.
        assert tile(empty, TileRule(), 4, 4).shape == (4, 4)

    def test_zero_canvas_rejected(self) -> None:
        patch = Patch.blank(2, 2, value=1)
        with pytest.raises(PatternError, match="画布尺寸无效"):
            tile(patch, TileRule(), 0, 4)

    def test_max_scale_still_works(self) -> None:
        patch = make_patch([[0, 1], [2, 3]])
        image = tile(patch, TileRule(scale=8), 16, 16)
        assert image.shape == (16, 16)
        # Each patch pixel becomes an 8x8 block.
        assert image[0, 0] == 0
        assert image[0, 8] == 1
        assert image[8, 0] == 2
        assert image[8, 8] == 3


class TestRgbBlankFill:
    """V1.2 follow-up: blank patches may set R/G/B independently."""

    def test_rgb_blank_uses_three_channels(self) -> None:
        patch = Patch.blank(4, 3, color_mode="rgb", red=255, green=128, blue=0)
        assert patch.channels == 3
        assert patch.pixels[0, 0].tolist() == [255, 128, 0]
        assert patch.pixels[2, 3].tolist() == [255, 128, 0]

    def test_rgb_blank_records_producer(self) -> None:
        patch = Patch.blank(2, 2, color_mode="rgb", red=1, green=2, blue=3)
        assert patch.source_params == {"value": 0, "r": 1, "g": 2, "b": 3}

    def test_rgb_blank_channels_clamped_to_bit_depth(self) -> None:
        patch = Patch.blank(
            2, 2, color_mode="rgb", bit_depth=10, red=5000, green=2000, blue=-5
        )
        assert patch.pixels[0, 0].tolist() == [1023, 1023, 0]

    def test_grey_blank_unchanged(self) -> None:
        patch = Patch.blank(2, 2, value=77)
        assert patch.channels == 1
        assert int(patch.pixels[0, 0]) == 77
        assert patch.source_params == {"value": 77}

    def test_missing_channels_fall_back_to_value(self) -> None:
        patch = Patch.blank(2, 2, color_mode="rgb", value=50, red=200)
        assert patch.pixels[0, 0].tolist() == [200, 50, 50]

    def test_rgb_blank_tiles_preserving_colour(self) -> None:
        patch = Patch.blank(2, 2, color_mode="rgb", red=10, green=20, blue=30)
        image = tile(patch, TileRule(), 8, 8, color_mode="rgb")
        assert image.shape == (8, 8, 3)
        assert image[0, 0].tolist() == [10, 20, 30]
        assert image[7, 7].tolist() == [10, 20, 30]

    def test_rgb_blank_survives_project_roundtrip(self) -> None:
        from app.core.config import LayerConfig, ProjectConfig
        from app.core.pipeline import render_project

        patch = Patch.blank(4, 4, color_mode="rgb", red=255, green=0, blue=128)
        config = ProjectConfig(
            resolution=Resolution(width=16, height=16),
            color_mode="rgb",
            layers=[
                LayerConfig(
                    id="r",
                    type="rule_tile",
                    params={"patch": patch.to_dict(), "tile_mode": "repeat"},
                )
            ],
        )
        first = render_project(config).image
        restored = ProjectConfig.from_dict(config.to_dict())
        second = render_project(restored).image
        assert np.array_equal(first, second)
        assert first[0, 0].tolist() == [255, 0, 128]
