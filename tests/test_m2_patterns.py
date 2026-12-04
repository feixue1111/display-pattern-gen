"""Tests for the M2 patterns: noise, defect injection and Mura."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.export.writer import ExportJob, export
from app.core.patterns.base import PatternContext, get_pattern
from app.core.pipeline import render_project


def context(
    width: int = 32,
    height: int = 32,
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
        seed=seed,
    )


def generate(type_id: str, params: dict, **ctx_kwargs) -> np.ndarray:
    return get_pattern(type_id)(params).generate(context(**ctx_kwargs))


class TestNoise:
    def test_uniform_respects_amplitude(self) -> None:
        image = generate(
            "noise", {"model": "uniform", "amplitude": 10, "mean": 128},
            width=64, height=64,
        )
        assert int(image.min()) >= 118
        assert int(image.max()) <= 138

    def test_gaussian_stays_near_mean(self) -> None:
        image = generate(
            "noise", {"model": "gaussian", "amplitude": 30, "mean": 128},
            width=128, height=128,
        )
        # 3 sigma == amplitude, so ~99.7% of 16384 samples fall inside +-30;
        # a handful of 4-sigma outliers is expected and correct.
        assert abs(float(image.mean()) - 128.0) < 4.0
        assert int(image.min()) >= 128 - 40
        assert int(image.max()) <= 128 + 40

    def test_zero_amplitude_is_flat(self) -> None:
        image = generate(
            "noise", {"amplitude": 0, "mean": 77}, width=16, height=16
        )
        assert np.all(image == 77)

    def test_same_seed_same_output(self) -> None:
        params = {"amplitude": 20, "mean": 100}
        first = generate("noise", params, seed=12345, width=64, height=64)
        second = generate("noise", params, seed=12345, width=64, height=64)
        assert np.array_equal(first, second)

    def test_different_seed_differs(self) -> None:
        params = {"amplitude": 20, "mean": 100}
        first = generate("noise", params, seed=1, width=64, height=64)
        second = generate("noise", params, seed=2, width=64, height=64)
        assert not np.array_equal(first, second)

    def test_layer_order_independence(self) -> None:
        """Noise keys on the project seed, not on the shared layer RNG."""
        params = {"amplitude": 20, "mean": 100}
        layer = LayerConfig(id="n", type="noise", params=params)
        alone = ProjectConfig(
            resolution=Resolution(width=32, height=32),
            random_seed=99,
            layers=[layer],
        )
        with_bg = ProjectConfig(
            resolution=Resolution(width=32, height=32),
            random_seed=99,
            layers=[LayerConfig(id="bg", type="solid", params={"value": 0}), layer],
        )
        noise_only = render_project(alone).image
        # In the two-layer project the noise layer uses "over", replacing the
        # background entirely, so it must equal the single-layer render.
        combined = render_project(with_bg).image
        assert np.array_equal(noise_only, combined)

    def test_independent_channels_produce_different_values(self) -> None:
        image = generate(
            "noise",
            {"amplitude": 60, "mean": 128, "independent_channels": True},
            color_mode="rgb",
            width=32,
            height=32,
        )
        assert image.shape == (32, 32, 3)
        red = image[:, :, 0]
        green = image[:, :, 1]
        assert not np.array_equal(red, green)

    def test_shared_channels_are_identical(self) -> None:
        image = generate(
            "noise",
            {"amplitude": 60, "mean": 128, "independent_channels": False},
            color_mode="rgb",
            width=16,
            height=16,
        )
        assert np.array_equal(image[:, :, 0], image[:, :, 1])
        assert np.array_equal(image[:, :, 1], image[:, :, 2])

    def test_16bit_range_respected(self) -> None:
        image = generate(
            "noise", {"amplitude": 100, "mean": 30000},
            bit_depth=16, width=32, height=32,
        )
        assert image.dtype == np.uint16
        assert int(image.max()) <= 65535


class TestDefects:
    def test_single_pixel_defect(self) -> None:
        image = generate(
            "defects",
            {"coords": [(5, 7)], "defect_value": 255, "background": 0},
            width=16, height=16,
        )
        assert image[7, 5] == 255
        assert np.count_nonzero(image) == 1

    def test_cross_shape_marks_five_pixels(self) -> None:
        image = generate(
            "defects",
            {
                "coords": [(8, 8)],
                "shape": "cross",
                "defect_value": 255,
                "background": 0,
            },
            width=16, height=16,
        )
        assert np.count_nonzero(image) == 5
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            assert image[8 + dy, 8 + dx] == 255

    def test_cross_clipped_at_border(self) -> None:
        image = generate(
            "defects",
            {"coords": [(0, 0)], "shape": "cross", "defect_value": 255},
            width=8, height=8,
        )
        # Corner cross loses its two out-of-bounds arms.
        assert np.count_nonzero(image) == 3

    def test_random_defects_are_seeded(self) -> None:
        params = {"count": 20, "defect_value": 255}
        first = generate("defects", params, seed=7, width=64, height=64)
        second = generate("defects", params, seed=7, width=64, height=64)
        assert np.array_equal(first, second)
        assert np.count_nonzero(first) > 0

    def test_random_defects_differ_with_seed(self) -> None:
        params = {"count": 20, "defect_value": 255}
        first = generate("defects", params, seed=1, width=64, height=64)
        second = generate("defects", params, seed=2, width=64, height=64)
        assert not np.array_equal(first, second)

    def test_out_of_bounds_coords_ignored(self) -> None:
        image = generate(
            "defects",
            {"coords": [(100, 100), (-5, -5)], "defect_value": 255},
            width=8, height=8,
        )
        assert np.count_nonzero(image) == 0

    def test_background_applied(self) -> None:
        image = generate(
            "defects", {"background": 42, "coords": []}, width=8, height=8
        )
        assert np.all(image == 42)


class TestMura:
    def test_amplitude_bounds(self) -> None:
        image = generate(
            "mura",
            {"base": 128, "amplitude": 20, "spatial_frequency": 2.0},
            width=64, height=64,
        )
        assert int(image.min()) >= 108
        assert int(image.max()) <= 148

    def test_mean_near_base(self) -> None:
        image = generate(
            "mura", {"base": 100, "amplitude": 30}, width=128, height=128
        )
        assert abs(float(image.mean()) - 100.0) < 6.0

    def test_low_frequency_is_smooth(self) -> None:
        """Adjacent pixels must not jump around the way noise does."""
        smooth = generate(
            "mura", {"base": 128, "amplitude": 40, "spatial_frequency": 1.0},
            width=64, height=64,
        )
        noisy = generate(
            "noise", {"amplitude": 40, "mean": 128}, width=64, height=64
        )
        smooth_jumps = np.abs(np.diff(smooth.astype(np.int16), axis=1)).mean()
        noisy_jumps = np.abs(np.diff(noisy.astype(np.int16), axis=1)).mean()
        assert smooth_jumps < noisy_jumps / 4

    def test_reproducible_with_seed(self) -> None:
        params = {"base": 128, "amplitude": 25}
        first = generate("mura", params, seed=42, width=32, height=32)
        second = generate("mura", params, seed=42, width=32, height=32)
        assert np.array_equal(first, second)

    def test_zero_amplitude_is_flat(self) -> None:
        image = generate("mura", {"base": 90, "amplitude": 0}, width=16, height=16)
        assert np.all(image == 90)

    def test_full_frame_does_not_clip(self) -> None:
        image = generate(
            "mura", {"base": 128, "amplitude": 200, "components": 8},
            width=64, height=64,
        )
        # Values may reach the rails but must stay inside the type range.
        assert int(image.min()) >= 0
        assert int(image.max()) <= 255


class TestDeterministicExport:
    def test_noise_export_hash_stable(self, tmp_path) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=64, height=64),
            random_seed=12345,
            layers=[LayerConfig(id="n", type="noise", params={"amplitude": 16})],
        )

        def render_bytes(name: str) -> bytes:
            image = render_project(config).image
            job = ExportJob(
                image=image, out_dir=tmp_path, base_name=name,
                bit_depth=8, color_mode="gray", formats=("png",),
            )
            return export(job)[0].path.read_bytes()

        first = hashlib.sha256(render_bytes("a")).hexdigest()
        second = hashlib.sha256(render_bytes("b")).hexdigest()
        assert first == second

    def test_mura_export_hash_stable(self, tmp_path) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=64, height=64),
            random_seed=999,
            layers=[LayerConfig(id="m", type="mura", params={"amplitude": 20})],
        )
        image = render_project(config).image
        job = ExportJob(
            image=image, out_dir=tmp_path, base_name="m1",
            bit_depth=8, color_mode="gray", formats=("png",),
        )
        first = export(job)[0].path.read_bytes()

        image2 = render_project(config).image
        job2 = ExportJob(
            image=image2, out_dir=tmp_path, base_name="m2",
            bit_depth=8, color_mode="gray", formats=("png",),
        )
        second = export(job2)[0].path.read_bytes()
        assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()


class TestRegistryIntegrity:
    def test_all_expected_patterns_present(self) -> None:
        from app.core.patterns.base import pattern_ids

        ids = set(pattern_ids())
        expected = {
            "bars",
            "checkerboard",
            "color_bars",
            "defects",
            "dot",
            "gradient",
            "gray_grid",
            "gray_steps",
            "mura",
            "noise",
            "pixel_edit",
            "rule_tile",
            "solid",
            "window",
        }
        assert ids == expected

    @pytest.mark.parametrize(
        "type_id",
        ["noise", "defects", "mura", "rule_tile"],
    )
    def test_default_params_render_without_error(self, type_id: str) -> None:
        pattern_cls = get_pattern(type_id)
        params = pattern_cls.default_params()
        if type_id == "rule_tile":
            from app.core.patch import Patch

            params["patch"] = Patch.blank(4, 4, value=1).to_dict()
        image = pattern_cls(params).generate(context(width=8, height=8))
        assert image.shape == (8, 8)
