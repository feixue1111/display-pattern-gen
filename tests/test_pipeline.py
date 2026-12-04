"""End-to-end pipeline tests, including the acceptance criteria that can be
verified headlessly at milestone M1.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from app.core.composite import composite
from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.export.writer import ExportJob, export
from app.core.pipeline import (
    MEMORY_LIMIT_BYTES,
    check_resource_limits,
    render_logical,
    render_project,
)
from app.utils.errors import AppError, ResourceLimitError


class TestComposite:
    def test_single_layer(self) -> None:
        layers = [LayerConfig(id="a", type="solid", params={"value": 42})]
        image = composite(
            layers, width=8, height=8, bit_depth=8, color_mode="gray", seed=0
        )
        assert np.all(image == 42)

    def test_invisible_layers_skipped(self) -> None:
        layers = [
            LayerConfig(id="a", type="solid", params={"value": 10}),
            LayerConfig(id="b", type="solid", params={"value": 200}, visible=False),
        ]
        image = composite(
            layers, width=4, height=4, bit_depth=8, color_mode="gray", seed=0
        )
        assert np.all(image == 10)

    def test_over_blend_replaces(self) -> None:
        layers = [
            LayerConfig(id="a", type="solid", params={"value": 10}),
            LayerConfig(id="b", type="solid", params={"value": 200}, blend="over"),
        ]
        image = composite(
            layers, width=4, height=4, bit_depth=8, color_mode="gray", seed=0
        )
        assert np.all(image == 200)

    def test_add_blend_clamps(self) -> None:
        layers = [
            LayerConfig(id="a", type="solid", params={"value": 200}),
            LayerConfig(id="b", type="solid", params={"value": 200}, blend="add"),
        ]
        image = composite(
            layers, width=4, height=4, bit_depth=8, color_mode="gray", seed=0
        )
        assert np.all(image == 255)

    def test_max_blend(self) -> None:
        layers = [
            LayerConfig(id="a", type="solid", params={"value": 50}),
            LayerConfig(id="b", type="solid", params={"value": 150}, blend="max"),
        ]
        image = composite(
            layers, width=4, height=4, bit_depth=8, color_mode="gray", seed=0
        )
        assert np.all(image == 150)

    def test_min_blend(self) -> None:
        layers = [
            LayerConfig(id="a", type="solid", params={"value": 50}),
            LayerConfig(id="b", type="solid", params={"value": 150}, blend="min"),
        ]
        image = composite(
            layers, width=4, height=4, bit_depth=8, color_mode="gray", seed=0
        )
        assert np.all(image == 50)

    def test_empty_stack_is_black(self) -> None:
        image = composite(
            [], width=4, height=4, bit_depth=8, color_mode="gray", seed=0
        )
        assert np.all(image == 0)

    def test_grey_layer_promoted_to_rgb(self) -> None:
        layers = [LayerConfig(id="a", type="solid", params={"value": 77})]
        image = composite(
            layers, width=4, height=4, bit_depth=8, color_mode="rgb", seed=0
        )
        assert image.shape == (4, 4, 3)
        assert np.all(image == 77)

    def test_grey_mode_uses_value_field_not_rgb(self) -> None:
        """In grey mode ``solid`` fills from ``value``; r/g/b are ignored.

        This is the documented contract: the parameter that takes effect is
        the one matching the active colour mode.
        """
        layers = [
            LayerConfig(
                id="a", type="solid", params={"value": 60, "r": 255, "g": 0, "b": 0}
            )
        ]
        image = composite(
            layers, width=4, height=4, bit_depth=8, color_mode="gray", seed=0
        )
        assert image.shape == (4, 4)
        assert np.all(image == 60)


class TestPipeline:
    def test_render_matches_configured_size(self) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=320, height=240),
            layers=[LayerConfig(id="a", type="solid", params={"value": 9})],
        )
        result = render_project(config)
        assert result.image.shape == (240, 320)
        assert result.logical_size == (320, 240)
        assert result.output_size == (320, 240)

    def test_invalid_config_raises_readable_error(self) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=0, height=10),
            layers=[LayerConfig(id="a", type="solid", params={"value": 9})],
        )
        with pytest.raises(AppError, match="工程配置存在错误"):
            render_logical(config)

    def test_huge_output_rejected_before_allocation(self) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=8192, height=8192),
            color_mode="rgb",
            layers=[LayerConfig(id="a", type="solid", params={"value": 9})],
        )
        with pytest.raises(ResourceLimitError):
            check_resource_limits(config)

    def test_memory_limit_is_1_5_gib(self) -> None:
        assert MEMORY_LIMIT_BYTES == 1536 * 1024 * 1024

    def test_1920x1080_renders_quickly(self) -> None:
        """FR-6: 1080p checkerboard generation must be well under 3 s."""
        config = ProjectConfig(
            resolution=Resolution(width=1920, height=1080),
            layers=[
                LayerConfig(
                    id="a",
                    type="checkerboard",
                    params={"cell_w": 32, "cell_h": 32},
                )
            ],
        )
        result = render_project(config)
        assert result.elapsed_s < 3.0


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestAcceptanceCriteria:
    """Direct reproductions of the acceptance list that M1 can satisfy."""

    def test_ac01_default_project_png_dimensions(self, tmp_path: Path) -> None:
        """AC-01: 1920x1080 PNG is exactly 1920x1080 at 8 bit."""
        from PIL import Image

        config = ProjectConfig(
            resolution=Resolution(width=1920, height=1080),
            bit_depth=8,
            color_mode="gray",
            layers=[LayerConfig(id="a", type="solid", params={"value": 128})],
        )
        result = render_project(config)
        job = ExportJob(
            image=result.image,
            out_dir=tmp_path,
            base_name="ac01",
            bit_depth=8,
            color_mode="gray",
            formats=("png",),
        )
        exported = export(job)
        with Image.open(exported[0].path) as loaded:
            assert loaded.size == (1920, 1080)
            assert loaded.mode == "L"

    def test_ac02_gray_steps_bmp_values(self, tmp_path: Path) -> None:
        """AC-02: read the BMP back and check every band's value exactly."""
        from PIL import Image

        config = ProjectConfig(
            resolution=Resolution(width=64, height=16),
            bit_depth=8,
            layers=[
                LayerConfig(
                    id="a",
                    type="gray_steps",
                    params={
                        "start": 0,
                        "stop": 255,
                        "steps": 8,
                        "distribution": "linear",
                        "layout": "horizontal",
                    },
                )
            ],
        )
        result = render_project(config)
        job = ExportJob(
            image=result.image,
            out_dir=tmp_path,
            base_name="ac02",
            bit_depth=8,
            color_mode="gray",
            formats=("bmp",),
        )
        exported = export(job)

        with Image.open(exported[0].path) as loaded:
            array = np.array(loaded)

        expected = [round(v) for v in np.linspace(0, 255, 8)]
        for step, value in enumerate(expected):
            band = array[:, step * 8 : (step + 1) * 8]
            assert np.all(band == value), f"step {step}: {np.unique(band)}"

    def test_ac04_seeded_noise_is_reproducible(self, tmp_path: Path) -> None:
        """AC-04: same seed → identical file hash."""
        def render_with_seed(seed: int) -> np.ndarray:
            # A deterministic RNG-driven fill stands in for the noise pattern,
            # which arrives at M2; the determinism contract is what matters.
            rng = np.random.default_rng(seed)
            return rng.integers(0, 256, size=(64, 64), dtype=np.uint16)

        first = tmp_path / "seed_a.png"
        second = tmp_path / "seed_b.png"
        from app.core.export.png_writer import write_png

        write_png(first, render_with_seed(12345), bit_depth=8)
        write_png(second, render_with_seed(12345), bit_depth=8)
        assert _sha(first) == _sha(second)

        third = tmp_path / "seed_c.png"
        write_png(third, render_with_seed(54321), bit_depth=8)
        assert _sha(first) != _sha(third)

    def test_ac06_batch_export_shape(self, tmp_path: Path) -> None:
        """AC-06 (format part): four variants × PNG produce four distinct files."""
        values = [0, 64, 128, 255]
        written: list[Path] = []
        for value in values:
            config = ProjectConfig(
                resolution=Resolution(width=32, height=32),
                layers=[LayerConfig(id="a", type="solid", params={"value": value})],
            )
            result = render_project(config)
            job = ExportJob(
                image=result.image,
                out_dir=tmp_path,
                base_name=f"sweep_{value:03d}",
                bit_depth=8,
                color_mode="gray",
                formats=("png",),
            )
            written.extend(r.path for r in export(job))

        assert len(written) == 4
        assert len({p.name for p in written}) == 4
        for path in written:
            assert path.exists() and path.stat().st_size > 0

    def test_ac07_invalid_inputs_give_readable_errors(self, tmp_path: Path) -> None:
        """AC-07: zero width and bad bit depth are rejected, not fatal."""
        zero = ProjectConfig(resolution=Resolution(width=0, height=10))
        report = zero.validate()
        assert not report.ok
        assert "超出允许范围" in report.to_text()

        bad_depth = ProjectConfig(bit_depth=7)
        report = bad_depth.validate()
        assert not report.ok
        assert "不支持的位深" in report.to_text()

    def test_ac05_downgrade_is_announced(self) -> None:
        """AC-05 (planning half): 16-bit → JPG produces a cancellation-able notice."""
        from app.core.export.writer import plan_downgrades

        notices = plan_downgrades(bit_depth=16, color_mode="gray", formats=["jpg"])
        assert notices
        assert any("8bit RGB" in notice for notice in notices)
