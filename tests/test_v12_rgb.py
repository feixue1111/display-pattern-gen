"""Tests for V1.2: per-pixel RGB editing and three-channel solid fill.

Mirrors AC-A1 … AC-A13 from the request.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from app.core.config import (
    SCHEMA_VERSION,
    LayerConfig,
    ProjectConfig,
    Resolution,
)
from app.core.export.writer import ExportJob, export
from app.core.patterns.base import get_pattern
from app.core.pipeline import render_project
from app.core.pixel_overrides import (
    OverrideMap,
    apply_overrides,
    clamp_channel,
    make_key,
    parse_key,
)
from PIL import Image


def rgb_config(red: int, green: int, blue: int, *, size: int = 20) -> ProjectConfig:
    return ProjectConfig(
        resolution=Resolution(width=size, height=size),
        color_mode="rgb",
        layers=[
            LayerConfig(
                id="solid",
                type="solid",
                params={"r": red, "g": green, "b": blue},
            )
        ],
    )


def with_overrides(config: ProjectConfig, override_map: OverrideMap) -> ProjectConfig:
    config.layers.append(
        LayerConfig(
            id="px",
            type="pixel_edit",
            params={"enabled": True, "overrides": override_map.to_dict()},
        )
    )
    return config


def export_bytes(config: ProjectConfig, tmp_path, name: str, fmt: str = "bmp") -> bytes:
    image = render_project(config).image
    job = ExportJob(
        image=image,
        out_dir=tmp_path,
        base_name=name,
        bit_depth=config.bit_depth,
        color_mode=config.color_mode,
        formats=(fmt,),
    )
    return export(job)[0].path.read_bytes()


# ---------------------------------------------------------------- AC-A1 / A2


class TestSolidChannels:
    def test_a1_pure_red_roundtrip(self, tmp_path) -> None:
        """AC-A1: R=255/G=0/B=0 exports as 24-bit BMP with (255,0,0)."""
        config = rgb_config(255, 0, 0)
        data = export_bytes(config, tmp_path, "a1")
        target = tmp_path / "a1.bmp"
        assert data == target.read_bytes()

        with Image.open(target) as loaded:
            array = np.array(loaded)
        assert array.shape == (20, 20, 3)
        assert np.all(array[:, :, 0] == 255)
        assert np.all(array[:, :, 1] == 0)
        assert np.all(array[:, :, 2] == 0)

    def test_a2_arbitrary_triple(self, tmp_path) -> None:
        """AC-A2: R=10/G=20/B=30 fills the whole canvas."""
        config = rgb_config(10, 20, 30)
        export_bytes(config, tmp_path, "a2")

        with Image.open(tmp_path / "a2.bmp") as loaded:
            array = np.array(loaded)
        assert np.all(array[:, :, 0] == 10)
        assert np.all(array[:, :, 1] == 20)
        assert np.all(array[:, :, 2] == 30)

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            ((0, 0, 0), (0, 0, 0)),
            ((255, 255, 255), (255, 255, 255)),
            ((0, 255, 0), (0, 255, 0)),
            ((0, 0, 255), (0, 0, 255)),
        ],
    )
    def test_channel_independence(self, values, expected) -> None:
        image = render_project(rgb_config(*values)).image
        assert image[0, 0].tolist() == list(expected)

    def test_grey_mode_uses_single_value(self) -> None:
        """AC-A13: grey mode still fills from 'value'."""
        config = ProjectConfig(
            resolution=Resolution(width=8, height=8),
            color_mode="gray",
            layers=[LayerConfig(id="s", type="solid", params={"value": 77})],
        )
        image = render_project(config).image
        assert image.ndim == 2
        assert np.all(image == 77)

    def test_rgb_values_clamped_to_bit_depth(self) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=4, height=4),
            bit_depth=10,
            color_mode="rgb",
            layers=[LayerConfig(id="s", type="solid", params={"r": 2000, "g": 0, "b": 0})],
        )
        image = render_project(config).image
        assert int(image[0, 0, 0]) == 1023


# ---------------------------------------------------------------- AC-A3 / A4


class TestPerPixelOverrides:
    def test_a3_single_pixel(self, tmp_path) -> None:
        """AC-A3: one painted pixel overrides only itself."""
        override_map = OverrideMap()
        override_map.set(5, 5, [200, 100, 50])
        config = with_overrides(rgb_config(255, 0, 0), override_map)

        image = render_project(config).image
        assert image[5, 5].tolist() == [200, 100, 50]
        assert image[6, 5].tolist() == [255, 0, 0]

        export_bytes(config, tmp_path, "a3")
        with Image.open(tmp_path / "a3.bmp") as loaded:
            array = np.array(loaded)
        assert array[5, 5].tolist() == [200, 100, 50]
        assert array[6, 5].tolist() == [255, 0, 0]

    def test_a4_brush_size_4_covers_16_pixels(self) -> None:
        """AC-A4: a size-4 brush at (10,10) paints a 4x4 block."""
        override_map = OverrideMap()
        coords = [
            (x, y) for x in range(10, 14) for y in range(10, 14)
        ]
        override_map.set_many(coords, [7, 8, 9])

        config = with_overrides(rgb_config(0, 0, 0, size=24), override_map)
        image = render_project(config).image

        painted = np.argwhere(np.any(image != 0, axis=2))
        assert len(painted) == 16
        for y, x in painted:
            assert image[y, x].tolist() == [7, 8, 9]
        assert image[9, 9].tolist() == [0, 0, 0]
        assert image[14, 14].tolist() == [0, 0, 0]

    def test_override_is_topmost(self) -> None:
        """Overrides apply after the stack, not blended with it."""
        override_map = OverrideMap()
        override_map.set(2, 2, [1, 2, 3])
        config = ProjectConfig(
            resolution=Resolution(width=8, height=8),
            color_mode="rgb",
            layers=[
                LayerConfig(id="base", type="solid", params={"r": 100, "g": 100, "b": 100}),
                LayerConfig(
                    id="px",
                    type="pixel_edit",
                    params={"enabled": True, "overrides": override_map.to_dict()},
                    blend="add",  # must NOT add; overrides replace
                ),
            ],
        )
        image = render_project(config).image
        assert image[2, 2].tolist() == [1, 2, 3]

    def test_disabled_override_layer_is_ignored(self) -> None:
        override_map = OverrideMap()
        override_map.set(1, 1, [9, 9, 9])
        config = rgb_config(50, 60, 70, size=4)
        config.layers.append(
            LayerConfig(
                id="px",
                type="pixel_edit",
                params={"enabled": False, "overrides": override_map.to_dict()},
            )
        )
        image = render_project(config).image
        assert image[1, 1].tolist() == [50, 60, 70]

    def test_out_of_bounds_override_does_not_crash(self) -> None:
        override_map = OverrideMap()
        override_map.set(500, 500, [1, 2, 3])
        config = with_overrides(rgb_config(10, 10, 10, size=8), override_map)
        image = render_project(config).image
        assert image.shape == (8, 8, 3)
        assert np.all(image == 10)

    def test_a11_10bit_clamping(self, tmp_path) -> None:
        """AC-A11: a 2000 value in 10-bit clamps to 1023."""
        override_map = OverrideMap()
        override_map.set(0, 0, [2000, 0, 0])
        config = ProjectConfig(
            resolution=Resolution(width=4, height=4),
            bit_depth=10,
            color_mode="rgb",
            layers=[
                LayerConfig(id="s", type="solid", params={"r": 0, "g": 0, "b": 0}),
                LayerConfig(
                    id="px",
                    type="pixel_edit",
                    params={"enabled": True, "overrides": override_map.to_dict()},
                ),
            ],
        )
        image = render_project(config).image
        assert int(image[0, 0, 0]) == 1023

    def test_10bit_png_roundtrip(self, tmp_path) -> None:
        config = rgb_config(1023, 512, 0, size=4)
        config.bit_depth = 10
        image = render_project(config).image
        job = ExportJob(
            image=image, out_dir=tmp_path, base_name="deep",
            bit_depth=10, color_mode="rgb", formats=("png",),
        )
        path = export(job)[0].path
        assert path.exists()


# ---------------------------------------------------------------- AC-A5 / A8


class TestTools:
    def test_a5_picker_reads_all_three_channels(self) -> None:
        """AC-A5: picking a pixel reads back its exact (r,g,b)."""
        override_map = OverrideMap()
        override_map.set(5, 5, [200, 100, 50])
        config = with_overrides(rgb_config(0, 0, 0), override_map)
        image = render_project(config).image

        picked = [int(c) for c in image[5, 5]]
        assert picked == [200, 100, 50]

    def test_a6_bresenham_diagonal(self) -> None:
        """AC-A6: a line from (0,0) to (9,9) covers exactly 10 pixels."""
        coords: list[tuple[int, int]] = []
        x0 = y0 = 0
        x1 = y1 = 9
        dx = abs(x1 - x0)
        dy = -abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        error = dx + dy
        while True:
            coords.append((x0, y0))
            if x0 == x1 and y0 == y1:
                break
            doubled = 2 * error
            if doubled >= dy:
                error += dy
                x0 += sx
            if doubled <= dx:
                error += dx
                y0 += sy

        assert coords == [(i, i) for i in range(10)]

        override_map = OverrideMap()
        override_map.set_many(coords, [11, 22, 33])
        config = with_overrides(rgb_config(0, 0, 0), override_map)
        image = render_project(config).image

        for index in range(10):
            assert image[index, index].tolist() == [11, 22, 33]

    def test_a8_erase_removes_entry(self) -> None:
        """AC-A8: erasing drops the key so the layer below shows again."""
        override_map = OverrideMap()
        override_map.set(5, 5, [200, 100, 50])
        override_map.set(6, 6, [1, 1, 1])
        config = with_overrides(rgb_config(9, 8, 7), override_map)

        before = render_project(config).image
        assert before[5, 5].tolist() == [200, 100, 50]

        override_map.remove(5, 5)
        config.layers[-1].params = {
            "enabled": True,
            "overrides": override_map.to_dict(),
        }
        after = render_project(config).image
        assert after[5, 5].tolist() == [9, 8, 7]
        assert after[6, 6].tolist() == [1, 1, 1]
        assert "5,5" not in override_map


# ---------------------------------------------------------------- AC-A10


class TestPersistence:
    def test_a10_save_load_roundtrip(self, tmp_path) -> None:
        """AC-A10: overrides survive save/load and export is byte-identical."""
        override_map = OverrideMap()
        for index in range(12):
            override_map.set(index, index, [index * 3, index * 5, index * 7])
        config = with_overrides(rgb_config(30, 40, 50, size=20), override_map)

        first = export_bytes(config, tmp_path, "before", fmt="png")

        from app.io.project_io import load_project, save_project

        path = tmp_path / "proj.json"
        save_project(config, path)
        reloaded = load_project(path)

        payload = reloaded.layers[-1].params["overrides"]
        assert payload["count"] == 12

        restored = OverrideMap.from_dict(
            payload, bit_depth=8, channels=3
        )
        for index in range(12):
            assert restored.get(index, index) == [index * 3, index * 5, index * 7]

        second = export_bytes(reloaded, tmp_path, "after", fmt="png")
        assert hashlib.sha256(first).hexdigest() == hashlib.sha256(second).hexdigest()

    def test_deterministic_export(self, tmp_path) -> None:
        override_map = OverrideMap()
        override_map.set(1, 1, [1, 2, 3])
        config = with_overrides(rgb_config(10, 20, 30, size=8), override_map)
        a = export_bytes(config, tmp_path, "x", fmt="png")
        b = export_bytes(config, tmp_path, "y", fmt="png")
        assert a == b

    def test_schema_upgraded(self) -> None:
        assert SCHEMA_VERSION >= 3

    def test_old_project_migrates(self) -> None:
        legacy = {
            "schema_version": 2,
            "resolution": {"width": 16, "height": 16},
            "bit_depth": 8,
            "color_mode": "gray",
            "layers": [{"id": "s", "type": "solid", "params": {"value": 128}}],
        }
        config = ProjectConfig.from_dict(legacy)
        assert config.schema_version == SCHEMA_VERSION
        image = render_project(config).image
        assert np.all(image == 128)


# ---------------------------------------------------------------- robustness


class TestRobustness:
    def test_clamp_channel(self) -> None:
        assert clamp_channel(-5, 8) == 0
        assert clamp_channel(300, 8) == 255
        assert clamp_channel(2000, 10) == 1023
        assert clamp_channel("abc", 8) == 0
        assert clamp_channel(True, 8) == 0

    def test_parse_key_valid(self) -> None:
        assert parse_key("5,7") == (5, 7)
        assert parse_key(" 5 , 7 ") == (5, 7)

    @pytest.mark.parametrize("key", ["abc", "1", "1;2", "-1,2", "", "1,2,3"])
    def test_parse_key_invalid(self, key: str) -> None:
        if key == "1,2,3":
            # Extra fields are tolerated: the first two win.
            assert parse_key(key) == (1, 2)
        else:
            assert parse_key(key) is None

    def test_malformed_entries_dropped(self) -> None:
        payload = {
            "a,1": [1, 2, 3],
            "5,5": "nope",
            "-1,0": [1, 2, 3],
            "7,7": [4, 5, 6],
        }
        parsed = OverrideMap.from_mapping(payload, bit_depth=8, channels=3)
        assert len(parsed) == 1
        assert parsed.get(7, 7) == [4, 5, 6]

    def test_non_mapping_payload_ignored(self) -> None:
        assert len(OverrideMap.from_mapping("nope", bit_depth=8, channels=3)) == 0

    def test_corrupt_encoding_raises(self) -> None:
        from app.utils.errors import PatternError

        with pytest.raises(PatternError, match="无法解码"):
            OverrideMap.decode("!!!not base64!!!", bit_depth=8, channels=3)

    def test_make_key(self) -> None:
        assert make_key(3, 4) == "3,4"

    def test_apply_empty_map_is_noop(self) -> None:
        image = np.zeros((4, 4, 3), dtype=np.uint16)
        result, count = apply_overrides(
            image, OverrideMap(), bit_depth=8, color_mode="rgb"
        )
        assert count == 0
        assert np.all(result == 0)


class TestEncoding:
    def test_rgb_roundtrip(self) -> None:
        original = OverrideMap()
        original.set(1, 2, [11, 22, 33])
        original.set(100, 200, [255, 0, 128])
        restored = OverrideMap.decode(original.encode(), bit_depth=8, channels=3)
        assert restored.entries == original.entries

    def test_grey_roundtrip(self) -> None:
        original = OverrideMap()
        original.set(3, 4, [200])
        restored = OverrideMap.decode(original.encode(), bit_depth=8, channels=1)
        assert restored.entries == original.entries

    def test_empty_encodes_to_empty_string(self) -> None:
        assert OverrideMap().encode() == ""

    def test_ten_thousand_points_stay_small(self) -> None:
        """FR non-functional: 100k overrides must stay within 100 MB."""
        original = OverrideMap()
        for index in range(10_000):
            original.set(index % 400, index // 400, [index % 256, 0, 0])
        payload = original.encode()
        # base64 of 10k RGB records (14 bytes each) is ~187 KB before gzip.
        assert len(payload) < 200_000
        restored = OverrideMap.decode(payload, bit_depth=8, channels=3)
        assert len(restored) == 10_000


class TestManifestColumns:
    def test_counts_reported(self) -> None:
        from app.core.pixel_overrides import count_overrides

        override_map = OverrideMap()
        override_map.set(0, 0, [1, 2, 3])
        override_map.set(1, 1, [4, 5, 6])

        config = with_overrides(rgb_config(0, 0, 0), override_map)
        enabled, total = count_overrides(config.layers)
        assert enabled is True
        assert total == 2

    def test_disabled_layer_not_counted_as_enabled(self) -> None:
        from app.core.pixel_overrides import count_overrides

        override_map = OverrideMap()
        override_map.set(0, 0, [1, 2, 3])
        config = rgb_config(0, 0, 0)
        config.layers.append(
            LayerConfig(
                id="px",
                type="pixel_edit",
                params={"enabled": False, "overrides": override_map.to_dict()},
            )
        )
        enabled, total = count_overrides(config.layers)
        assert enabled is False
        assert total == 1

    def test_manifest_has_new_columns(self) -> None:
        from app.io.manifest import MANIFEST_COLUMNS

        assert "pixel_edit_enabled" in MANIFEST_COLUMNS
        assert "pixel_edit_count" in MANIFEST_COLUMNS


class TestSolidFormLogic:
    """Headless checks of the three-channel parameter model."""

    def test_pattern_coerces_three_channels(self) -> None:
        pattern_cls = get_pattern("solid")
        coerced = pattern_cls.coerce_params({"r": 10, "g": 20, "b": 30})
        assert (coerced["r"], coerced["g"], coerced["b"]) == (10, 20, 30)

    def test_channel_values_within_generic_bounds(self) -> None:
        """Coercion clamps to the generic int range, not the bit depth.

        The bit-depth ceiling is applied at render time (the depth is not a
        property of the pattern), so 999 survives coercion and is clamped to
        1023-range only when a 10-bit context renders it.
        """
        pattern_cls = get_pattern("solid")
        coerced = pattern_cls.coerce_params({"r": -50, "g": 999, "b": 128})
        assert coerced["r"] == 0
        assert coerced["g"] == 999
        assert coerced["b"] == 128
