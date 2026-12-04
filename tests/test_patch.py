"""Tests for the Patch data model (FR-9 content sources, FR-14 persistence)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from app.core.patch import (
    MAX_PATCH,
    PATCH_ENCODING_VERSION,
    Patch,
)
from app.utils.errors import AppError, PatternError
from PIL import Image


def _large_patch_dict() -> dict:
    """A serialised patch above the plain-encoding limit (compressed form)."""
    side = 128
    patch = Patch(side, side, np.zeros((side, side), dtype=np.uint16))
    return patch.to_dict()


class TestConstruction:
    def test_valid_grey_patch(self) -> None:
        patch = Patch(4, 3, np.zeros((3, 4), dtype=np.uint16))
        assert patch.width == 4
        assert patch.height == 3
        assert patch.channels == 1
        assert patch.shape == (3, 4)

    def test_valid_rgb_patch(self) -> None:
        patch = Patch(2, 2, np.zeros((2, 2, 3), dtype=np.uint16))
        assert patch.channels == 3

    @pytest.mark.parametrize("width", [0, -1, MAX_PATCH + 1])
    def test_width_out_of_range(self, width: int) -> None:
        with pytest.raises(PatternError, match="宽度"):
            Patch(width, 4, np.zeros((4, max(1, width)), dtype=np.uint16))

    @pytest.mark.parametrize("height", [0, -1, MAX_PATCH + 1])
    def test_height_out_of_range(self, height: int) -> None:
        with pytest.raises(PatternError, match="高度"):
            Patch(4, height, np.zeros((max(1, height), 4), dtype=np.uint16))

    def test_bad_ndim_rejected(self) -> None:
        with pytest.raises(PatternError, match="维度"):
            Patch(2, 2, np.zeros((2, 2, 2, 2), dtype=np.uint16))

    def test_bad_channel_count_rejected(self) -> None:
        with pytest.raises(PatternError, match="第三维"):
            Patch(2, 2, np.zeros((2, 2, 4), dtype=np.uint16))

    def test_size_mismatch_rejected(self) -> None:
        with pytest.raises(PatternError, match="尺寸声明"):
            Patch(8, 8, np.zeros((4, 4), dtype=np.uint16))

    def test_non_uint16_is_converted(self) -> None:
        patch = Patch(2, 2, np.array([[1, 2], [3, 4]], dtype=np.int32))
        assert patch.pixels.dtype == np.uint16

    def test_clamped_method(self) -> None:
        patch = Patch(2, 2, np.full((2, 2), 4000, dtype=np.uint16))
        clamped = patch.clamped(8)
        assert int(clamped.max()) == 255
        # The original must be untouched.
        assert int(patch.pixels.max()) == 4000


class TestBlank:
    def test_grey_blank(self) -> None:
        patch = Patch.blank(4, 4, value=77, color_mode="gray")
        assert patch.source == "blank"
        assert np.all(patch.pixels == 77)
        assert patch.channels == 1

    def test_rgb_blank(self) -> None:
        patch = Patch.blank(4, 4, value=200, color_mode="rgb")
        assert patch.pixels.shape == (4, 4, 3)
        assert np.all(patch.pixels == 200)

    def test_value_clamped_to_bit_depth(self) -> None:
        patch = Patch.blank(2, 2, value=99999, bit_depth=10)
        assert int(patch.pixels.max()) == 1023

    def test_negative_value_clamped_to_zero(self) -> None:
        patch = Patch.blank(2, 2, value=-5)
        assert int(patch.pixels.min()) == 0


class TestFromPattern:
    def test_checkerboard_patch(self) -> None:
        patch = Patch.from_pattern(
            "checkerboard",
            {"cell_w": 1, "cell_h": 1, "value_a": 0, "value_b": 255},
            width=4,
            height=4,
            bit_depth=8,
            color_mode="gray",
        )
        assert patch.source == "pattern"
        assert patch.source_params["type"] == "checkerboard"
        assert set(np.unique(patch.pixels).tolist()) == {0, 255}

    def test_rule_tile_cannot_be_a_patch_source(self) -> None:
        with pytest.raises(PatternError, match="自身作为 patch"):
            Patch.from_pattern(
                "rule_tile", {}, width=4, height=4, bit_depth=8, color_mode="gray"
            )

    def test_seeded_pattern_is_reproducible(self) -> None:
        def build() -> Patch:
            return Patch.from_pattern(
                "noise",
                {"amplitude": 20, "mean": 128},
                width=16,
                height=16,
                bit_depth=8,
                color_mode="gray",
                seed=999,
            )

        assert np.array_equal(build().pixels, build().pixels)

    def test_unknown_pattern_raises(self) -> None:
        with pytest.raises(PatternError, match="未知图案类型"):
            Patch.from_pattern(
                "nope", {}, width=2, height=2, bit_depth=8, color_mode="gray"
            )


class TestFromImage:
    @staticmethod
    def _write(path: Path, array: np.ndarray, mode: str) -> None:
        Image.fromarray(array, mode=mode).save(path)

    def test_exact_size_grey(self, tmp_path: Path) -> None:
        source = np.arange(16, dtype=np.uint8).reshape(4, 4)
        path = tmp_path / "src.png"
        self._write(path, source, "L")

        patch = Patch.from_image(
            path, width=4, height=4, bit_depth=8, color_mode="gray"
        )
        assert patch.pixels.tolist() == source.tolist()
        assert patch.source == "import"

    def test_scale_fit(self, tmp_path: Path) -> None:
        source = np.full((8, 8), 128, dtype=np.uint8)
        path = tmp_path / "src.png"
        self._write(path, source, "L")

        patch = Patch.from_image(
            path, width=4, height=4, bit_depth=8, color_mode="gray", fit="scale"
        )
        assert patch.pixels.shape == (4, 4)
        assert np.all(patch.pixels == 128)

    def test_crop_fit_pads_when_source_is_smaller(self, tmp_path: Path) -> None:
        source = np.full((2, 2), 200, dtype=np.uint8)
        path = tmp_path / "src.png"
        self._write(path, source, "L")

        patch = Patch.from_image(
            path, width=4, height=4, bit_depth=8, color_mode="gray", fit="crop"
        )
        assert patch.pixels[0, 0] == 200
        assert patch.pixels[3, 3] == 0  # padded

    def test_crop_fit_discards_extra(self, tmp_path: Path) -> None:
        source = np.zeros((8, 8), dtype=np.uint8)
        source[0, 1] = 99
        path = tmp_path / "src.png"
        self._write(path, source, "L")

        patch = Patch.from_image(
            path, width=2, height=2, bit_depth=8, color_mode="gray", fit="crop"
        )
        assert patch.pixels[0, 1] == 99

    def test_rgb_source_to_grey_patch(self, tmp_path: Path) -> None:
        source = np.zeros((4, 4, 3), dtype=np.uint8)
        source[:, :, 0] = 255
        path = tmp_path / "src.png"
        self._write(path, source, "RGB")

        patch = Patch.from_image(
            path, width=4, height=4, bit_depth=8, color_mode="gray"
        )
        assert patch.channels == 1
        # BT.601 red weight is 77/256.
        assert 70 <= int(patch.pixels[0, 0]) <= 80

    def test_grey_source_to_rgb_patch(self, tmp_path: Path) -> None:
        source = np.full((4, 4), 60, dtype=np.uint8)
        path = tmp_path / "src.png"
        self._write(path, source, "L")

        patch = Patch.from_image(
            path, width=4, height=4, bit_depth=8, color_mode="rgb"
        )
        assert patch.channels == 3
        assert np.all(patch.pixels == 60)

    def test_16bit_target_scales_values(self, tmp_path: Path) -> None:
        source = np.full((2, 2), 255, dtype=np.uint8)
        path = tmp_path / "src.png"
        self._write(path, source, "L")

        patch = Patch.from_image(
            path, width=2, height=2, bit_depth=16, color_mode="gray"
        )
        assert int(patch.pixels[0, 0]) == 65535

    def test_unknown_fit_mode_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "x.png"
        self._write(path, np.zeros((2, 2), dtype=np.uint8), "L")
        with pytest.raises(ValueError, match="fit mode"):
            Patch.from_image(
                path, width=2, height=2, bit_depth=8, color_mode="gray", fit="bogus"
            )

    def test_missing_file_raises_app_error(self, tmp_path: Path) -> None:
        with pytest.raises(AppError, match="无法读取图片"):
            Patch.from_image(
                tmp_path / "nope.png", width=2, height=2, bit_depth=8,
                color_mode="gray",
            )

    def test_corrupt_file_raises_app_error(self, tmp_path: Path) -> None:
        path = tmp_path / "bad.png"
        path.write_bytes(b"not an image")
        with pytest.raises(AppError, match="无法读取图片"):
            Patch.from_image(
                path, width=2, height=2, bit_depth=8, color_mode="gray"
            )


class TestSerialisation:
    def test_grey_roundtrip(self) -> None:
        pixels = np.arange(20, dtype=np.uint16).reshape(4, 5)
        patch = Patch(5, 4, pixels)
        restored = Patch.from_dict(patch.to_dict())
        assert restored.width == 5
        assert restored.height == 4
        assert np.array_equal(restored.pixels, pixels)

    def test_rgb_roundtrip(self) -> None:
        pixels = np.arange(48, dtype=np.uint16).reshape(4, 4, 3)
        patch = Patch(4, 4, pixels)
        restored = Patch.from_dict(patch.to_dict())
        assert restored.channels == 3
        assert np.array_equal(restored.pixels, pixels)

    def test_encoding_version_recorded(self) -> None:
        payload = Patch.blank(2, 2).to_dict()
        assert payload["encoding_version"] == PATCH_ENCODING_VERSION
        assert payload["dtype"] == "uint16-le"

    def test_source_metadata_preserved(self) -> None:
        patch = Patch.blank(2, 2, value=5)
        restored = Patch.from_dict(patch.to_dict())
        assert restored.source == "blank"
        assert restored.source_params["value"] == 5

    def test_non_dict_rejected(self) -> None:
        with pytest.raises(PatternError, match="格式无效"):
            Patch.from_dict("not a dict")  # type: ignore[arg-type]

    def test_missing_keys_rejected(self) -> None:
        with pytest.raises(PatternError, match="缺少必要字段"):
            Patch.from_dict({"w": 2})

    def test_bad_channel_count_rejected(self) -> None:
        payload = Patch.blank(2, 2).to_dict()
        payload["channels"] = 7
        with pytest.raises(PatternError, match="通道数"):
            Patch.from_dict(payload)

    def test_plain_shape_mismatch_rejected(self) -> None:
        payload = Patch.blank(2, 2).to_dict()
        payload["pixels"] = [[1]]
        with pytest.raises(PatternError, match="形状"):
            Patch.from_dict(payload)

    def test_plain_non_numeric_rejected(self) -> None:
        payload = Patch.blank(1, 1).to_dict()
        payload["pixels"] = [["nope"]]
        with pytest.raises(PatternError, match="非数值"):
            Patch.from_dict(payload)

    def test_missing_pixels_rejected(self) -> None:
        payload = Patch.blank(1, 1).to_dict()
        payload.pop("pixels")
        with pytest.raises(PatternError, match="缺失"):
            Patch.from_dict(payload)

    def test_future_encoding_version_rejected(self) -> None:
        payload = _large_patch_dict()
        payload["encoding_version"] = PATCH_ENCODING_VERSION + 5
        with pytest.raises(PatternError, match="高于本程序支持"):
            Patch.from_dict(payload)

    def test_invalid_base64_rejected(self, tmp_path) -> None:
        """Only compressed payloads parse base64; the plain form does not."""
        payload = _large_patch_dict()
        payload["data"] = "@@@not base64@@@"
        with pytest.raises(PatternError, match="base64"):
            Patch.from_dict(payload)

    def test_corrupt_zlib_rejected(self) -> None:
        import base64

        payload = _large_patch_dict()
        payload["encoding"] = "zlib+base64"
        payload["data"] = base64.b64encode(b"garbage bytes").decode("ascii")
        with pytest.raises(PatternError, match="无法解压"):
            Patch.from_dict(payload)

    def test_unknown_encoding_rejected(self) -> None:
        payload = _large_patch_dict()
        payload["encoding"] = "rot13"
        with pytest.raises(PatternError, match="未知的 patch 编码"):
            Patch.from_dict(payload)

    def test_length_mismatch_rejected(self) -> None:
        payload = _large_patch_dict()
        payload["w"] = 3
        with pytest.raises(PatternError, match="长度不匹配"):
            Patch.from_dict(payload)


class TestTransforms:
    def test_resized_keeps_values(self) -> None:
        patch = Patch.blank(4, 4, value=50)
        resized = patch.resized(8, 8)
        assert resized.width == 8
        assert np.all(resized.pixels == 50)

    def test_resized_downscale(self) -> None:
        pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
        patch = Patch(8, 8, pixels)
        resized = patch.resized(4, 4)
        assert resized.pixels.shape == (4, 4)

    def test_to_gray_from_rgb(self) -> None:
        pixels = np.zeros((2, 2, 3), dtype=np.uint16)
        pixels[:, :, 1] = 255  # pure green
        patch = Patch(2, 2, pixels)
        grey = patch.to_gray()
        assert grey.channels == 1
        assert 140 <= int(grey.pixels[0, 0]) <= 155

    def test_to_gray_is_idempotent(self) -> None:
        patch = Patch.blank(2, 2, value=10)
        assert patch.to_gray() is patch

    def test_to_rgb_from_gray(self) -> None:
        patch = Patch.blank(2, 2, value=30)
        rgb = patch.to_rgb()
        assert rgb.channels == 3
        assert np.all(rgb.pixels == 30)

    def test_to_rgb_is_idempotent(self) -> None:
        patch = Patch(2, 2, np.zeros((2, 2, 3), dtype=np.uint16))
        assert patch.to_rgb() is patch


class TestCompression:
    def test_large_patch_uses_zlib(self) -> None:
        side = 128
        pixels = np.tile(np.arange(side, dtype=np.uint16), (side, 1))
        payload = Patch(side, side, pixels).to_dict()
        assert payload["encoding"] in ("zlib+base64", "base64")
        assert len(payload["data"]) < side * side * 2

    def test_small_patch_stays_readable(self) -> None:
        pixels = np.arange(64, dtype=np.uint16).reshape(8, 8)
        payload = Patch(8, 8, pixels).to_dict()
        assert payload["encoding"] == "plain"
        assert isinstance(payload["pixels"], list)

    def test_size_tradeoff_is_sane(self) -> None:
        """Whatever encoding is chosen, payload must stay well under raw JSON."""
        pixels = np.tile(np.arange(128, dtype=np.uint16), (128, 1))
        payload = Patch(128, 128, pixels).to_dict()
        # Raw JSON of 16384 integers would be far larger than this.
        assert len(payload["data"]) < 128 * 128 * 2
