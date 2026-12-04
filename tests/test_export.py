"""Tests for the export writers.

Every test reads the file back and asserts on actual pixel values, because
the contract is "the bytes on disk mean exactly what the parameters say".
"""

from __future__ import annotations

import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
import pytest
from app.core.export.bmp_writer import write_bmp
from app.core.export.filename import build_filename, sanitize_component
from app.core.export.jpeg_writer import write_jpeg
from app.core.export.png_writer import PNG_SIGNATURE, write_png
from app.core.export.writer import ExportJob, export, plan_downgrades
from app.utils.errors import ExportError
from PIL import Image


def read_png_raw(path: Path) -> tuple[int, int, int, int, bytes]:
    """Decode a PNG without Pillow, returning (w, h, bit_depth, colour_type, pixels)."""
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE)

    offset = len(PNG_SIGNATURE)
    width = height = depth = colour = 0
    idat = bytearray()

    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        tag = data[offset + 4 : offset + 8]
        payload = data[offset + 8 : offset + 8 + length]
        offset += 12 + length

        if tag == b"IHDR":
            width, height, depth, colour = struct.unpack(">IIBB", payload[:10])
        elif tag == b"IDAT":
            idat += payload
        elif tag == b"IEND":
            break

    return width, height, depth, colour, zlib.decompress(bytes(idat))


def strip_filter_bytes(
    raw: bytes, width: int, height: int, bit_depth: int, channels: int
) -> bytes:
    """Remove the per-scanline filter byte, asserting every filter is 0 (None)."""
    row_bytes = width * channels * (bit_depth // 8)
    out = bytearray()
    offset = 0
    for _ in range(height):
        assert raw[offset] == 0, "writer must use filter type 0"
        out += raw[offset + 1 : offset + 1 + row_bytes]
        offset += 1 + row_bytes
    return bytes(out)


def png_chunk_tags(path: Path) -> list[bytes]:
    data = path.read_bytes()
    offset = len(PNG_SIGNATURE)
    tags: list[bytes] = []
    while offset < len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        tags.append(data[offset + 4 : offset + 8])
        offset += 12 + length
    return tags


class TestPng8Bit:
    def test_dimensions_and_values(self, tmp_path: Path) -> None:
        image = np.array([[0, 64], [128, 255]], dtype=np.uint16)
        target = tmp_path / "test.png"
        write_png(target, image, bit_depth=8)

        width, height, depth, colour, raw = read_png_raw(target)
        assert (width, height) == (2, 2)
        assert depth == 8
        assert colour == 0  # greyscale
        # Each scanline is prefixed with filter type 0.
        assert raw == bytes([0, 0, 64, 0, 128, 255])

    def test_pillow_can_read_it(self, tmp_path: Path) -> None:
        image = np.full((10, 20), 200, dtype=np.uint16)
        target = tmp_path / "grey.png"
        write_png(target, image, bit_depth=8)

        with Image.open(target) as loaded:
            assert loaded.size == (20, 10)
            assert loaded.mode == "L"
            assert np.all(np.array(loaded) == 200)

    def test_rgb(self, tmp_path: Path) -> None:
        image = np.zeros((4, 4, 3), dtype=np.uint16)
        image[:, :, 0] = 255
        image[:, :, 1] = 10
        image[:, :, 2] = 20
        target = tmp_path / "rgb.png"
        write_png(target, image, bit_depth=8)

        with Image.open(target) as loaded:
            assert loaded.mode == "RGB"
            array = np.array(loaded)
            assert array[0, 0].tolist() == [255, 10, 20]


class TestPng16Bit:
    def test_grey_16bit_roundtrip(self, tmp_path: Path) -> None:
        image = np.array([[0, 1000, 65535]], dtype=np.uint16)
        target = tmp_path / "g16.png"
        write_png(target, image, bit_depth=16)

        width, height, depth, colour, raw = read_png_raw(target)
        assert depth == 16
        assert colour == 0
        # Skip the filter byte; samples are big-endian.
        samples = np.frombuffer(raw[1:], dtype=">u2")
        assert samples.tolist() == [0, 1000, 65535]

    def test_native_alignment_keeps_small_values(self, tmp_path: Path) -> None:
        """Decision Q2: a 10-bit 1023 is stored as 1023, not 65472."""
        image = np.array([[1023]], dtype=np.uint16)
        target = tmp_path / "native.png"
        write_png(target, image, bit_depth=10, sixteen_bit_align="native")

        _w, _h, depth, _c, raw = read_png_raw(target)
        assert depth == 16
        samples = np.frombuffer(raw[1:], dtype=">u2")
        assert samples.tolist() == [1023]

    def test_msb_alignment_shifts_up(self, tmp_path: Path) -> None:
        image = np.array([[1023]], dtype=np.uint16)
        target = tmp_path / "msb.png"
        write_png(target, image, bit_depth=10, sixteen_bit_align="msb")

        _w, _h, _depth, _c, raw = read_png_raw(target)
        samples = np.frombuffer(raw[1:], dtype=">u2")
        assert samples.tolist() == [1023 << 6]

    def test_rgb_16bit_is_really_16bit(self, tmp_path: Path) -> None:
        """Pillow cannot write this; our writer must."""
        image = np.zeros((2, 2, 3), dtype=np.uint16)
        image[:, :, 0] = 65535
        image[:, :, 1] = 1234
        image[:, :, 2] = 5678
        target = tmp_path / "rgb16.png"
        write_png(target, image, bit_depth=16)

        width, height, depth, colour, raw = read_png_raw(target)
        assert depth == 16
        assert colour == 2
        pixels = strip_filter_bytes(raw, width, height, 16, 3)
        samples = np.frombuffer(pixels, dtype=">u2")
        assert samples[:3].tolist() == [65535, 1234, 5678]
        assert len(samples) == 2 * 2 * 3

    def test_no_metadata_chunks(self, tmp_path: Path) -> None:
        image = np.full((2, 2), 5, dtype=np.uint16)
        target = tmp_path / "clean.png"
        write_png(target, image, bit_depth=16)
        tags = png_chunk_tags(target)
        assert tags == [b"IHDR", b"IDAT", b"IEND"]


class TestBmp:
    def test_grey_8bit_header(self, tmp_path: Path) -> None:
        image = np.array([[10, 20], [30, 40]], dtype=np.uint16)
        target = tmp_path / "test.bmp"
        size = write_bmp(target, image, bit_depth=8)

        data = target.read_bytes()
        assert data[:2] == b"BM"
        assert len(data) == size
        assert struct.unpack("<I", data[2:6])[0] == size
        # 8bpp, palette present.
        assert struct.unpack("<H", data[28:30])[0] == 8
        assert struct.unpack("<I", data[46:50])[0] == 256

    def test_pillow_reads_bottom_up_rows(self, tmp_path: Path) -> None:
        image = np.array([[0, 1], [254, 255]], dtype=np.uint16)
        target = tmp_path / "rows.bmp"
        write_bmp(target, image, bit_depth=8)

        with Image.open(target) as loaded:
            assert np.array(loaded).tolist() == [[0, 1], [254, 255]]

    def test_rgb_24bit_bgr_order(self, tmp_path: Path) -> None:
        image = np.zeros((1, 1, 3), dtype=np.uint16)
        image[0, 0] = [255, 0, 0]  # pure red
        target = tmp_path / "red.bmp"
        write_bmp(target, image, bit_depth=8)

        data = target.read_bytes()
        # Pixel data starts at 54 for 24-bit; bytes are B, G, R.
        assert data[54:57] == b"\x00\x00\xff"

    def test_row_padding(self, tmp_path: Path) -> None:
        # Width 3 at 8bpp needs 1 byte of padding to reach a 4-byte boundary.
        image = np.zeros((2, 3), dtype=np.uint16)
        target = tmp_path / "pad.bmp"
        write_bmp(target, image, bit_depth=8)
        expected = 54 + 1024 + ((3 + 3) // 4) * 4 * 2
        assert target.stat().st_size == expected

    def test_16bit_input_is_downgraded(self, tmp_path: Path) -> None:
        image = np.array([[65535]], dtype=np.uint16)
        target = tmp_path / "down.bmp"
        write_bmp(target, image, bit_depth=16)

        with Image.open(target) as loaded:
            assert np.array(loaded)[0, 0] == 255


class TestJpeg:
    def test_grey_becomes_rgb(self, tmp_path: Path) -> None:
        image = np.full((8, 8), 128, dtype=np.uint16)
        target = tmp_path / "grey.jpg"
        write_jpeg(target, image, bit_depth=8)

        with Image.open(target) as loaded:
            assert loaded.mode == "RGB"
            assert loaded.size == (8, 8)

    def test_16bit_is_converted(self, tmp_path: Path) -> None:
        image = np.full((8, 8), 65535, dtype=np.uint16)
        target = tmp_path / "deep.jpg"
        write_jpeg(target, image, bit_depth=16)

        with Image.open(target) as loaded:
            array = np.array(loaded)
            assert array.max() >= 250

    def test_444_preserves_saturated_colour(self, tmp_path: Path) -> None:
        image = np.zeros((16, 16, 3), dtype=np.uint16)
        image[:, :, 0] = 255
        image[:, 1::2, 1] = 255  # odd columns carry green
        target = tmp_path / "444.jpg"
        write_jpeg(target, image, bit_depth=8, quality=100, subsampling_444=True)

        with Image.open(target) as loaded:
            array = np.array(loaded)
            # No chroma bleed: green alternates cleanly along a row.
            assert array[0, 1, 1] > 200
            assert array[0, 0, 1] < 60


class TestFilename:
    def test_placeholders_expanded(self) -> None:
        import datetime

        name = build_filename(
            "{pattern}_{resolution}_{bitdepth}_{date}_{time}_{index}",
            pattern="checkerboard",
            width=1920,
            height=1080,
            bit_depth=8,
            index=3,
            now=datetime.datetime(2026, 11, 10, 15, 30, 45),
        )
        assert name == "checkerboard_1920x1080_8bit_20261110_153045_003"

    def test_seed_placeholder(self) -> None:
        name = build_filename(
            "{pattern}_{seed}", pattern="solid", width=1, height=1,
            bit_depth=8, index=1, seed=12345,
        )
        assert name == "solid_12345"

    def test_chinese_and_spaces_survive(self) -> None:
        name = build_filename(
            "测试 图案_{resolution}", pattern="x", width=8, height=8,
            bit_depth=8, index=1,
        )
        assert name == "测试 图案_8x8"

    def test_illegal_chars_replaced(self) -> None:
        assert sanitize_component('a<b>c:d"e/f\\g|h?i*j') == "a_b_c_d_e_f_g_h_i_j"

    def test_reserved_device_name_prefixed(self) -> None:
        assert sanitize_component("CON") == "_CON"
        assert sanitize_component("com1") == "_com1"

    def test_trailing_dot_stripped(self) -> None:
        assert sanitize_component("name...") == "name"


class TestDowngradePlanning:
    def test_png_16bit_needs_no_notice(self) -> None:
        assert plan_downgrades(bit_depth=16, color_mode="gray", formats=["png"]) == []

    def test_bmp_16bit_warns(self) -> None:
        notices = plan_downgrades(
            bit_depth=16, color_mode="gray", formats=["bmp"]
        )
        assert any("BMP" in n for n in notices)

    def test_jpeg_from_16bit_warns(self) -> None:
        notices = plan_downgrades(
            bit_depth=16, color_mode="gray", formats=["jpg"]
        )
        assert any("8bit RGB" in n for n in notices)

    def test_jpeg_from_grey_warns(self) -> None:
        notices = plan_downgrades(bit_depth=8, color_mode="gray", formats=["jpg"])
        assert any("灰度" in n for n in notices)

    def test_no_duplicate_notices(self) -> None:
        notices = plan_downgrades(
            bit_depth=16, color_mode="rgb", formats=["bmp", "bmp"]
        )
        assert len(notices) == len(set(notices))


class TestExportDispatch:
    def test_writes_every_requested_format(self, tmp_path: Path) -> None:
        image = np.full((16, 16), 100, dtype=np.uint16)
        job = ExportJob(
            image=image,
            out_dir=tmp_path / "out",
            base_name="unit",
            bit_depth=8,
            color_mode="gray",
            formats=("png", "bmp", "jpg"),
        )
        results = export(job)
        assert len(results) == 3
        assert {r.format for r in results} == {"png", "bmp", "jpg"}
        for result in results:
            assert result.path.exists()
            assert result.bytes_written == result.path.stat().st_size

    def test_creates_missing_directory(self, tmp_path: Path) -> None:
        job = ExportJob(
            image=np.zeros((4, 4), dtype=np.uint16),
            out_dir=tmp_path / "deep" / "nested" / "dir",
            base_name="nested",
            bit_depth=8,
            color_mode="gray",
            formats=("png",),
        )
        results = export(job)
        assert results[0].path.exists()

    def test_chinese_and_space_in_path(self, tmp_path: Path) -> None:
        job = ExportJob(
            image=np.zeros((4, 4), dtype=np.uint16),
            out_dir=tmp_path / "输出 目录",
            base_name="中文 名称",
            bit_depth=8,
            color_mode="gray",
            formats=("png",),
        )
        results = export(job)
        assert results[0].path.exists()
        assert "中文 名称" in results[0].path.name

    def test_empty_formats_raises(self, tmp_path: Path) -> None:
        job = ExportJob(
            image=np.zeros((4, 4), dtype=np.uint16),
            out_dir=tmp_path,
            base_name="x",
            bit_depth=8,
            color_mode="gray",
            formats=(),
        )
        with pytest.raises(ExportError, match="没有选择导出格式"):
            export(job)

    def test_cancel_aborts(self, tmp_path: Path) -> None:
        from app.utils.errors import PipelineCancelled

        job = ExportJob(
            image=np.zeros((4, 4), dtype=np.uint16),
            out_dir=tmp_path,
            base_name="cancel",
            bit_depth=8,
            color_mode="gray",
            formats=("png", "bmp"),
        )
        with pytest.raises(PipelineCancelled):
            export(job, cancel=lambda: True)

    def test_progress_reaches_one(self, tmp_path: Path) -> None:
        seen: list[float] = []
        job = ExportJob(
            image=np.zeros((4, 4), dtype=np.uint16),
            out_dir=tmp_path,
            base_name="prog",
            bit_depth=8,
            color_mode="gray",
            formats=("png",),
        )
        export(job, progress=lambda f, m: seen.append(f))
        assert seen[-1] == 1.0

    def test_out_of_range_values_are_clamped_not_fatal(self, tmp_path: Path) -> None:
        image = np.full((4, 4), 900, dtype=np.uint16)  # 900 > 255 for 8-bit
        job = ExportJob(
            image=image,
            out_dir=tmp_path,
            base_name="clamp",
            bit_depth=8,
            color_mode="gray",
            formats=("png",),
        )
        results = export(job)
        with Image.open(results[0].path) as loaded:
            assert np.array(loaded).max() == 255


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestDeterminism:
    """Same input + same parameters must produce identical bytes."""

    def test_png_is_byte_identical(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(7)
        image = rng.integers(0, 256, size=(64, 64), dtype=np.uint16)

        first = tmp_path / "a.png"
        second = tmp_path / "b.png"
        write_png(first, image, bit_depth=8, compress_level=6)
        write_png(second, image, bit_depth=8, compress_level=6)
        assert sha256(first) == sha256(second)

    def test_bmp_is_byte_identical(self, tmp_path: Path) -> None:
        image = np.arange(0, 256, dtype=np.uint16).reshape(16, 16)
        first = tmp_path / "a.bmp"
        second = tmp_path / "b.bmp"
        write_bmp(first, image, bit_depth=8)
        write_bmp(second, image, bit_depth=8)
        assert sha256(first) == sha256(second)

    def test_png_16bit_is_byte_identical(self, tmp_path: Path) -> None:
        rng = np.random.default_rng(11)
        image = rng.integers(0, 65536, size=(32, 32, 3), dtype=np.uint16)
        first = tmp_path / "a16.png"
        second = tmp_path / "b16.png"
        write_png(first, image, bit_depth=16)
        write_png(second, image, bit_depth=16)
        assert sha256(first) == sha256(second)
