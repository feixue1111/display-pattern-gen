"""Tests for bit-depth arithmetic."""

from __future__ import annotations

import numpy as np
import pytest
from app.core.bitmath import (
    clamp,
    clamp_array,
    format_value,
    from_normalized,
    max_value,
    parse_value,
    quantise_for_8bit,
    to_normalized,
)


@pytest.mark.parametrize(
    ("depth", "expected"),
    [(8, 255), (10, 1023), (12, 4095), (16, 65535)],
)
def test_max_value(depth: int, expected: int) -> None:
    assert max_value(depth) == expected


@pytest.mark.parametrize("depth", [7, 9, 32])
def test_max_value_rejects_unsupported(depth: int) -> None:
    with pytest.raises(ValueError):
        max_value(depth)


def test_clamp() -> None:
    assert clamp(-5, 8) == 0
    assert clamp(300, 8) == 255
    assert clamp(128, 8) == 128
    assert clamp(2000, 10) == 1023


def test_clamp_array_in_place() -> None:
    array = np.array([[0, 300], [500, 100]], dtype=np.uint16)
    result = clamp_array(array, 8)
    assert result is array
    assert array.tolist() == [[0, 255], [255, 100]]


def test_clamp_array_noop_for_16bit() -> None:
    array = np.array([[0, 65535]], dtype=np.uint16)
    assert clamp_array(array, 16).tolist() == [[0, 65535]]


class TestParseValue:
    def test_decimal(self) -> None:
        assert parse_value("128", 8) == (128, False)

    def test_hex_lowercase(self) -> None:
        assert parse_value("0xff", 8) == (255, False)

    def test_hex_uppercase(self) -> None:
        assert parse_value("0XFF", 8) == (255, False)

    def test_clamps_high(self) -> None:
        assert parse_value("300", 8) == (255, True)

    def test_clamps_negative(self) -> None:
        assert parse_value("-1", 8) == (0, True)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="不能为空"):
            parse_value("  ", 8)

    def test_garbage_raises(self) -> None:
        with pytest.raises(ValueError, match="无法解析"):
            parse_value("abc", 8)

    def test_16bit_range(self) -> None:
        assert parse_value("65535", 16) == (65535, False)
        assert parse_value("65536", 16) == (65535, True)


def test_format_value() -> None:
    assert format_value(255, 8) == "255 (0xFF)"
    assert format_value(1023, 10) == "1023 (0x3FF)"


def test_normalisation_roundtrip() -> None:
    original = np.array([[0, 128, 255]], dtype=np.uint16)
    normalised = to_normalized(original, 8)
    restored = from_normalized(normalised, 8)
    assert restored.tolist() == original.tolist()


def test_normalisation_16bit_roundtrip() -> None:
    original = np.array([[0, 1000, 65535]], dtype=np.uint16)
    restored = from_normalized(to_normalized(original, 16), 16)
    assert restored.tolist() == original.tolist()


class TestQuantiseFor8Bit:
    def test_identity_at_8bit(self) -> None:
        array = np.array([[0, 128, 255]], dtype=np.uint16)
        assert quantise_for_8bit(array, 8).tolist() == [[0, 128, 255]]

    @pytest.mark.parametrize(
        ("depth", "value", "expected"),
        [
            (10, 0, 0),
            (10, 1023, 255),
            (10, 512, 128),
            (12, 4095, 255),
            (16, 65535, 255),
        ],
    )
    def test_full_range_maps_to_full_range(
        self, depth: int, value: int, expected: int
    ) -> None:
        array = np.array([[value]], dtype=np.uint16)
        assert int(quantise_for_8bit(array, depth)[0, 0]) == expected

    def test_monotonic(self) -> None:
        ramp = np.arange(0, 1024, dtype=np.uint16).reshape(1, -1)
        eight = quantise_for_8bit(ramp, 10)
        assert np.all(np.diff(eight.astype(np.int16)) >= 0)

    def test_no_overflow_at_16bit(self) -> None:
        array = np.array([[65535, 65534]], dtype=np.uint16)
        result = quantise_for_8bit(array, 16)
        assert result.dtype == np.uint8
        assert result.max() <= 255
