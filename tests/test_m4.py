"""Tests for M4: zone grid, per-pixel editing and undo/redo."""

from __future__ import annotations

import numpy as np
import pytest
from app.core.config import LayerConfig, ProjectConfig, Resolution
from app.core.patterns.base import PatternContext, get_pattern
from app.core.patterns.gray_grid import MAX_GRID, GrayGridPattern
from app.core.patterns.pixel_edit import PixelEditPattern
from app.core.pipeline import render_project
from app.ui.undo import UndoStack


def context(width: int = 16, height: int = 16, bit_depth: int = 8,
            color_mode: str = "gray") -> PatternContext:
    return PatternContext(
        width=width,
        height=height,
        bit_depth=bit_depth,
        color_mode=color_mode,
        rng=np.random.default_rng(0),
        seed=0,
    )


def generate(type_id: str, params: dict, **ctx_kwargs) -> np.ndarray:
    return get_pattern(type_id)(params).generate(context(**ctx_kwargs))


class TestGrayGrid:
    def test_four_by_three_grid(self) -> None:
        """FR-2 b: 4 columns × 3 rows, each cell its own value."""
        image = generate(
            "gray_grid",
            {
                "cols": 4,
                "rows": 3,
                "values": [0, 50, 100, 150, 200, 250, 10, 20, 30, 40, 60, 80],
            },
            width=8,
            height=6,
        )
        # 8/4 = 2 px per column, 6/3 = 2 px per row.
        assert image[0, 0] == 0
        assert image[0, 2] == 50
        assert image[0, 4] == 100
        assert image[0, 6] == 150
        assert image[2, 0] == 200
        assert image[4, 6] == 80

    def test_row_increment(self) -> None:
        image = generate(
            "gray_grid",
            {"cols": 1, "rows": 4, "values": [10, 10, 10, 10], "row_increment": 20},
            width=1,
            height=4,
        )
        assert image[:, 0].tolist() == [10, 30, 50, 70]

    def test_col_increment(self) -> None:
        image = generate(
            "gray_grid",
            {"cols": 4, "rows": 1, "values": [0, 0, 0, 0], "col_increment": 25},
            width=4,
            height=1,
        )
        assert image[0].tolist() == [0, 25, 50, 75]

    def test_increments_clamped_to_bit_depth(self) -> None:
        image = generate(
            "gray_grid",
            {"cols": 2, "rows": 1, "values": [200, 200], "col_increment": 200},
            width=2,
            height=1,
        )
        assert image[0].tolist() == [200, 255]

    def test_negative_increment_wraps_down(self) -> None:
        image = generate(
            "gray_grid",
            {"cols": 1, "rows": 3, "values": [100, 100, 100], "row_increment": -60},
            width=1,
            height=3,
        )
        assert image[:, 0].tolist() == [100, 40, 0]

    def test_short_value_list_padded_with_zero(self) -> None:
        image = generate(
            "gray_grid", {"cols": 2, "rows": 2, "values": [99]}, width=2, height=2
        )
        assert image[0, 0] == 99
        assert image[1, 1] == 0

    def test_extra_values_trimmed(self) -> None:
        image = generate(
            "gray_grid",
            {"cols": 1, "rows": 1, "values": [5, 6, 7, 8]},
            width=1,
            height=1,
        )
        assert int(image[0, 0]) == 5

    def test_every_pixel_assigned(self) -> None:
        """Non-divisible canvas sizes must still cover all pixels."""
        image = generate(
            "gray_grid",
            {"cols": 3, "rows": 2, "values": [10, 20, 30, 40, 50, 60]},
            width=7,
            height=5,
        )
        assert image.shape == (5, 7)
        assert set(np.unique(image).tolist()) <= {10, 20, 30, 40, 50, 60}
        assert np.all(image > 0)

    def test_rgb_mode(self) -> None:
        image = generate(
            "gray_grid", {"cols": 2, "rows": 1, "values": [7, 9]},
            color_mode="rgb", width=2, height=1,
        )
        assert image.shape == (1, 2, 3)
        assert image[0, 0].tolist() == [7, 7, 7]

    def test_grid_size_capped(self) -> None:
        cols, rows, grid = get_pattern("gray_grid")(
            {"cols": MAX_GRID + 10, "rows": 1, "values": []}
        )._resolved_grid(255)
        assert cols == MAX_GRID
        assert grid.shape == (1, MAX_GRID)

    def test_make_grid_helper(self) -> None:
        grid = GrayGridPattern.make_grid(3, 2, [1, 2], fill=9)
        assert grid == [1, 2, 9, 9, 9, 9]

    def test_16bit_values(self) -> None:
        image = generate(
            "gray_grid",
            {"cols": 1, "rows": 1, "values": [60000]},
            bit_depth=16, width=1, height=1,
        )
        assert int(image[0, 0]) == 60000


class TestPixelEditEncoding:
    def test_roundtrip(self) -> None:
        coords = np.array([[1, 2], [30, 40], [99, 7]], dtype=np.int64)
        values = np.array([10, 200, 65535], dtype=np.uint16)
        payload = PixelEditPattern.encode_paint(coords, values)
        got_coords, got_values = PixelEditPattern.decode_paint(payload)
        assert got_coords.tolist() == coords.tolist()
        assert got_values.tolist() == values.tolist()

    def test_empty_payload(self) -> None:
        assert PixelEditPattern.encode_paint(
            np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.uint16)
        ) == ""
        coords, values = PixelEditPattern.decode_paint("")
        assert coords.size == 0
        assert values.size == 0

    def test_sparse_paint_is_small(self) -> None:
        """A handful of painted pixels must not bloat the project file."""
        coords = np.array([[i, i] for i in range(10)], dtype=np.int64)
        values = np.full(10, 255, dtype=np.uint16)
        payload = PixelEditPattern.encode_paint(coords, values)
        assert len(payload) < 200

    def test_corrupt_payload_raises(self) -> None:
        from app.utils.errors import PatternError

        with pytest.raises(PatternError, match="无法解码"):
            PixelEditPattern.decode_paint("!!!not base64!!!")

    def test_bad_length_raises(self) -> None:
        import base64
        import zlib

        from app.utils.errors import PatternError

        payload = base64.b64encode(zlib.compress(b"x" * 7)).decode("ascii")
        with pytest.raises(PatternError, match="整数倍"):
            PixelEditPattern.decode_paint(payload)


class TestPixelEditPattern:
    def test_background_fill(self) -> None:
        image = generate("pixel_edit", {"background": 77}, width=8, height=8)
        assert np.all(image == 77)

    def test_painted_pixel_overrides_background(self) -> None:
        coords = np.array([[3, 4]], dtype=np.int64)
        values = np.array([200], dtype=np.uint16)
        image = generate(
            "pixel_edit",
            {
                "background": 10,
                "paint": PixelEditPattern.encode_paint(coords, values),
            },
            width=8,
            height=8,
        )
        assert image[4, 3] == 200
        assert image[0, 0] == 10

    def test_out_of_bounds_paints_ignored(self) -> None:
        coords = np.array([[100, 100]], dtype=np.int64)
        values = np.array([255], dtype=np.uint16)
        image = generate(
            "pixel_edit",
            {"background": 5, "paint": PixelEditPattern.encode_paint(coords, values)},
            width=8,
            height=8,
        )
        assert np.all(image == 5)

    def test_values_clamped_to_bit_depth(self) -> None:
        coords = np.array([[0, 0]], dtype=np.int64)
        values = np.array([60000], dtype=np.uint16)
        image = generate(
            "pixel_edit",
            {"paint": PixelEditPattern.encode_paint(coords, values)},
            bit_depth=10, width=2, height=2,
        )
        assert int(image[0, 0]) == 1023

    def test_rgb_mode_paints_all_channels(self) -> None:
        coords = np.array([[1, 1]], dtype=np.int64)
        values = np.array([42], dtype=np.uint16)
        image = generate(
            "pixel_edit",
            {"paint": PixelEditPattern.encode_paint(coords, values)},
            color_mode="rgb", width=2, height=2,
        )
        assert image[1, 1].tolist() == [42, 42, 42]

    def test_duplicate_coords_last_wins(self) -> None:
        coords = np.array([[1, 1], [1, 1]], dtype=np.int64)
        values = np.array([10, 20], dtype=np.uint16)
        image = generate(
            "pixel_edit",
            {"background": 0, "paint": PixelEditPattern.encode_paint(coords, values)},
            width=4, height=4,
        )
        assert int(image[1, 1]) == 20


class TestUndoStack:
    def make_config(self, value: int) -> ProjectConfig:
        return ProjectConfig(
            resolution=Resolution(width=8, height=8),
            layers=[LayerConfig(id="l", type="solid", params={"value": value})],
        )

    def test_push_and_undo(self) -> None:
        stack = UndoStack()
        first = self.make_config(10)
        stack.push(first, "test")
        assert stack.can_undo
        restored = stack.undo(self.make_config(20))
        assert restored is not None
        assert restored.layers[0].params["value"] == 10

    def test_undo_then_redo(self) -> None:
        stack = UndoStack()
        stack.push(self.make_config(10), "a")
        current = self.make_config(20)
        previous = stack.undo(current)
        assert previous is not None
        assert stack.can_redo
        following = stack.redo(previous)
        assert following is not None
        assert following.layers[0].params["value"] == 20

    def test_depth_limit_enforced(self) -> None:
        stack = UndoStack(depth=50)
        for index in range(120):
            stack.push(self.make_config(index), f"step{index}")
        assert len(stack) == 50

    def test_default_depth_exceeds_required_fifty(self) -> None:
        assert UndoStack().depth >= 50

    def test_new_push_clears_redo(self) -> None:
        stack = UndoStack()
        stack.push(self.make_config(1), "a")
        stack.undo(self.make_config(2))
        assert stack.can_redo
        stack.push(self.make_config(3), "b")
        assert not stack.can_redo

    def test_undo_on_empty_returns_none(self) -> None:
        assert UndoStack().undo(self.make_config(1)) is None

    def test_redo_on_empty_returns_none(self) -> None:
        assert UndoStack().redo(self.make_config(1)) is None

    def test_coalescing_merges_rapid_same_label(self) -> None:
        stack = UndoStack()
        for index in range(10):
            stack.push(self.make_config(index), "same-field")
        assert len(stack) == 1

    def test_different_labels_not_coalesced(self) -> None:
        stack = UndoStack()
        stack.push(self.make_config(1), "field-a")
        stack.push(self.make_config(2), "field-b")
        assert len(stack) == 2

    def test_snapshot_is_independent(self) -> None:
        stack = UndoStack()
        config = self.make_config(10)
        stack.push(config, "a")
        config.layers[0].params["value"] = 999
        restored = stack.undo(self.make_config(20))
        assert restored is not None
        assert restored.layers[0].params["value"] == 10

    def test_listener_notified(self) -> None:
        stack = UndoStack()
        calls: list[int] = []
        stack.add_listener(lambda: calls.append(1))
        stack.push(self.make_config(1), "a")
        stack.undo(self.make_config(2))
        assert len(calls) == 2

    def test_clear(self) -> None:
        stack = UndoStack()
        stack.push(self.make_config(1), "a")
        stack.clear()
        assert not stack.can_undo
        assert not stack.can_redo

    def test_labels_reported(self) -> None:
        stack = UndoStack()
        stack.push(self.make_config(1), "分辨率")
        assert stack.undo_label() == "分辨率"


class TestM4Persistence:
    def test_grid_layer_roundtrips(self) -> None:
        config = ProjectConfig(
            layers=[
                LayerConfig(
                    id="g",
                    type="gray_grid",
                    params={
                        "cols": 2,
                        "rows": 2,
                        "values": [1, 2, 3, 4],
                        "row_increment": 5,
                        "col_increment": 0,
                    },
                )
            ]
        )
        restored = ProjectConfig.from_dict(config.to_dict())
        assert restored.to_dict() == config.to_dict()

    def test_pixel_edit_layer_roundtrips(self) -> None:
        coords = np.array([[1, 1], [5, 5]], dtype=np.int64)
        values = np.array([100, 200], dtype=np.uint16)
        config = ProjectConfig(
            layers=[
                LayerConfig(
                    id="p",
                    type="pixel_edit",
                    params={
                        "background": 0,
                        "paint": PixelEditPattern.encode_paint(coords, values),
                    },
                )
            ]
        )
        restored = ProjectConfig.from_dict(config.to_dict())
        first = render_project(config).image
        second = render_project(restored).image
        assert np.array_equal(first, second)

    def test_grid_renders_in_pipeline(self) -> None:
        config = ProjectConfig(
            resolution=Resolution(width=8, height=8),
            layers=[
                LayerConfig(
                    id="g", type="gray_grid",
                    params={"cols": 2, "rows": 2, "values": [0, 128, 255, 64]},
                )
            ],
        )
        image = render_project(config).image
        assert image[0, 0] == 0
        assert image[0, 4] == 128
        assert image[4, 0] == 255
        assert image[4, 4] == 64


class TestGrayGridEdgeCases:
    """Branches not covered by the main behaviour tests."""

    def test_non_numeric_cell_falls_back_to_zero(self) -> None:
        image = generate(
            "gray_grid",
            {"cols": 2, "rows": 1, "values": ["abc", 90]},
            width=2, height=1,
        )
        assert image[0].tolist() == [0, 90]

    def test_values_not_a_list_is_ignored(self) -> None:
        image = generate(
            "gray_grid",
            {"cols": 2, "rows": 1, "values": "nope"},
            width=2, height=1,
        )
        assert image[0].tolist() == [0, 0]

    def test_combined_row_and_col_increment(self) -> None:
        image = generate(
            "gray_grid",
            {
                "cols": 2, "rows": 2,
                "values": [0, 0, 0, 0],
                "row_increment": 10, "col_increment": 1,
            },
            width=2, height=2,
        )
        assert image.tolist() == [[0, 1], [10, 11]]

    def test_parse_grid_values_helper(self) -> None:
        from app.core.patterns.gray_grid import parse_grid_values

        assert parse_grid_values([1, "2", None, 3]) == [1, 2, 0, 3]
        assert parse_grid_values("nope") == []

    def test_zero_rows_clamped_to_one(self) -> None:
        image = generate(
            "gray_grid", {"cols": 1, "rows": 0, "values": [55]},
            width=2, height=2,
        )
        assert np.all(image == 55)


class TestUndoLabelFormatting:
    def test_empty_label_uses_plain_text(self) -> None:
        stack = UndoStack()
        stack.push(ProjectConfig(), "")
        assert stack.undo_label() == ""
        assert stack.can_undo
