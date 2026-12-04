"""Tests for manifest generation and batch export (M5, FR-5, AC-06)."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from app.core.config import (
    ExportConfig,
    LayerConfig,
    ProjectConfig,
    Resolution,
)
from app.core.patch import Patch
from app.io.manifest import (
    MANIFEST_COLUMNS,
    BatchVariant,
    build_manifest_row,
    expand_variants,
    rule_layer_summary,
    run_batch,
    write_manifest,
)


def _solid_config(value: int = 128, width: int = 32) -> ProjectConfig:
    return ProjectConfig(
        resolution=Resolution(width=width, height=width),
        layers=[LayerConfig(id="l1", type="solid", params={"value": value})],
        export=ExportConfig(
            formats=["png"],
            filename_template="{pattern}_{resolution}_{bitdepth}_{index}",
        ),
    )


class TestRuleLayerSummary:
    def test_empty_for_non_rule_project(self) -> None:
        summary = rule_layer_summary(_solid_config())
        assert summary["rule_layer_name"] == ""
        assert summary["patch_w"] == ""

    def test_extracts_rule_layer(self) -> None:
        patch = Patch.blank(8, 4, value=10)
        config = ProjectConfig(
            layers=[
                LayerConfig(
                    id="rule-a",
                    type="rule_tile",
                    params={
                        "patch": patch.to_dict(),
                        "tile_mode": "mirror_x",
                        "offset_pattern": "row_parity",
                        "offset_x": 3,
                        "offset_y": 0,
                        "scale": 2,
                        "rotation": 90,
                        "randomize": True,
                        "jitter_amplitude": 7,
                        "jitter_position": 1,
                    },
                )
            ]
        )
        summary = rule_layer_summary(config)
        assert summary["rule_layer_name"] == "rule-a"
        assert summary["patch_w"] == 8
        assert summary["patch_h"] == 4
        assert summary["tile_mode"] == "mirror_x"
        assert summary["offset_pattern"] == "row_parity"
        assert summary["offset_x"] == 3
        assert summary["scale"] == 2
        assert summary["rotation"] == 90
        assert summary["randomize"] == 1
        assert summary["jitter_amplitude"] == 7
        assert summary["jitter_position"] == 1


class TestManifestRow:
    def test_row_has_every_column(self) -> None:
        from app.core.export.writer import ExportResult

        result = ExportResult(
            path=Path("x.png"), format="png", bytes_written=123, elapsed_s=0.01
        )
        row = build_manifest_row(_solid_config(), result, index=1)
        for column in MANIFEST_COLUMNS:
            assert column in row, f"missing column {column}"

    def test_variant_parsed_into_parameter_columns(self) -> None:
        from app.core.export.writer import ExportResult

        result = ExportResult(
            path=Path("x.png"), format="png", bytes_written=1, elapsed_s=0.0
        )
        variant = BatchVariant(label="value=128", layer_params={"value": 128})
        row = build_manifest_row(
            _solid_config(), result, index=1, variant=variant
        )
        assert row["batch_parameter"] == "value"
        assert row["batch_value"] == "128"


class TestExpandVariants:
    def test_single_parameter_sweep(self) -> None:
        variants = expand_variants(_solid_config(), {"value": [0, 64, 128, 255]})
        assert len(variants) == 4
        assert variants[0].layer_params == {"value": 0}
        assert variants[0].label == "value=0"

    def test_two_parameter_cartesian_product(self) -> None:
        variants = expand_variants(
            _solid_config(), {"value": [0, 255], "cell_w": [4, 8]}
        )
        assert len(variants) == 4
        labels = {variant.label for variant in variants}
        assert "value=0,cell_w=4" in labels

    def test_empty_sweep_yields_one_variant(self) -> None:
        variants = expand_variants(_solid_config(), {})
        assert len(variants) == 1
        assert variants[0].label == ""


class TestWriteManifest:
    def test_roundtrip(self, tmp_path: Path) -> None:
        rows = [{"index": 1, "filename": "a.png", "format": "png"}]
        path = write_manifest(tmp_path / "manifest.csv", rows)
        with path.open(encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            read_rows = list(reader)
        assert reader.fieldnames == list(MANIFEST_COLUMNS)
        assert read_rows[0]["filename"] == "a.png"

    def test_extra_keys_ignored(self, tmp_path: Path) -> None:
        rows = [{"index": 1, "filename": "a.png", "bogus": "x"}]
        path = write_manifest(tmp_path / "m.csv", rows)
        text = path.read_text(encoding="utf-8-sig")
        assert "bogus" not in text


class TestRunBatch:
    def test_ac06_four_variants_png(self, tmp_path: Path) -> None:
        """AC-06: grey sweep 0/64/128/255 over PNG -> 4 files + manifest."""
        base = _solid_config()
        variants = expand_variants(base, {"value": [0, 64, 128, 255]})
        result = run_batch(base, variants, tmp_path / "out")

        assert len(result.files) == 4
        assert result.manifest_path is not None
        assert result.manifest_path.exists()

        with result.manifest_path.open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 4
        assert len(rows) == len(result.files)
        for row in rows:
            assert row["filename"]
            assert row["resolution_w"] == "32"
            assert row["bit_depth"] == "8"
            assert row["sha256"]

    def test_values_actually_differ(self, tmp_path: Path) -> None:
        from PIL import Image

        base = _solid_config()
        variants = expand_variants(base, {"value": [0, 128, 255]})
        result = run_batch(base, variants, tmp_path / "out")

        means: list[float] = []
        for item in result.files:
            with Image.open(item.path) as loaded:
                means.append(float(np.array(loaded).mean()))
        assert means == sorted(means)
        assert means[0] == 0.0
        assert means[-1] == 255.0

    def test_manifest_records_rule_layer(self, tmp_path: Path) -> None:
        patch = Patch.blank(4, 4, value=50)
        base = ProjectConfig(
            resolution=Resolution(width=16, height=16),
            layers=[
                LayerConfig(
                    id="rule-x",
                    type="rule_tile",
                    params={
                        "patch": patch.to_dict(),
                        "tile_mode": "mirror_y",
                        "offset_pattern": "hex",
                    },
                )
            ],
            export=ExportConfig(formats=["png"]),
        )
        result = run_batch(base, [BatchVariant(label="")], tmp_path / "out")
        assert result.manifest_path is not None

        with result.manifest_path.open(encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        assert rows[0]["rule_layer_name"] == "rule-x"
        assert rows[0]["patch_w"] == "4"
        assert rows[0]["tile_mode"] == "mirror_y"
        assert rows[0]["offset_pattern"] == "hex"

    def test_failed_variant_is_recorded_not_fatal(self, tmp_path: Path) -> None:
        base = _solid_config()
        broken = base.clone()
        broken.layers[0].type = "does_not_exist"
        result = run_batch(
            base,
            [BatchVariant(label="ok"), BatchVariant(label="broken", config=broken)],
            tmp_path / "out",
        )
        # The good variant still produced a file.
        assert len(result.files) >= 1
        assert result.errors

    def test_progress_reaches_completion(self, tmp_path: Path) -> None:
        seen: list[float] = []
        base = _solid_config()
        variants = expand_variants(base, {"value": [0, 255]})
        run_batch(
            base, variants, tmp_path / "out",
            progress=lambda fraction, _msg: seen.append(fraction),
        )
        assert seen[-1] == 1.0

    def test_cancel_raises(self, tmp_path: Path) -> None:
        from app.utils.errors import PipelineCancelled

        base = _solid_config()
        variants = expand_variants(base, {"value": [0, 1, 2]})
        with pytest.raises(PipelineCancelled):
            run_batch(base, variants, tmp_path / "out", cancel=lambda: True)

    def test_deterministic_hashes_across_runs(self, tmp_path: Path) -> None:
        base = _solid_config()
        variants = expand_variants(base, {"value": [77]})
        first = run_batch(base, variants, tmp_path / "a")
        second = run_batch(base, variants, tmp_path / "b")
        assert first.files[0].bytes_written == second.files[0].bytes_written
        import hashlib

        assert (
            hashlib.sha256(first.files[0].path.read_bytes()).hexdigest()
            == hashlib.sha256(second.files[0].path.read_bytes()).hexdigest()
        )
