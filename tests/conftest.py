"""Shared pytest fixtures."""

from __future__ import annotations

import pytest
from app.core.config import LayerConfig, ProjectConfig, Resolution


@pytest.fixture
def base_config() -> ProjectConfig:
    return ProjectConfig(
        resolution=Resolution(width=64, height=64),
        bit_depth=8,
        color_mode="gray",
    )


@pytest.fixture
def solid_config() -> ProjectConfig:
    config = ProjectConfig(
        resolution=Resolution(width=32, height=32),
        bit_depth=8,
        color_mode="gray",
        layers=[LayerConfig(id="l1", type="solid", params={"value": 128})],
    )
    return config
