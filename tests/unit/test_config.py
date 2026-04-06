"""Test the Pydantic config loader."""

import pytest
from src.core.config import load_config
from src.core.exceptions import ConfigError
from pathlib import Path


def test_config_loads_successfully() -> None:
    """Test if config properly parses the real YAML files."""
    # Assuming tests run from project root, where config/ lives
    config_dir = Path(__file__).parent.parent.parent / "config"
    try:
        cfg = load_config(config_dir)
        assert cfg.project.name == "demand_forecasting"
        assert cfg.runtime.device in ("cpu", "cuda")
    except ConfigError:
        pytest.fail("Failed to load valid configs")
