"""Shared pytest fixtures (synthetic data only, no Bloomberg)."""
import pytest

from src.config import load_config


@pytest.fixture(scope="session")
def cfg() -> dict:
    """Project configuration."""
    return load_config()
