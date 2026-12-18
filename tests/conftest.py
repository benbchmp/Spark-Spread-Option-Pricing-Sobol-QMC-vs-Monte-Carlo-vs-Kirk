"""Shared pytest fixtures (synthetic data only, never the workbook)."""
import pytest

from src.config import load_config
from src.market import synthetic_market


@pytest.fixture(scope="session")
def cfg() -> dict:
    """Project configuration."""
    return load_config()


@pytest.fixture(scope="session")
def market(cfg):
    """Small synthetic market (n_months_small months)."""
    return synthetic_market(n_months=cfg["tests"]["n_months_small"])
