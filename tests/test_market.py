"""Tests for the Market container and the synthetic market used by all other tests."""
import dataclasses

import numpy as np
import pytest

from src.market import Market, synthetic_market


def test_synthetic_market_shapes_and_correlation():
    m = synthetic_market(n_months=4, rho_pg=0.6)
    assert m.n_months == 4 and m.forwards.shape == (8,) and m.corr.shape == (8, 8)
    assert np.all(np.linalg.eigvalsh(m.corr) > 0)
    assert all(np.isclose(m.corr[i, 4 + i], 0.6) for i in range(4))


def test_market_rejects_inconsistent_inputs():
    m = synthetic_market(n_months=3)
    with pytest.raises(ValueError):
        dataclasses.replace(m, forwards=m.forwards[:5])
    with pytest.raises(ValueError):
        dataclasses.replace(m, fixing_times=m.fixing_times[::-1])
