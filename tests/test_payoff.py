"""Tests for the strip product, grid, synthetic market and pathwise values."""
import numpy as np
import pytest

from src.models import simulate_factors
from src.payoff import kirk_strip, prices_from_factors, strip_values
from src.synthetic import synthetic_spec


def test_n_steps_and_month_mapping(cfg):
    s = synthetic_spec(cfg)
    assert s.n_steps == 156
    m = s.month_of_step
    assert m[0] == 0 and m[-1] == 35 and np.all(np.diff(m) >= 0)
    assert set(np.bincount(m)) <= {4, 5}
    assert np.isclose(s.maturities[-1], 3.0)


def test_non_integer_grid_raises(cfg):
    with pytest.raises(ValueError):
        synthetic_spec(cfg, n_months=5).n_steps


def test_simulated_prices_match_forwards(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    z = np.random.default_rng(1).standard_normal((200_000, s.n_steps, 2))
    S = prices_from_factors(s, simulate_factors(s.params, s.dt, z))
    np.testing.assert_allclose(S[:, -1].mean(axis=0), s.forwards[-1], rtol=0.01)


def test_zero_vol_gives_intrinsic_strip(cfg):
    s = synthetic_spec(cfg, sigma_scale=0.0)
    z = np.random.default_rng(2).standard_normal((16, s.n_steps, 2))
    intrinsic = s.discount_factors * np.maximum(
        s.forwards[:, 0] - s.heat_rate * s.forwards[:, 1] - s.strike, 0)
    np.testing.assert_allclose(strip_values(s, z), intrinsic.sum(), rtol=1e-12)
    np.testing.assert_allclose(kirk_strip(s), intrinsic, rtol=1e-12)


def test_month_mapping_exact_values(cfg):
    s = synthetic_spec(cfg)
    m = s.month_of_step
    assert np.bincount(m)[0] == 4 and m[3] == 0 and m[4] == 1
    assert s.maturities[0] == 4 / 52
    assert s.month_end_steps[0] == 4 and s.month_end_steps[-1] == 156
