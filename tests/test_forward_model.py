"""Tests for the Black-76 and Heston forward simulators (synthetic market)."""
import dataclasses

import numpy as np
import pytest

from src.forward_model import (HestonParams, black76_dimension, black76_fixings,
                               heston_dimension, heston_fixings)
from src.market import synthetic_market


def _z(n, d, seed=0):
    return np.random.default_rng(seed).standard_normal((n, d))


@pytest.mark.parametrize("bridge", [False, True])
def test_black76_martingale(market, cfg, bridge):  # spec test 3
    f = black76_fixings(market, _z(2**16, black76_dimension(market)), bridge)
    se = f.std(axis=0, ddof=1) / np.sqrt(f.shape[0])
    assert np.all(np.abs(f.mean(axis=0) - market.forwards) < cfg["tests"]["n_sigma"] * se)


@pytest.mark.parametrize("bridge", [False, True])
def test_black76_log_covariance(market, bridge):
    M = market.n_months
    x = np.log(black76_fixings(market, _z(2**17, black76_dimension(market), 1), bridge))
    expected = market.vols[0] * market.vols[M + 3] * market.corr[0, M + 3] * market.fixing_times[0]
    assert np.cov(x[:, 0], x[:, M + 3])[0, 1] == pytest.approx(expected, rel=0.1)


def test_black76_zero_vol_returns_forwards(market):  # spec test 4
    flat = dataclasses.replace(market, vols=np.zeros_like(market.vols))
    f = black76_fixings(flat, _z(8, black76_dimension(flat)), True)
    np.testing.assert_allclose(f, np.tile(market.forwards, (8, 1)))


def test_heston_dimension():
    m = synthetic_market(n_months=3)
    assert heston_dimension(m, 4) == 4 * ((2 + 6) + (2 + 4) + (2 + 2))


def test_heston_martingale_and_mean_variance(cfg):  # spec tests 3 and 7
    m = synthetic_market(n_months=3)
    p = HestonParams(kappa=(2.0, 1.5), xi=(0.8, 0.6), steps_per_month=8)
    f, v = heston_fixings(m, p, _z(2**15, heston_dimension(m, 8), 2))
    se = f.std(axis=0, ddof=1) / np.sqrt(f.shape[0])
    assert np.all(np.abs(f.mean(axis=0) - m.forwards) < cfg["tests"]["n_sigma"] * se)
    np.testing.assert_allclose(v.mean(axis=0), 1.0, atol=0.03)


def test_heston_zero_vol_of_vol_keeps_variance_at_one():
    m = synthetic_market(n_months=2)
    p = HestonParams(kappa=(2.0, 1.5), xi=(0.0, 0.0), steps_per_month=3)
    _, v = heston_fixings(m, p, _z(16, heston_dimension(m, 3), 3))
    np.testing.assert_allclose(v, 1.0)


def test_rejects_wrong_dimension(market):
    with pytest.raises(ValueError):
        black76_fixings(market, _z(4, 7), False)
