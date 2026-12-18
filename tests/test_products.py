"""Tests for payoffs, Kirk strip and the Gauss-Hermite spread-option reference."""
import numpy as np
import pytest

from src.kirk import kirk_price, margrabe_price
from src.products import (PRODUCTS, asian_forward_value, kirk_strip, product_values,
                          spread_option_quadrature, value_columns)


def test_columns(market):
    cols = value_columns(market.n_months)
    assert cols[:3] == list(PRODUCTS) and cols[-1] == f"month_{market.n_months:02d}"


def test_intrinsic_at_forwards(market):  # spec test 4
    v = product_values(market, market.forwards[None, :], strike=3.0)
    ss = 100.0 - 2.0 * 40.0
    assert v[0, 0] == pytest.approx(np.sum(market.discount_factors * (ss - 3.0)))
    assert v[0, 1] == pytest.approx(market.discount_factors[-1] * (ss - 3.0)) and v[0, 2] == 0.0
    np.testing.assert_allclose(v[0, 3:], market.discount_factors * (ss - 3.0))


def test_asian_put_call_parity_pathwise(market):  # spec test 8
    f = market.forwards * np.exp(0.3 * np.random.default_rng(0).standard_normal((1000, 2 * market.n_months)))
    v = product_values(market, f, strike=20.0)
    M = market.n_months
    avg = (f[:, :M] - market.heat_rate * f[:, M:]).mean(axis=1)
    np.testing.assert_allclose(v[:, 1] - v[:, 2], market.discount_factors[-1] * (avg - 20.0), atol=1e-10)
    assert asian_forward_value(market, 20.0) == pytest.approx(market.discount_factors[-1] * (20.0 - 20.0))


def test_kirk_strip_zero_strike_is_margrabe(market):
    M = market.n_months
    T = market.fixing_times
    expected = margrabe_price(market.forwards[:M], market.heat_rate * market.forwards[M:],
                              market.vols[:M]**2 * T, market.vols[M:]**2 * T,
                              np.diag(market.corr[:M, M:]), market.discount_factors)
    np.testing.assert_allclose(kirk_strip(market, 0.0), expected, rtol=1e-12)


def test_quadrature_equals_margrabe_at_zero_strike():  # spec test 1
    q = spread_option_quadrature(150.0, 66.0, 2.11, 0.0, 0.06, 0.2, 0.56, 0.95)
    assert q == pytest.approx(float(margrabe_price(150.0, 2.11 * 66.0, 0.06, 0.2, 0.56, 0.95)), rel=1e-12)


def test_kirk_close_to_quadrature_for_small_strike():
    args = (150.16, 65.96, 2.11, 3.0, 0.237**2 * 1.05, 0.437**2 * 1.05, 0.9, 0.97)
    assert float(kirk_price(*args)) == pytest.approx(spread_option_quadrature(*args), rel=1e-2)
