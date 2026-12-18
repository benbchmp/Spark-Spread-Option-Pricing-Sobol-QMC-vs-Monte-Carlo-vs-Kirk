"""Tests for the EUR OIS bootstrap (synthetic quotes)."""
import numpy as np
import pandas as pd
import pytest

from src.curves import bootstrap_ois, discount_factor, tenor_to_years

QUOTES = pd.DataFrame({"Tenor": ["1W", "3M", "6M", "1Y", "18M", "2Y", "3Y", "4Y", "5Y", "7Y"],
                       "Yield": [2.0, 2.1, 2.2, 2.5, 2.6, 2.8, 3.0, 3.1, 3.2, 3.4]})
TAU = 365.0 / 360.0


def test_tenor_to_years():
    assert tenor_to_years("1W") == pytest.approx(1 / 52)
    assert tenor_to_years("18M") == pytest.approx(1.5)
    assert tenor_to_years(" 2y ") == 2.0
    with pytest.raises(ValueError):
        tenor_to_years("2D")


def test_short_end_is_zero_coupon():
    mats, dfs = bootstrap_ois(QUOTES)
    i = int(np.flatnonzero(np.isclose(mats, 1.0))[0])
    assert dfs[i] == pytest.approx(1 / (1 + 0.025 * TAU))


def test_reprices_annual_par_swaps():  # spec test 9
    mats, dfs = bootstrap_ois(QUOTES)
    for n, r in [(2, 0.028), (3, 0.030), (4, 0.031), (5, 0.032)]:
        d = [float(discount_factor(k, mats, dfs)) for k in range(1, n + 1)]
        assert r * TAU * sum(d) + d[-1] == pytest.approx(1.0, abs=1e-12)


def test_stops_at_first_missing_year_and_skips_broken_tenors():
    mats, _ = bootstrap_ois(QUOTES)
    assert mats.max() == 5.0 and 1.5 not in mats


def test_discount_factor_interpolation():
    mats, dfs = bootstrap_ois(QUOTES)
    assert float(discount_factor(0.0, mats, dfs)) == 1.0
    grid = discount_factor(np.linspace(0, 5, 50), mats, dfs)
    assert np.all(np.diff(grid) < 0)
    with pytest.raises(ValueError):
        discount_factor(6.0, mats, dfs)
