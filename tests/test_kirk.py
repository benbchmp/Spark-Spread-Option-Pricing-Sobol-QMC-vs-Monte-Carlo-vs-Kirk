import numpy as np
import pytest
from scipy.stats import norm

from src.kirk import kirk_price, margrabe_price


def test_kirk_zero_strike_equals_margrabe():  # mandatory test 1
    f_p = np.array([90.0, 50.0]); f_g = np.array([35.0, 30.0]); H = 2.0
    vp = np.array([0.1, 0.3]); vg = np.array([0.05, 0.2])
    rho = np.array([0.5, 0.9]); df = np.array([0.98, 0.95])
    np.testing.assert_allclose(kirk_price(f_p, f_g, H, 0.0, vp, vg, rho, df),
                               margrabe_price(f_p, H * f_g, vp, vg, rho, df), rtol=1e-12)


def test_margrabe_known_value():
    expected = 100 * (2 * norm.cdf(np.sqrt(0.08) / 2) - 1)
    assert np.isclose(margrabe_price(100.0, 100.0, 0.04, 0.04, 0.0, 1.0), expected, rtol=1e-12)


def test_kirk_zero_variance_is_intrinsic():
    assert np.isclose(kirk_price(90.0, 35.0, 2.0, 3.0, 0.0, 0.0, 0.5, 0.9), 0.9 * 17.0)


def test_kirk_rejects_nonpositive_effective_strike():
    with pytest.raises(ValueError):
        kirk_price(90.0, 35.0, 2.0, -80.0, 0.1, 0.1, 0.5, 1.0)

