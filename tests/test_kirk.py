import numpy as np
import pytest
from scipy.stats import norm

from src.kirk import kirk_price, margrabe_price, ou_effective_moments
from src.models import OUParams, TwoFactorParams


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


def test_effective_rho_tends_to_rho_for_equal_kappas():
    p = TwoFactorParams(OUParams(3.0, 1.0), OUParams(3.0, 0.5), 0.7)
    _, _, r = ou_effective_moments(p, np.array([0.5, 3.0]))
    np.testing.assert_allclose(r, 0.7, rtol=1e-12)


def test_effective_rho_zero_at_zero_maturity():
    p = TwoFactorParams(OUParams(3.0, 1.0), OUParams(2.0, 0.5), 0.7)
    vp, vg, r = ou_effective_moments(p, np.array([0.0]))
    assert vp[0] == 0.0 and vg[0] == 0.0 and r[0] == 0.0
