"""Tests for the realised-variance moment estimator of kappa and xi."""
import numpy as np
import pytest

from src.heston_calibration import estimate_heston


def _returns_from_ar1(b, n_blocks, block, seed):
    """Returns whose block mean of squares equals an AR(1) series exactly (no sampling noise)."""
    rng = np.random.default_rng(seed)
    x = np.empty(n_blocks)
    x[0] = 1.0
    for t in range(1, n_blocks):
        x[t] = 1.0 + b * (x[t - 1] - 1.0) + 0.1 * rng.standard_normal()
    x = np.maximum(x, 0.05)
    return np.repeat(np.sqrt(x), block) * rng.choice([-1.0, 1.0], size=n_blocks * block)


def test_recovers_b_without_noise():  # spec test 12
    e = estimate_heston(_returns_from_ar1(0.9, 20_000, 5, 0), 5, 260.0, noise_correction=False)
    assert abs(e.b - 0.9) < 0.01
    assert e.kappa == pytest.approx(-np.log(e.b) / (5 / 260))
    assert e.xi == pytest.approx(np.sqrt(2 * e.kappa * e.var_v))
    assert e.n_blocks == 20_000 and e.kappa_se > 0 and e.xi_se > 0


def test_raises_when_not_mean_reverting():
    r = np.repeat(np.sqrt(np.tile([0.5, 1.5], 200)), 5)   # alternating: b < 0
    with pytest.raises(ValueError):
        estimate_heston(r, 5, 260.0, noise_correction=False)
