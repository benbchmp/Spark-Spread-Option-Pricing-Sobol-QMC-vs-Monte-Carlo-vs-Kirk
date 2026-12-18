"""Tests for returns, correlation repair, augmented matrix and per-month Cholesky blocks."""
import numpy as np
import pandas as pd

from src.correlation import (augmented_correlation, correlation_matrix, log_returns,
                             min_eigenvalue, monthly_cholesky_blocks, repair_correlation)


def test_log_returns_drop_incomplete_dates():
    p = pd.DataFrame({"a": [1.0, 2.0, np.nan, 4.0], "b": [1.0, 1.0, 1.0, 2.0]})
    r = log_returns(p)
    assert len(r) == 2 and np.isclose(r["a"].iloc[0], np.log(2.0))


def test_correlation_matrix_matches_numpy():
    r = pd.DataFrame(np.random.default_rng(0).standard_normal((300, 4)))
    c = correlation_matrix(r)
    np.testing.assert_allclose(c, np.corrcoef(r.to_numpy(), rowvar=False), atol=1e-12)
    assert np.all(np.diag(c) == 1.0) and np.array_equal(c, c.T)


def test_repair_returns_unit_diagonal_pd():  # spec test 11
    bad = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
    assert min_eigenvalue(bad) < 0
    good = repair_correlation(bad)
    assert min_eigenvalue(good) > 0 and np.allclose(np.diag(good), 1.0)


def test_augmented_layout():
    a = augmented_correlation(np.eye(4), n_power=2, rho_vol=0.3, leverage=(0.1, -0.2))
    assert a.shape == (6, 6) and a[0, 1] == 0.3
    assert np.all(a[0, 2:4] == 0.1) and np.all(a[0, 4:] == 0) and np.all(a[1, 4:] == -0.2)


def test_monthly_blocks_reproduce_submatrices():  # spec test 11
    rng = np.random.default_rng(1)
    x = rng.standard_normal((500, 6))
    aug = augmented_correlation(np.corrcoef(x, rowvar=False), n_power=3)
    blocks = monthly_cholesky_blocks(aug, n_months=3)
    alive, L = blocks[1]
    assert list(alive) == [1, 2, 4, 5]
    idx = np.r_[0, 1, 2 + alive]
    np.testing.assert_allclose(L @ L.T, aug[np.ix_(idx, idx)], atol=1e-12)
