"""Tests for the convergence protocol helpers (synthetic data only)."""
import numpy as np

from src.convergence import METHODS, loglog_slope, paths_for_target, run_convergence
from src.synthetic import synthetic_spec


def test_loglog_slope_exact():
    n = 2.0 ** np.arange(8, 15)
    assert np.isclose(loglog_slope(n, 3 * n**-0.5), -0.5)


def test_paths_for_target_interpolates_and_nan():
    n = np.array([256.0, 1024.0])
    r = np.array([0.2, 0.1])
    assert np.isclose(paths_for_target(n, r, 0.1414213562), 512.0, rtol=1e-6)
    assert np.isnan(paths_for_target(n, r, 0.01))


def test_run_convergence_smoke(cfg):
    s = synthetic_spec(cfg, n_months=cfg["tests"]["n_months_small"])
    df = run_convergence(s, cfg, log2_paths=[6, 7], n_repetitions=2)
    assert len(df) == 4 * 2 * 2 and set(df["method"]) == set(METHODS)
    assert df.groupby("method")["price"].nunique().min() > 1   # repetitions really differ
