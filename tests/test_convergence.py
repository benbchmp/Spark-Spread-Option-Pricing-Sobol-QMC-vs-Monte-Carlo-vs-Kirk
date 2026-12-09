"""Tests for the convergence protocol helpers (synthetic data only)."""
import numpy as np
import pandas as pd

from src.convergence import METHODS, loglog_slope, paths_for_target, run_convergence, summarize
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
    assert (df.groupby("method")["price"].nunique() == 2 * 2).all()   # every price distinct


def _hand_runs() -> pd.DataFrame:
    """Reference 100; deviations +/-0.2 at N=256 and +/-0.1 at N=1024; 1 s and 4 s."""
    rows = [("mc", 8, 256, r, 100 + d, 1.0) for r, d in enumerate([0.2, -0.2])]
    rows += [("mc", 10, 1024, r, 100 + d, 4.0) for r, d in enumerate([0.1, -0.1])]
    return pd.DataFrame(rows, columns=["method", "log2_n", "n_paths", "rep", "price", "seconds"])


def test_summarize_hand_built():
    out = summarize(_hand_runs(), reference=100.0, target=0.1414213562)
    assert np.allclose(out["rmse"], [0.2, 0.1])
    assert np.allclose(out["rmse_x_time"], [0.2, 0.4])
    assert np.allclose(out["slope"], -0.5)
    assert np.allclose(out["n_for_target"], 512.0, rtol=1e-6)
    assert np.allclose(out["seconds_for_target"], 2.0, rtol=1e-6)   # geometric mean of 1 and 4


def test_summarize_unreachable_target_gives_nan():
    out = summarize(_hand_runs(), reference=100.0, target=0.01)
    assert out["n_for_target"].isna().all() and out["seconds_for_target"].isna().all()
