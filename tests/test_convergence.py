"""Tests for the convergence protocol helpers (synthetic market)."""
import numpy as np
import pandas as pd

from src.convergence import loglog_slope, paths_for_target, run_convergence, summarize
from src.market import synthetic_market
from src.pricer import PricingCase


def test_loglog_slope_exact():
    n = 2.0 ** np.arange(8, 15)
    assert np.isclose(loglog_slope(n, 3 * n**-0.5), -0.5)


def test_paths_for_target_interpolates_and_nan():
    n, r = np.array([256.0, 1024.0]), np.array([0.2, 0.1])
    assert np.isclose(paths_for_target(n, r, 0.1414213562), 512.0, rtol=1e-6)
    assert np.isnan(paths_for_target(n, r, 0.01))


def test_run_convergence_smoke(cfg):
    case = PricingCase(synthetic_market(n_months=2), 3.0)
    methods = ("mc", "mc_antithetic", "qmc", "qmc_bridge")
    df = run_convergence(case, cfg, [6, 7], 2, methods, 7, ("strip", "asian_call"))
    assert len(df) == 4 * 2 * 2 * 2 and set(df["product"]) == {"strip", "asian_call"}
    assert (df.groupby(["product", "method"])["price"].nunique() == 4).all()


def _hand_runs() -> pd.DataFrame:
    rows = [("mc", 8, 256, r, "strip", 100 + d, 1.0) for r, d in enumerate([0.2, -0.2])]
    rows += [("mc", 10, 1024, r, "strip", 100 + d, 4.0) for r, d in enumerate([0.1, -0.1])]
    return pd.DataFrame(rows, columns=["method", "log2_n", "n_paths", "rep", "product", "price", "seconds"])


def test_summarize_hand_built():
    out = summarize(_hand_runs(), {"strip": 100.0}, target=0.1414213562)
    assert np.allclose(out["rmse"], [0.2, 0.1]) and np.allclose(out["slope"], -0.5)
    assert np.allclose(out["n_for_target"], 512.0, rtol=1e-6)
    assert np.allclose(out["seconds_for_target"], 2.0, rtol=1e-6)
    assert (out["product"] == "strip").all()
