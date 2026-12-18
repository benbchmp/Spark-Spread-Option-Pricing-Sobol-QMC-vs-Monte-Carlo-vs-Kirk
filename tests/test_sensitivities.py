"""Test for the Kirk validity grid (synthetic market)."""
from src.market import synthetic_market
from src.run_sensitivities import kirk_validity_grid


def test_kirk_grid_zero_strike_is_exact(cfg):
    m = synthetic_market(n_months=14)
    g = kirk_validity_grid(m, cfg)
    assert len(g) == 4 * 4 * 3
    assert (g.loc[g["strike"] == 0.0, "rel_error"].abs() < 1e-10).all()
