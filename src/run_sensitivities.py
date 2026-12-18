"""Q3: Kirk error vs exact quadrature over (K, rho, T); Heston sensitivity to kappa and xi.

Run: python -m src.run_sensitivities
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import load_config
from src.figures import plot_kirk_validity
from src.kirk import kirk_price
from src.market import Market, build_market
from src.pricer import PricingCase, heston_params_from_cfg
from src.products import PRODUCTS, spread_option_quadrature
from src.qmc import price_qmc


def kirk_validity_grid(market: Market, cfg: dict) -> pd.DataFrame:
    """Kirk vs quadrature for the representative month's forwards and vols, DF = 1."""
    s, M = cfg["sensitivities"], market.n_months
    i = s["kirk_month_index"]
    fp, fg = market.forwards[i], market.forwards[M + i]
    sp, sg, h = market.vols[i], market.vols[M + i], market.heat_rate
    rows = []
    for t in s["maturity_years"]:
        for rho in s["rho"]:
            for k in s["strike"]:
                exact = spread_option_quadrature(fp, fg, h, k, sp**2 * t, sg**2 * t, rho, 1.0)
                kirk = float(kirk_price(fp, fg, h, k, sp**2 * t, sg**2 * t, rho, 1.0))
                rows.append({"maturity": t, "rho": rho, "strike": k, "exact": exact, "kirk": kirk,
                             "abs_error": kirk - exact, "rel_error": (kirk - exact) / exact})
    return pd.DataFrame(rows)


def heston_sensitivity(market: Market, cfg: dict) -> pd.DataFrame:
    """Products under Heston with xi (both markets) and kappa (both markets) scaled."""
    s, k = cfg["sensitivities"], cfg["product"]["strike_eur_mwh"]
    grid = [("xi", m, heston_params_from_cfg(cfg, xi_mult=m)) for m in s["xi_multiplier"]]
    grid += [("kappa", m, heston_params_from_cfg(cfg, kappa_mult=m)) for m in s["kappa_multiplier"]]
    rows = []
    for param, mult, params in grid:
        case = PricingCase(market, k, "heston", params)
        res = price_qmc(case, 2 ** s["heston_log2_paths"], cfg["qmc"]["seed"], False,
                        cfg["convergence"]["heston"]["batch_log2"], cfg["qmc"]["clip_eps"],
                        s["heston_n_scrambles"])
        cols = case.columns()
        row = {"parameter": param, "multiplier": mult}
        for p in PRODUCTS:
            row[p], row[f"{p}_stderr"] = res.price[cols.index(p)], res.stderr[cols.index(p)]
        rows.append(row)
        print(row)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config()
    tables, figures = Path(cfg["outputs"]["tables_dir"]), Path(cfg["outputs"]["figures_dir"])
    market, _ = build_market(cfg)
    grid = kirk_validity_grid(market, cfg)
    grid.to_csv(tables / "kirk_validity.csv", index=False)
    plot_kirk_validity(grid, figures / "fig5_kirk_error.png", cfg["outputs"]["dpi"])
    print(grid.pivot_table(index=["maturity", "rho"], columns="strike", values="rel_error").round(4))
    heston_sensitivity(market, cfg).to_csv(tables / "heston_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
