"""Q1: strip and Asian prices (Black-76, Heston), Kirk strip, calibration report, Drive check.

Run: python -m src.run_pricing
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.figures import plot_forward_curves, plot_simulated_spreads
from src.heston_calibration import estimate_heston
from src.market import Market, build_market
from src.pricer import PricingCase, heston_params_from_cfg
from src.products import PRODUCTS, asian_forward_value, kirk_strip
from src.qmc import price_qmc
from src.result import PriceResult


def calibrate(info: dict, cfg: dict) -> pd.DataFrame:
    """Indicative kappa, xi per market from the front contract (status column if not identified)."""
    c, table, rows = cfg["heston"]["calibration"], info["contracts"], []
    for name, ticker in (("power", table["power_ticker"].iloc[0]), ("gas", table["gas_ticker"].iloc[0])):
        row = {"market": name, "contract": ticker}
        try:
            e = estimate_heston(info["returns"][ticker].to_numpy(), c["block_days"],
                                c["trading_days_per_year"], c["noise_correction"])
            row.update(dataclasses.asdict(e), feller=bool(2 * e.kappa >= e.xi**2), status="ok")
        except ValueError as err:
            row["status"] = f"not identified: {err}"
        rows.append(row)
    return pd.DataFrame(rows)


def model_cases(market: Market, cfg: dict, calib: pd.DataFrame) -> dict[str, PricingCase]:
    """black76, heston_drive (config) and heston_estimated (if both markets were identified)."""
    k, base = cfg["product"]["strike_eur_mwh"], heston_params_from_cfg(cfg)
    cases = {"black76": PricingCase(market, k), "heston_drive": PricingCase(market, k, "heston", base)}
    if (calib["status"] == "ok").all():
        est = dataclasses.replace(base, kappa=tuple(calib["kappa"]), xi=tuple(calib["xi"]))
        cases["heston_estimated"] = PricingCase(market, k, "heston", est)
    return cases


def price_case(case: PricingCase, cfg: dict, seed=None, log2=None, scrambles=None) -> PriceResult:
    """RQMC price: Black-76 with bridge, Heston without; sizes from the pricing section."""
    p, black = cfg["pricing"], case.model == "black76"
    log2 = log2 or (p["log2_paths"] if black else p["heston_log2_paths"])
    scrambles = scrambles or (p["n_scrambles"] if black else p["heston_n_scrambles"])
    batch = cfg["convergence"]["black76" if black else "heston"]["batch_log2"]
    return price_qmc(case, 2**log2, cfg["qmc"]["seed"] if seed is None else seed, black, batch,
                     cfg["qmc"]["clip_eps"], scrambles)


def summary_table(market: Market, cases: dict, results: dict, strike: float) -> pd.DataFrame:
    """One row per model x product, plus Kirk strip and Asian parity check."""
    fwd, rows = asian_forward_value(market, strike), []
    for name, res in results.items():
        cols = cases[name].columns()
        for p in PRODUCTS:
            i = cols.index(p)
            rows.append({"model": name, "product": p, "price": res.price[i], "stderr": res.stderr[i],
                         "n_paths": res.n_paths, "seconds": res.seconds})
        gap = res.price[cols.index("asian_call")] - res.price[cols.index("asian_put")] - fwd
        rows.append({"model": name, "product": "asian_parity_gap", "price": gap})
    rows.append({"model": "kirk", "product": "strip", "price": float(kirk_strip(market, strike).sum())})
    rows.append({"model": "forward", "product": "asian_call_minus_put", "price": fwd})
    return pd.DataFrame(rows)


def monthly_table(market: Market, cases: dict, results: dict, strike: float) -> pd.DataFrame:
    """Per month: T, DF, rho_i, Kirk and simulated price of each monthly option (no raw quotes)."""
    M = market.n_months
    out = pd.DataFrame({"month": market.labels, "maturity": market.fixing_times,
                        "discount_factor": market.discount_factors,
                        "rho_pg": np.diag(market.corr[:M, M:]), "kirk": kirk_strip(market, strike)})
    for name, res in results.items():
        cols = cases[name].columns()
        idx = [cols.index(f"month_{i + 1:02d}") for i in range(M)]
        out[name], out[f"{name}_stderr"] = res.price[idx], res.stderr[idx]
    out["black76_minus_kirk"] = out["black76"] - out["kirk"]
    return out


def drive_check(cases: dict, results: dict, cfg: dict) -> pd.DataFrame:
    """Reproduce the Drive v3 numbers: Heston placeholders, 2^16 Sobol points, one scramble."""
    d = cfg["drive_check"]
    res = price_case(cases["heston_drive"], cfg, seed=d["seed"], log2=d["log2_paths"], scrambles=1)
    cols = cases["heston_drive"].columns()
    b76 = results["black76"].price[cols.index("asian_call")]
    rows = [("heston_call", res.price[cols.index("asian_call")], d["call"], d["tol_call"]),
            ("heston_put", res.price[cols.index("asian_put")], d["put"], d["tol_put"]),
            ("black76_call", b76, d["black76_call"], d["tol_call"])]
    df = pd.DataFrame(rows, columns=["quantity", "ours", "drive_v3", "tolerance"])
    df["diff"] = df["ours"] - df["drive_v3"]
    df["pass"] = df["diff"].abs() <= df["tolerance"]
    return df


def main() -> None:
    cfg = load_config()
    tables, figures, cache = (Path(cfg["outputs"][k]) for k in ("tables_dir", "figures_dir", "cache_dir"))
    for folder in (tables, figures, cache):
        folder.mkdir(parents=True, exist_ok=True)
    dpi, strike = cfg["outputs"]["dpi"], cfg["product"]["strike_eur_mwh"]
    market, info = build_market(cfg)
    info["contracts"].to_csv(cache / "market_inputs.csv", index=False)       # raw quotes: cache only
    calib = calibrate(info, cfg)
    calib.to_csv(tables / "heston_calibration.csv", index=False)
    print(calib.to_string(index=False))
    cases = model_cases(market, cfg, calib)
    results = {}
    for name, case in cases.items():
        results[name] = price_case(case, cfg)
        print(f"{name}: {results[name].seconds:.0f} s")
    summary = summary_table(market, cases, results, strike)
    summary.to_csv(tables / "pricing_summary.csv", index=False)
    monthly_table(market, cases, results, strike).to_csv(tables / "pricing_monthly.csv", index=False)
    check = drive_check(cases, results, cfg)
    check.to_csv(tables / "drive_check.csv", index=False)
    print(summary.to_string(index=False))
    print(check.to_string(index=False))
    plot_forward_curves(market, figures / "fig2_forward_curves.png", dpi)
    n = 2 ** cfg["pricing"]["figure_log2_paths"]
    rng = np.random.default_rng(cfg["simulation"]["seed"])
    sims = {"Black-76": cases["black76"].fixings(rng.standard_normal((n, cases["black76"].dimension())), False),
            "Heston (κ, ξ du Drive)": cases["heston_drive"].fixings(
                rng.standard_normal((n, cases["heston_drive"].dimension())), False)}
    plot_simulated_spreads(market, sims, figures / "fig2b_simulated_spreads.png", dpi)


if __name__ == "__main__":
    main()
