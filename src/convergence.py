"""Convergence protocol (Q2): RMSE vs an RQMC reference, log-log slopes, time to accuracy.

Run: python -m src.convergence [black76|heston|all]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.figures import AXIS, BLUE, GOLD, GREEN, ORANGE, RED, save, style_axes
from src.market import build_market
from src.mc import price_mc
from src.pricer import PricingCase, heston_params_from_cfg
from src.qmc import price_qmc
from src.result import PriceResult

METHODS = ("mc", "mc_antithetic", "qmc", "qmc_bridge")
COLORS = {"mc": BLUE, "mc_antithetic": ORANGE, "qmc": GREEN, "qmc_bridge": GOLD}
LABELS = {"mc": "MC", "mc_antithetic": "MC antithétique", "qmc": "QMC Sobol",
          "qmc_bridge": "QMC Sobol + pont brownien"}
PRODUCT_LABELS = {"strip": "strip de 24 options mensuelles", "asian_call": "call asiatique"}
MODEL_LABELS = {"black76": "Black-76", "heston": "Heston"}


def price_with(method: str, case: PricingCase, n_paths: int, seed, cfg: dict,
               batch_log2: int) -> PriceResult:
    """Price every value column with one of METHODS (seed: int or SeedSequence)."""
    if method in ("mc", "mc_antithetic"):
        return price_mc(case, n_paths, seed, method == "mc_antithetic", batch_log2)
    if method in ("qmc", "qmc_bridge"):
        return price_qmc(case, n_paths, seed, method == "qmc_bridge", batch_log2, cfg["qmc"]["clip_eps"])
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


def run_convergence(case: PricingCase, cfg: dict, log2_paths, n_repetitions: int, methods,
                    batch_log2: int, products) -> pd.DataFrame:
    """Every method x N x repetition; repetition r uses child r of SeedSequence(simulation.seed)
    for MC methods and of SeedSequence(qmc.seed) for QMC methods (same child at every N)."""
    cols = case.columns()
    idx = {p: cols.index(p) for p in products}
    rows = []
    for method in methods:
        key = "simulation" if method.startswith("mc") else "qmc"
        children = np.random.SeedSequence(cfg[key]["seed"]).spawn(n_repetitions)
        for m in log2_paths:
            for rep, child in enumerate(children):
                res = price_with(method, case, 2**m, child, cfg, batch_log2)
                rows += [(method, m, 2**m, rep, p, float(res.price[i]), res.seconds) for p, i in idx.items()]
    return pd.DataFrame(rows, columns=["method", "log2_n", "n_paths", "rep", "product", "price", "seconds"])


def loglog_slope(n_paths: np.ndarray, rmse: np.ndarray) -> float:
    """OLS slope of log(rmse) on log(n)."""
    return float(np.polyfit(np.log(n_paths), np.log(rmse), 1)[0])


def paths_for_target(n_paths: np.ndarray, rmse: np.ndarray, target: float) -> float:
    """N at the first crossing of rmse <= target (log-log interpolation); nan if never."""
    hit = np.flatnonzero(rmse <= target)
    if hit.size == 0:
        return float("nan")
    i = int(hit[0])
    if i == 0:
        return float(n_paths[0])
    x0, x1 = np.log(n_paths[i - 1]), np.log(n_paths[i])
    y0, y1 = np.log(rmse[i - 1]), np.log(rmse[i])
    return float(np.exp(x0 + (np.log(target) - y0) * (x1 - x0) / (y1 - y0)))


def _summarize_one(runs: pd.DataFrame, reference: float, target: float) -> pd.DataFrame:
    runs = runs.assign(sq=(runs["price"] - reference) ** 2)
    g = runs.groupby(["method", "n_paths"], as_index=False).agg(
        log2_n=("log2_n", "first"), rmse=("sq", lambda s: float(np.sqrt(s.mean()))),
        mean_seconds=("seconds", "mean"))
    g["rmse_x_time"] = g["rmse"] * g["mean_seconds"]
    extra = []
    for method, d in g.groupby("method"):
        d = d.sort_values("n_paths")
        n, r, t = d["n_paths"].to_numpy(float), d["rmse"].to_numpy(), d["mean_seconds"].to_numpy()
        n_t = paths_for_target(n, r, target)
        sec = float(np.exp(np.interp(np.log(n_t), np.log(n), np.log(t)))) if np.isfinite(n_t) else float("nan")
        extra.append((method, loglog_slope(n, r), n_t, sec))
    extra = pd.DataFrame(extra, columns=["method", "slope", "n_for_target", "seconds_for_target"])
    out = g.merge(extra, on="method")
    out["method"] = pd.Categorical(out["method"], categories=METHODS, ordered=True)
    return out.sort_values(["method", "n_paths"]).reset_index(drop=True)


def summarize(runs: pd.DataFrame, reference: dict, target: float) -> pd.DataFrame:
    """Per product x method x N: rmse, mean_seconds, rmse_x_time, slope, n/seconds for target."""
    parts = []
    for product, d in runs.groupby("product", sort=False):
        s = _summarize_one(d, reference[product], target)
        s.insert(0, "product", product)
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


def _plot(summary: pd.DataFrame, xcol: str, path: Path, dpi: int, target: float, title: str,
          xlabel: str, guide: bool) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor="white")
    for method in METHODS:
        d = summary[summary["method"] == method]
        if d.empty:
            continue
        ax.plot(d[xcol], d["rmse"], color=COLORS[method], lw=2, marker="o", ms=7,
                label=f"{LABELS[method]} (pente {d['slope'].iloc[0]:.2f})")
    if guide:
        first = summary[summary["method"] == summary["method"].iloc[0]]
        n = first["n_paths"].to_numpy(float)
        ax.plot(n, first["rmse"].iloc[0] * (n / n[0]) ** -0.5, "--", color=AXIS, lw=1.5, label="guide $N^{-1/2}$")
    ax.axhline(target, color=RED, lw=1.5, ls=":", label=f"cible {target} €/MWh")
    ax.set(xscale="log", yscale="log", xlabel=xlabel, ylabel="RMSE vs référence (€/MWh)", title=title)
    style_axes(ax)
    ax.legend(frameon=False)
    save(fig, path, dpi)


def run_protocol(case: PricingCase, cfg: dict, section: str, out_tables: Path, out_figures: Path) -> pd.DataFrame:
    """Reference, runs, summary, 2 tables and 2 figures per product for one model section."""
    c, conv = cfg["convergence"][section], cfg["convergence"]
    products, target, dpi = tuple(conv["products"]), conv["rmse_target_eur_mwh"], cfg["outputs"]["dpi"]
    ref = price_qmc(case, 2 ** c["reference_log2_paths"], cfg["qmc"]["reference_seed"],
                    c["reference_bridge"], c["batch_log2"], cfg["qmc"]["clip_eps"], c["reference_n_scrambles"])
    cols = case.columns()
    reference = {p: float(ref.price[cols.index(p)]) for p in products}
    runs = run_convergence(case, cfg, range(c["log2_paths_min"], c["log2_paths_max"] + 1),
                           c["n_repetitions"], tuple(c["methods"]), c["batch_log2"], products)
    summary = summarize(runs, reference, target)
    summary["reference"] = summary["product"].map(reference)
    summary["reference_stderr"] = summary["product"].map({p: float(ref.stderr[cols.index(p)]) for p in products})
    runs.to_csv(out_tables / f"convergence_{section}.csv", index=False)
    summary.to_csv(out_tables / f"convergence_summary_{section}.csv", index=False)
    pre = c["figure_prefix"]
    for p in products:
        s = summary[summary["product"] == p]
        name = f"{MODEL_LABELS[section]}, {PRODUCT_LABELS[p]}"
        _plot(s, "n_paths", out_figures / f"fig3{pre}_convergence_{section}_{p}.png", dpi, target,
              f"Convergence — {name}", "Nombre de chemins N", True)
        _plot(s, "mean_seconds", out_figures / f"fig4{pre}_time_to_accuracy_{section}_{p}.png", dpi, target,
              f"Temps pour une précision donnée — {name}", "Temps CPU moyen (s)", False)
    print(summary.drop_duplicates(["product", "method"])[
        ["product", "method", "slope", "n_for_target", "seconds_for_target"]].to_string(index=False))
    return summary


def main() -> None:
    cfg = load_config()
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    market, _ = build_market(cfg)
    k = cfg["product"]["strike_eur_mwh"]
    cases = {"black76": PricingCase(market, k),
             "heston": PricingCase(market, k, "heston", heston_params_from_cfg(cfg))}
    tables, figures = Path(cfg["outputs"]["tables_dir"]), Path(cfg["outputs"]["figures_dir"])
    for section in (cases if which == "all" else [which]):
        run_protocol(cases[section], cfg, section, tables, figures)


if __name__ == "__main__":
    main()
