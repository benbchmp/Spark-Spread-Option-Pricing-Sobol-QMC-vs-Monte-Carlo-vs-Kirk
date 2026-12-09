"""Convergence protocol: RMSE vs a QMC reference, log-log slopes, time-to-accuracy (CLAUDE.md s.8)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import load_config
from src.mc import price_mc
from src.payoff import PriceResult, StripSpec, kirk_strip
from src.qmc import price_qmc
from src.synthetic import synthetic_spec

METHODS = ("mc", "mc_antithetic", "qmc", "qmc_bridge")
COLORS = {"mc": "#257de0", "mc_antithetic": "#f47230", "qmc": "#00b894", "qmc_bridge": "#f2a600"}
LABELS = {"mc": "MC", "mc_antithetic": "MC antithétique", "qmc": "QMC Sobol",
          "qmc_bridge": "QMC Sobol + pont brownien"}
GRID, AXIS = "#e6e6e6", "#8a8a8a"


def price_with(method: str, spec: StripSpec, n_paths: int, seed, cfg: dict) -> PriceResult:
    """Price the strip with one of METHODS (seed: int or SeedSequence)."""
    batch = cfg["simulation"]["batch_log2"]
    if method in ("mc", "mc_antithetic"):
        return price_mc(spec, n_paths, seed, antithetic=method == "mc_antithetic", batch_log2=batch)
    if method in ("qmc", "qmc_bridge"):
        return price_qmc(spec, n_paths, seed, bridge=method == "qmc_bridge", batch_log2=batch,
                         clip_eps=cfg["qmc"]["clip_eps"])
    raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")


def reference_price(spec: StripSpec, cfg: dict) -> PriceResult:
    """Reference: QMC + bridge, 2**reference_log2_paths points, mean of independent scrambles."""
    c = cfg["convergence"]
    return price_qmc(spec, 2 ** c["reference_log2_paths"], cfg["qmc"]["seed"], bridge=True,
                     batch_log2=cfg["simulation"]["batch_log2"], clip_eps=cfg["qmc"]["clip_eps"],
                     n_scrambles=c["reference_n_scrambles"])


def run_convergence(spec: StripSpec, cfg: dict, log2_paths: list[int],
                    n_repetitions: int) -> pd.DataFrame:
    """Price every method at every N, n_repetitions independent times (one seed child each).

    Seed pairing: repetition r uses the r-th child of SeedSequence(simulation.seed) for both
    mc and mc_antithetic, and the r-th child of SeedSequence(qmc.seed) for both qmc and
    qmc_bridge (common random numbers within each family, for paired comparison). The same
    child is reused at every N. The two families are not claimed to be independent of each
    other: they are independent only if the two config seeds differ.
    """
    rows = []
    for method in METHODS:
        key = "simulation" if method.startswith("mc") else "qmc"
        children = np.random.SeedSequence(cfg[key]["seed"]).spawn(n_repetitions)
        for m in log2_paths:
            for rep, child in enumerate(children):
                res = price_with(method, spec, 2 ** m, child, cfg)
                rows.append((method, m, 2 ** m, rep, res.price, res.seconds))
    return pd.DataFrame(rows, columns=["method", "log2_n", "n_paths", "rep", "price", "seconds"])


def loglog_slope(n_paths: np.ndarray, rmse: np.ndarray) -> float:
    """OLS slope of log(rmse) on log(n)."""
    return float(np.polyfit(np.log(n_paths), np.log(rmse), 1)[0])


def paths_for_target(n_paths: np.ndarray, rmse: np.ndarray, target: float) -> float:
    """N at the first crossing of rmse <= target (log-log linear interpolation); nan if never."""
    hit = np.flatnonzero(rmse <= target)
    if hit.size == 0:
        return float("nan")
    i = int(hit[0])
    if i == 0:
        return float(n_paths[0])
    x0, x1 = np.log(n_paths[i - 1]), np.log(n_paths[i])
    y0, y1 = np.log(rmse[i - 1]), np.log(rmse[i])
    return float(np.exp(x0 + (np.log(target) - y0) * (x1 - x0) / (y1 - y0)))


def summarize(runs: pd.DataFrame, reference: float, target: float) -> pd.DataFrame:
    """Per method x N: rmse, mean_seconds, rmse_x_time; per method (repeated): slope, n_for_target,
    seconds_for_target (mean seconds log-log interpolated at n_for_target)."""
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


def _style(ax: plt.Axes) -> None:
    """Recessive grid, muted axes, no top/right spines."""
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=AXIS)


def _plot_methods(ax: plt.Axes, summary: pd.DataFrame, xcol: str) -> None:
    for method in METHODS:
        d = summary[summary["method"] == method]
        ax.plot(d[xcol], d["rmse"], color=COLORS[method], linewidth=2, marker="o", markersize=8,
                label=f"{LABELS[method]} (pente {d['slope'].iloc[0]:.2f})")


def plot_convergence(summary: pd.DataFrame, path: str | Path, dpi: int, target: float) -> None:
    """Figure 3: log-log RMSE vs N, N^-1/2 guide and target line."""
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor="white")
    _plot_methods(ax, summary, "n_paths")
    mc = summary[summary["method"] == "mc"]
    n = mc["n_paths"].to_numpy(float)
    ax.plot(n, mc["rmse"].iloc[0] * (n / n[0]) ** -0.5, "--", color=AXIS, linewidth=1.5,
            label="guide $N^{-1/2}$")
    ax.axhline(target, color="#c0392b", linewidth=1.5, linestyle=":", label=f"cible {target} €/MWh")
    ax.set(xscale="log", yscale="log", xlabel="Nombre de chemins N", ylabel="RMSE vs référence (€/MWh)",
           title="Convergence du prix du strip (paramètres synthétiques)")
    _style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def plot_time_to_accuracy(summary: pd.DataFrame, path: str | Path, dpi: int, target: float) -> None:
    """Figure 4: log-log RMSE vs mean CPU seconds (lower-left is better)."""
    fig, ax = plt.subplots(figsize=(8, 5.5), facecolor="white")
    _plot_methods(ax, summary, "mean_seconds")
    ax.axhline(target, color="#c0392b", linewidth=1.5, linestyle=":", label=f"cible {target} €/MWh")
    ax.set(xscale="log", yscale="log", xlabel="Temps CPU moyen (s)", ylabel="RMSE vs référence (€/MWh)",
           title="Temps pour atteindre une précision donnée (paramètres synthétiques)")
    _style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def run_protocol(cfg: dict, log2_paths: list[int], n_repetitions: int, out_tables: Path,
                 out_figures: Path) -> pd.DataFrame:
    """Full protocol on the synthetic spec; writes 2 tables and 2 figures, returns the summary."""
    spec = synthetic_spec(cfg)
    ref = reference_price(spec, cfg)
    kirk = float(kirk_strip(spec).sum())
    target = cfg["convergence"]["rmse_target_eur_mwh"]
    runs = run_convergence(spec, cfg, log2_paths, n_repetitions)
    summary = summarize(runs, ref.price, target)
    summary["reference"], summary["kirk_strip"] = ref.price, kirk
    summary["reference_minus_kirk"] = ref.price - kirk
    out_tables.mkdir(parents=True, exist_ok=True)
    out_figures.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out_tables / "convergence_synthetic.csv", index=False)
    summary.to_csv(out_tables / "convergence_summary_synthetic.csv", index=False)
    dpi = cfg["outputs"]["dpi"]
    plot_convergence(summary, out_figures / "fig3_convergence_loglog_synthetic.png", dpi, target)
    plot_time_to_accuracy(summary, out_figures / "fig4_time_to_accuracy_synthetic.png", dpi, target)
    print(f"reference = {ref.price:.4f}  kirk strip = {kirk:.4f}  reference - kirk = {ref.price - kirk:+.4f}")
    print(summary.drop_duplicates("method")[["method", "slope", "n_for_target", "seconds_for_target"]]
          .to_string(index=False))
    return summary


def main() -> None:
    """Run the full convergence protocol from config.yaml."""
    cfg = load_config()
    c, o = cfg["convergence"], cfg["outputs"]
    run_protocol(cfg, list(range(c["log2_paths_min"], c["log2_paths_max"] + 1)), c["n_repetitions"],
                 Path(o["tables_dir"]), Path(o["figures_dir"]))


if __name__ == "__main__":
    main()
