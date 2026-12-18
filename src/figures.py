"""Shared figure style and the market, simulation and Kirk figures (PNG)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.market import Market

GRID, AXIS = "#e6e6e6", "#8a8a8a"
BLUE, ORANGE, GREEN, GOLD, RED = "#257de0", "#f47230", "#00b894", "#f2a600", "#c0392b"


def style_axes(ax: plt.Axes) -> None:
    """Recessive grid, muted axes, no top/right spines."""
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=AXIS)


def save(fig: plt.Figure, path: str | Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, facecolor="white")
    plt.close(fig)


def _month_ticks(ax: plt.Axes, market: Market) -> None:
    x = np.arange(market.n_months)[::3]
    ax.set_xticks(x, [market.labels[i] for i in x], rotation=45, ha="right")


def plot_forward_curves(market: Market, path: str | Path, dpi: int) -> None:
    """Figure 2: power forwards, H x gas forwards and forward spark spread by delivery month."""
    M, H = market.n_months, market.heat_rate
    x, fp, fg = np.arange(M), market.forwards[:M], market.forwards[M:]
    fig, ax = plt.subplots(figsize=(9, 5.5), facecolor="white")
    ax.plot(x, fp, color=BLUE, lw=2, marker="o", ms=5, label="Électricité DE base $F_{P,i}(0)$")
    ax.plot(x, H * fg, color=ORANGE, lw=2, marker="o", ms=5, label=f"{H} × gaz TTF $F_{{G,i}}(0)$")
    ax.plot(x, fp - H * fg, color=GREEN, lw=2, marker="o", ms=5, label="spark spread forward")
    ax.axhline(0.0, color=AXIS, lw=1)
    _month_ticks(ax, market)
    ax.set(ylabel="€/MWh", title="Courbes forward à la date de valorisation et spark spread")
    style_axes(ax)
    ax.legend(frameon=False)
    save(fig, path, dpi)


def plot_simulated_spreads(market: Market, fixings: dict[str, np.ndarray], path: str | Path,
                           dpi: int) -> None:
    """Figure 2b: fan (5-95 %, 25-75 %, median) of the simulated spread at each fixing."""
    M, H = market.n_months, market.heat_rate
    x = np.arange(M)
    fwd = market.forwards[:M] - H * market.forwards[M:]
    fig, axes = plt.subplots(1, len(fixings), figsize=(6.5 * len(fixings), 5), sharey=True,
                             facecolor="white")
    for ax, (name, f) in zip(np.atleast_1d(axes), fixings.items()):
        q = np.percentile(f[:, :M] - H * f[:, M:], [5, 25, 50, 75, 95], axis=0)
        ax.fill_between(x, q[0], q[4], color=BLUE, alpha=0.15, lw=0, label="5–95 %")
        ax.fill_between(x, q[1], q[3], color=BLUE, alpha=0.30, lw=0, label="25–75 %")
        ax.plot(x, q[2], color=BLUE, lw=2, label="médiane")
        ax.plot(x, fwd, color=ORANGE, lw=1.5, ls="--", label="forward")
        _month_ticks(ax, market)
        ax.set(title=name, ylabel="Spark spread au fixing (€/MWh)")
        style_axes(ax)
    np.atleast_1d(axes)[0].legend(frameon=False)
    save(fig, path, dpi)


def plot_kirk_validity(grid: pd.DataFrame, path: str | Path, dpi: int) -> None:
    """Figure 5: Kirk relative error vs strike, one line per rho, one panel per maturity."""
    mats = sorted(grid["maturity"].unique())
    colors = [BLUE, GREEN, GOLD, RED, ORANGE]
    fig, axes = plt.subplots(1, len(mats), figsize=(5.5 * len(mats), 4.8), sharey=True,
                             facecolor="white")
    for ax, t in zip(np.atleast_1d(axes), mats):
        for color, rho in zip(colors, sorted(grid["rho"].unique())):
            d = grid[(grid["maturity"] == t) & (grid["rho"] == rho)].sort_values("strike")
            ax.plot(d["strike"], 100 * d["rel_error"], color=color, lw=2, marker="o", ms=6,
                    label=f"ρ = {rho}")
        ax.axhline(0.0, color=AXIS, lw=1)
        ax.set(title=f"T = {t:g} an", xlabel="Strike K (€/MWh)")
        style_axes(ax)
    np.atleast_1d(axes)[0].set_ylabel("Erreur relative de Kirk (%)")
    np.atleast_1d(axes)[0].legend(frameon=False)
    save(fig, path, dpi)
