"""Indicative estimate of the CIR variance parameters (kappa, xi) from daily returns."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HestonEstimate:
    kappa: float
    kappa_se: float
    xi: float
    xi_se: float
    b: float
    var_v: float
    n_blocks: int


def estimate_heston(log_returns: np.ndarray, block_days: int, trading_days_per_year: float,
                    noise_correction: bool = True) -> HestonEstimate:
    """Moment estimator on non-overlapping realised variances normalised to mean 1.

    var_v = (g0 - q) / (1 + q) with q = 2 / block_days (Gaussian sampling noise of a block mean
    of squared returns) or 0; b = g1 / var_v; kappa = -ln(b) / dt; xi = sqrt(2 kappa var_v).
    Raises ValueError when var_v <= 0 or b is not in (0, 1).
    """
    r = np.asarray(log_returns, dtype=float)
    n = r.size // block_days
    rv = (r[:n * block_days] ** 2).reshape(n, block_days).mean(axis=1)
    x = rv / rv.mean() - 1.0
    x = x - x.mean()
    g0, g1 = float(np.mean(x**2)), float(np.mean(x[1:] * x[:-1]))
    q = 2.0 / block_days if noise_correction else 0.0
    var_v = (g0 - q) / (1.0 + q)
    if var_v <= 0:
        raise ValueError(f"variance of the latent variance not identified (var_v = {var_v:.3g})")
    b = g1 / var_v
    if not 0.0 < b < 1.0:
        raise ValueError(f"AR(1) coefficient b = {b:.3g} is not in (0, 1)")
    dt = block_days / trading_days_per_year
    kappa = -np.log(b) / dt
    xi = np.sqrt(2.0 * kappa * var_v)
    b_se = np.sqrt((1.0 - b**2) / n)
    kappa_se = b_se / (b * dt)
    xi_se = xi * np.sqrt((kappa_se / (2.0 * kappa)) ** 2 + 1.0 / (2.0 * n))
    return HestonEstimate(float(kappa), float(kappa_se), float(xi), float(xi_se), float(b),
                          float(var_v), int(n))
