"""Two-factor correlated Ornstein-Uhlenbeck model with exact simulation.

dX_i = -kappa_i X_i dt + sigma_i dW_i,  d<W_P, W_G> = rho dt.
Forward anchoring of the level is handled elsewhere (see CLAUDE.md section 3).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OUParams:
    """Mean reversion speed and volatility of one OU factor."""

    kappa: float
    sigma: float


@dataclass(frozen=True)
class TwoFactorParams:
    """Power / gas OU factors, instantaneous correlation and initial deviations."""

    power: OUParams
    gas: OUParams
    rho: float
    x0: tuple[float, float] = (0.0, 0.0)


def _decay_integral(rate: float, t):
    """Return (1 - exp(-rate*t)) / rate, with the rate -> 0 limit t."""
    t = np.asarray(t, dtype=float)
    if rate > 0:
        return -np.expm1(-rate * t) / rate
    return t


def _out(x, like):
    """Return a Python float when the input time was a scalar."""
    return float(x) if np.ndim(like) == 0 else x


def ou_mean(x0: float, kappa: float, t):
    """Mean of the OU factor at time t: x0 * exp(-kappa t)."""
    return _out(x0 * np.exp(-kappa * np.asarray(t, dtype=float)), t)


def ou_var(kappa: float, sigma: float, t):
    """Variance sigma^2 (1 - exp(-2 kappa t)) / (2 kappa); sigma^2 t when kappa = 0."""
    return _out(sigma**2 * _decay_integral(2.0 * kappa, t), t)


def ou_cov(params: TwoFactorParams, t):
    """Covariance of the two factors: rho s_P s_G (1 - exp(-(k_P+k_G) t)) / (k_P+k_G)."""
    p, g = params.power, params.gas
    return _out(params.rho * p.sigma * g.sigma * _decay_integral(p.kappa + g.kappa, t), t)


def simulate_factors(params: TwoFactorParams, dt: float, z: np.ndarray) -> np.ndarray:
    """Exact simulation of (X_P, X_G) on a constant grid.

    z: iid N(0,1) of shape (n_paths, n_steps, 2). Returns X of shape (n_paths, n_steps + 1, 2).
    Step: X_{k+1} = exp(-kappa dt) X_k + eps_k, eps ~ N(0, Sigma(dt)) via explicit 2x2 Cholesky
    (robust to rho = +-1 and sigma = 0).
    """
    p, g = params.power, params.gas
    v_p, v_g, c = ou_var(p.kappa, p.sigma, dt), ou_var(g.kappa, g.sigma, dt), ou_cov(params, dt)
    a = np.sqrt(v_p)
    b = c / a if a > 0 else 0.0
    d = np.sqrt(max(v_g - b * b, 0.0))
    eps_p = a * z[..., 0]
    eps_g = b * z[..., 0] + d * z[..., 1]
    decay = np.exp(-np.array([p.kappa, g.kappa]) * dt)
    n_paths, n_steps, _ = z.shape
    x = np.empty((n_paths, n_steps + 1, 2))
    x[:, 0] = params.x0
    for k in range(n_steps):
        x[:, k + 1, 0] = decay[0] * x[:, k, 0] + eps_p[:, k]
        x[:, k + 1, 1] = decay[1] * x[:, k, 1] + eps_g[:, k]
    return x
