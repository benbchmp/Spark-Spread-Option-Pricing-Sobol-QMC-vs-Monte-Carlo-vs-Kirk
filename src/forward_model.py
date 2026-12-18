"""Multi-contract forward model: Black-76 (exact on the fixing dates) and Heston/CIR (daily).

dF_a / F_a = sigma_a sqrt(v_c(a)) dW_a, d<W_a, W_b> = R_ab dt, contract frozen at its fixing.
Black-76: v = 1. Heston: dv_c = kappa_c (1 - v_c) dt + xi_c sqrt(v_c) dZ_c, v_c(0) = 1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.brownian_bridge import brownian_bridge, brownian_path
from src.correlation import augmented_correlation, monthly_cholesky_blocks
from src.market import Market


@dataclass(frozen=True)
class HestonParams:
    kappa: tuple[float, float]               # (power, gas)
    xi: tuple[float, float]
    rho_vol: float = 0.0
    leverage: tuple[float, float] = (0.0, 0.0)
    steps_per_month: int = 22


def black76_dimension(market: Market) -> int:
    """Normals per path: 2M independent Brownian components on M fixing dates."""
    return market.n_months * 2 * market.n_months


def black76_fixings(market: Market, z: np.ndarray, bridge: bool) -> np.ndarray:
    """F_a(T_a) for every contract (n, 2M) from normals z (n, M * 2M).

    z is read as (n, M, 2M): axis 1 = fixing date (bridge=False) or bridge-schedule position
    (bridge=True; the first 2M coordinates are the terminal values of all components, the next
    2M their mid points, ...), axis 2 = independent component B_c. W = L B with L the Cholesky
    factor of R, so Cov(W_a(s), W_b(t)) = R_ab min(s, t). Exact:
    log F_a(T_a) = log F_a(0) - sigma_a^2 T_a / 2 + sigma_a W_a(T_a).
    """
    M = market.n_months
    if z.ndim != 2 or z.shape[1] != black76_dimension(market):
        raise ValueError(f"expected normals of shape (n, {black76_dimension(market)})")
    z3 = z.reshape(z.shape[0], M, 2 * M)
    B = brownian_bridge(z3, market.fixing_times) if bridge else brownian_path(z3, market.fixing_times)
    L = np.linalg.cholesky(market.corr)
    rows = np.stack([np.arange(M), M + np.arange(M)], axis=1)       # P_m and G_m fix at T_m
    W = np.einsum("nmc,mkc->nmk", B, L[rows])                        # (n, M, 2)
    W = np.concatenate([W[:, :, 0], W[:, :, 1]], axis=1)             # contract order
    T = np.tile(market.fixing_times, 2)
    return market.forwards * np.exp(-0.5 * market.vols**2 * T + market.vols * W)


def heston_dimension(market: Market, steps_per_month: int) -> int:
    """Normals per path: at each step 2 variance shocks + one per alive contract."""
    M = market.n_months
    return steps_per_month * sum(2 + 2 * (M - m) for m in range(M))


def heston_fixings(market: Market, params: HestonParams,
                   z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Daily scheme of the Drive pricer: (fixings (n, 2M), v at the last fixing (n, 2)).

    Each fixing interval is cut into steps_per_month equal steps; per step the normals
    [Z_P, Z_G, alive contracts] are correlated with that month's Cholesky block. Forwards:
    exact log step given v_k; variance: full-truncation Euler (Lord et al., 2010).
    """
    M, steps = market.n_months, params.steps_per_month
    if z.ndim != 2 or z.shape[1] != heston_dimension(market, steps):
        raise ValueError(f"expected normals of shape (n, {heston_dimension(market, steps)})")
    blocks = monthly_cholesky_blocks(
        augmented_correlation(market.corr, M, params.rho_vol, params.leverage), M)
    kappa, xi = np.asarray(params.kappa, float), np.asarray(params.xi, float)
    base_var = market.vols**2
    factor = np.r_[np.zeros(M, dtype=int), np.ones(M, dtype=int)]
    periods = np.diff(np.r_[0.0, market.fixing_times])
    n = z.shape[0]
    log_f = np.tile(np.log(market.forwards), (n, 1))
    v = np.ones((n, 2))
    pos = 0
    for m, (alive, L) in enumerate(blocks):
        dt, LT = periods[m] / steps, L.T
        width, bv, fac = LT.shape[0], base_var[alive], factor[alive]
        for _ in range(steps):
            shocks = z[:, pos:pos + width] @ LT
            pos += width
            vp = np.maximum(v, 0.0)
            inst = bv * vp[:, fac]
            log_f[:, alive] += -0.5 * inst * dt + np.sqrt(inst * dt) * shocks[:, 2:]
            v = v + kappa * (1.0 - vp) * dt + xi * np.sqrt(vp * dt) * shocks[:, :2]
    return np.exp(log_f), np.maximum(v, 0.0)
