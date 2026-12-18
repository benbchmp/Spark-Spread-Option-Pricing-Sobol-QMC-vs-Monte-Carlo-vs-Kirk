"""Products on the simulated fixings, Kirk benchmark and exact two-asset reference."""
from __future__ import annotations

import numpy as np

from src.kirk import call_on_lognormal, kirk_price
from src.market import Market

PRODUCTS = ("strip", "asian_call", "asian_put")


def value_columns(n_months: int) -> list[str]:
    """Column names of product_values: the three products, then each monthly option."""
    return list(PRODUCTS) + [f"month_{i + 1:02d}" for i in range(n_months)]


def spark_spreads(market: Market, fixings: np.ndarray) -> np.ndarray:
    """SS_i = F_P,i(T_i) - H F_G,i(T_i), shape (n, M)."""
    M = market.n_months
    return fixings[:, :M] - market.heat_rate * fixings[:, M:]


def product_values(market: Market, fixings: np.ndarray, strike: float) -> np.ndarray:
    """Discounted path values (n, 3 + M): strip (paid at each T_i), Asian call and put on the
    average spread (paid at T_M), then each monthly option."""
    ss = spark_spreads(market, fixings)
    monthly = market.discount_factors * np.maximum(ss - strike, 0.0)
    avg, df = ss.mean(axis=1), market.discount_factors[-1]
    return np.column_stack([monthly.sum(axis=1), df * np.maximum(avg - strike, 0.0),
                            df * np.maximum(strike - avg, 0.0), monthly])


def asian_forward_value(market: Market, strike: float) -> float:
    """Call - put of the Asian option = DF(T_M) (mean_i forward spread - K)."""
    M = market.n_months
    fwd = market.forwards[:M] - market.heat_rate * market.forwards[M:]
    return float(market.discount_factors[-1] * (fwd.mean() - strike))


def kirk_strip(market: Market, strike: float) -> np.ndarray:
    """Kirk price of each monthly option (Black-76 inputs: sigma^2 T, rho_i = R[P_i, G_i])."""
    M, T = market.n_months, market.fixing_times
    return kirk_price(market.forwards[:M], market.forwards[M:], market.heat_rate, strike,
                      market.vols[:M]**2 * T, market.vols[M:]**2 * T,
                      np.diag(market.corr[:M, M:]), market.discount_factors)


def spread_option_quadrature(f_p: float, f_g: float, heat_rate: float, strike: float,
                             total_var_p: float, total_var_g: float, rho: float, df: float,
                             n_nodes: int = 64) -> float:
    """Exact price of max(P - H G - K, 0) for jointly lognormal martingales P, G.

    Gauss-Hermite on the gas shock x: G = f_g exp(-v_G/2 + sqrt(v_G) x); given x, P is
    lognormal with mean f_p exp(rho sqrt(v_P) x - rho^2 v_P / 2) and variance (1 - rho^2) v_P.
    """
    x, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    w = w / np.sqrt(2.0 * np.pi)
    sp, sg = np.sqrt(total_var_p), np.sqrt(total_var_g)
    g = f_g * np.exp(-0.5 * total_var_g + sg * x)
    p_mean = f_p * np.exp(rho * sp * x - 0.5 * rho**2 * total_var_p)
    k_x = heat_rate * g + strike
    safe = np.where(k_x > 0, k_x, 1.0)
    vals = np.where(k_x > 0, call_on_lognormal(p_mean, safe, (1.0 - rho**2) * total_var_p, 1.0),
                    p_mean - k_x)
    return float(df * np.sum(w * vals))
