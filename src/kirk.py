"""Kirk's spread option approximation and Margrabe's exchange option.

All variances are total variances over the maturity (no extra factor T).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def call_on_lognormal(f1, f2, total_var, df):
    """Black-type price df*[f1 N(d1) - f2 N(d2)]; intrinsic when total_var = 0."""
    f1, f2, total_var, df = np.broadcast_arrays(*(np.asarray(a, dtype=float)
                                                  for a in (f1, f2, total_var, df)))
    sig = np.sqrt(np.maximum(total_var, 0.0))
    pos = sig > 0
    safe = np.where(pos, sig, 1.0)
    d1 = (np.log(f1 / f2) + 0.5 * safe**2) / safe
    black = f1 * norm.cdf(d1) - f2 * norm.cdf(d1 - safe)
    return df * np.where(pos, black, np.maximum(f1 - f2, 0.0))


def margrabe_price(f1, f2, total_var1, total_var2, rho, df) -> np.ndarray:
    """Exchange option max(S1 - S2, 0); f2 already includes any heat rate."""
    v1, v2, rho = (np.asarray(a, dtype=float) for a in (total_var1, total_var2, rho))
    sigma2 = v1 + v2 - 2.0 * rho * np.sqrt(v1 * v2)
    return call_on_lognormal(f1, f2, sigma2, df)


def kirk_price(f_p, f_g, heat_rate, strike, total_var_p, total_var_g, rho, df) -> np.ndarray:
    """Kirk's approximation for max(P - H*G - K, 0); raises if H*f_g + K <= 0."""
    f_p, f_g, v_p, v_g, rho = (np.asarray(a, dtype=float)
                               for a in (f_p, f_g, total_var_p, total_var_g, rho))
    f2 = heat_rate * f_g + strike
    if np.any(f2 <= 0):
        raise ValueError("Kirk requires heat_rate * f_g + strike > 0")
    w = heat_rate * f_g / f2
    sigma_k2 = v_p - 2.0 * rho * np.sqrt(v_p * v_g) * w + v_g * w**2
    return call_on_lognormal(f_p, f2, sigma_k2, df)
