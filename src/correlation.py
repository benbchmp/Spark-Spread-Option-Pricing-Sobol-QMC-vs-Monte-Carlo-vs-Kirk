"""Log-returns, correlation matrix (check / repair), augmented matrix and per-month Cholesky."""
from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log-returns on the dates where every contract has a price."""
    clean = prices.dropna(how="any")
    return np.log(clean / clean.shift(1)).dropna(how="any")


def correlation_matrix(returns: pd.DataFrame) -> np.ndarray:
    """Pearson correlation, exactly symmetric with a unit diagonal."""
    c = np.corrcoef(returns.to_numpy(), rowvar=False)
    c = 0.5 * (c + c.T)
    np.fill_diagonal(c, 1.0)
    return c


def min_eigenvalue(matrix: np.ndarray) -> float:
    """Smallest eigenvalue of the symmetric part."""
    m = np.asarray(matrix, dtype=float)
    return float(np.linalg.eigvalsh(0.5 * (m + m.T)).min())


def repair_correlation(matrix: np.ndarray, floor: float = 1e-8) -> np.ndarray:
    """Floor the eigenvalues, rebuild and rescale to a unit diagonal."""
    m = np.asarray(matrix, dtype=float)
    w, v = np.linalg.eigh(0.5 * (m + m.T))
    r = v @ np.diag(np.maximum(w, floor)) @ v.T
    s = 1.0 / np.sqrt(np.diag(r))
    r = r * np.outer(s, s)
    r = 0.5 * (r + r.T)
    np.fill_diagonal(r, 1.0)
    return r


def augmented_correlation(price_corr: np.ndarray, n_power: int, rho_vol: float = 0.0,
                          leverage: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """Correlation of [Z_P, Z_G, W_1..W_d]: variance shocks first, then the d forwards
    (power contracts first). leverage = (corr(Z_P, W_power), corr(Z_G, W_gas))."""
    d = price_corr.shape[0]
    a = np.eye(d + 2)
    a[0, 1] = a[1, 0] = rho_vol
    a[2:, 2:] = price_corr
    a[0, 2:2 + n_power] = a[2:2 + n_power, 0] = leverage[0]
    a[1, 2 + n_power:] = a[2 + n_power:, 1] = leverage[1]
    return a


def monthly_cholesky_blocks(augmented: np.ndarray, n_months: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each month m: (alive contract indices, Cholesky factor of [Z_P, Z_G, alive])."""
    blocks = []
    for m in range(n_months):
        alive = np.r_[np.arange(m, n_months), n_months + np.arange(m, n_months)]
        idx = np.r_[0, 1, 2 + alive]
        blocks.append((alive, np.linalg.cholesky(augmented[np.ix_(idx, idx)])))
    return blocks
