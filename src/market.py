"""Market container (contracts, vols, correlation, discount factors) and its builders."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.correlation import correlation_matrix, log_returns, min_eigenvalue, repair_correlation
from src.curves import bootstrap_ois, discount_factor
from src.market_data import build_contract_table, load_workbook


@dataclass(frozen=True)
class Market:
    """Contract order everywhere: power months 0..M-1, then gas months 0..M-1."""
    fixing_times: np.ndarray       # (M,) years
    forwards: np.ndarray           # (2M,) EUR/MWh
    vols: np.ndarray               # (2M,) annualised
    corr: np.ndarray               # (2M, 2M)
    discount_factors: np.ndarray   # (M,) DF(0, T_i)
    heat_rate: float
    labels: tuple = ()

    def __post_init__(self):
        for name in ("fixing_times", "forwards", "vols", "corr", "discount_factors"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), dtype=float))
        m = self.fixing_times.size
        if (self.forwards.shape != (2 * m,) or self.vols.shape != (2 * m,)
                or self.corr.shape != (2 * m, 2 * m) or self.discount_factors.shape != (m,)):
            raise ValueError("inconsistent market shapes")
        if np.any(np.diff(np.r_[0.0, self.fixing_times]) <= 0):
            raise ValueError("fixing times must be positive and increasing")
        if np.any(self.forwards <= 0) or np.any(self.vols < 0):
            raise ValueError("forwards must be > 0 and vols >= 0")

    @property
    def n_months(self) -> int:
        return self.fixing_times.size


def synthetic_market(n_months: int = 6, f_p: float = 100.0, f_g: float = 40.0,
                     vol_p: float = 0.4, vol_g: float = 0.5, rho_pg: float = 0.5,
                     rho_term: float = 0.8, rate: float = 0.02, heat_rate: float = 2.0) -> Market:
    """Flat curves, monthly fixings, corr = [[1, rho_pg], [rho_pg, 1]] kron rho_term^|i-j|."""
    t = (np.arange(n_months) + 1) / 12.0
    a = rho_term ** np.abs(np.subtract.outer(np.arange(n_months), np.arange(n_months)))
    corr = np.kron(np.array([[1.0, rho_pg], [rho_pg, 1.0]]), a)
    return Market(t, np.r_[np.full(n_months, f_p), np.full(n_months, f_g)],
                  np.r_[np.full(n_months, vol_p), np.full(n_months, vol_g)], corr,
                  np.exp(-rate * t), heat_rate, tuple(f"m{i + 1}" for i in range(n_months)))


def build_market(cfg: dict) -> tuple[Market, dict]:
    """Market from the workbook; info holds valuation date, contract table, returns, eigen check."""
    d = cfg["data"]
    raw = load_workbook(d["workbook"], d["sheets"], d["power_suffix"], d["gas_suffix"])
    val = (pd.Timestamp(d["valuation_date"]) if d["valuation_date"]
           else raw["hist_prices"].index.max())
    table = build_contract_table(raw, val, cfg["product"]["n_months"], d["power_suffix"],
                                 d["gas_suffix"], d["day_count"])
    tickers = list(table["power_ticker"]) + list(table["gas_ticker"])
    returns = log_returns(raw["hist_prices"][tickers])
    corr = correlation_matrix(returns)
    lam = min_eigenvalue(corr)
    repaired = lam <= 1e-10
    if repaired:
        corr = repair_correlation(corr)
    mats, dfs = bootstrap_ois(raw["ois"], d["day_count"], d["ois_day_count"])
    t = table["time_to_fixing"].to_numpy(dtype=float)
    market = Market(t, np.r_[table["power_fwd"], table["gas_fwd"]],
                    np.r_[table["power_vol"], table["gas_vol"]], corr,
                    discount_factor(t, mats, dfs), cfg["product"]["heat_rate"],
                    tuple(m.strftime("%b %Y") for m in table["delivery_month"]))
    info = {"valuation_date": val, "contracts": table, "returns": returns,
            "min_eigenvalue": lam, "repaired": repaired, "ois": (mats, dfs)}
    return market, info
