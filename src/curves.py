"""EUR OIS (ESTR) discount curve: bootstrap and log-linear interpolation (Drive pricer v3)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd


def tenor_to_years(tenor) -> float:
    """'1W' -> 1/52, '3M' -> 0.25, '2Y' -> 2."""
    m = re.fullmatch(r"\s*(\d+)\s*([WMY])\s*", str(tenor).upper())
    if m is None:
        raise ValueError(f"unknown tenor {tenor!r}")
    return int(m.group(1)) / {"W": 52.0, "M": 12.0, "Y": 1.0}[m.group(2)]


def bootstrap_ois(quotes: pd.DataFrame, day_count: float = 365.0,
                  ois_day_count: float = 360.0) -> tuple[np.ndarray, np.ndarray]:
    """Discount factors from OIS par rates (columns Tenor, Yield in %).

    Maturity <= 1Y: one payment, DF = 1 / (1 + S T tau). Maturity > 1Y: annual fixed legs,
    whole years only, DF_n = (1 - S tau sum_{k<n} DF_k) / (1 + S tau); stops at the first
    missing year. tau = day_count / ois_day_count. Returns increasing maturities and DFs.
    """
    q = pd.DataFrame({"t": [tenor_to_years(x) for x in quotes["Tenor"]],
                      "r": quotes["Yield"].to_numpy(dtype=float) / 100.0}).sort_values("t")
    tau = day_count / ois_day_count
    mats, dfs = [], []
    for t, r in q[q["t"] <= 1.0 + 1e-9].itertuples(index=False):
        mats.append(t)
        dfs.append(1.0 / (1.0 + r * t * tau))
    if not mats or abs(mats[-1] - 1.0) > 1e-9:
        raise ValueError("the OIS quotes must contain the 1Y tenor")
    annual = [dfs[-1]]
    next_year = 2
    for t, r in q[q["t"] > 1.0 + 1e-9].itertuples(index=False):
        if abs(t - round(t)) > 1e-9:
            continue
        if int(round(t)) != next_year:
            break
        df = (1.0 - r * tau * sum(annual)) / (1.0 + r * tau)
        annual.append(df)
        mats.append(t)
        dfs.append(df)
        next_year += 1
    return np.array(mats), np.array(dfs)


def discount_factor(t, maturities: np.ndarray, dfs: np.ndarray) -> np.ndarray:
    """DF(0, t) by log-linear interpolation with DF(0, 0) = 1; raises outside [0, last pillar]."""
    t = np.asarray(t, dtype=float)
    if np.any(t < 0) or np.any(t > maturities[-1]):
        raise ValueError("maturity outside the OIS curve")
    grid = np.concatenate(([0.0], maturities))
    return np.exp(np.interp(t, grid, np.concatenate(([0.0], np.log(dfs)))))
