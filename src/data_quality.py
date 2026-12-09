"""Data-quality checks on the raw Bloomberg series (gaps, non-positive prices, roll jumps, date alignment).

All functions take plain pandas Series indexed by date, so they are testable on synthetic data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def coverage(s: pd.Series) -> dict:
    """Basic coverage statistics of one series."""
    s = s.dropna()
    gaps = s.index.to_series().diff().dt.days.dropna()
    return {
        "series_id": s.name,
        "n_obs": int(len(s)),
        "first": s.index.min().date(),
        "last": s.index.max().date(),
        "max_gap_days": int(gaps.max()) if len(gaps) else 0,
        "min": float(s.min()),
        "max": float(s.max()),
        "last_value": float(s.iloc[-1]),
        "n_nonpositive": int((s <= 0).sum()),
        "share_nonpositive": float((s <= 0).mean()),
    }


def large_gaps(s: pd.Series, max_days: int) -> pd.DataFrame:
    """Holes longer than `max_days` calendar days between consecutive observations."""
    idx = s.dropna().index.to_series()
    gap = idx.diff().dt.days
    mask = gap > max_days
    return pd.DataFrame({"from": idx.shift(1)[mask].values, "to": idx[mask].values, "days": gap[mask].values})


def log_return_jumps(s: pd.Series, threshold: float) -> pd.DataFrame:
    """Daily log-returns whose absolute value exceeds `threshold` (requires positive prices)."""
    s = s.dropna()
    s = s[s > 0]
    r = np.log(s).diff().dropna()
    j = r[r.abs() > threshold]
    return pd.DataFrame({"date": j.index, "log_return": j.values, "january": j.index.month == 1})


def year_turn_jumps(s: pd.Series) -> pd.DataFrame:
    """Log-return across each year turn (last obs of year y → first obs of y+1): roll of rolling Cal generics."""
    s = s.dropna()
    s = s[s > 0]
    rows = []
    years = sorted(set(s.index.year))
    for y in years[:-1]:
        before, after = s[s.index.year == y], s[s.index.year == y + 1]
        if len(before) and len(after):
            rows.append({"year": y + 1, "last_before": before.iloc[-1], "first_after": after.iloc[0],
                         "log_jump": float(np.log(after.iloc[0] / before.iloc[-1]))})
    return pd.DataFrame(rows)


def typical_abs_log_return(s: pd.Series) -> float:
    """Median absolute daily log-return (scale to judge whether a jump is unusual)."""
    s = s.dropna()
    s = s[s > 0]
    return float(np.log(s).diff().abs().median())


def alignment(a: pd.Series, b: pd.Series) -> dict:
    """Date overlap between two series (e.g. power 7/7 vs gas business days)."""
    ia, ib = a.dropna().index, b.dropna().index
    common = ia.intersection(ib)
    return {
        "n_a": len(ia), "n_b": len(ib), "n_common": len(common),
        "only_a": len(ia.difference(ib)), "only_b": len(ib.difference(ia)),
        "only_a_weekend_share": float((ia.difference(ib).day_of_week >= 5).mean()) if len(ia.difference(ib)) else 0.0,
    }


def monthly_profile(s: pd.Series) -> pd.Series:
    """Mean monthly seasonal profile: per year, monthly mean / annual mean; then averaged over years (mean 1)."""
    s = s.dropna()
    m = s.resample("MS").mean()
    ratio = m / m.groupby(m.index.year).transform("mean")
    prof = ratio.groupby(ratio.index.month).mean()
    return prof / prof.mean()
