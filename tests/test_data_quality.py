import numpy as np
import pandas as pd

from src.data_quality import (alignment, coverage, large_gaps, log_return_jumps, monthly_profile,
                              year_turn_jumps)


def _series(values, start="2020-01-01", freq="D", name="x"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq=freq), name=name, dtype=float)


def test_coverage_counts_nonpositive_and_gap():
    s = _series([10, -1, 0, 5, 6]).drop(pd.Timestamp("2020-01-04"))
    c = coverage(s)
    assert c["n_obs"] == 4 and c["n_nonpositive"] == 2 and c["max_gap_days"] == 2
    assert np.isclose(c["share_nonpositive"], 0.5) and c["last_value"] == 6


def test_large_gaps_finds_hole():
    s = _series(np.ones(30)).drop(pd.date_range("2020-01-10", "2020-01-19"))
    g = large_gaps(s, max_days=5)
    assert len(g) == 1 and g["days"].iloc[0] == 11


def test_log_return_jumps_flags_jump_and_january():
    s = _series([100, 100, 150, 150], start="2021-01-01")
    j = log_return_jumps(s, threshold=0.2)
    assert len(j) == 1 and np.isclose(j["log_return"].iloc[0], np.log(1.5)) and j["january"].iloc[0]


def test_year_turn_jumps():
    s = pd.Series([10.0, 20.0], index=pd.to_datetime(["2020-12-31", "2021-01-04"]))
    y = year_turn_jumps(s)
    assert y["year"].tolist() == [2021] and np.isclose(y["log_jump"].iloc[0], np.log(2))


def test_alignment_weekend_only_dates():
    daily = _series(np.ones(14), start="2024-01-01")           # Monday, 2 weeks
    business = daily[daily.index.day_of_week < 5]
    a = alignment(daily, business)
    assert a["n_common"] == 10 and a["only_a"] == 4 and a["only_b"] == 0 and a["only_a_weekend_share"] == 1.0


def test_monthly_profile_has_mean_one_and_recovers_pattern():
    idx = pd.date_range("2018-01-01", "2020-12-31", freq="D")
    s = pd.Series(np.where(idx.month == 1, 2.0, 1.0), index=idx)
    p = monthly_profile(s)
    assert np.isclose(p.mean(), 1.0) and np.isclose(p[1] / p[2], 2.0)
