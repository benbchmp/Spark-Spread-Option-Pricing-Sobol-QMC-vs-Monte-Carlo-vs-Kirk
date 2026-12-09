"""Load Bloomberg series into data/raw/ (one download per series per day) and read them back.

Usage (on a PC with a logged-in Bloomberg Terminal):
    python -m src.data_loader            # downloads every VALIDATED ticker of data/bloomberg_tickers.csv

Raw CSVs are named data/raw/<series_id>_<YYYYMMDD>.csv (extraction date) and are git-ignored.
The same naming is used for manual BDH exports (mode B), so `load_series` works for both modes.
"""
from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import pandas as pd
import yaml

log = logging.getLogger(__name__)

VALIDATED = "VALIDATED"


def load_config(path: str = "config.yaml") -> dict:
    """Load the project configuration."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def raw_path(raw_dir: str, series_id: str, extraction: date) -> Path:
    """Path of the raw CSV of a series for a given extraction date."""
    return Path(raw_dir) / f"{series_id}_{extraction:%Y%m%d}.csv"


def latest_raw(raw_dir: str, series_id: str) -> Path | None:
    """Most recent raw CSV of a series, or None."""
    files = sorted(Path(raw_dir).glob(f"{series_id}_[0-9]*.csv"))
    return files[-1] if files else None


def summarize(series_id: str, df: pd.DataFrame, field: str) -> dict:
    """Observation count, first/last date and missing values of a series."""
    return {
        "series_id": series_id,
        "n_obs": int(df[field].notna().sum()),
        "first": df.index.min(),
        "last": df.index.max(),
        "n_missing": int(df[field].isna().sum()),
    }


def download_all(cfg: dict, today: date | None = None) -> pd.DataFrame:
    """Download each validated series once per day; skip if today's CSV already exists."""
    from src import bbg  # imported lazily: tests and mode B never need blpapi

    today = today or date.today()
    d, b = cfg["data"], cfg["bloomberg"]
    end = d["end_date"] or f"{today:%Y-%m-%d}"
    Path(d["raw_dir"]).mkdir(parents=True, exist_ok=True)
    tickers = pd.read_csv(d["tickers_file"])
    todo = tickers[tickers["status"] == VALIDATED]
    if todo.empty:
        raise ValueError("No ticker has status VALIDATED in the ticker file: validate them first.")

    summaries = []
    for row in todo.itertuples():
        path = raw_path(d["raw_dir"], row.series_id, today)
        if path.exists():
            log.info("%s: %s already exists, not re-downloaded.", row.series_id, path.name)
            df = pd.read_csv(path, index_col="date", parse_dates=True)
        else:
            start = str(row.start).replace("-", "")
            res = bbg.hist([row.ticker], [row.field], start, end.replace("-", ""), b["periodicity"],
                           host=b["host"], port=b["port"], timeout_ms=b["timeout_ms"])
            df = res[row.ticker]
            df.index.name = "date"
            df.to_csv(path)
        s = summarize(row.series_id, df, row.field)
        log.info("%s: %d obs, %s -> %s, %d missing", s["series_id"], s["n_obs"], s["first"], s["last"],
                 s["n_missing"])
        summaries.append(s)
    return pd.DataFrame(summaries)


def load_series(cfg: dict, series_id: str, field: str = "PX_LAST") -> pd.Series:
    """Read the latest raw CSV of a series (API or BDH export) as a float Series indexed by date."""
    path = latest_raw(cfg["data"]["raw_dir"], series_id)
    if path is None:
        raise FileNotFoundError(f"No raw file for {series_id} in {cfg['data']['raw_dir']}.")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    return pd.to_numeric(df[field], errors="coerce").rename(series_id).sort_index()


def main() -> None:
    """Entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    print(download_all(load_config()).to_string(index=False))


if __name__ == "__main__":
    main()
