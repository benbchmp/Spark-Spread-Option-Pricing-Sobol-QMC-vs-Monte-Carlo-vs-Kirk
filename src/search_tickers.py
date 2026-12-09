"""Search candidate Bloomberg tickers for each required series (no history download).

Usage:  python -m src.search_tickers
Writes outputs/cache/ticker_candidates.csv (git-ignored) for Ben's review.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml

from src import bbg

REF_FIELDS = ["NAME", "SECURITY_DES", "EXCH_CODE", "CRNCY", "FUT_CONT_SIZE", "QUOTE_UNITS", "PX_LAST"]


def load_config(path: str = "config.yaml") -> dict:
    """Load the project configuration."""
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


YELLOW_KEYS = {"cmdty": "Comdty", "curncy": "Curncy", "govt": "Govt", "mtge": "Mtge", "muni": "Muni",
               "pfd": "Pfd", "m-mkt": "M-Mkt"}


def to_ref_ticker(security: str) -> str:
    """Convert a search hit such as 'MOZ22<cmdty>' to the refdata form 'MOZ22 Comdty'."""
    m = re.fullmatch(r"(.*)<(\w+)>", security.strip())
    if not m:
        return security
    key = m.group(2).lower()
    return f"{m.group(1).strip()} {YELLOW_KEYS.get(key, key.capitalize())}"


def search_all(series: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run every search query of the ticker file and enrich hits with reference fields."""
    b = cfg["bloomberg"]
    frames = []
    for _, row in series.iterrows():
        for query in str(row["search_queries"]).split("|"):
            hits = bbg.search_instruments(query.strip(), b["max_search_results"],
                                          host=b["host"], port=b["port"], timeout_ms=b["timeout_ms"])
            hits.insert(0, "series_id", row["series_id"])
            hits.insert(1, "query", query.strip())
            frames.append(hits)
    cands = pd.concat(frames, ignore_index=True).drop_duplicates(["series_id", "security"])
    if cands.empty:
        return cands
    cands.insert(3, "ticker", cands["security"].map(to_ref_ticker))
    meta = bbg.ref(cands["ticker"].unique().tolist(), REF_FIELDS,
                   host=b["host"], port=b["port"], timeout_ms=b["timeout_ms"])
    return cands.merge(meta, left_on="ticker", right_index=True, how="left")


def main() -> None:
    """Entry point."""
    cfg = load_config()
    series = pd.read_csv(cfg["data"]["tickers_file"])
    out = search_all(series, cfg)
    out_dir = Path(cfg["outputs"]["cache_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_dir / "ticker_candidates.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    main()
