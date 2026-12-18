"""Read the SS-OP-Datas workbook and build the table of monthly power/gas contract pairs."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

MONTH_CODES = {"F": 1, "G": 2, "H": 3, "J": 4, "K": 5, "M": 6,
               "N": 7, "Q": 8, "U": 9, "V": 10, "X": 11, "Z": 12}


def resolve_path(path) -> Path:
    """Return path, or a case-insensitive match in the same folder."""
    p = Path(path)
    if p.exists():
        return p
    if p.parent.exists():
        for candidate in p.parent.iterdir():
            if candidate.name.lower() == p.name.lower():
                return candidate
    raise FileNotFoundError(f"workbook not found: {path} (put SS-OP-Datas.xlsx in data/raw/)")


def _curve(book: pd.ExcelFile, sheet: str, suffix: str, field: str, fallback: str | None = None):
    raw = book.parse(sheet)
    raw["Ticker"] = raw["Ticker"].astype(str).str.strip()
    raw = raw[raw["Ticker"].str.endswith(suffix)].set_index("Ticker")
    s = pd.to_numeric(raw[field], errors="coerce")
    if fallback is not None and fallback in raw.columns:
        s = s.fillna(pd.to_numeric(raw[fallback], errors="coerce"))
    return s.dropna()


def load_workbook(path, sheets: dict, power_suffix: str, gas_suffix: str) -> dict:
    """power_fwd, gas_fwd (ticker -> EUR/MWh), ois (Tenor, Yield %), hist_prices (ascending
    dates x tickers), hist_vol (ticker -> annualised vol, decimal)."""
    book = pd.ExcelFile(resolve_path(path))
    ois = book.parse(sheets["ois"])[["Tenor", "Yield"]].dropna()
    ois["Yield"] = pd.to_numeric(ois["Yield"], errors="coerce")
    hist = book.parse(sheets["hist_prices"])
    hist = hist.rename(columns={hist.columns[0]: "Date"})
    hist["Date"] = pd.to_datetime(hist["Date"])
    hist = hist.set_index("Date").sort_index().apply(pd.to_numeric, errors="coerce")
    hist.columns = [str(c).strip() for c in hist.columns]
    vol = book.parse(sheets["hist_vol"])
    vol = pd.to_numeric(vol.set_index(vol.columns[0])[vol.columns[1]], errors="coerce").dropna() / 100.0
    vol.index = vol.index.astype(str).str.strip()
    return {"power_fwd": _curve(book, sheets["power_fwd"], power_suffix, "Fair Value"),
            "gas_fwd": _curve(book, sheets["gas_fwd"], gas_suffix, "LastTrade", "Close"),
            "ois": ois.dropna().reset_index(drop=True), "hist_prices": hist, "hist_vol": vol}


def parse_delivery_month(ticker: str, valuation_date: pd.Timestamp) -> pd.Timestamp:
    """'ELGBM Z26 BCFV Index' -> 2026-12-01; 'LFTZ6 Comdty' -> first Dec with year digit 6
    not before the valuation year."""
    m = re.search(r"([FGHJKMNQUVXZ])(\d{1,2})\b", ticker)
    if m is None:
        raise ValueError(f"cannot read the delivery month of {ticker!r}")
    digits = m.group(2)
    if len(digits) == 2:
        year = 2000 + int(digits)
    else:
        year = valuation_date.year
        while year % 10 != int(digits):
            year += 1
    return pd.Timestamp(year=year, month=MONTH_CODES[m.group(1)], day=1)


def build_contract_table(raw: dict, valuation_date: pd.Timestamp, n_months: int,
                         power_suffix: str, gas_suffix: str, day_count: float) -> pd.DataFrame:
    """First n_months delivery months quoted for both power and gas in every sheet.

    Fixing = last business day before the delivery month; time_to_fixing ACT/day_count.
    Raises if fewer than n_months pairs exist or a contract has already fixed.
    """
    def available(suffix: str, fwd: pd.Series) -> dict:
        return {parse_delivery_month(t, valuation_date): t for t in raw["hist_prices"].columns
                if t.endswith(suffix) and t in fwd.index and t in raw["hist_vol"].index}

    power, gas = available(power_suffix, raw["power_fwd"]), available(gas_suffix, raw["gas_fwd"])
    months = sorted(set(power) & set(gas))[:n_months]
    if len(months) < n_months:
        raise ValueError(f"only {len(months)} of {n_months} monthly power/gas pairs are available")
    rows = []
    for month in months:
        p, g = power[month], gas[month]
        fixing = month - pd.offsets.BDay(1)
        rows.append({"delivery_month": month, "fixing_date": fixing,
                     "time_to_fixing": (fixing - valuation_date).days / day_count,
                     "power_ticker": p, "gas_ticker": g,
                     "power_fwd": float(raw["power_fwd"][p]), "gas_fwd": float(raw["gas_fwd"][g]),
                     "power_vol": float(raw["hist_vol"][p]), "gas_vol": float(raw["hist_vol"][g])})
    table = pd.DataFrame(rows)
    if (table["time_to_fixing"] <= 0).any():
        raise ValueError("a contract has already fixed at the valuation date")
    return table
