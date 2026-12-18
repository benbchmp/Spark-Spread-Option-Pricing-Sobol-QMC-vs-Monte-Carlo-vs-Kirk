"""Tests for ticker parsing and the contract table (synthetic workbook content)."""
import pandas as pd
import pytest

from src.market_data import build_contract_table, parse_delivery_month, resolve_path

VAL = pd.Timestamp("2026-11-10")


def _raw():
    power = [f"ELGBM {m} BCFV Index" for m in ("Z26", "F27", "G27")]
    gas = [f"{m} Comdty" for m in ("LFTZ6", "LFTF7", "LFTG7")]
    hist = pd.DataFrame(100.0, index=pd.bdate_range("2026-10-01", periods=30), columns=power + gas)
    return {"power_fwd": pd.Series([100.0, 110.0, 105.0], index=power),
            "gas_fwd": pd.Series([40.0, 45.0, 44.0], index=gas),
            "hist_prices": hist, "hist_vol": pd.Series(0.5, index=power + gas), "ois": None}


@pytest.mark.parametrize("ticker,expected", [("ELGBM Z26 BCFV Index", "2026-12-01"),
                                             ("LFTZ6 Comdty", "2026-12-01"),
                                             ("LFTF7 Comdty", "2027-01-01"),
                                             ("ELGBM X28 BCFV Index", "2028-11-01")])
def test_parse_delivery_month(ticker, expected):  # spec test 10
    assert parse_delivery_month(ticker, VAL) == pd.Timestamp(expected)


def test_parse_rejects_unknown_ticker():
    with pytest.raises(ValueError):
        parse_delivery_month("FOO Index", VAL)


def test_contract_table_fixings_and_times():
    t = build_contract_table(_raw(), VAL, 3, "Index", "Comdty", 365.0)
    assert list(t["fixing_date"]) == [pd.Timestamp(d) for d in ("2026-11-30", "2026-12-31", "2027-01-29")]
    assert t["time_to_fixing"].iloc[0] == pytest.approx(20 / 365)
    assert list(t["power_fwd"]) == [100.0, 110.0, 105.0] and list(t["gas_fwd"]) == [40.0, 45.0, 44.0]


def test_contract_table_requires_enough_months():
    with pytest.raises(ValueError):
        build_contract_table(_raw(), VAL, 4, "Index", "Comdty", 365.0)


def test_resolve_path_is_case_insensitive(tmp_path):
    (tmp_path / "SS-OP-Datas.xlsx").write_bytes(b"x")
    assert resolve_path(tmp_path / "SS-OP-DATAS.xlsx").name.lower() == "ss-op-datas.xlsx"
    with pytest.raises(FileNotFoundError):
        resolve_path(tmp_path / "missing.xlsx")
