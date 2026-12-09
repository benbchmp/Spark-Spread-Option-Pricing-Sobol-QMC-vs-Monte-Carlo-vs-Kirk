"""Mode B (fallback): build data/bdh_template.xlsx with one BDH formula per series.

Usage:  python -m src.make_bdh_template
The template contains NO data: tickers are cell references that Ben fills after validation.
"""
from __future__ import annotations

import pandas as pd
import yaml
from openpyxl import Workbook
from openpyxl.styles import Font

OUTPUT = "data/bdh_template.xlsx"

INSTRUCTIONS = [
    "MODE B - manual Bloomberg export (use only if the Desktop API is unavailable)",
    "",
    "1. Open this file in Excel on the PC with the Bloomberg Terminal logged in and the Bloomberg Excel add-in active.",
    "2. In sheet 'series', column D: type each VALIDATED ticker (find it with SECF <GO> or by typing the name in the Terminal search bar).",
    "3. Each series sheet pulls the history with BDH from cell B1 (ticker) and B2 (field). Press 'Refresh Workbook' in the Bloomberg ribbon.",
    "4. Wait until no cell shows '#N/A Requesting Data...'.",
    "5. For each series sheet: File > Save a copy > CSV UTF-8, name: data/raw/<series_id>_<YYYYMMDD>.csv (YYYYMMDD = extraction date).",
    "6. Keep only the 2 columns date,PX_LAST with a header row 'date,PX_LAST'.",
    "7. NEVER commit this file once refreshed (it then contains Bloomberg data) nor the CSVs: they are git-ignored.",
]


def build(cfg: dict) -> Workbook:
    """Create the workbook: instructions, series list, one BDH sheet per series."""
    series = pd.read_csv(cfg["data"]["tickers_file"])
    start = cfg["data"]["start_date"].replace("-", "")
    wb = Workbook()
    ws = wb.active
    ws.title = "instructions"
    for i, line in enumerate(INSTRUCTIONS, start=1):
        ws.cell(row=i, column=1, value=line).font = Font(bold=(i == 1))

    lst = wb.create_sheet("series")
    lst.append(["series_id", "description", "field", "ticker (fill in)", "status"])
    for _, r in series.iterrows():
        lst.append([r["series_id"], r["description"], r["field"], r["ticker"] if pd.notna(r["ticker"]) else "",
                    r["status"]])

    for i, r in enumerate(series.itertuples(), start=2):
        sh = wb.create_sheet(r.series_id[:31])
        sh["A1"], sh["B1"] = "ticker", f"=series!D{i}"
        sh["A2"], sh["B2"] = "field", r.field
        sh["A3"], sh["B3"] = "start", start
        sh["A5"], sh["B5"] = "date", "PX_LAST"
        sh["A6"] = f'=IF(B1="","fill ticker in sheet series",BDH(B1,B2,B3,"","Dir=V","Days=T","Dts=S"))'
    return wb


def main() -> None:
    """Entry point."""
    with open("config.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    build(cfg).save(OUTPUT)
    print(f"Written {OUTPUT}")


if __name__ == "__main__":
    main()
