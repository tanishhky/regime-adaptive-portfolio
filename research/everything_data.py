"""Data for research/everything.py. Writes to data/raw/everything/ (gitignored).

  sp500_members.csv     CRSP S&P 500 membership spells (permno, start, end)
  sp500_daily.csv.gz    CRSP daily total returns, market cap and SIC code for every
                        stock that was a member at any time from 1999 to 2025
  sectors_tr_long.csv   sector SPDR ETFs and SPY, adjusted closes, from December 1998

CRSP data stays local (licence); only code and aggregate results are committed.
Needs a WRDS entry in ~/.pgpass.

    python research/everything_data.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "everything"


def _connect():
    import psycopg2
    line = next(l for l in open(os.path.expanduser("~/.pgpass")).read().splitlines()
                if l.startswith("wrds-pgdata"))
    return psycopg2.connect(host="wrds-pgdata.wharton.upenn.edu", port=9737, dbname="wrds",
                            user=line.split(":")[3], sslmode="require")


def crsp() -> None:
    con = _connect()
    mem = pd.read_sql("select permno, mbrstartdt as start, mbrenddt as end from crsp.dsp500list_v2 "
                      "where mbrenddt >= '1999-01-01'", con)
    mem.to_csv(OUT / "sp500_members.csv", index=False)
    permnos = ",".join(str(int(p)) for p in sorted(mem.permno.unique()))
    parts = []
    for y in range(1999, 2026):
        q = (f"select permno, dlycaldt as date, dlyret as ret, dlycap as cap, siccd as sic "
             f"from crsp.dsf_v2 where permno in ({permnos}) "
             f"and dlycaldt between '{y}-01-01' and '{y}-12-31'")
        d = pd.read_sql(q, con)
        parts.append(d)
        print(y, len(d), flush=True)
    pd.concat(parts).to_csv(OUT / "sp500_daily.csv.gz", index=False, compression="gzip")


def etfs() -> None:
    import yfinance as yf
    tk = ["SPY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    px = yf.download(tk, start="1998-12-22", end="2026-01-01", auto_adjust=True, progress=False)["Close"]
    px.index.name = "Date"
    px.to_csv(OUT / "sectors_tr_long.csv")
    print("etfs", px.shape, px.index.min().date(), px.index.max().date())


def universes() -> None:
    """Adjusted closes for the paper's three other universes (coupons and dividends in)."""
    import yfinance as yf
    tk = ["SPY", "DBC", "EEM", "EFA", "GLD", "IEF", "TLT", "VNQ", "EWG", "EWJ", "EWU", "EWY",
          "EWZ", "FXI", "MTUM", "QUAL", "SIZE", "USMV", "VLUE"]
    px = yf.download(tk, start="2007-01-01", end="2026-01-01", auto_adjust=True, progress=False)["Close"]
    px.index.name = "Date"
    px.to_csv(OUT / "universes_tr.csv")
    print("universes", px.shape, px.index.min().date(), px.index.max().date())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "sectors_tr_long.csv").exists():
        etfs()
    if not (OUT / "universes_tr.csv").exists():
        universes()
    if not (OUT / "sp500_daily.csv.gz").exists():
        crsp()
