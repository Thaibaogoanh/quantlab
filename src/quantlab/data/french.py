"""Ken French Data Library: FF5 (2x3) + momentum, daily and monthly (decision D1).

The CSVs inside the zips have free-text preambles, a header line starting with ',',
data rows keyed by YYYYMMDD (daily) or YYYYMM (monthly), and for monthly files a second
"Annual Factors" block that we must NOT mix in. Values are in percent -> divide by 100.
-99.99 / -999 are missing-value codes.
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from pathlib import Path

import polars as pl

from quantlab.data.fetch import RawFile

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff5_daily": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom_daily": "F-F_Momentum_Factor_daily_CSV.zip",
    "ff5_monthly": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom_monthly": "F-F_Momentum_Factor_CSV.zip",
}


def raw_files() -> list[RawFile]:
    return [RawFile("french", name, BASE + name) for name in FILES.values()]


def parse_french_csv(text: str, freq: str) -> pl.DataFrame:
    """Parse the FIRST data block of a Ken French CSV. freq: 'D' (YYYYMMDD) or 'M' (YYYYMM)."""
    key_len = {"D": 8, "M": 6}[freq]
    lines = text.splitlines()
    header_i = next(i for i, ln in enumerate(lines) if ln.startswith(",") and ln.strip(", "))
    cols = [c.strip() for c in lines[header_i].split(",")[1:]]
    rows = []
    for ln in lines[header_i + 1 :]:
        parts = [p.strip() for p in ln.split(",")]
        if not parts[0].isdigit() or len(parts[0]) != key_len:
            break  # end of first block (blank line, copyright, or "Annual Factors")
        rows.append(parts)
    if not rows:
        raise ValueError("no data rows found")
    if freq == "D":
        dates = [dt.datetime.strptime(r[0], "%Y%m%d").date() for r in rows]
    else:  # month label -> month-end date
        dates = []
        for r in rows:
            y, m = int(r[0][:4]), int(r[0][4:])
            nxt = dt.date(y + (m == 12), m % 12 + 1, 1)
            dates.append(nxt - dt.timedelta(days=1))
    data = {"date": dates}
    for j, c in enumerate(cols, start=1):
        vals = [float(r[j]) for r in rows]
        data[c] = [None if v <= -99.99 else v / 100.0 for v in vals]
    df = pl.DataFrame(data).with_columns(pl.col("date").cast(pl.Date))
    return df.rename({c: c.replace("-", "_").replace(" ", "") for c in df.columns})


def read_zip(path: Path, freq: str) -> pl.DataFrame:
    with zipfile.ZipFile(path) as z:
        (name,) = [n for n in z.namelist() if n.lower().endswith(".csv")]
        text = io.TextIOWrapper(z.open(name), encoding="latin-1").read()
    return parse_french_csv(text, freq)


def build_factors(raw_dir: Path) -> dict[str, pl.DataFrame]:
    """{"daily", "monthly"} -> columns date, Mkt_RF, SMB, HML, RMW, CMA, RF, UMD."""
    out = {}
    for freq, label in (("D", "daily"), ("M", "monthly")):
        ff5 = read_zip(raw_dir / FILES[f"ff5_{label}"], freq)
        mom = read_zip(raw_dir / FILES[f"mom_{label}"], freq)
        (mom_col,) = [c for c in mom.columns if c != "date"]
        df = ff5.join(mom.rename({mom_col: "UMD"}), on="date", how="left").sort("date")
        out[label] = df
    return out
