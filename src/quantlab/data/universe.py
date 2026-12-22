"""Point-in-time S&P 500 universe (roadmap Phase 1, step 1; decision D13).

Source format (fja05680/sp500 "S&P 500 Historical Components.csv"):
one row per change date, column `date` (YYYY-MM-DD) and column `tickers`
(comma-separated list of ALL constituents as of that date).

Semantics (checked by tests/test_universe.py):
- As-of: on day d the members are the ticker list of the latest snapshot with date <= d.
  A snapshot dated after d never influences the answer (no look-ahead).
- Intervals are half-open [start, end): `end` is the first snapshot date where the ticker
  is no longer present; `end` is null if the ticker is still a member in the last snapshot.
- A ticker that leaves and re-joins gets two separate intervals.
- Before the first snapshot there is no universe: ValueError (we never guess).

Note: a *ticker* is not a company (e.g. AAL = Alexander & Alexander in 1996, American Airlines
from 2015). This module only answers "which ticker strings were members when"; mapping tickers
to permanent security ids is the job of the security master (decision D14).
"""

from __future__ import annotations

import datetime as dt

import polars as pl

_INTERVAL_SCHEMA = {"ticker": pl.Utf8, "start": pl.Date, "end": pl.Date}


def snapshots_to_intervals(snapshots: pl.DataFrame) -> pl.DataFrame:
    """Convert snapshots (`date`: Date, `tickers`: Utf8 comma-separated) into intervals.

    Returns columns `ticker`, `start`, `end` (nullable), sorted by (`ticker`, `start`).
    Idea: number snapshots 0..n-1; for each ticker, a run of consecutive snapshot numbers is one
    membership spell. `idx - rank_within_ticker` is constant inside a run ("gaps and islands").
    """
    if snapshots.height == 0:
        return pl.DataFrame(schema=_INTERVAL_SCHEMA)
    if snapshots["date"].is_duplicated().any():
        raise ValueError("duplicate snapshot dates")

    snaps = snapshots.sort("date").with_row_index("idx").with_columns(pl.col("idx").cast(pl.Int64))
    n = snaps.height
    idx_to_date = snaps.select("idx", "date")

    long = (
        snaps.select("idx", pl.col("tickers").str.split(",").alias("ticker"))
        .explode("ticker")
        .with_columns(pl.col("ticker").str.strip_chars())
        .filter(pl.col("ticker").is_not_null() & (pl.col("ticker") != ""))
        .unique(["idx", "ticker"])
        .sort(["ticker", "idx"])
        .with_columns(
            (pl.col("idx") - pl.col("idx").rank("ordinal").over("ticker").cast(pl.Int64)).alias(
                "run"
            )
        )
    )
    runs = long.group_by(["ticker", "run"]).agg(
        pl.col("idx").min().alias("first_idx"), pl.col("idx").max().alias("last_idx")
    )
    out = (
        runs.join(idx_to_date.rename({"idx": "first_idx", "date": "start"}), on="first_idx")
        .with_columns((pl.col("last_idx") + 1).alias("end_idx"))
        .join(idx_to_date.rename({"idx": "end_idx", "date": "end"}), on="end_idx", how="left")
        # end_idx == n means "still a member in the last snapshot" -> left join gives null
        .select("ticker", "start", "end")
        .sort(["ticker", "start"])
    )
    assert out.filter(pl.col("end").is_null()).height == long.filter(pl.col("idx") == n - 1).height
    return out


def _first_date(intervals: pl.DataFrame) -> dt.date:
    if intervals.height == 0:
        raise ValueError("empty universe")
    return intervals["start"].min()  # type: ignore[return-value]


def _active(start: pl.Expr, end: pl.Expr, day: pl.Expr) -> pl.Expr:
    return (start <= day) & (end.is_null() | (end > day))


def members_at(intervals: pl.DataFrame, day: dt.date) -> set[str]:
    """Tickers that are members on `day` (as-of semantics, half-open intervals)."""
    if day < _first_date(intervals):
        raise ValueError(f"{day} is before the first snapshot; no universe defined")
    mask = _active(pl.col("start"), pl.col("end"), pl.lit(day))
    return set(intervals.filter(mask)["ticker"].to_list())


def monthly_universe(intervals: pl.DataFrame, month_ends: list[dt.date]) -> pl.DataFrame:
    """Long table (`date`, `ticker`) with the members on each date in `month_ends`.

    Vectorised: cross join (dates x intervals) then filter. Size is ~#dates x #intervals
    (~400 x ~1.5k for S&P 500 since 1996), small enough that a range join is not needed.
    """
    if not month_ends:
        return pl.DataFrame(schema={"date": pl.Date, "ticker": pl.Utf8})
    if min(month_ends) < _first_date(intervals):
        raise ValueError("a requested date is before the first snapshot")
    dates = pl.DataFrame({"date": month_ends}, schema={"date": pl.Date}).unique()
    return (
        dates.join(intervals, how="cross")
        .filter(_active(pl.col("start"), pl.col("end"), pl.col("date")))
        .select("date", "ticker")
        .unique()
        .sort(["date", "ticker"])
    )


def load_snapshots_csv(path: str) -> pl.DataFrame:
    """Read the fja05680 historical components CSV into (`date`: Date, `tickers`: Utf8)."""
    return pl.read_csv(path, schema={"date": pl.Utf8, "tickers": pl.Utf8}).with_columns(
        pl.col("date").str.to_date("%Y-%m-%d")
    )
