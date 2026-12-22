"""Point-in-time S&P 500 universe (roadmap Phase 1, step 1; decision D13).

Source format (fja05680/sp500 "S&P 500 Historical Components & Changes" CSV):
one row per change date, column `date` (YYYY-MM-DD) and column `tickers`
(comma-separated list of ALL constituents as of that date).

Semantics you must implement (and that the tests in tests/test_universe.py check):
- As-of: on day d the members are the ticker list of the latest snapshot with date <= d.
  A snapshot dated after d must never influence the answer (no look-ahead).
- Intervals are half-open [start, end): `end` is the first snapshot date where the ticker
  is no longer present; `end` is null if the ticker is still a member in the last snapshot.
- A ticker that leaves and re-joins gets two separate intervals.
- Before the first snapshot there is no universe: raise ValueError (do not guess).

TODO(learner): implement the three functions. Then remove the `todo` marker in the tests.
Hints are in docs/reference/status.md under "Bài đang làm"; ask for hint 1/2 if stuck.
"""

from __future__ import annotations

import datetime as dt

import polars as pl


def snapshots_to_intervals(snapshots: pl.DataFrame) -> pl.DataFrame:
    """Convert snapshots (`date`: Date, `tickers`: Utf8 comma-separated) into intervals.

    Returns columns: `ticker` (Utf8), `start` (Date), `end` (Date, nullable),
    sorted by (`ticker`, `start`).
    """
    raise NotImplementedError


def members_at(intervals: pl.DataFrame, day: dt.date) -> set[str]:
    """Tickers that are members on `day` (as-of semantics, half-open intervals)."""
    raise NotImplementedError


def monthly_universe(intervals: pl.DataFrame, month_ends: list[dt.date]) -> pl.DataFrame:
    """Long table (`date`, `ticker`) with the members on each month-end date.

    Must agree with `members_at` for every date. Prefer a vectorised join over a Python loop.
    """
    raise NotImplementedError
