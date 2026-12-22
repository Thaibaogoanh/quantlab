"""Spec for quantlab.data.universe. Remove `pytestmark` once implemented: these must all pass."""

import datetime as dt

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quantlab.data.universe import members_at, monthly_universe, snapshots_to_intervals

pytestmark = pytest.mark.todo  # TODO(learner): delete this line when you start the step

D = dt.date


def _snaps(rows: list[tuple[dt.date, list[str]]]) -> pl.DataFrame:
    return pl.DataFrame(
        {"date": [d for d, _ in rows], "tickers": [",".join(t) for _, t in rows]},
        schema={"date": pl.Date, "tickers": pl.Utf8},
    )


SNAPS = _snaps(
    [
        (D(2000, 1, 3), ["AAA", "BBB", "CCC"]),
        (D(2000, 3, 1), ["AAA", "CCC", "DDD"]),  # BBB out, DDD in
        (D(2000, 6, 1), ["AAA", "BBB", "DDD"]),  # BBB re-joins, CCC out
    ]
)


def test_intervals_half_open_and_rejoin():
    iv = snapshots_to_intervals(SNAPS)
    bbb = iv.filter(pl.col("ticker") == "BBB").sort("start")
    assert bbb.select("start", "end").rows() == [
        (D(2000, 1, 3), D(2000, 3, 1)),
        (D(2000, 6, 1), None),
    ]
    ccc = iv.filter(pl.col("ticker") == "CCC")
    assert ccc.select("start", "end").rows() == [(D(2000, 1, 3), D(2000, 6, 1))]


def test_members_on_change_date_uses_new_list():
    iv = snapshots_to_intervals(SNAPS)
    assert members_at(iv, D(2000, 3, 1)) == {"AAA", "CCC", "DDD"}
    assert members_at(iv, D(2000, 2, 29)) == {"AAA", "BBB", "CCC"}


def test_before_first_snapshot_raises():
    iv = snapshots_to_intervals(SNAPS)
    with pytest.raises(ValueError):
        members_at(iv, D(1999, 12, 31))


def test_monthly_universe_matches_members_at():
    iv = snapshots_to_intervals(SNAPS)
    month_ends = [D(2000, 1, 31), D(2000, 3, 31), D(2000, 7, 31)]
    mu = monthly_universe(iv, month_ends)
    for d in month_ends:
        assert set(mu.filter(pl.col("date") == d)["ticker"]) == members_at(iv, d)


# --- property test: no look-ahead -------------------------------------------------------

_TICKERS = st.sampled_from([f"T{i}" for i in range(12)])
_SNAP_LISTS = st.lists(st.sets(_TICKERS, min_size=1, max_size=8), min_size=2, max_size=8)


@settings(max_examples=200, deadline=None)
@given(lists=_SNAP_LISTS, query_offset=st.integers(0, 400), extra=st.sets(_TICKERS, min_size=1))
def test_future_snapshot_does_not_change_the_past(lists, query_offset, extra):
    """Appending a snapshot dated after `day` must not change the answer for `day`."""
    start = D(2001, 1, 1)
    dates = [start + dt.timedelta(days=30 * i) for i in range(len(lists))]
    rows = [(d, sorted(t)) for d, t in zip(dates, lists, strict=True)]
    day = start + dt.timedelta(days=query_offset)
    if day > dates[-1]:
        day = dates[-1]
    before = members_at(snapshots_to_intervals(_snaps(rows)), day)
    future = rows + [(dates[-1] + dt.timedelta(days=30), sorted(extra))]
    after = members_at(snapshots_to_intervals(_snaps(future)), day)
    assert before == after


@settings(max_examples=200, deadline=None)
@given(lists=_SNAP_LISTS)
def test_members_equal_latest_snapshot_on_every_snapshot_date(lists):
    start = D(2001, 1, 1)
    dates = [start + dt.timedelta(days=30 * i) for i in range(len(lists))]
    iv = snapshots_to_intervals(_snaps([(d, sorted(t)) for d, t in zip(dates, lists, strict=True)]))
    for d, t in zip(dates, lists, strict=True):
        assert members_at(iv, d) == set(t)
