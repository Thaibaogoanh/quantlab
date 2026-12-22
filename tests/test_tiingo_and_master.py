import datetime as dt

import polars as pl

from quantlab.data import security_master
from quantlab.data.tiingo import RequestBudget, drop_frozen_tail, fetch_all, to_tiingo_symbol

D = dt.date


def test_symbol_spelling():
    assert to_tiingo_symbol("BRK.B") == "BRK-B"
    assert to_tiingo_symbol(" bf.b ") == "BF-B"


def test_frozen_tail_removed_but_real_flat_days_kept():
    df = pl.DataFrame(
        {
            "date": [D(2020, 1, d) for d in (2, 3, 6, 7, 8)],
            "close": [10.0, 10.0, 11.0, 11.0, 11.0],
            "volume": [100.0, 50.0, 70.0, 0.0, 0.0],
        }
    )
    out = drop_frozen_tail(df)
    assert out["date"].to_list() == [D(2020, 1, 2), D(2020, 1, 3), D(2020, 1, 6)]


def test_budget_blocks_until_window_frees():
    t = [0.0]
    slept = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    b = RequestBudget(per_hour=2, per_day=100, clock=lambda: t[0], sleep=sleep)
    b.acquire()
    b.acquire()
    b.acquire()  # third call in the same hour must wait ~3600s
    assert slept and 3599 < slept[0] < 3601


class _FakeClient:
    def __init__(self, fail=()):
        self.calls = []
        self.fail = set(fail)

    def daily_prices(self, sym, start):
        self.calls.append(sym)
        if sym in self.fail:
            return 500, pl.DataFrame()
        return 200, pl.DataFrame({"date": [D(2020, 1, 2)], "close": [1.0], "volume": [1.0]})


def test_fetch_all_resumes_and_retries_errors(tmp_path):
    c = _FakeClient(fail={"B"})
    log = tmp_path / "log.csv"
    r1 = fetch_all(["A", "B", "C"], c, price_dir=tmp_path, log_path=log)
    assert r1 == {"cached": 0, "ok": 2, "empty": 0, "error": 1}
    c2 = _FakeClient()
    r2 = fetch_all(["A", "B", "C"], c2, price_dir=tmp_path, log_path=log)
    assert c2.calls == ["B"]  # only the failed one is retried
    assert r2["cached"] == 2 and r2["ok"] == 1


def test_fetch_all_respects_max_requests(tmp_path):
    c = _FakeClient()
    r = fetch_all(list("ABCDE"), c, price_dir=tmp_path, log_path=tmp_path / "l.csv", max_requests=2)
    assert r["ok"] == 2 and len(c.calls) == 2


def test_security_master_flags_recycled_ticker():
    intervals = pl.DataFrame(
        {
            "ticker": ["AAL", "AAL", "XOM", "ENE"],
            "start": [D(1996, 1, 2), D(2015, 3, 23), D(1996, 1, 2), D(1996, 1, 2)],
            "end": [D(1997, 1, 15), None, None, D(2001, 11, 29)],
        }
    )
    names = intervals.select("ticker", "start").with_columns(pl.lit("x").alias("company"))
    supported = pl.DataFrame(
        {
            "ticker": ["AAL", "XOM"],
            "exchange": ["NASDAQ", "NYSE"],
            "startDate": [D(2005, 9, 27), D(1970, 1, 2)],
            "endDate": [D(2026, 12, 21), D(2026, 12, 21)],
        }
    )
    m = security_master.build(intervals, names, supported, last_date=D(2026, 12, 4))
    st = dict(zip(m["sid"], m["price_status"], strict=True))
    assert st["AAL@1996-01-02"] == "starts_late"  # Alexander & Alexander not in Tiingo
    assert st["AAL@2015-03-23"] == "covered"
    assert st["XOM@1996-01-02"] == "covered"
    assert st["ENE@1996-01-02"] == "missing"


def test_vectorised_symbol_matches_reference():
    xs = ["BRK.B", " bf.b ", "aapl", "A/B"]
    got = pl.DataFrame({"t": xs}).select(security_master.tiingo_symbol_expr(pl.col("t")))["t"]
    assert got.to_list() == [to_tiingo_symbol(x) for x in xs]


def test_chain_renames_recovers_ticker_change_only_when_safe():
    m = pl.DataFrame(
        {
            "sid": ["AOC@1996", "AON@2009", "OLD@1996", "NEW@2001"],
            "ticker": ["AOC", "AON", "OLD", "NEW"],
            "company": ["Aon Corporation", "Aon Corporation", "Oldco Inc", "Newco Inc"],
            "start": [D(1996, 1, 2), D(2009, 12, 1), D(1996, 1, 2), D(2001, 1, 2)],
            "end": [D(2009, 12, 1), None, D(2001, 1, 2), None],
            "symbol": ["AOC", "AON", "OLD", "NEW"],
            "exchange": [None, "NYSE", None, "NYSE"],
            "t_start": [None, D(1980, 1, 2), None, D(1990, 1, 2)],
            "t_end": [None, D(2026, 12, 1), None, D(2026, 12, 1)],
            "price_status": ["missing", "covered", "missing", "covered"],
        },
        schema_overrides={"exchange": pl.Utf8},
    )
    out = security_master.chain_renames(m)
    got = dict(zip(out["sid"], zip(out["symbol"], out["price_status"], strict=True), strict=True))
    assert got["AOC@1996"] == ("AON", "covered")  # same first word + history long enough
    assert got["OLD@1996"] == ("OLD", "missing")  # different company name -> never spliced


def test_research_start_year_requires_coverage_to_stay_high():
    rep = {"coverage_by_year": {1996: 0.4, 2000: 0.9, 2001: 0.8, 2002: 0.86, 2003: 0.95}}
    assert security_master.research_start_year(rep, 0.85) == 2002
