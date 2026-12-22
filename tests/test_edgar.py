import datetime as dt

import polars as pl

from quantlab.data import edgar

D = dt.date


def _facts(rows):
    return pl.DataFrame(rows, schema=["cik", "group", "end", "filed", "val"], orient="row")


F = _facts(
    [
        # FY2019 assets filed 2020-02-20; FY2020 filed 2021-02-18; FY2020 restated 2021-06-01
        (1, "assets", D(2019, 12, 31), D(2020, 2, 20), 100.0),
        (1, "assets", D(2020, 12, 31), D(2021, 2, 18), 120.0),
        (1, "assets", D(2019, 12, 31), D(2021, 2, 18), 101.0),  # comparative in FY2020 10-K
        (1, "assets", D(2020, 12, 31), D(2021, 6, 1), 125.0),  # restatement 10-K/A
    ]
)


def q(*dates, cik=1):
    return pl.DataFrame({"cik": [cik] * len(dates), "date": list(dates)})


def test_asof_never_sees_future_filings():
    out = edgar.asof(F, q(D(2020, 2, 20), D(2020, 2, 21), D(2021, 2, 19), D(2021, 6, 2)), "assets")
    # filed day itself is not usable (lag 1 day); restatement only from its own filing
    assert out["assets"].to_list() == [None, 100.0, 120.0, 125.0]
    assert out["assets_end"].to_list()[1:] == [D(2019, 12, 31), D(2020, 12, 31), D(2020, 12, 31)]


def test_older_period_refiling_does_not_replace_current():
    out = edgar.asof(F, q(D(2021, 3, 1)), "assets")
    assert out["assets"].item() == 120.0  # not 101 (the comparative for 2019)


def test_stale_value_becomes_null():
    out = edgar.asof(F, q(D(2023, 1, 1)), "assets")
    assert out["assets"].item() is None


def test_prior_year_value_as_known_then():
    cur = edgar.asof(F, q(D(2021, 3, 1)), "assets")
    out = edgar.asof_prior_year(F, cur, "assets")
    assert out["assets_prev"].item() == 101.0  # latest version of FY2019 filed by 2021-03-01


def test_future_filing_does_not_change_past_answer():
    base = edgar.asof(F, q(D(2021, 3, 1)), "assets")["assets"].item()
    extra = pl.concat([F, _facts([(1, "assets", D(2021, 12, 31), D(2022, 2, 15), 999.0)])])
    assert edgar.asof(extra, q(D(2021, 3, 1)), "assets")["assets"].item() == base


def test_select_kind_keeps_annual_flows_and_resolves_alias_priority():
    raw = pl.DataFrame(
        {
            "cik": [1, 1, 1, 1],
            "group": ["revenue"] * 4,
            "priority": [1, 0, 0, 0],
            "val": [10.0, 11.0, 3.0, 12.0],
            "start": [D(2020, 1, 1), D(2020, 1, 1), D(2020, 10, 1), D(2020, 1, 1)],
            "end": [D(2020, 12, 31)] * 4,
            "form": ["10-K", "10-K", "10-K", "10-Q"],
            "filed": [D(2021, 2, 1)] * 4,
            "accn": ["a"] * 4,
        },
        schema=edgar.FACT_SCHEMA,
    )
    out = edgar.select_kind(raw)
    assert out["val"].to_list() == [11.0]  # quarter dropped, 10-Q dropped, priority 0 wins


def test_normalize_name():
    assert edgar.normalize_name("The Procter & Gamble Company") == "PROCTER AND GAMBLE"
    assert edgar.normalize_name("Apple Inc.") == "APPLE"
    assert edgar.normalize_name("AT&T Corp. (Old)") == "AT AND T"


def test_match_ciks_priority_and_ambiguity():
    master = pl.DataFrame(
        {
            "sid": ["A@1", "B@1", "C@1", "D@1"],
            "symbol": ["A", "B", "C", "D"],
            "company": ["Alpha Inc", "Beta Corp", "Gamma Co", "Delta"],
            "end": [None, D(2001, 1, 1), D(2001, 1, 1), D(2001, 1, 1)],
        }
    )
    lookup = pl.DataFrame({"norm": ["BETA", "GAMMA", "GAMMA"], "cik": [2, 3, 4]})
    live = pl.DataFrame({"ticker": ["A"], "cik": [1]})
    out = edgar.match_ciks(master, lookup, live)
    got = dict(zip(out["sid"], zip(out["cik"], out["cik_source"], strict=True), strict=True))
    assert got["A@1"] == (1, "ticker_live")
    assert got["B@1"] == (2, "name_unique")
    assert got["C@1"] == (None, "ambiguous")
    assert got["D@1"] == (None, "unmatched")
