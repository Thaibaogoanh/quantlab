import datetime as dt

import numpy as np
import polars as pl
import pytest

from quantlab.vn.panel import build_vn_panel, daily_flags

D = dt.date


def _bdays(start: D, end: D) -> list[D]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


START, END = D(2013, 1, 1), D(2015, 6, 30)


def make_vn(codes=("AAA", "BBB"), start=START, end=END, seed=0, floors=None):
    rng = np.random.default_rng(seed)
    rows = []
    for c in codes:
        px = 20.0
        for d in _bdays(start, end):
            ref = px
            px = float(np.clip(px * np.exp(rng.normal(0.0003, 0.02)), ref * 0.931, ref * 1.069))
            fl = (floors or {}).get(c, lambda _d: "HOSE")(d)
            rows.append(
                {
                    "code": c,
                    "date": d,
                    "floor": fl,
                    "basicPrice": ref,
                    "ceilingPrice": round(ref * 1.07, 6),
                    "floorPrice": round(ref * 0.93, 6),
                    "close": px,
                    "adClose": px,
                    "adHigh": px * 1.01,
                    "adLow": px * 0.99,
                    "nmVolume": 1e5,
                    "nmValue": px * 1e3 * 1e5,
                }
            )
    return pl.DataFrame(rows)


def test_limit_flags():
    d = pl.DataFrame(
        {
            "code": ["A"] * 3,
            "date": [D(2020, 1, 2), D(2020, 1, 3), D(2020, 1, 6)],
            "close": [10.7, 9.3, 10.0],
            "ceilingPrice": [10.7, 10.7, 10.7],
            "floorPrice": [9.3, 9.3, 9.3],
            "adClose": [10.7, 9.3, 10.0],
            "nmVolume": [1.0, 1.0, 0.0],
        }
    )
    f = daily_flags(d)
    assert f["hit_up"].to_list() == [True, False, False]
    assert f["hit_dn"].to_list() == [False, True, False]
    assert f["traded"].to_list() == [True, True, False]


def test_label_runs_exec_to_exec_and_signals_are_gap_safe():
    daily = make_vn()
    p = build_vn_panel(daily, last_date=D(2015, 6, 30))
    a = daily.filter(pl.col("code") == "AAA").sort("date")
    ym = a.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("ym"))
    g = ym.group_by("ym").agg(
        pl.col("adClose").first().alias("f"), pl.col("adClose").last().alias("l")
    )
    first = dict(zip(g["ym"], g["f"], strict=True))
    last = dict(zip(g["ym"], g["l"], strict=True))
    row = p.filter((pl.col("code") == "AAA") & (pl.col("date") == D(2014, 3, 31))).row(
        0, named=True
    )
    assert row["label"] == pytest.approx(first["2014-05"] / first["2014-04"] - 1)
    assert row["mom_12_1"] == pytest.approx(last["2014-02"] / last["2013-03"] - 1)
    assert row["strev_1"] == pytest.approx(-(last["2014-03"] / last["2014-02"] - 1))


def test_universe_uses_floor_at_formation_date():
    moved = D(2014, 6, 15)
    daily = make_vn(floors={"BBB": lambda d: "HOSE" if d < moved else "UPCOM"})
    p = build_vn_panel(daily, last_date=D(2015, 6, 30), min_value=0)
    b = p.filter(pl.col("code") == "BBB")
    assert b.filter(pl.col("date") == D(2014, 5, 31))["in_univ"].item()
    assert not b.filter(pl.col("date") == D(2014, 6, 30))["in_univ"].item()
    # the label of the last HOSE month still exists (left HOSE while held)
    assert b.filter(pl.col("date") == D(2014, 5, 31))["label"].is_not_null().item()


def test_delisted_series_gets_return_to_last_price_with_convention():
    daily = make_vn().filter(~((pl.col("code") == "BBB") & (pl.col("date") > D(2014, 4, 10))))
    p0 = build_vn_panel(daily, last_date=D(2015, 6, 30), delist_return=0.0)
    p1 = build_vn_panel(daily, last_date=D(2015, 6, 30), delist_return=-0.3)
    r0 = p0.filter((pl.col("code") == "BBB") & (pl.col("date") == D(2014, 3, 31))).row(
        0, named=True
    )
    r1 = p1.filter((pl.col("code") == "BBB") & (pl.col("date") == D(2014, 3, 31))).row(
        0, named=True
    )
    assert r0["delisted"]
    assert (1 + r1["label"]) == pytest.approx((1 + r0["label"]) * 0.7)


def test_future_changes_do_not_alter_past_signals():
    daily = make_vn()
    cut = D(2014, 9, 30)
    p = build_vn_panel(daily, last_date=D(2015, 6, 30))
    bumped = daily.with_columns(
        pl.when(pl.col("date") > cut)
        .then(pl.col("adClose") * 3)
        .otherwise(pl.col("adClose"))
        .alias("adClose")
    )
    q = build_vn_panel(bumped, last_date=D(2015, 6, 30))
    cols = ["code", "date", "mom_12_1", "mom_6_1", "strev_1", "wrev_5", "in_univ"]
    a = p.filter(pl.col("date") <= cut).select(cols).sort("code", "date")
    b = q.filter(pl.col("date") <= cut).select(cols).sort("code", "date")
    assert a.equals(b)


def test_panel_to_study_end_to_end():
    from quantlab.vn.study import VNCosts, run_study

    codes = [f"C{i:02d}" for i in range(30)]
    daily = make_vn(codes=codes, seed=5)
    p = build_vn_panel(daily, last_date=END, min_value=0)
    res = run_study(p.filter(pl.col("date") >= D(2014, 1, 31)), VNCosts())
    assert res["primary"]["variant"] == "strev_1|limit"
    assert set(res["signals"]) == {"mom_12_1", "mom_6_1", "strev_1", "wrev_5"}
    assert res["dsr_inputs"]["n_trials_raw"] == 12
