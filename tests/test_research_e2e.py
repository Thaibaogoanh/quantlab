"""End-to-end on the synthetic market: the whole chain runs and finds the planted effect.

These numbers are NOT research results; they only prove the machinery works.
"""

import datetime as dt

import polars as pl

from quantlab.backtest import BTConfig
from quantlab.data.panel import build_price_panel, market_daily
from quantlab.research import bt_stage, cv_stage, ic_stage
from quantlab.signals.normalize import normalize
from quantlab.signals.price import daily_features
from quantlab.signals.registry import BY_NAME
from quantlab.synthetic import make_market

D = dt.date


def test_full_chain_on_synthetic_market():
    prices, ff, master = make_market(n=40, end=D(2007, 12, 31), seed=31)
    for f in ("SMB", "HML", "RMW", "CMA", "UMD"):
        ff = ff.with_columns(pl.lit(0.0).alias(f))
    panel = build_price_panel(prices, ff, master, last_price_date=D(2007, 12, 31), min_price=0.0)
    sigs = ["mom_12_1", "vol_63", "strev_1"]
    panel = normalize(panel, sigs, signs={s: BY_NAME[s].sign for s in sigs})

    table, _ = ic_stage(panel, sigs)
    assert table.filter(pl.col("signal") == "mom_12_1")["ic_mean"].item() > 0

    first = int(panel["midx"].min()) + 48
    cv = cv_stage(
        panel,
        [f"z_{s}" for s in sigs],
        first,
        val_len=12,
        horizon=1,
        embargo=1,
        models=("equal", "ridge"),
    )
    assert cv["ridge"]["oos_ic_mean"] > 0

    ffm = ff.group_by(pl.col("date").dt.month_end()).agg(
        [((pl.col(c) + 1).product() - 1).alias(c) for c in ff.columns if c != "date"]
    )
    daily = daily_features(prices, market_daily(ff))
    preds = cv["ridge"]["pred"].filter(pl.col("date") <= D(2006, 6, 30))
    res = bt_stage(
        panel,
        preds,
        daily,
        ff,
        ffm,
        BTConfig(mode="naive", use_industry=False),
        [1e7, 1e9],
        n_trials=3,
        var_sr=0.01,
    )
    small, big = res["10000000"], res["1000000000"]
    assert small["net"]["months"] > 10
    assert big["cost_impact_monthly"] > small["cost_impact_monthly"]
    assert 0.0 <= small["net"]["dsr"] <= 1.0
