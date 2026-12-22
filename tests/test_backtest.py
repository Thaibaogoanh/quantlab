import datetime as dt

import polars as pl
import pytest

from quantlab.backtest import BTConfig, run
from quantlab.data.panel import build_price_panel, market_daily
from quantlab.models.combine import walk_forward_predict
from quantlab.models.cv import walk_forward
from quantlab.signals.normalize import normalize
from quantlab.signals.price import daily_features
from quantlab.synthetic import make_market

D = dt.date


@pytest.fixture(scope="module")
def setup():
    prices, ff, master = make_market(n=40, end=D(2006, 12, 31), seed=21)
    for f in ("SMB", "HML", "RMW", "CMA", "UMD"):
        ff = ff.with_columns(pl.lit(0.0).alias(f))
    panel = build_price_panel(prices, ff, master, last_price_date=D(2006, 12, 31), min_price=0.0)
    panel = normalize(panel, ["mom_12_1"])
    months = sorted(panel["midx"].unique().to_list())
    folds = walk_forward(months, months[0] + 36, test_len=12, min_train=24)
    preds, _ = walk_forward_predict(panel, ["z_mom_12_1"], folds, "equal", 12, 1, 1)
    daily = daily_features(prices, market_daily(ff))
    return panel, preds, daily, ff


@pytest.mark.parametrize("mode", ["naive", "opt"])
def test_backtest_runs_and_respects_constraints(setup, mode):
    panel, preds, daily, ff = setup
    cfg = BTConfig(mode=mode, max_weight=0.1, gross=2.0, use_industry=False)
    out = run(panel, preds.filter(pl.col("date") <= D(2005, 6, 30)), daily, ff, cfg)
    assert out.height > 6
    assert (out["gross_leverage"] <= 2.0 + 1e-5).all()
    assert (out["max_violation"] < 1e-5).all()
    assert (out["net"] <= out["gross"] + 1e-12).all()  # costs never negative
    if mode == "opt":
        assert out["beta_mkt"].abs().max() < 1e-5


def test_higher_aum_costs_more(setup):
    panel, preds, daily, ff = setup
    p = preds.filter(pl.col("date") <= D(2005, 3, 31))
    small = run(panel, p, daily, ff, BTConfig(mode="naive", aum=1e7, use_industry=False))
    big = run(panel, p, daily, ff, BTConfig(mode="naive", aum=1e9, use_industry=False))
    assert big["cost_impact"].sum() > small["cost_impact"].sum()
    # naive weights do not depend on AUM -> identical gross returns
    assert small["gross"].to_list() == pytest.approx(big["gross"].to_list())


def test_sensitivity_eta_and_delisting(setup):
    from quantlab.research import bt_sensitivity

    panel, preds, daily, ff = setup
    p = preds.filter(pl.col("date") <= D(2005, 3, 31))
    ffm = (
        ff.with_columns(pl.col("date").dt.month_end().alias("m"))
        .group_by("m")
        .agg(pl.col(c).sum() for c in ("Mkt_RF", "SMB", "HML", "RMW", "CMA", "UMD", "RF"))
        .rename({"m": "date"})
    )
    base = BTConfig(mode="naive", aum=1e8, use_industry=False)
    out = bt_sensitivity(panel, p, daily, ff, ffm, base, eta_mults=(0.5, 2.0), delist=(-1.0,))
    assert set(out) == {"eta_x0.5", "eta_x2.0", "delist_-1.0"}
    lo, hi = out["eta_x0.5"], out["eta_x2.0"]
    assert hi["cost_impact_monthly"] > lo["cost_impact_monthly"]
    assert hi["net"]["mean_monthly"] < lo["net"]["mean_monthly"]
