import datetime as dt

import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from quantlab.data.panel import build_price_panel, market_daily
from quantlab.signals.normalize import normalize
from quantlab.signals.price import daily_features, lag_months, month_end_rows
from quantlab.signals.registry import PRICE, SIGNALS
from quantlab.synthetic import make_market

D = dt.date
PRICES, FF, MASTER = make_market(n=12, end=D(2002, 12, 31), seed=1)
FEATS = ["vol_63", "beta_252", "idiovol_252", "high52", "amihud", "maxret_21", "log_dvol_21"]


@settings(max_examples=15, deadline=None)
@given(cut=st.integers(300, 700), bump=st.floats(0.5, 2.0))
def test_daily_features_do_not_look_ahead(cut, bump):
    """Changing prices strictly after day `cut` leaves every feature up to `cut` unchanged."""
    days = sorted(PRICES["date"].unique().to_list())
    cutoff = days[cut]
    base = daily_features(PRICES, market_daily(FF)).filter(pl.col("date") <= cutoff)
    shocked = PRICES.with_columns(
        pl.when(pl.col("date") > cutoff)
        .then(pl.col("adjClose") * bump)
        .otherwise(pl.col("adjClose")),
        pl.when(pl.col("date") > cutoff).then(pl.col("close") * bump).otherwise(pl.col("close")),
    )
    after = daily_features(shocked, market_daily(FF)).filter(pl.col("date") <= cutoff)
    for c in FEATS:
        a, b = base[c].fill_null(-9.0), after[c].fill_null(-9.0)
        assert ((a - b).abs() < 1e-12).all(), c


def test_lag_months_is_gap_safe():
    df = pl.DataFrame({"symbol": ["A"] * 3, "midx": [10, 11, 13], "x": [1.0, 2.0, 4.0]})
    out = lag_months(df, "x", 1, "x_l1")
    assert out["x_l1"].to_list() == [None, 1.0, None]  # month 12 missing -> no silent shift


def test_month_end_rows_take_last_trading_day():
    me = month_end_rows(daily_features(PRICES, market_daily(FF)))
    jan = me.filter(
        (pl.col("symbol") == "S000")
        & (pl.col("date").dt.month() == 1)
        & (pl.col("date").dt.year() == 2001)
    )
    assert jan["date"].item() == D(2001, 1, 31)


def test_normalize_per_date_only_and_bounded():
    df = pl.DataFrame({"date": [1, 1, 1, 1, 2, 2], "x": [1.0, 2.0, 3.0, None, 100.0, -5.0]})
    a = normalize(df, ["x"], p=0.0)
    assert a.filter(pl.col("date") == 1)["z_x"].to_list() == [-0.5, 0.0, 0.5, 0.0]
    b = normalize(df.filter(pl.col("date") == 1), ["x"], p=0.0)
    assert b["z_x"].to_list() == a.filter(pl.col("date") == 1)["z_x"].to_list()
    neg = normalize(df, ["x"], p=0.0, signs={"x": -1})
    assert neg.filter(pl.col("date") == 1)["z_x"].to_list() == [0.5, -0.0, -0.5, 0.0]


def test_normalize_handles_inf_and_nan():
    df = pl.DataFrame({"date": [1, 1, 1], "x": [1.0, float("inf"), float("nan")]})
    assert normalize(df, ["x"])["z_x"].to_list() == [0.0, 0.0, 0.0]


def test_panel_delisting_label_and_membership():
    prices, ff, master = make_market(n=5, end=D(2003, 12, 31), seed=3, delist={2: D(2002, 6, 14)})
    panel = build_price_panel(
        prices, ff, master, last_price_date=D(2003, 12, 31), delist_return=-0.3, min_price=0.0
    )
    s2 = panel.filter(pl.col("symbol") == "S002").sort("date")
    last = s2.tail(1)
    assert last["date"].item() == D(2002, 5, 31)  # June row not investable (no last-week trade)
    assert last["delisted_fwd"].item() is True
    # June partial return then -30%: (1 + r_partial) * 0.7 - 1
    px = prices.filter(pl.col("symbol") == "S002")
    p_may = px.filter(pl.col("date") == D(2002, 5, 31))["adjClose"].item()
    p_end = px.filter(pl.col("date") == D(2002, 6, 14))["adjClose"].item()
    assert abs(last["ret_fwd"].item() - ((p_end / p_may) * 0.7 - 1)) < 1e-12
    assert panel.filter(pl.col("symbol") == "S001")["delisted_fwd"].sum() == 0


def test_registry_has_20_to_30_unique_signals():
    names = [s.name for s in SIGNALS]
    assert 20 <= len(names) <= 30 and len(set(names)) == len(names)
    assert all(s.sign in (-1, 1) for s in SIGNALS)
    assert set(PRICE) <= {"mom_12_1", "mom_6_1", "strev_1", "season", *FEATS}
