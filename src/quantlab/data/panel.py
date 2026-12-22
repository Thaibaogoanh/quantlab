"""Monthly research panel: one row per (formation month-end t, membership spell `sid`).

Columns: date (calendar month end t), trade_date (last trade in t), midx, sid, ticker, symbol, cik,
close, adjClose, adv_21, price signals, [fundamental signals], ret_fwd (month t+1 return) and
`delisted_fwd` (series ended inside t+1, delisting convention applied).

Membership is decided at t (as-of), the label is the full t+1 return even if the stock leaves the
index during t+1; leaving the index is not a reason to drop the return (that would be a
look-ahead survivorship filter).
"""

from __future__ import annotations

import polars as pl

from quantlab.signals.price import daily_features, lag_months, month_end_rows, monthly_price_signals


def market_daily(ff_daily: pl.DataFrame) -> pl.DataFrame:
    return ff_daily.select("date", pl.col("Mkt_RF").alias("mkt"), pl.col("RF").alias("rf"))


def build_price_panel(
    prices: pl.DataFrame,
    ff_daily: pl.DataFrame,
    master: pl.DataFrame,
    last_price_date,
    delist_return: float = 0.0,
    min_price: float = 5.0,
) -> pl.DataFrame:
    """prices: Tiingo long table (symbol, date, close, adjClose, volume, splitFactor, ...)."""
    covered = master.filter(pl.col("price_status") == "covered")
    px = prices.filter(pl.col("symbol").is_in(covered["symbol"].unique().implode()))
    daily = daily_features(px, market_daily(ff_daily))
    me = monthly_price_signals(month_end_rows(daily))
    # canonical cross-sectional key = calendar month end; a stock must have traded in the last
    # week of the month to be investable at formation (otherwise it is not tradable at t)
    me = me.rename({"date": "trade_date"}).with_columns(
        pl.date(pl.col("midx") // 12, pl.col("midx") % 12 + 1, 1).dt.month_end().alias("date")
    )
    # NOTE: labels are computed BEFORE the investability filter below; filtering first would drop
    # the partial last month of a delisting stock and lose its return (test_panel_delisting...).
    last_day = px.group_by("symbol").agg(pl.col("date").max().alias("series_end"))
    me = lag_months(me, "ret_m", -1, "ret_fwd_raw")  # label: month t+1 (future, by design)
    me = me.join(last_day, on="symbol", how="left")
    me = me.with_columns(
        (pl.col("midx") + 1).alias("_next"),
        (pl.col("series_end").dt.year() * 12 + pl.col("series_end").dt.month() - 1).alias("_end_m"),
    )
    # series ends inside month t+1 (or right at t) and before the global data end -> delisting
    ended = (pl.col("_end_m") <= pl.col("_next")) & (pl.col("series_end") < last_price_date)
    me = me.with_columns(
        ended.alias("delisted_fwd"),
        pl.when(ended)
        .then((1 + pl.col("ret_fwd_raw").fill_null(0.0)) * (1 + delist_return) - 1)
        .otherwise(pl.col("ret_fwd_raw"))
        .alias("ret_fwd"),
    ).drop("_next", "_end_m", "ret_fwd_raw")
    me = me.filter(pl.col("trade_date") >= pl.col("date") - pl.duration(days=7))

    # attach membership spell valid at the formation date (as-of, half-open)
    spells = covered.select(
        "sid", "ticker", "symbol", "start", "end", *(["cik"] if "cik" in covered.columns else [])
    )
    panel = me.join(spells, on="symbol", how="inner").filter(
        (pl.col("start") <= pl.col("date"))
        & (pl.col("end").is_null() | (pl.col("end") > pl.col("date")))
    )
    return panel.filter(pl.col("close") >= min_price).drop("start", "end").sort(["date", "sid"])


def apply_delisting(panel: pl.DataFrame, alt: float, base: float = 0.0) -> pl.DataFrame:
    """Re-label delisted rows under another delisting-return convention (D5c sensitivity):
    undo the `base` convention used when the panel was built, then apply `alt`."""
    if base <= -1:
        raise ValueError("a -100% base convention cannot be undone; rebuild the panel instead")
    return panel.with_columns(
        pl.when(pl.col("delisted_fwd"))
        .then((1 + pl.col("ret_fwd")) / (1 + base) * (1 + alt) - 1)
        .otherwise(pl.col("ret_fwd"))
        .alias("ret_fwd")
    )
