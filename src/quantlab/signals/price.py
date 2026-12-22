"""Price/volume signals (tier a, decision D2), computed from daily Tiingo data.

Conventions
- Formation date t = last trading day of a calendar month. Every daily feature sampled at t uses
  only rows with date <= t (rolling windows look backwards; nothing is centred).
- Monthly lags use a month index (12*year + month) join, not row shifts, so a missing month can
  never silently turn a 12-month lag into 13 (gap-safe).
- Returns use adjusted close (splits + dividends); dollar volume uses unadjusted close x volume.
"""

from __future__ import annotations

import polars as pl

W_VOL, W_YEAR, W_MONTH = 63, 252, 21


def daily_features(prices: pl.DataFrame, market: pl.DataFrame) -> pl.DataFrame:
    """prices: symbol,date,close,adjClose,volume · market: date, mkt (market excess), rf (daily)."""
    p = (
        prices.select("symbol", "date", "close", "adjClose", "volume")
        .sort(["symbol", "date"])
        .with_columns(
            (pl.col("adjClose") / pl.col("adjClose").shift(1).over("symbol") - 1).alias("ret"),
            (pl.col("close") * pl.col("volume")).alias("dvol"),
        )
        .join(market.select("date", "mkt", "rf"), on="date", how="left")
        .with_columns((pl.col("ret") - pl.col("rf")).alias("xret"))
    )
    by = "symbol"
    x, m = pl.col("xret"), pl.col("mkt")

    def rmean(e: pl.Expr, w: int, mp: int) -> pl.Expr:
        return e.rolling_mean(w, min_samples=mp).over(by)

    mp_y = 200
    ex, em = rmean(x, W_YEAR, mp_y), rmean(m, W_YEAR, mp_y)
    cov = rmean(x * m, W_YEAR, mp_y) - ex * em
    var_m = rmean(m * m, W_YEAR, mp_y) - em * em
    var_x = rmean(x * x, W_YEAR, mp_y) - ex * ex
    beta = cov / var_m
    return p.with_columns(
        pl.col("ret").rolling_std(W_VOL, min_samples=50).over(by).alias("vol_63"),
        beta.alias("beta_252"),
        (var_x - beta * beta * var_m).clip(lower_bound=0).sqrt().alias("idiovol_252"),
        (
            pl.col("adjClose") / pl.col("adjClose").rolling_max(W_YEAR, min_samples=mp_y).over(by)
        ).alias("high52"),
        rmean(pl.col("ret").abs() / pl.col("dvol").replace(0, None) * 1e6, W_YEAR, mp_y).alias(
            "amihud"
        ),
        pl.col("ret").rolling_max(W_MONTH, min_samples=15).over(by).alias("maxret_21"),
        rmean(pl.col("dvol"), W_MONTH, 15).log().alias("log_dvol_21"),
        rmean(pl.col("dvol"), W_MONTH, 15).alias("adv_21"),
    )


def month_end_rows(daily: pl.DataFrame) -> pl.DataFrame:
    """Last trading row of each (symbol, calendar month), plus month index `midx`."""
    return (
        daily.with_columns(
            (pl.col("date").dt.year() * 12 + pl.col("date").dt.month() - 1).alias("midx")
        )
        .sort(["symbol", "date"])
        .group_by(["symbol", "midx"], maintain_order=True)
        .last()
    )


def lag_months(df: pl.DataFrame, col: str, k: int, name: str) -> pl.DataFrame:
    """Gap-safe: value of `col` at month index midx - k (k < 0 = future, only for labels)."""
    src = df.select("symbol", (pl.col("midx") + k).alias("midx"), pl.col(col).alias(name))
    return df.join(src, on=["symbol", "midx"], how="left")


def monthly_price_signals(me: pl.DataFrame) -> pl.DataFrame:
    """me: month_end_rows output. Adds ret_m and monthly signals (all known at t)."""
    me = lag_months(me, "adjClose", 1, "_p1")
    me = me.with_columns((pl.col("adjClose") / pl.col("_p1") - 1).alias("ret_m"))
    for k in (6, 12):
        me = lag_months(me, "adjClose", k, f"_p{k}")
    me = me.with_columns(
        (pl.col("_p1") / pl.col("_p12") - 1).alias("mom_12_1"),
        (pl.col("_p1") / pl.col("_p6") - 1).alias("mom_6_1"),
        pl.col("ret_m").alias("strev_1"),
    )
    # Heston-Sadka seasonality: forecasting month t+1 with the same calendar month in past years,
    # i.e. returns at t+1-12k = t-11, t-23, ... (all <= t-11, so known at t)
    seas = []
    for j, k in enumerate((11, 23, 35, 47, 59)):
        me = lag_months(me, "ret_m", k, f"_s{j}")
        seas.append(f"_s{j}")
    me = me.with_columns(
        pl.when(pl.sum_horizontal(pl.col(seas).is_not_null()) >= 3)
        .then(pl.mean_horizontal(seas))
        .otherwise(None)
        .alias("season")
    )
    return me.drop([c for c in me.columns if c.startswith("_")])
