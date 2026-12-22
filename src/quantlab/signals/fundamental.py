"""Fundamental signals (tier b, XBRL era) from point-in-time EDGAR values.

Market equity uses shares outstanding as known on t (cover page of the latest 10-K/10-Q filed
before t) times the unadjusted close at t, corrected for splits between the share-count date and
t (Tiingo splitFactor). Without that correction a 2:1 split after the filing halves market cap
until the next filing: a classic silent bug.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from quantlab.data import edgar


def split_adjustment(prices: pl.DataFrame) -> pl.DataFrame:
    """Daily cumulative split factor per symbol: cum[t] / cum[d] = splits in (d, t]."""
    return (
        prices.select("symbol", "date", pl.col("splitFactor").fill_null(1.0))
        .sort(["symbol", "date"])
        .with_columns(pl.col("splitFactor").cum_prod().over("symbol").alias("cum_split"))
        .select("symbol", "date", "cum_split")
    )


def market_equity(q: pl.DataFrame, facts: pl.DataFrame, splits: pl.DataFrame) -> pl.DataFrame:
    """q: symbol, cik, date, close. Adds shares, me (market equity, $)."""
    sh = edgar.asof(facts, q.select("cik", "date").unique(), "shares")
    q = q.join(sh, on=["cik", "date"], how="left")
    sp = splits.sort("date")
    at_t = q.sort("date").join_asof(
        sp, on="date", by="symbol", strategy="backward", check_sortedness=False
    )
    at_d = (
        q.select("symbol", "date", pl.col("shares_end").alias("_d"))
        .filter(pl.col("_d").is_not_null())
        .sort("_d")
        .join_asof(
            sp.rename({"date": "_d", "cum_split": "cum_split_d"}),
            on="_d",
            by="symbol",
            strategy="backward",
            check_sortedness=False,
        )
        .select("symbol", "date", "cum_split_d")
    )
    out = at_t.join(at_d, on=["symbol", "date"], how="left")
    adj = (pl.col("cum_split") / pl.col("cum_split_d")).fill_null(1.0)
    return out.with_columns((pl.col("shares") * adj * pl.col("close")).alias("me")).drop(
        "cum_split", "cum_split_d"
    )


def fundamental_signals(q: pl.DataFrame, facts: pl.DataFrame) -> pl.DataFrame:
    """q: symbol, cik, date, me, shares. Adds the tier-b signals of registry.FUND."""
    keys = q.select("cik", "date").unique()
    vals = keys
    for g in (
        "assets",
        "liabilities",
        "equity",
        "revenue",
        "cogs",
        "net_income",
        "operating_income",
        "cfo",
    ):
        cur = edgar.asof(facts, keys, g)
        if g in ("assets", "revenue"):
            cur = edgar.asof_prior_year(facts, cur, g)
        vals = vals.join(cur.drop(f"{g}_end"), on=["cik", "date"], how="left")
    # shares 12 months earlier, as known then (for net share issuance)
    lag = keys.with_columns((pl.col("date") - dt.timedelta(days=365)).alias("_d12"))
    sh12 = (
        edgar.asof(facts, lag.select("cik", pl.col("_d12").alias("date")), "shares")
        .rename({"date": "_d12", "shares": "shares_12"})
        .drop("shares_end")
    )
    vals = vals.join(
        lag.join(sh12, on=["cik", "_d12"], how="left").drop("_d12"), on=["cik", "date"], how="left"
    )

    pos = lambda c: pl.when(pl.col(c) > 0).then(pl.col(c)).otherwise(None)  # noqa: E731
    out = q.join(vals, on=["cik", "date"], how="left")
    return out.with_columns(
        pos("me").log().alias("size"),
        (pl.col("equity") / pos("me")).alias("bm"),
        (pl.col("net_income") / pos("me")).alias("ep"),
        (pl.col("revenue") / pos("me")).alias("sp"),
        (pl.col("cfo") / pos("me")).alias("cfp"),
        ((pl.col("revenue") - pl.col("cogs")) / pos("assets")).alias("gp"),
        (pl.col("net_income") / pos("equity")).alias("roe"),
        (pl.col("operating_income") / pos("equity")).alias("opprof"),
        (pl.col("assets") / pos("assets_prev") - 1).alias("agr"),
        (
            (pl.col("net_income") - pl.col("cfo"))
            / ((pl.col("assets") + pl.col("assets_prev")) / 2)
        ).alias("accruals"),
        (pl.col("liabilities") / pos("assets")).alias("lev"),
        (pl.col("revenue") / pos("revenue_prev") - 1).alias("sgr"),
        (pos("shares") / pos("shares_12")).log().alias("nsi"),
    )
