"""Monthly HOSE research panel (preregistration-vn.md).

One row per (code, formation month t), for EVERY code with a price row in t (not only HOSE), so
that positions in stocks that left HOSE can still be valued and sold. `in_univ` marks the
investable HOSE universe at formation.

  formation   last session of month t (signals use adClose up to that close)
  execution   first session of month t+1 (1-session implementation lag)
  label       adClose(first session of t+2) / adClose(first session of t+1) - 1
              series ends before that -> return to the last available price, then the delisting
              convention (1 + label) * (1 + delist_return) - 1 (D5c-style sensitivity)
  hit_up/dn   close at the daily ceiling / floor price (limit-locked; orders on the queue side
              of the book are assumed unfilled)
Prices are in thousand VND; nmValue is in VND.
"""

from __future__ import annotations

import polars as pl

from quantlab.costs.model import corwin_schultz

EPS = 1e-6


def daily_flags(daily: pl.DataFrame) -> pl.DataFrame:
    return daily.with_columns(
        ((pl.col("ceilingPrice") > 0) & (pl.col("close") >= pl.col("ceilingPrice") - EPS)).alias(
            "hit_up"
        ),
        ((pl.col("floorPrice") > 0) & (pl.col("close") <= pl.col("floorPrice") + EPS)).alias(
            "hit_dn"
        ),
        (pl.col("nmVolume") > 0).alias("traded"),
    )


def _month_end(midx: pl.Expr) -> pl.Expr:
    return pl.date(midx // 12, midx % 12 + 1, 1).dt.month_end()


def build_vn_panel(
    daily: pl.DataFrame,
    last_date,
    *,
    min_value: float = 1e9,
    min_traded: int = 15,
    min_price: float = 1.0,
    delist_return: float = 0.0,
) -> pl.DataFrame:
    d = daily_flags(daily.sort("code", "date")).with_columns(
        (pl.col("date").dt.year() * 12 + pl.col("date").dt.month() - 1).alias("midx")
    )
    d = d.with_columns(
        pl.col("traded").cast(pl.Int32).rolling_sum(21, min_samples=1).over("code").alias("n_tr21"),
        pl.col("nmValue").rolling_median(63, min_samples=21).over("code").alias("medval63"),
        (pl.col("adClose") / pl.col("adClose").shift(5) - 1).over("code").alias("ret5"),
        (pl.col("adClose") / pl.col("adClose").shift(1) - 1)
        .over("code")
        .rolling_std(63, min_samples=21)
        .over("code")
        .alias("vol_63"),
        corwin_schultz(pl.col("adHigh"), pl.col("adLow")).over("code").alias("cs"),
    ).with_columns(
        (pl.col("cs").rolling_mean(21, min_samples=10).over("code") / 2).alias("half_spread")
    )
    form = d.group_by("code", "midx").agg(pl.all().sort_by("date").last())
    exe = d.group_by("code", "midx").agg(
        pl.col("date").min().alias("exec_date"),
        pl.col("adClose").sort_by("date").first().alias("exec_px"),
        pl.col("hit_up").sort_by("date").first().alias("exec_up"),
        pl.col("hit_dn").sort_by("date").first().alias("exec_dn"),
        pl.col("traded").sort_by("date").first().alias("exec_traded"),
    )
    last = d.group_by("code").agg(
        pl.col("date").max().alias("series_end"),
        pl.col("adClose").sort_by("date").last().alias("last_px"),
    )

    def lag(col: str, k: int, name: str) -> pl.DataFrame:
        return form.select("code", (pl.col("midx") + k).alias("midx"), pl.col(col).alias(name))

    p = (
        form.join(lag("adClose", 1, "px_m1"), on=["code", "midx"], how="left")
        .join(lag("adClose", 6, "px_m6"), on=["code", "midx"], how="left")
        .join(lag("adClose", 12, "px_m12"), on=["code", "midx"], how="left")
    )
    nxt1 = exe.with_columns((pl.col("midx") - 1).alias("midx"))  # exec in t+1
    nxt2 = exe.select(
        "code", (pl.col("midx") - 2).alias("midx"), pl.col("exec_px").alias("exit_px")
    )
    p = (
        p.join(nxt1, on=["code", "midx"], how="left")
        .join(nxt2, on=["code", "midx"], how="left")
        .join(last, on="code", how="left")
    )
    ended = (
        pl.col("exit_px").is_null()
        & pl.col("exec_px").is_not_null()
        & (pl.col("series_end") < last_date)
    )
    raw = (
        pl.when(ended)
        .then(pl.col("last_px") / pl.col("exec_px") - 1)
        .otherwise(pl.col("exit_px") / pl.col("exec_px") - 1)
    )
    p = p.with_columns(
        _month_end(pl.col("midx")).alias("date"),
        ended.alias("delisted"),
        pl.when(ended).then((1 + raw) * (1 + delist_return) - 1).otherwise(raw).alias("label"),
        (pl.col("px_m1") / pl.col("px_m12") - 1).alias("mom_12_1"),
        (pl.col("px_m1") / pl.col("px_m6") - 1).alias("mom_6_1"),
        (-(pl.col("adClose") / pl.col("px_m1") - 1)).alias("strev_1"),
        (-pl.col("ret5")).alias("wrev_5"),
        (pl.col("adClose") / pl.col("px_m1") - 1).alias("cont_1"),
        (
            (pl.col("floor") == "HOSE")
            & (pl.col("n_tr21") >= min_traded)
            & (pl.col("medval63") >= min_value)
            & (pl.col("close") >= min_price)
        )
        .fill_null(False)
        .alias("in_univ"),
    )
    keep = [
        "code", "date", "midx", "floor", "in_univ", "close", "adClose", "medval63",
        "half_spread", "vol_63",
        "hit_up", "hit_dn", "mom_12_1", "mom_6_1", "strev_1", "wrev_5", "cont_1",
        "exec_date", "exec_up", "exec_dn", "exec_traded", "label", "delisted",
    ]  # fmt: skip
    return p.select(keep).sort("date", "code")
