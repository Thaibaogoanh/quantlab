"""Information-coefficient analysis (validation-protocol B).

IC_t = Spearman(signal_t, ret_fwd_t) across stocks on date t. Summary statistics treat the IC
series as a time series: mean, Newey-West t-stat (HAC, autocorrelation-robust), IC IR
(mean/std), hit rate, by-year means, and decile long-short spreads.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import statsmodels.api as sm


def ic_series(
    df: pl.DataFrame, signal: str, label: str = "ret_fwd", by: str = "date", min_n: int = 20
) -> pl.DataFrame:
    d = (
        df.select(by, signal, label)
        .drop_nulls()
        .filter(pl.col(signal).is_finite() & pl.col(label).is_finite())
    )
    d = d.with_columns(
        pl.col(signal).rank("average").over(by).alias("_rs"),
        pl.col(label).rank("average").over(by).alias("_rl"),
    )
    return (
        d.group_by(by)
        .agg(pl.corr("_rs", "_rl").alias("ic"), pl.len().alias("n"))
        .filter(pl.col("n") >= min_n)
        .sort(by)
    )


def newey_west_t(x: np.ndarray, lags: int) -> tuple[float, float]:
    """Mean and HAC t-stat of a series (regression on a constant)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < max(10, lags + 2):
        return float("nan"), float("nan")
    res = sm.OLS(x, np.ones_like(x)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.params[0]), float(res.tvalues[0])


def decile_spread(
    df: pl.DataFrame, signal: str, label: str = "ret_fwd", by: str = "date", q: int = 10
) -> pl.DataFrame:
    d = df.select(by, signal, label).drop_nulls()
    d = d.with_columns(
        ((pl.col(signal).rank("ordinal").over(by) - 1) * q // pl.len().over(by)).alias("bucket")
    )
    g = d.group_by(by, "bucket").agg(pl.col(label).mean().alias("r"))
    top = g.filter(pl.col("bucket") == q - 1).select(by, pl.col("r").alias("top"))
    bot = g.filter(pl.col("bucket") == 0).select(by, pl.col("r").alias("bot"))
    return top.join(bot, on=by).with_columns((pl.col("top") - pl.col("bot")).alias("ls")).sort(by)


def summarize(ics: pl.DataFrame, nw_lags: int = 6) -> dict:
    x = ics["ic"].to_numpy()
    mean, t = newey_west_t(x, nw_lags)
    by_year = (
        ics.with_columns(pl.col("date").dt.year().alias("y"))
        .group_by("y")
        .agg(pl.col("ic").mean())
        .sort("y")
    )
    sd = float(np.nanstd(x, ddof=1)) if len(x) > 1 else float("nan")
    return {
        "n_dates": int(len(x)),
        "ic_mean": mean,
        "ic_t_nw": t,
        "ic_ir": mean / sd if sd and np.isfinite(sd) else float("nan"),
        "hit_rate": float(np.mean(x > 0)) if len(x) else float("nan"),
        "ic_by_year": {int(y): float(v) for y, v in by_year.iter_rows()},
    }


def ic_table(
    df: pl.DataFrame, signals: list[str], pub_year: dict[str, int] | None = None, nw_lags: int = 6
) -> pl.DataFrame:
    """One row per signal; optional pre/post publication split (McLean-Pontiff)."""
    rows = []
    for s in signals:
        ics = ic_series(df, s)
        if ics.height == 0:
            continue
        summ = summarize(ics, nw_lags)
        ls = decile_spread(df, s)
        ls_mean, ls_t = (
            newey_west_t(ls["ls"].to_numpy(), nw_lags) if ls.height else (np.nan, np.nan)
        )
        row = {
            "signal": s,
            **{k: v for k, v in summ.items() if k != "ic_by_year"},
            "ls_mean": ls_mean,
            "ls_t_nw": ls_t,
        }
        if pub_year and s in pub_year:
            pre = ics.filter(pl.col("date").dt.year() <= pub_year[s])["ic"]
            post = ics.filter(pl.col("date").dt.year() > pub_year[s])["ic"]
            row["ic_pre_pub"] = float(pre.mean()) if pre.len() else None
            row["ic_post_pub"] = float(post.mean()) if post.len() else None
        rows.append(row)
    return pl.DataFrame(rows)


def signal_correlations(df: pl.DataFrame, signals: list[str], by: str = "date") -> pl.DataFrame:
    """Time-average of cross-sectional Spearman correlations between signals."""
    ranked = df.select(by, *[pl.col(s).rank("average").over(by).alias(s) for s in signals])
    out = []
    for i, a in enumerate(signals):
        for b in signals[i + 1 :]:
            c = ranked.group_by(by).agg(pl.corr(a, b).alias("c"))["c"].mean()
            out.append({"a": a, "b": b, "corr": c})
    return pl.DataFrame(out)
