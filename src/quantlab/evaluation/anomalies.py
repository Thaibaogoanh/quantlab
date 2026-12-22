"""Study A0: published anomalies on real OSAP long-short returns (no API key needed).

Input `ls`: long table osap, date (month end, return EARNED in that month), osap_ls (decimal).
OSAP LS is already long the expected-high side (signal x Sign), so no sign flip is needed here.

label_periods  in_sample (<= SampleEndYear) / oos_pre_pub (<= pub Year) / post_pub, by calendar year
decay_table    per signal x period: months, mean, Newey-West t, annual Sharpe
pooled_decay   McLean-Pontiff (2016) pooled regression
               r_it / mean_in_i = a + b_pre D_pre + b_post D_post
               with month-clustered SE; b_post = fractional decay after publication
realtime_combo combination an investor could have run: at month t only signals published before
               year(t), weights from returns <= t-1 only (equal or inverse variance)
"""

from __future__ import annotations

import numpy as np
import polars as pl
import statsmodels.api as sm

from quantlab.evaluation import stats
from quantlab.evaluation.ic import newey_west_t

PERIODS = ("in_sample", "oos_pre_pub", "post_pub")


def label_periods(ls: pl.DataFrame, meta: pl.DataFrame, strict: bool = False) -> pl.DataFrame:
    """strict=False (pre-registered): in_sample = every year <= SampleEndYear.
    strict=True (sensitivity, McLean-Pontiff definition): years before SampleStartYear are
    'pre_sample' and excluded from the decay regression."""
    y = pl.col("date").dt.year()
    start = pl.col("sample_start_year") if strict else pl.lit(-1)
    cols = ["osap", "pub_year", "sample_end_year"] + (["sample_start_year"] if strict else [])
    return (
        ls.join(meta.select(cols), on="osap", how="inner")
        .with_columns(
            pl.when(y < start)
            .then(pl.lit("pre_sample"))
            .when(y <= pl.col("sample_end_year"))
            .then(pl.lit("in_sample"))
            .when(y <= pl.col("pub_year"))
            .then(pl.lit("oos_pre_pub"))
            .otherwise(pl.lit("post_pub"))
            .alias("period")
        )
        .drop("sample_start_year", strict=False)
        .sort("osap", "date")
    )


def _summ(x: np.ndarray, nw_lags: int) -> dict:
    mean, t = newey_west_t(x, nw_lags)
    sr = stats.sharpe(x)
    return {
        "months": int(np.isfinite(x).sum()),
        "mean_monthly": mean,
        "t_nw": t,
        "sr_ann": stats.annualize_sharpe(sr) if np.isfinite(sr) else float("nan"),
    }


def decay_table(labelled: pl.DataFrame, nw_lags: int = 6) -> pl.DataFrame:
    rows = []
    for (name, period), g in labelled.group_by(["osap", "period"]):
        rows.append({"osap": name, "period": period, **_summ(g["osap_ls"].to_numpy(), nw_lags)})
    return pl.DataFrame(rows).sort("osap", "period")


def window_table(ls: pl.DataFrame, start, end, nw_lags: int = 6) -> pl.DataFrame:
    """Per-signal stats inside [start, end] (inclusive month ends)."""
    w = ls.filter(pl.col("date").is_between(start, end))
    rows = [
        {"osap": n, **_summ(g.sort("date")["osap_ls"].to_numpy(), nw_lags)}
        for (n,), g in w.group_by(["osap"])
    ]
    return pl.DataFrame(rows).sort("osap")


def pooled_decay(labelled: pl.DataFrame) -> dict:
    labelled = labelled.filter(pl.col("period").is_in(PERIODS))
    ins = (
        labelled.filter(pl.col("period") == "in_sample")
        .group_by("osap")
        .agg(pl.col("osap_ls").mean().alias("mean_in"))
    )
    keep = ins.filter(pl.col("mean_in") > 0)
    d = labelled.join(keep, on="osap", how="inner").with_columns(
        (pl.col("osap_ls") / pl.col("mean_in")).alias("y"),
        (pl.col("period") == "oos_pre_pub").cast(pl.Float64).alias("pre"),
        (pl.col("period") == "post_pub").cast(pl.Float64).alias("post"),
    )
    x = sm.add_constant(d.select("pre", "post").to_numpy())
    groups = d["date"].rank("dense").cast(pl.Int64).to_numpy()
    res = sm.OLS(d["y"].to_numpy(), x).fit(cov_type="cluster", cov_kwds={"groups": groups})
    n = d.group_by("period").agg(pl.col("osap").n_unique().alias("k"), pl.len().alias("obs"))
    return {
        "a": float(res.params[0]),
        "b_pre": float(res.params[1]),
        "b_post": float(res.params[2]),
        "t_pre": float(res.tvalues[1]),
        "t_post": float(res.tvalues[2]),
        "obs": int(d.height),
        "n_signals_used": int(keep.height),
        "n_signals_dropped": int(ins.height - keep.height),
        "dropped": sorted(ins.filter(pl.col("mean_in") <= 0)["osap"].to_list()),
        "by_period": {r["period"]: {"signals": r["k"], "obs": r["obs"]} for r in n.to_dicts()},
    }


def realtime_combo(
    ls: pl.DataFrame, meta: pl.DataFrame, scheme: str = "equal", min_hist: int = 60
) -> pl.DataFrame:
    """date, ret, n_signals. Signal i enters at month t iff pub_year_i < year(t) and it has a
    return at t; inverse variance additionally needs >= min_hist past returns (dates < t)."""
    if scheme not in ("equal", "inv_var"):
        raise ValueError(scheme)
    wide = ls.pivot(on="osap", index="date", values="osap_ls").sort("date")
    names = [c for c in wide.columns if c != "date"]
    pub = dict(zip(meta["osap"], meta["pub_year"], strict=True))
    names = [n for n in names if pub.get(n) is not None]
    r = wide.select(names).to_numpy().astype(float)
    dates = wide["date"].to_list()
    pub_arr = np.array([pub[n] for n in names])
    # expanding moments of PAST returns only (row t uses rows < t)
    fin = np.isfinite(r)
    x = np.where(fin, r, 0.0)
    cnt = np.vstack([np.zeros((1, len(names))), np.cumsum(fin, 0)[:-1]])
    s1 = np.vstack([np.zeros((1, len(names))), np.cumsum(x, 0)[:-1]])
    s2 = np.vstack([np.zeros((1, len(names))), np.cumsum(x * x, 0)[:-1]])
    with np.errstate(invalid="ignore", divide="ignore"):
        var = (s2 - s1 * s1 / cnt) / (cnt - 1)
    out = []
    for i, d in enumerate(dates):
        ok = fin[i] & (pub_arr < d.year)
        if scheme == "inv_var":
            ok &= (cnt[i] >= min_hist) & (var[i] > 0)
        if not ok.any():
            continue
        w = np.ones(ok.sum()) if scheme == "equal" else 1.0 / var[i, ok]
        out.append({"date": d, "ret": float(w @ r[i, ok] / w.sum()), "n_signals": int(ok.sum())})
    return pl.DataFrame(out, schema={"date": pl.Date, "ret": pl.Float64, "n_signals": pl.Int64})


def correlation_summary(ls: pl.DataFrame) -> dict:
    wide = ls.pivot(on="osap", index="date", values="osap_ls").sort("date")
    names = [c for c in wide.columns if c != "date"]
    common = wide.drop_nulls()
    m = common.select(names).to_numpy()
    c = np.corrcoef(m, rowvar=False)
    iu = np.triu_indices(len(names), 1)
    pairs = sorted(
        ((float(c[i, j]), names[i], names[j]) for i, j in zip(*iu, strict=True)), reverse=True
    )
    return {
        "common_months": int(common.height),
        "common_start": common["date"].min(),
        "n_signals": len(names),
        "mean_abs_corr": float(np.abs(c[iu]).mean()),
        "effective_n": stats.effective_trials(m),
        "top_pairs": [{"corr": v, "a": a, "b": b} for v, a, b in pairs[:5]],
        "bottom_pairs": [{"corr": v, "a": a, "b": b} for v, a, b in pairs[-5:]],
        "matrix": {"names": names, "corr": np.round(c, 4).tolist()},
    }


def paper_vs_reproduction(labelled_strict: pl.DataFrame, meta: pl.DataFrame) -> pl.DataFrame:
    """Paper's reported LS return/t (SignalDoc) vs OSAP's reproduction over the paper's own sample
    years. Paper numbers use the paper's own weighting/quantiles, so gaps are expected."""
    ins = (
        labelled_strict.filter(pl.col("period") == "in_sample")
        .group_by("osap")
        .agg(pl.col("osap_ls").mean().alias("osap_mean"), pl.col("osap_ls").alias("x"))
    )
    rows = []
    for r in ins.iter_rows(named=True):
        mean, t = newey_west_t(np.array(r["x"]), 6)
        rows.append({"osap": r["osap"], "osap_mean_pct": 100 * mean, "osap_t": t})
    j = pl.DataFrame(rows).join(
        meta.select("osap", "paper_return_pct", "paper_t", "sample_start_year", "sample_end_year"),
        on="osap",
        how="left",
    )
    return j.with_columns(
        (pl.col("osap_mean_pct") - pl.col("paper_return_pct")).alias("diff_pct")
    ).sort("osap")
