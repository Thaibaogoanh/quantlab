"""Study A0 runner: real OSAP long-short returns, sealed at the holdout date (no API key needed).

Pre-registered in docs/research/preregistration-osap.md (metrics, windows, the 4 trials).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from quantlab import holdout
from quantlab.data import osap
from quantlab.evaluation import anomalies as an
from quantlab.evaluation import stats
from quantlab.research import summarize_returns
from quantlab.risk.model import FACTORS

UNIVERSES = ("op", "large")
SCHEMES = ("equal", "inv_var")
FULL = (dt.date(1964, 1, 31), dt.date(2023, 12, 31))
MAIN = (dt.date(2011, 1, 31), dt.date(2023, 12, 31))
PRIMARY = ("large", "equal")


def load(names: list[str]) -> tuple[dict[str, pl.DataFrame], pl.DataFrame]:
    meta = osap.signal_meta(osap.FILES["signal_doc"].path)
    ls = {u: holdout.seal(osap.long_short(osap.FILES[u].path, names)) for u in UNIVERSES}
    return ls, meta


def _win(df: pl.DataFrame, w) -> pl.DataFrame:
    return df.filter(pl.col("date").is_between(*w))


def run(ls: dict[str, pl.DataFrame], meta: pl.DataFrame, ff_monthly: pl.DataFrame) -> dict:
    out: dict = {"windows": {"full": FULL, "main": MAIN}, "universes": {}}
    for u, d in ls.items():
        lab = an.label_periods(d, meta)
        strict = an.label_periods(d, meta, strict=True)
        out["universes"][u] = {
            "n_signals": int(d["osap"].n_unique()),
            "pooled_decay": an.pooled_decay(lab),
            "pooled_decay_strict_sample": an.pooled_decay(strict),
            "decay_table_strict_sample": an.decay_table(strict).to_dicts(),
            "decay_table": an.decay_table(lab).to_dicts(),
            "window_main": an.window_table(d, *MAIN).to_dicts(),
            "window_full": an.window_table(d, *FULL).to_dicts(),
            "correlation_main": an.correlation_summary(_win(d, MAIN)),
        }
    # Q2: large / op mean ratio per signal
    ratio = {}
    for w in ("main", "full"):
        a = pl.DataFrame(out["universes"]["large"][f"window_{w}"]).select("osap", "mean_monthly")
        b = pl.DataFrame(out["universes"]["op"][f"window_{w}"]).select("osap", "mean_monthly")
        j = a.join(b, on="osap", suffix="_op").with_columns(
            (pl.col("mean_monthly") / pl.col("mean_monthly_op")).alias("ratio")
        )
        ok = j.filter(pl.col("mean_monthly_op") > 0)
        ratio[w] = {
            "median_ratio_where_op_positive": float(ok["ratio"].median()),
            "n_op_positive": int(ok.height),
            "pooled_ratio": float(j["mean_monthly"].mean() / j["mean_monthly_op"].mean()),
            "per_signal": j.to_dicts(),
        }
    out["large_vs_op"] = ratio
    out["paper_vs_osap_op"] = an.paper_vs_reproduction(
        an.label_periods(ls["op"], meta, strict=True), meta
    ).to_dicts()

    # Q3: 4 pre-registered trials
    series = {f"{u}_{s}": an.realtime_combo(ls[u], meta, s) for u in UNIVERSES for s in SCHEMES}
    wide = None
    for k, s in series.items():
        x = _win(s, MAIN).select("date", pl.col("ret").alias(k))
        wide = x if wide is None else wide.join(x, on="date", how="inner")
    m = wide.drop("date").to_numpy()
    n_eff = stats.effective_trials(m)
    srs = [stats.sharpe(m[:, i]) for i in range(m.shape[1])]
    var_sr = float(np.var(srs, ddof=1))
    ffm = ff_monthly.with_columns(pl.col("date").dt.month_end())
    combos = {}
    for k, s in series.items():
        combos[k] = {"first_date": s["date"].min(), "n_signals_last": int(s["n_signals"][-1])}
        for w, rng in (("full", FULL), ("main", MAIN)):
            x = _win(s, rng).join(ffm, on="date", how="left")
            r = x["ret"].to_numpy()
            fac = x.select(FACTORS).to_numpy().astype(float)
            combos[k][w] = {
                **summarize_returns(r, n_eff, var_sr),
                "ff5_umd": stats.factor_regression(r, fac),
                "mean_n_signals": float(x["n_signals"].mean()),
            }
    out["combos"] = combos
    out["dsr_inputs"] = {
        "window": "main",
        "n_trials_effective": n_eff,
        "var_sr_monthly": var_sr,
        "n_trials_raw": len(series),
    }
    out["primary"] = {"trial": "_".join(PRIMARY), **combos["_".join(PRIMARY)]["main"]}
    out["_series"] = series
    return out
