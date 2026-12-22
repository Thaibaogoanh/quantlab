"""Avellaneda-Lee runner on our data: S&P 500 point-in-time members with Tiingo prices.

Pre-registered in docs/research/preregistration-statarb.md. Needs the `prices` stage (Tiingo key).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl

from quantlab import holdout
from quantlab.evaluation import stats
from quantlab.statarb.al import ALParams, backtest

WINDOWS = {
    "main": (dt.date(2011, 1, 1), dt.date(2023, 12, 31)),
    # overlaps the paper's sample; survivorship-biased in our free data (coverage < 85%)
    "paper_overlap_biased": (dt.date(1997, 1, 1), dt.date(2007, 12, 31)),
}


def build_matrix(
    prices: pl.DataFrame, master: pl.DataFrame, start: dt.date, end: dt.date
) -> tuple[list[dt.date], list[str], np.ndarray, np.ndarray]:
    """Daily return matrix (T, N) from adjClose and an (T, N) membership mask: symbol was an index
    member (covered spell) on that day. A one-year burn-in before `start` feeds the PCA window."""
    cov = master.filter(pl.col("price_status") == "covered")
    burn = start - dt.timedelta(days=400)
    px = prices.filter(
        pl.col("date").is_between(burn, end) & pl.col("symbol").is_in(cov["symbol"].implode())
    )
    px = px.sort("symbol", "date").with_columns(
        (pl.col("adjClose") / pl.col("adjClose").shift(1) - 1).over("symbol").alias("ret")
    )
    wide = px.pivot(on="symbol", index="date", values="ret").sort("date")
    dates = wide["date"].to_list()
    syms = [c for c in wide.columns if c != "date"]
    r = wide.select(syms).to_numpy().astype(float)
    mem = np.zeros_like(r, dtype=bool)
    darr = np.array(dates, dtype="datetime64[D]")
    for row in cov.filter(pl.col("symbol").is_in(syms)).iter_rows(named=True):
        j = syms.index(row["symbol"])
        lo = np.datetime64(row["start"])
        hi = np.datetime64(row["end"]) if row["end"] is not None else np.datetime64("2100-01-01")
        mem[:, j] |= (darr >= lo) & (darr < hi)
    return dates, syms, r, mem


def summarize_daily(x: np.ndarray, n_trials: float, var_sr: float) -> dict:
    x = x[np.isfinite(x)]
    sr = stats.sharpe(x)
    lo, hi = stats.block_bootstrap_sharpe_ci(x, block=20)
    return {
        "days": int(len(x)),
        "mean_daily": float(x.mean()),
        "sr_ann": stats.annualize_sharpe(sr, 252),
        "sr_ann_ci95": [stats.annualize_sharpe(lo, 252), stats.annualize_sharpe(hi, 252)],
        "dsr": stats.dsr(x, n_trials, var_sr)["dsr"],
        "max_drawdown": stats.max_drawdown(x),
    }


def run(prices: pl.DataFrame, master: pl.DataFrame, params: ALParams | None = None) -> dict:
    params = params or ALParams()
    prices = holdout.seal(prices, "date")
    series, meta = {}, {}
    for name, (a, b) in WINDOWS.items():
        dates, syms, r, mem = build_matrix(prices, master, a, b)
        if not dates:
            continue
        bt = backtest(r, params, active=mem)
        keep = np.array([d >= a for d in dates])
        series[name] = {k: v[keep] for k, v in bt.items()}
        series[name]["date"] = [d for d, k in zip(dates, keep, strict=True) if k]
        meta[name] = {"n_symbols": len(syms), "mean_members": float(mem[keep].sum(axis=1).mean())}
    trials = {f"{w}|{k}": s[k] for w, s in series.items() for k in ("pnl", "net")}
    m = np.column_stack(list(trials.values())) if trials else np.zeros((0, 0))
    n_eff = stats.effective_trials(m) if m.size else 1.0
    var_sr = (
        float(np.var([stats.sharpe(m[:, i]) for i in range(m.shape[1])], ddof=1)) if m.size else 0.0
    )
    out = {
        "params": params.__dict__,
        "windows": {k: [str(a), str(b)] for k, (a, b) in WINDOWS.items()},
        "dsr_inputs": {
            "n_trials_raw": len(trials),
            "n_trials_effective": n_eff,
            "var_sr_daily": var_sr,
        },
    }
    for w, s in series.items():
        out[w] = {
            **meta[w],
            "gross": summarize_daily(s["pnl"], n_eff, var_sr),
            "net": summarize_daily(s["net"], n_eff, var_sr),
            "mean_long": float(s["n_long"].mean()),
            "mean_short": float(s["n_short"].mean()),
            "mean_gross_leverage": float(s["gross_leverage"].mean()),
            "cost_daily": float(s["cost"].mean()),
        }
    out["primary"] = {"window": "main", **out["main"]["net"]} if "main" in out else {}
    out["_series"] = series
    return out
