"""HOSE momentum / reversal study (preregistration-vn.md).

long_only     top-quintile equal-weight portfolio, monthly, with limit-aware execution:
              a buy is not filled if the execution close is at the ceiling, a sell is not filled
              if it is at the floor (or the stock did not trade) -> stuck weight / cash.
              Costs: commission per side + half-spread on traded value, sell tax on sells.
              Weights drift with returns between rebalances. Benchmark: EW universe (gross).
quintile_ls   theoretical Q5 - Q1 (no short selling of HOSE stocks in practice), gross.
run_study     everything the pre-registration lists, as one dict.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from quantlab.evaluation import stats
from quantlab.evaluation.ic import ic_series, summarize

SIGNALS = ("mom_12_1", "mom_6_1", "strev_1", "wrev_5")
PRIMARY = "strev_1"


@dataclass(frozen=True)
class VNCosts:
    commission: float = 0.0015
    sell_tax: float = 0.001
    min_half_spread: float = 0.001


def rebalance_weights(
    prev: dict[str, float],
    target: dict[str, float],
    blocked_buy: set[str],
    blocked_sell: set[str],
) -> dict[str, float]:
    """Names that cannot trade keep their previous weight; unfilled buys stay in cash. If stuck
    weight leaves less room than the free names want, the free names are scaled down."""
    names = set(prev) | set(target)
    stuck, free = {}, {}
    for k in names:
        p, t = prev.get(k, 0.0), target.get(k, 0.0)
        if (t > p and k in blocked_buy) or (t < p and k in blocked_sell):
            stuck[k] = p
        else:
            free[k] = t
    room = max(0.0, 1.0 - sum(stuck.values()))
    s = sum(free.values())
    scale = min(1.0, room / s) if s > 0 else 0.0
    out = {**{k: v * scale for k, v in free.items()}, **stuck}
    return {k: v for k, v in out.items() if v > 1e-12}


def _top(g: pl.DataFrame, signal: str, q: int = 5) -> list[str]:
    u = g.filter(pl.col("in_univ") & pl.col(signal).is_not_null() & pl.col(signal).is_finite())
    if u.height < q:
        return []
    u = u.with_columns(((pl.col(signal).rank("ordinal") - 1) * q // pl.len()).alias("b"))
    return u.filter(pl.col("b") == q - 1)["code"].to_list()


def long_only(
    panel: pl.DataFrame,
    signal: str,
    costs: VNCosts,
    *,
    limit_aware: bool = True,
    exclude_limit_at_formation: bool = False,
) -> pl.DataFrame:
    prev: dict[str, float] = {}
    rows = []
    for (date,), g in panel.sort("date").group_by(["date"], maintain_order=True):
        if exclude_limit_at_formation:
            g = g.with_columns(
                (pl.col("in_univ") & ~pl.col("hit_up") & ~pl.col("hit_dn")).alias("in_univ")
            )
        top = _top(g, signal)
        target = {c: 1.0 / len(top) for c in top} if top else {}
        info = {r["code"]: r for r in g.iter_rows(named=True)}
        # names held but absent this month: series ended -> already valued by the last label
        prev = {k: v for k, v in prev.items() if k in info}
        if limit_aware:
            bb = {k for k, r in info.items() if r["exec_up"] or not r["exec_traded"]}
            bs = {k for k, r in info.items() if r["exec_dn"] or not r["exec_traded"]}
        else:
            bb, bs = set(), set()
        w = rebalance_weights(prev, target, bb, bs)
        cost = 0.0
        for k in set(w) | set(prev):
            dw = w.get(k, 0.0) - prev.get(k, 0.0)
            if dw == 0:
                continue
            hs = info[k]["half_spread"]
            hs = max(costs.min_half_spread, hs if hs is not None and np.isfinite(hs) else 0.0)
            cost += abs(dw) * (costs.commission + hs) + (costs.sell_tax * -dw if dw < 0 else 0.0)
        lab = {k: (info[k]["label"] if info[k]["label"] is not None else 0.0) for k in w}
        gross = float(sum(w[k] * lab[k] for k in w))
        univ = g.filter(pl.col("in_univ") & pl.col("label").is_not_null())["label"]
        bench = float(univ.mean()) if univ.len() else float("nan")
        rows.append(
            {
                "date": date,
                "gross": gross,
                "cost": cost,
                "net": gross - cost,
                "bench": bench,
                "active_gross": gross - bench,
                "active_net": gross - cost - bench,
                "n_hold": len(w),
                "cash": max(0.0, 1.0 - sum(w.values())),
                "turnover": sum(abs(w.get(k, 0.0) - prev.get(k, 0.0)) for k in set(w) | set(prev))
                / 2,
            }
        )
        port = 1 + gross
        prev = {k: v * (1 + lab[k]) / port for k, v in w.items()} if port > 0 else {}
    return pl.DataFrame(rows)


def quintile_ls(panel: pl.DataFrame, signal: str) -> pl.DataFrame:
    u = panel.filter(
        pl.col("in_univ") & pl.col(signal).is_finite() & pl.col("label").is_not_null()
    ).with_columns(
        ((pl.col(signal).rank("ordinal").over("date") - 1) * 5 // pl.len().over("date")).alias("b")
    )
    g = u.group_by("date", "b").agg(pl.col("label").mean().alias("r"))
    w = g.pivot(on="b", index="date", values="r").sort("date")
    w = w.rename({c: f"q{int(c) + 1}" for c in w.columns if c != "date"})
    return w.with_columns((pl.col("q5") - pl.col("q1")).alias("ls"))


def _sr_block(r: np.ndarray, n_trials: float, var_sr: float) -> dict:
    r = r[np.isfinite(r)]
    if len(r) < 12:
        return {"months": int(len(r))}
    lo, hi = stats.block_bootstrap_sharpe_ci(r)
    sr = stats.sharpe(r)
    return {
        "months": int(len(r)),
        "mean_monthly": float(r.mean()),
        "sr_ann": stats.annualize_sharpe(sr),
        "sr_ann_ci95": [stats.annualize_sharpe(lo), stats.annualize_sharpe(hi)],
        "dsr": stats.dsr(r, n_trials, var_sr)["dsr"],
        "max_drawdown": stats.max_drawdown(r),
    }


def run_study(panel: pl.DataFrame, costs: VNCosts, label_suffix: str = "") -> dict:
    variants = {}
    for s in SIGNALS:
        variants[f"{s}|limit"] = long_only(panel, s, costs)
        variants[f"{s}|fill_all"] = long_only(panel, s, costs, limit_aware=False)
    for s in ("strev_1", "wrev_5"):
        variants[f"{s}|limit|excl_limit_at_formation"] = long_only(
            panel, s, costs, exclude_limit_at_formation=True
        )
    for m in (0.5, 2.0):
        c = VNCosts(costs.commission * m, costs.sell_tax, costs.min_half_spread)
        variants[f"{PRIMARY}|limit|commission_x{m}"] = long_only(panel, PRIMARY, c)

    keys = list(variants)
    mat = None
    for k in keys:
        x = variants[k].select("date", pl.col("active_net").alias(k))
        mat = x if mat is None else mat.join(x, on="date", how="inner")
    m = mat.drop("date").to_numpy()
    n_eff = stats.effective_trials(m)
    srs = [stats.sharpe(m[:, i]) for i in range(m.shape[1])]
    var_sr = float(np.nanvar(srs, ddof=1))

    out: dict = {
        "dsr_inputs": {
            "n_trials_raw": len(keys),
            "n_trials_effective": n_eff,
            "var_sr_monthly": var_sr,
        }
    }
    ic = {}
    for s in SIGNALS:
        ser = ic_series(panel.filter(pl.col("in_univ")), s, label="label", min_n=30)
        ic[s] = {**summarize(ser), "months": int(ser.height)}
        ls = quintile_ls(panel, s)
        ic[s]["q5_minus_q1_gross"] = _sr_block(ls["ls"].to_numpy(), n_eff, var_sr)
        ic[s]["quintile_mean_monthly"] = {
            q: float(ls[q].mean()) for q in ("q1", "q2", "q3", "q4", "q5") if q in ls.columns
        }
    out["signals"] = ic
    pf = {}
    for k, df in variants.items():
        pf[k] = {
            "active_net": _sr_block(df["active_net"].to_numpy(), n_eff, var_sr),
            "active_gross": _sr_block(df["active_gross"].to_numpy(), n_eff, var_sr),
            "abs_net": _sr_block(df["net"].to_numpy(), n_eff, var_sr),
            "bench": _sr_block(df["bench"].to_numpy(), n_eff, var_sr),
            "turnover_monthly": float(df["turnover"].mean()),
            "cost_monthly": float(df["cost"].mean()),
            "mean_cash": float(df["cash"].mean()),
            "mean_holdings": float(df["n_hold"].mean()),
        }
    out["portfolios"] = pf
    out["primary"] = {"variant": f"{PRIMARY}|limit", **pf[f"{PRIMARY}|limit"]["active_net"]}
    out["_series"] = variants
    return out
