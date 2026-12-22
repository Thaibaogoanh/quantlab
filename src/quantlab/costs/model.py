"""Transaction costs (roadmap Phase 6): spread from daily high/low + square-root impact.

half-spread  Corwin & Schultz (2012) two-day high-low estimator, monthly average of daily
             estimates with negative values set to 0; fallback = default_half_spread.
impact       square-root law: cost fraction of traded dollars = eta * sigma_daily * sqrt(Q / ADV)
             -> total $ cost = eta * sigma * |Q|^1.5 / sqrt(ADV)
In weight space with AUM A and trade dw: cost / A = hs*|dw| + eta*sigma*sqrt(A/ADV)*|dw|^1.5,
which is convex in dw, so the optimiser can include it exactly.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def corwin_schultz(high: pl.Expr, low: pl.Expr) -> pl.Expr:
    """Daily CS spread estimate S (full spread, fraction of price) from two consecutive days."""
    k = 3 - 2 * np.sqrt(2)
    b = (high / low).log() ** 2 + (high.shift(1) / low.shift(1)).log() ** 2
    hi2 = pl.max_horizontal(high, high.shift(1))
    lo2 = pl.min_horizontal(low, low.shift(1))
    g = (hi2 / lo2).log() ** 2
    a = ((2 * b).sqrt() - b.sqrt()) / k - (g / k).sqrt()
    return (2 * (a.exp() - 1) / (1 + a.exp())).clip(lower_bound=0.0)


def monthly_half_spread(prices: pl.DataFrame, default: float = 0.0005) -> pl.DataFrame:
    """prices: symbol, date, adjHigh, adjLow. Returns symbol, midx, half_spread."""
    d = prices.sort(["symbol", "date"]).with_columns(
        corwin_schultz(pl.col("adjHigh"), pl.col("adjLow")).over("symbol").alias("cs"),
        (pl.col("date").dt.year() * 12 + pl.col("date").dt.month() - 1).alias("midx"),
    )
    return d.group_by("symbol", "midx").agg(
        (pl.col("cs").mean() / 2).fill_null(default).alias("half_spread")
    )


def trade_cost(
    dw: np.ndarray,
    aum: float,
    half_spread: np.ndarray,
    sigma: np.ndarray,
    adv: np.ndarray,
    eta: float = 1.0,
) -> dict[str, float]:
    """Cost of a rebalance as a fraction of AUM, split into spread and impact."""
    adw = np.abs(dw)
    adv = np.where(adv > 0, adv, np.nan)
    spread = float(np.nansum(half_spread * adw))
    impact = float(np.nansum(eta * sigma * np.sqrt(aum / adv) * adw**1.5))
    return {"spread": spread, "impact": impact, "total": spread + impact}
