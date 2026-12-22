"""Synthetic market for TESTS ONLY (never for results/). Numbers produced here are not research.

Each stock i has a persistent daily drift mu_i ~ N(0, drift_sd) plus beta_i * market + noise, so
past winners keep winning: momentum has a *planted* positive IC. Tests use this to check the
machinery can recover a known effect (and that a shuffled signal recovers nothing).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl


def business_days(start: dt.date, end: dt.date) -> list[dt.date]:
    out, d = [], start
    while d <= end:
        if d.weekday() < 5:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def make_market(
    n: int = 80,
    start: dt.date = dt.date(2000, 1, 3),
    end: dt.date = dt.date(2008, 12, 31),
    seed: int = 7,
    drift_sd: float = 0.0006,
    delist: dict[int, dt.date] | None = None,
):
    """Returns (prices, ff_daily, master). delist: {stock index: last trading day}."""
    rng = np.random.default_rng(seed)
    days = business_days(start, end)
    t = len(days)
    mkt = rng.normal(0.0003, 0.01, t)
    beta = rng.uniform(0.6, 1.4, n)
    mu = rng.normal(0.0, drift_sd, n)
    eps = rng.normal(0.0, 0.015, (t, n))
    ret = mu + beta * mkt[:, None] + eps
    px = 50 * np.exp(np.cumsum(np.log1p(ret), axis=0))
    vol = rng.uniform(1e5, 1e6, n)
    frames = []
    delist = delist or {}
    for i in range(n):
        sym = f"S{i:03d}"
        df = pl.DataFrame(
            {
                "symbol": sym,
                "date": days,
                "close": px[:, i],
                "adjClose": px[:, i],
                "volume": vol[i] * rng.uniform(0.5, 1.5, t),
                "splitFactor": 1.0,
            }
        )
        if i in delist:
            df = df.filter(pl.col("date") <= delist[i])
        frames.append(df)
    prices = pl.concat(frames)
    ff = pl.DataFrame({"date": days, "Mkt_RF": mkt, "RF": 0.0})
    master = pl.DataFrame(
        {
            "sid": [f"S{i:03d}@{start}" for i in range(n)],
            "ticker": [f"S{i:03d}" for i in range(n)],
            "symbol": [f"S{i:03d}" for i in range(n)],
            "start": [start] * n,
            "end": [None] * n,
            "price_status": ["covered"] * n,
        },
        schema_overrides={"end": pl.Date},
    )
    return prices, ff, master
