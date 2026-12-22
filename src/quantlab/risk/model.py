"""Risk exposures, neutralisation and covariance (roadmap Phase 4).

Exposures per stock at formation date t (all from data <= t):
  beta_mkt, b_SMB, b_HML, b_RMW, b_CMA, b_UMD: rolling 252-day time-series regression of daily
  excess returns on FF5+UMD; beta shrunk toward 1 (Vasicek-style, weight `shrink`).
  industry: FF12 dummies.
Neutralisation (a): residual of a cross-sectional OLS of alpha on [exposures, industry dummies].
Covariance: Ledoit-Wolf shrinkage on the trailing daily return window of the current names.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.covariance import LedoitWolf

FACTORS = ["Mkt_RF", "SMB", "HML", "RMW", "CMA", "UMD"]


def factor_betas_at(
    daily_ret: np.ndarray, factors: np.ndarray, shrink: float = 0.33, min_obs: int = 200
) -> np.ndarray:
    """daily_ret: (T, N) excess returns with NaN for missing; factors: (T, K). Returns (N, K)."""
    t, n = daily_ret.shape
    k = factors.shape[1]
    out = np.full((n, k), np.nan)
    x = np.column_stack([np.ones(t), factors])
    for i in range(n):
        ok = np.isfinite(daily_ret[:, i]) & np.isfinite(factors).all(axis=1)
        if ok.sum() < min_obs:
            continue
        coef, *_ = np.linalg.lstsq(x[ok], daily_ret[ok, i], rcond=None)
        out[i] = coef[1:]
    out[:, 0] = (1 - shrink) * out[:, 0] + shrink * 1.0  # market beta toward 1
    return out


def neutralize(alpha: np.ndarray, exposures: np.ndarray) -> np.ndarray:
    """Residual of alpha on [1, exposures] (cross-sectional OLS). Rows with NaN exposure -> 0."""
    ok = np.isfinite(exposures).all(axis=1) & np.isfinite(alpha)
    res = np.zeros_like(alpha, dtype=float)
    if ok.sum() <= exposures.shape[1] + 1:
        return res
    x = np.column_stack([np.ones(ok.sum()), exposures[ok]])
    coef, *_ = np.linalg.lstsq(x, alpha[ok], rcond=None)
    res[ok] = alpha[ok] - x @ coef
    return res


def industry_dummies(ind: list[str | None], names: list[str]) -> np.ndarray:
    """One column per industry except the first (avoids collinearity with the intercept)."""
    return np.array([[1.0 if g == nm else 0.0 for nm in names[1:]] for g in ind])


def ledoit_wolf_cov(daily_ret: np.ndarray, min_obs: int = 120) -> np.ndarray:
    """Covariance of daily returns (T, N); missing values filled with 0 after demeaning.

    Names with < min_obs observations get a diagonal-only entry at the cross-sectional median
    variance (no spurious correlations from almost-empty columns).
    """
    r = np.array(daily_ret, dtype=float)
    cnt = np.isfinite(r).sum(axis=0)
    mu = np.nanmean(np.where(np.isfinite(r), r, np.nan), axis=0)
    r = np.where(np.isfinite(r), r - mu, 0.0)
    cov = LedoitWolf().fit(r).covariance_
    thin = cnt < min_obs
    if thin.any():
        med = np.median(np.diag(cov)[~thin]) if (~thin).any() else 1e-4
        cov[thin, :] = 0.0
        cov[:, thin] = 0.0
        cov[thin, thin] = med
    return (cov + cov.T) / 2


def portfolio_exposures(w: np.ndarray, exposures: np.ndarray) -> np.ndarray:
    e = np.where(np.isfinite(exposures), exposures, 0.0)
    return w @ e


def daily_matrix(
    daily: pl.DataFrame, symbols: list[str], end, window: int = 252, col: str = "xret"
) -> tuple[np.ndarray, list]:
    """(T, N) matrix of `col` for the last `window` trading days <= end, columns = symbols."""
    d = daily.filter(pl.col("date") <= end).filter(pl.col("symbol").is_in(symbols))
    dates = sorted(d["date"].unique().to_list())[-window:]
    d = d.filter(pl.col("date").is_in(dates))
    wide = d.pivot(on="symbol", index="date", values=col).sort("date")
    for s in symbols:
        if s not in wide.columns:
            wide = wide.with_columns(pl.lit(None, pl.Float64).alias(s))
    return wide.select(symbols).to_numpy().astype(float), wide["date"].to_list()
