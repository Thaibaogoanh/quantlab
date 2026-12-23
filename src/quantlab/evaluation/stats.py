"""Performance statistics with honest uncertainty (validation-protocol F).

Sharpe ratios here are per-period (not annualised) unless the name says _ann. PSR/DSR follow
Bailey & López de Prado (2012, 2014):
  PSR(SR*) = Phi( (SR - SR*) * sqrt(T-1) / sqrt(1 - g3*SR + (g4-1)/4 * SR^2) )
  SR0      = sqrt(V[SR_trials]) * ((1-gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N e)))
  DSR      = PSR(SR0)
g3 = skewness, g4 = kurtosis (not excess; normal = 3), gamma = Euler-Mascheroni.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe(r: np.ndarray) -> float:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if len(r) > 1 and sd > 0 else float("nan")


def annualize_sharpe(sr: float, periods_per_year: int = 12) -> float:
    return sr * math.sqrt(periods_per_year)


def sharpe_se(sr: float, t: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Std. error of the per-period Sharpe (Lo 2002 / Mertens 2002, non-normal returns)."""
    return math.sqrt((1 - skew * sr + (kurt - 1) / 4 * sr**2) / (t - 1))


def psr_from_moments(
    sr: float, t: int, skew: float = 0.0, kurt: float = 3.0, sr_star: float = 0.0
) -> float:
    """PSR from summary moments (per-period SR, raw kurtosis). Checked against the
    numerical example of Bailey & Lopez de Prado (2014) in the tests."""
    den = math.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - sr_star) * math.sqrt(t - 1) / den))


def psr(r: np.ndarray, sr_star: float = 0.0) -> float:
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    g3 = float(stats.skew(r))
    g4 = float(stats.kurtosis(r, fisher=False))
    return psr_from_moments(sharpe(r), len(r), g3, g4, sr_star)


def expected_max_sharpe(n_trials: float, var_sr: float) -> float:
    """E[max SR] of N independent trials whose true SR is 0 (False Strategy Theorem)."""
    if n_trials <= 1:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * math.e))
    return math.sqrt(var_sr) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def dsr(r: np.ndarray, n_trials: float, var_sr_trials: float) -> dict[str, float]:
    sr0 = expected_max_sharpe(n_trials, var_sr_trials)
    return {"sr": sharpe(r), "sr0": sr0, "dsr": psr(r, sr0), "n_trials": float(n_trials)}


def effective_trials(returns: np.ndarray) -> float:
    """Effective number of independent trials from a (T, K) matrix of trial return series.

    N_eff = (sum eigenvalues)^2 / sum eigenvalues^2 of the correlation matrix (participation
    ratio): K identical trials -> 1, K uncorrelated trials -> K.
    """
    x = np.asarray(returns, dtype=float)
    if x.ndim == 2:
        x = x[np.isfinite(x).all(axis=1)]  # common, finite rows only
        x = (
            x[:, np.nanstd(x, axis=0) > 0] if len(x) > 1 else x[:, :0]
        )  # constant series carry no info
    if x.ndim != 2 or x.shape[1] < 2:
        return float(max(x.shape[1], 1) if x.ndim == 2 else 1)
    c = np.corrcoef(x, rowvar=False)
    ev = np.clip(np.linalg.eigvalsh(np.nan_to_num(c)), 0, None)
    return float(ev.sum() ** 2 / (ev**2).sum())


def block_bootstrap_sharpe_ci(
    r: np.ndarray, block: int = 6, n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Moving-block bootstrap CI of the per-period Sharpe (keeps autocorrelation)."""
    r = np.asarray(r, dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(t / block)
    srs = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, t - block + 1, n_blocks)
        sample = np.concatenate([r[s : s + block] for s in starts])[:t]
        srs[b] = sharpe(sample)
    return float(np.nanquantile(srs, alpha / 2)), float(np.nanquantile(srs, 1 - alpha / 2))


def max_drawdown(r: np.ndarray) -> float:
    w = np.cumprod(1 + np.nan_to_num(np.asarray(r, dtype=float)))
    peak = np.maximum.accumulate(w)
    return float((w / peak - 1).min())


def factor_regression(r: np.ndarray, factors: np.ndarray, nw_lags: int = 6) -> dict:
    """Alpha/betas of strategy returns on factor returns, Newey-West t-stats."""
    import statsmodels.api as sm

    ok = np.isfinite(r) & np.isfinite(factors).all(axis=1)
    res = sm.OLS(r[ok], sm.add_constant(factors[ok])).fit(
        cov_type="HAC", cov_kwds={"maxlags": nw_lags}
    )
    return {
        "alpha": float(res.params[0]),
        "alpha_t": float(res.tvalues[0]),
        "betas": [float(b) for b in res.params[1:]],
        "r2": float(res.rsquared),
        "n": int(ok.sum()),
    }


def drawdown_stats(r: np.ndarray) -> dict:
    """Max drawdown with its peak / trough / recovery index (period index of the return that
    closes the gap; None if never recovered) and the longest underwater stretch in periods."""
    w = np.cumprod(1 + np.nan_to_num(np.asarray(r, dtype=float)))
    w = np.concatenate([[1.0], w])  # wealth before the first return
    peak = np.maximum.accumulate(w)
    dd = w / peak - 1
    if dd.min() >= 0:
        return {
            "max_drawdown": 0.0,
            "peak_idx": None,
            "trough_idx": None,
            "recovery_idx": None,
            "months_to_recover": 0,
            "longest_underwater_months": 0,
        }
    trough = int(np.argmin(dd))
    peak_i = int(np.argmax(w[: trough + 1]))
    rec = np.nonzero(w[trough:] >= w[peak_i])[0]
    rec_i = int(trough + rec[0]) if len(rec) else None
    under, longest = 0, 0
    for x in dd[1:]:
        under = under + 1 if x < 0 else 0
        longest = max(longest, under)
    # convert wealth indices (0 = start) to return indices (0 = first return)
    return {
        "max_drawdown": float(dd[trough]),
        "peak_idx": max(peak_i - 1, 0),
        "trough_idx": trough - 1,
        "recovery_idx": None if rec_i is None else rec_i - 1,
        "months_to_recover": None if rec_i is None else rec_i - trough,
        "longest_underwater_months": int(longest),
    }


def by_year(dates, r: np.ndarray, periods_per_year: int = 12) -> dict:
    """dates = the period each return is EARNED in."""
    r = np.asarray(r, dtype=float)
    years = np.array([d.year for d in dates])
    out = {}
    for y in sorted(set(years.tolist())):
        x = r[years == y]
        x = x[np.isfinite(x)]
        sr = sharpe(x) if len(x) > 2 else float("nan")
        out[str(y)] = {
            "months": int(len(x)),
            "compound": float(np.prod(1 + x) - 1),
            "sr_ann": annualize_sharpe(sr, periods_per_year) if np.isfinite(sr) else float("nan"),
        }
    return out


REGIMES = {
    "gfc_2008": ("2007-10-01", "2009-03-31"),
    "euro_2011": ("2011-07-01", "2011-09-30"),
    "covid_2020": ("2020-02-01", "2020-04-30"),
    "rates_2022": ("2022-01-01", "2022-12-31"),
}


def regime_returns(dates, r: np.ndarray, regimes: dict | None = None) -> dict:
    import datetime as dt

    regimes = regimes or REGIMES
    r = np.asarray(r, dtype=float)
    out = {}
    for name, (a, b) in regimes.items():
        lo, hi = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
        m = np.array([lo <= d <= hi for d in dates], dtype=bool) & np.isfinite(r)
        x = r[m]
        out[name] = {
            "window": [a, b],
            "months": int(m.sum()),
            "compound": float(np.prod(1 + x) - 1) if len(x) else float("nan"),
            "worst_month": float(x.min()) if len(x) else float("nan"),
        }
    return out
