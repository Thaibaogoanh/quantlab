"""Avellaneda & Lee (2010), "Statistical arbitrage in the US equities market" — PCA version.

Each day t, using only returns <= t:
 1. factors   : correlation matrix of the last `window_pca` daily returns (names with a full
                window); top `n_factors` eigenvectors v_j -> eigenportfolios Q_j,i = v_j,i / sd_i;
                factor returns F_j = sum_i Q_j,i R_i
 2. residuals : regress each stock's last `window_ou` returns on F (with intercept):
                R_i = beta0_i + beta_i F + eps_i ; X_i(k) = cumulative sum of eps_i
 3. OU fit    : X(k+1) = a + b X(k) + zeta ;  kappa = -ln(b) * 252 ; m = a / (1 - b) ;
                sigma_eq = sqrt(Var(zeta) / (1 - b^2)); valid iff 0 < b < 1, kappa > min_kappa
                (paper: mean-reversion time below half the window)
 4. s-score   : s = (X_last - m) / sigma_eq with X_last = 0 (OLS residuals sum to zero), and m
                centred across names (m_i - mean(m)), as in the paper
 5. rules     : open long s < -1.25, open short s > 1.25, close long s > -0.50, close short s < 0.75
 6. book      : each open name has notional `w_per_name` (long or short) and is hedged with
                -sign * w * beta_i in the eigenportfolios -> net stock weights
 7. pnl       : weights set at close t earn the returns of day t+1; cost = `cost_bps` per side
                on |change in net stock weights| (paper's ~10 bp round trip)
Inputs are dense (T, N) return matrices; names with any NaN in a window are skipped that day.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ALParams:
    window_pca: int = 252
    window_ou: int = 60
    n_factors: int = 15
    min_kappa: float = 252 / 30  # mean reversion faster than ~30 trading days
    s_bo: float = 1.25  # buy to open:  s < -s_bo
    s_so: float = 1.25  # sell to open: s > s_so
    s_sc: float = 0.50  # close long:   s > -s_sc
    s_bc: float = 0.75  # close short:  s < s_bc
    w_per_name: float = 0.01
    cost_bps: float = 5.0


def eigenportfolios(r: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """r: (T, N) complete window. Returns Q (k, N) and the eigenvalues (k,)."""
    sd = r.std(axis=0, ddof=1)
    z = (r - r.mean(axis=0)) / sd
    c = np.corrcoef(z, rowvar=False)
    ev, vec = np.linalg.eigh(c)
    idx = np.argsort(ev)[::-1][:k]
    v = vec[:, idx].T  # (k, N)
    v = v * np.sign(v.sum(axis=1, keepdims=True) + 1e-300)  # fix the arbitrary sign
    return v / sd, ev[idx]


def estimate_ou(x: np.ndarray, min_kappa: float = 0.0) -> dict:
    x = np.asarray(x, dtype=float)
    y, z = x[1:], x[:-1]
    zc = z - z.mean()
    denom = (zc**2).sum()
    if denom <= 0:
        return {"valid": False}
    b = float((zc * (y - y.mean())).sum() / denom)
    a = float(y.mean() - b * z.mean())
    if not (0 < b < 1):
        return {"valid": False, "b": b}
    resid = y - a - b * z
    var_z = float(resid.var(ddof=2))
    kappa = -np.log(b) * 252
    return {
        "valid": bool(kappa > min_kappa),
        "a": a,
        "b": b,
        "kappa": float(kappa),
        "m": a / (1 - b),
        "sigma_eq": float(np.sqrt(var_z / (1 - b * b))),
    }


def s_scores(r_ou: np.ndarray, f_ou: np.ndarray, p: ALParams) -> tuple[np.ndarray, dict]:
    """r_ou: (W, N) stock returns, f_ou: (W, k) factor returns (same days). Returns s (N,) with
    NaN where the OU fit is invalid, plus betas (N, k)."""
    W, N = r_ou.shape
    X = np.column_stack([np.ones(W), f_ou])
    coef, *_ = np.linalg.lstsq(X, r_ou, rcond=None)  # (1+k, N)
    eps = r_ou - X @ coef
    xcum = np.cumsum(eps, axis=0)
    m = np.full(N, np.nan)
    sig = np.full(N, np.nan)
    for i in range(N):
        o = estimate_ou(xcum[:, i], p.min_kappa)
        if o["valid"] and o["sigma_eq"] > 0:
            m[i], sig[i] = o["m"], o["sigma_eq"]
    ok = np.isfinite(m)
    s = np.full(N, np.nan)
    if ok.any():
        mc = m - np.nanmean(m)
        s[ok] = (xcum[-1, ok] - mc[ok]) / sig[ok]
    return s, {"beta": coef[1:].T, "n_valid": int(ok.sum())}


def step_positions(pos: np.ndarray, s: np.ndarray, p: ALParams) -> np.ndarray:
    new = pos.copy()
    fin = np.isfinite(s)
    flat = pos == 0
    new[flat & fin & (s < -p.s_bo)] = 1
    new[flat & fin & (s > p.s_so)] = -1
    new[(pos == 1) & fin & (s > -p.s_sc)] = 0
    new[(pos == -1) & fin & (s < p.s_bc)] = 0
    new[~fin] = 0  # no valid model -> no position (conservative)
    return new


def backtest(r: np.ndarray, p: ALParams, active: np.ndarray | None = None) -> dict:
    """r: (T, N) daily returns (NaN = not trading / not in universe). active: (T, N) bool
    membership known at t (e.g. index membership); default = all.
    Returns per-day arrays: pnl (gross), cost, net, n_long, n_short, gross_leverage."""
    T, N = r.shape
    active = np.ones((T, N), bool) if active is None else active
    pos = np.zeros(N, int)
    w_prev = np.zeros(N)
    out = {k: np.zeros(T) for k in ("pnl", "cost", "net", "n_long", "n_short", "gross_leverage")}
    start = max(p.window_pca, p.window_ou)
    w = np.zeros(N)
    for t in range(T):
        rt = np.nan_to_num(r[t])
        out["pnl"][t] = float(w_prev @ rt)  # weights decided at t-1 earn day t
        # drift is ignored for daily rebalancing (weights are reset every day)
        if t + 1 < start:
            continue
        win = r[t + 1 - p.window_pca : t + 1]
        ok = np.isfinite(win).all(axis=0) & active[t]
        w = np.zeros(N)
        if ok.sum() > p.n_factors + 5:
            idx = np.nonzero(ok)[0]
            rw = win[:, idx]
            q, _ = eigenportfolios(rw, p.n_factors)
            f = rw @ q.T  # (window_pca, k)
            s, info = s_scores(rw[-p.window_ou :], f[-p.window_ou :], p)
            full_s = np.full(N, np.nan)
            full_s[idx] = s
            pos = step_positions(np.where(ok, pos, 0), full_s, p)
            sub = pos[idx].astype(float) * p.w_per_name
            hedge = -(sub @ info["beta"]) @ q  # short beta * eigenportfolios, in stock weights
            w[idx] = sub + hedge
        else:
            pos[:] = 0
        dw = np.abs(w - w_prev).sum()
        out["cost"][t] = dw * p.cost_bps / 1e4
        out["n_long"][t] = int((pos == 1).sum())
        out["n_short"][t] = int((pos == -1).sum())
        out["gross_leverage"][t] = float(np.abs(w).sum())
        w_prev = w
    out["net"] = out["pnl"] - out["cost"]
    return out
