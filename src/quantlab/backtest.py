"""Monthly backtest engine (Phases 4-6 glued together).

At each formation date t (only information <= t):
  1. forecast  : out-of-sample prediction from walk_forward_predict (already purged)
  2. risk      : rolling 252d FF5+UMD betas, FF12 industry dummies, Ledoit-Wolf covariance
  3. alpha     : neutralised forecast -> Grinold alpha = IC_prior * sigma * z, where IC_prior is
                 the mean realised IC of PREVIOUS months only (expanding; prior before enough data)
  4. weights   : CVXPY optimiser with turnover + spread + impact for the given AUM ("opt"), or
                 a naive neutralised-rank portfolio scaled to gross leverage ("naive")
  5. pnl       : gross = w . r_{t+1}; costs on |w_t - drifted w_{t-1}| incl. names that left
Weights drift with returns between rebalances: w_i <- w_i (1 + r_i) / (1 + sum_j w_j r_j).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from quantlab.costs.model import trade_cost
from quantlab.portfolio.optimize import optimize, score_to_alpha
from quantlab.risk.model import (
    FACTORS,
    factor_betas_at,
    industry_dummies,
    ledoit_wolf_cov,
    neutralize,
)


@dataclass
class BTConfig:
    aum: float = 1e8
    mode: str = "opt"  # "opt" | "naive"
    gross: float = 2.0
    max_weight: float = 0.02
    risk_aversion: float = 10.0
    turnover_penalty: float = 0.0005
    impact_eta: float = 1.0
    default_half_spread: float = 0.0005
    ic_prior: float = 0.02
    ic_min_months: int = 24
    window: int = 252
    use_industry: bool = True


def _naive(alpha: np.ndarray, gross: float, max_weight: float) -> np.ndarray:
    a = alpha - alpha.mean()
    s = np.abs(a).sum()
    if s == 0:
        return np.zeros_like(a)
    w = a / s * gross
    return np.clip(w, -max_weight, max_weight) - np.clip(w, -max_weight, max_weight).mean()


def run(
    panel: pl.DataFrame,
    preds: pl.DataFrame,
    daily: pl.DataFrame,
    ff_daily: pl.DataFrame,
    cfg: BTConfig,
    industries: list[str] | None = None,
) -> pl.DataFrame:
    """panel: date, sid, symbol, ret_fwd, vol_63, adv_21, [half_spread], [industry]
    preds: date, sid, pred · daily: symbol, date, ret, (xret) · ff_daily: date + FACTORS + RF."""
    d = daily.join(ff_daily.select("date", "RF"), on="date", how="left").with_columns(
        (pl.col("ret") - pl.col("RF")).alias("xret")
    )
    fac = ff_daily.select("date", *FACTORS).sort("date")
    data = panel.join(preds.select("date", "sid", "pred"), on=["date", "sid"], how="inner")
    dates = sorted(data["date"].unique().to_list())

    prev_w: dict[str, float] = {}
    realised_ic: list[float] = []
    rows = []
    for t in dates:
        cur = data.filter(pl.col("date") == t).sort("sid")
        syms = cur["symbol"].to_list()
        sids = cur["sid"].to_list()
        win = d.filter((pl.col("date") <= t) & pl.col("symbol").is_in(syms))
        days = sorted(win["date"].unique().to_list())[-cfg.window :]
        wide = (
            win.filter(pl.col("date").is_in(days))
            .pivot(on="symbol", index="date", values="xret")
            .sort("date")
        )
        for s in syms:
            if s not in wide.columns:
                wide = wide.with_columns(pl.lit(None, pl.Float64).alias(s))
        rmat = wide.select(syms).to_numpy().astype(float)
        fmat = fac.filter(pl.col("date").is_in(wide["date"].implode())).sort("date")
        fmat = fmat.select(FACTORS).to_numpy().astype(float)

        betas = factor_betas_at(rmat, fmat)
        expo = betas
        if cfg.use_industry and "industry" in cur.columns and industries:
            expo = np.column_stack([betas, industry_dummies(cur["industry"].to_list(), industries)])
        expo_ok = np.where(np.isfinite(expo), expo, 0.0)

        score = neutralize(cur["pred"].to_numpy().astype(float), expo_ok)
        ic_hat = (
            float(np.mean(realised_ic)) if len(realised_ic) >= cfg.ic_min_months else cfg.ic_prior
        )
        ic_hat = max(ic_hat, 0.0)
        sig_m = np.nan_to_num(cur["vol_63"].to_numpy().astype(float), nan=0.02) * np.sqrt(21)
        alpha = score_to_alpha(score, ic_hat, sig_m)

        w0_full = {k: v for k, v in prev_w.items()}
        w0 = np.array([w0_full.pop(s, 0.0) for s in sids])
        exited = np.array(list(w0_full.values())) if w0_full else np.zeros(0)

        hs = (
            cur["half_spread"].fill_null(cfg.default_half_spread).to_numpy().astype(float)
            if "half_spread" in cur.columns
            else np.full(len(sids), cfg.default_half_spread)
        )
        adv = cur["adv_21"].to_numpy().astype(float)
        sig_d = np.nan_to_num(cur["vol_63"].to_numpy().astype(float), nan=0.02)
        imp = cfg.impact_eta * sig_d * np.sqrt(cfg.aum / np.where(adv > 0, adv, np.inf))

        if cfg.mode == "opt":
            sigma = ledoit_wolf_cov(rmat) * 21
            res = optimize(
                alpha,
                sigma,
                w0,
                expo_ok,
                risk_aversion=cfg.risk_aversion,
                turnover_penalty=cfg.turnover_penalty,
                half_spread=hs,
                impact_coef=imp,
                max_weight=cfg.max_weight,
                gross=cfg.gross,
            )
            w, status, viol = res.w, res.status, res.max_constraint_violation
        else:
            w, status, viol = _naive(score, cfg.gross, cfg.max_weight), "naive", 0.0

        r = cur["ret_fwd"].fill_null(0.0).to_numpy().astype(float)
        gross_ret = float(w @ r)
        dw = np.concatenate([w - w0, -exited])
        c = trade_cost(
            dw,
            cfg.aum,
            np.concatenate([hs, np.full(len(exited), cfg.default_half_spread)]),
            np.concatenate([sig_d, np.full(len(exited), 0.02)]),
            np.concatenate([adv, np.full(len(exited), np.nanmedian(adv))]),
            cfg.impact_eta,
        )
        realised = cur.select(pl.corr(pl.col("pred").rank(), pl.col("ret_fwd").rank())).item()
        if realised is not None and np.isfinite(realised):
            realised_ic.append(float(realised))  # known only after t+1: used from next month on

        port_r = 1 + gross_ret
        prev_w = {
            s: wi * (1 + ri) / port_r
            for s, wi, ri in zip(syms, w, r, strict=True)
            if abs(wi) > 1e-10
        }
        rows.append(
            {
                "date": t,
                "gross": gross_ret,
                "cost_spread": c["spread"],
                "cost_impact": c["impact"],
                "net": gross_ret - c["total"],
                "turnover": float(np.abs(dw).sum() / 2),
                "gross_leverage": float(np.abs(w).sum()),
                "n_long": int((w > 1e-6).sum()),
                "n_short": int((w < -1e-6).sum()),
                "beta_mkt": float(w @ expo_ok[:, 0]),
                "ic_hat": ic_hat,
                "status": status,
                "max_violation": viol,
            }
        )
    return pl.DataFrame(rows)
