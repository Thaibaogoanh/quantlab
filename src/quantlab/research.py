"""Pure research flow on DataFrames (no I/O), so it is testable end to end on synthetic data.

ic_stage   -> per-signal IC table + decile LS series
cv_stage   -> walk-forward OOS predictions for equal / ridge / lgbm + OOS diagnostics
bt_stage   -> backtest at several AUM levels + statistics (Sharpe, CI, PSR, DSR, FF alpha)
"""

from __future__ import annotations

import numpy as np
import polars as pl

from quantlab.backtest import BTConfig, run
from quantlab.evaluation import stats
from quantlab.evaluation.ic import decile_spread, ic_series, ic_table
from quantlab.models.combine import walk_forward_predict
from quantlab.models.cv import walk_forward
from quantlab.risk.model import FACTORS


def ic_stage(
    panel: pl.DataFrame,
    signals: list[str],
    pub_year: dict[str, int] | None = None,
    nw_lags: int = 6,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    table = ic_table(panel, signals, pub_year, nw_lags)
    ls = []
    for s in signals:
        d = decile_spread(panel, s)
        if d.height:
            ls.append(d.select("date", pl.lit(s).alias("signal"), "ls"))
    return table, (pl.concat(ls) if ls else pl.DataFrame())


def cv_stage(
    panel: pl.DataFrame,
    features: list[str],
    first_test_midx: int,
    *,
    val_len: int,
    horizon: int,
    embargo: int,
    models=("equal", "ridge", "lgbm"),
) -> dict:
    months = sorted(panel["midx"].unique().to_list())
    folds = walk_forward(
        months,
        first_test_midx,
        horizon=horizon,
        embargo=embargo,
        test_len=12,
        min_train=max(36, val_len + horizon + embargo + 12),
    )
    out = {}
    for m in models:
        pred, diags = walk_forward_predict(panel, features, folds, m, val_len, horizon, embargo)
        j = pred.join(panel.select("date", "sid", "ret_fwd"), on=["date", "sid"])
        ics = ic_series(j, "pred")
        ls = decile_spread(j, "pred")
        out[m] = {
            "pred": pred,
            "diags": diags,
            "oos_ic_mean": float(ics["ic"].mean()) if ics.height else float("nan"),
            "oos_ic_t": float(ics["ic"].mean() / ics["ic"].std() * np.sqrt(ics.height))
            if ics.height > 2
            else float("nan"),
            "ls_sr_monthly": stats.sharpe(ls["ls"].to_numpy()) if ls.height else float("nan"),
            "n_months": int(ics.height),
        }
    return out


def summarize_returns(r: np.ndarray, n_trials: float, var_sr: float, earn_dates=None) -> dict:
    """earn_dates (optional): the month each return is earned -> by-year and crisis tables."""
    sr = stats.sharpe(r)
    lo, hi = stats.block_bootstrap_sharpe_ci(r)
    d = stats.dsr(r, n_trials, var_sr)
    extra = {}
    if earn_dates is not None:
        extra = {
            "drawdown": stats.drawdown_stats(r),
            "by_year": stats.by_year(earn_dates, r),
            "regimes": stats.regime_returns(earn_dates, r),
        }
    return {
        "months": int(np.isfinite(r).sum()),
        "mean_monthly": float(np.nanmean(r)),
        "sr_monthly": sr,
        "sr_ann": stats.annualize_sharpe(sr),
        "sr_ann_ci95": [stats.annualize_sharpe(lo), stats.annualize_sharpe(hi)],
        "psr_vs_0": stats.psr(r, 0.0),
        "dsr": d["dsr"],
        "dsr_sr0_monthly": d["sr0"],
        "max_drawdown": stats.max_drawdown(r),
        **extra,
    }


def bt_stage(
    panel: pl.DataFrame,
    preds: pl.DataFrame,
    daily: pl.DataFrame,
    ff_daily: pl.DataFrame,
    ff_monthly: pl.DataFrame,
    base: BTConfig,
    aum_levels: list[float],
    n_trials: float,
    var_sr: float,
    industries: list[str] | None = None,
) -> dict:
    res = {}
    for aum in aum_levels:
        cfg = BTConfig(**{**base.__dict__, "aum": aum})
        bt = run(panel, preds, daily, ff_daily, cfg, industries)
        # strategy return of formation month t is earned in t+1 -> align with FF month t+1
        bt_m = bt.with_columns(pl.col("date").dt.offset_by("1mo").dt.month_end().alias("earn"))
        ffm = ff_monthly.with_columns(pl.col("date").dt.month_end().alias("earn"))
        j = bt_m.join(ffm, on="earn", how="left")
        fac = j.select(FACTORS).to_numpy().astype(float)
        earn = bt_m["earn"].to_list()
        res[str(int(aum))] = {
            "series": bt,
            "gross": summarize_returns(bt["gross"].to_numpy(), n_trials, var_sr, earn),
            "net": summarize_returns(bt["net"].to_numpy(), n_trials, var_sr, earn),
            "ff_alpha_net": stats.factor_regression(bt["net"].to_numpy(), fac),
            "turnover_monthly": float(bt["turnover"].mean()),
            "cost_spread_monthly": float(bt["cost_spread"].mean()),
            "cost_impact_monthly": float(bt["cost_impact"].mean()),
            "mean_abs_beta": float(bt["beta_mkt"].abs().mean()),
            "solver_not_optimal": int((~bt["status"].is_in(["optimal", "naive"])).sum()),
        }
    return res


def bt_sensitivity(
    panel: pl.DataFrame,
    preds: pl.DataFrame,
    daily: pl.DataFrame,
    ff_daily: pl.DataFrame,
    ff_monthly: pl.DataFrame,
    base: BTConfig,
    *,
    eta_mults=(0.5, 2.0),
    delist=(-0.3, -1.0),
    delist_base: float = 0.0,
    n_trials: float = 1.0,
    var_sr: float = 0.0,
    industries: list[str] | None = None,
) -> dict:
    """Pre-registered robustness at the base AUM (validation-protocol E and A):
    impact eta x {0.5, 2} and delisting return {-30%, -100%} instead of the default.
    Forecasts are held fixed: only costs / labels change, so differences are attributable."""
    from quantlab.data.panel import apply_delisting

    runs = {
        f"eta_x{m}": (panel, BTConfig(**{**base.__dict__, "impact_eta": base.impact_eta * m}))
        for m in eta_mults
    }
    runs |= {f"delist_{d}": (apply_delisting(panel, d, delist_base), base) for d in delist}
    out = {}
    for name, (pnl, cfg) in runs.items():
        r = bt_stage(
            pnl, preds, daily, ff_daily, ff_monthly, cfg, [cfg.aum], n_trials, var_sr, industries
        )[str(int(cfg.aum))]
        out[name] = {k: v for k, v in r.items() if k != "series"}
        out[name]["n_delisted_rows"] = (
            int(pnl["delisted_fwd"].sum()) if "delisted_fwd" in pnl.columns else 0
        )
    return out
