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


def summarize_returns(r: np.ndarray, n_trials: float, var_sr: float) -> dict:
    sr = stats.sharpe(r)
    lo, hi = stats.block_bootstrap_sharpe_ci(r)
    d = stats.dsr(r, n_trials, var_sr)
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
        res[str(int(aum))] = {
            "series": bt,
            "gross": summarize_returns(bt["gross"].to_numpy(), n_trials, var_sr),
            "net": summarize_returns(bt["net"].to_numpy(), n_trials, var_sr),
            "ff_alpha_net": stats.factor_regression(bt["net"].to_numpy(), fac),
            "turnover_monthly": float(bt["turnover"].mean()),
            "cost_spread_monthly": float(bt["cost_spread"].mean()),
            "cost_impact_monthly": float(bt["cost_impact"].mean()),
            "mean_abs_beta": float(bt["beta_mkt"].abs().mean()),
            "solver_not_optimal": int((~bt["status"].is_in(["optimal", "naive"])).sum()),
        }
    return res
