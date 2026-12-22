import numpy as np
import pytest

from quantlab.statarb.al import (
    ALParams,
    backtest,
    eigenportfolios,
    estimate_ou,
    s_scores,
    step_positions,
)


def test_estimate_ou_recovers_ar1_parameters():
    rng = np.random.default_rng(0)
    a, b, sd = 0.02, 0.9, 0.01
    x = np.zeros(20000)
    for t in range(1, len(x)):
        x[t] = a + b * x[t - 1] + rng.normal(0, sd)
    o = estimate_ou(x)
    assert o["b"] == pytest.approx(b, abs=0.01)
    assert o["kappa"] == pytest.approx(-np.log(b) * 252, rel=0.1)
    assert o["m"] == pytest.approx(a / (1 - b), rel=0.05)
    assert o["sigma_eq"] == pytest.approx(np.sqrt(sd**2 / (1 - b**2)), rel=0.05)


def test_estimate_ou_rejects_non_mean_reverting():
    o = estimate_ou(np.arange(60.0))  # deterministic trend: b = 1, no mean reversion
    assert not o["valid"]


def test_eigenportfolio_weights_scale_by_inverse_vol():
    rng = np.random.default_rng(2)
    f = rng.normal(0, 0.01, 1000)
    r = np.column_stack([f * 1.0, f * 3.0]) + rng.normal(0, 1e-6, (1000, 2))
    q, _ = eigenportfolios(r, 1)
    w = q[0] / q[0].sum()
    vol = r.std(axis=0)
    assert w[0] / w[1] == pytest.approx(vol[1] / vol[0], rel=1e-3)


def test_s_score_sign_buys_names_below_their_equilibrium():
    rng = np.random.default_rng(3)
    T, N = 60, 40
    F = rng.normal(0, 0.01, (T, 2))
    beta = rng.normal(1, 0.2, (N, 2))
    eps = rng.normal(0, 0.005, (T, N))
    # stock 0: residual path drifts up then falls hard at the end (cheap now)
    eps[:45, 0] += 0.004
    eps[45:, 0] -= 0.012
    r = F @ beta.T + eps
    s, info = s_scores(r, F, ALParams(min_kappa=0.0))
    assert s[0] < -1.0
    assert np.isfinite(s).sum() > N // 2


def test_step_positions_state_machine():
    p = ALParams()
    pos = np.array([0, 0, 1, 1, -1, -1, 0])
    s = np.array([-1.3, 1.3, -0.4, -0.6, 0.7, 0.8, np.nan])
    new = step_positions(pos, s, p)
    # open long, open short, close long (s > -0.5), keep long, close short (s < 0.75), keep short
    assert new.tolist() == [1, -1, 0, 1, 0, -1, 0]


def test_backtest_uses_next_day_returns_only():
    rng = np.random.default_rng(4)
    T, N = 400, 30
    common = rng.normal(0, 0.01, (T, 1))
    r = common @ rng.normal(1, 0.2, (1, N)) + rng.normal(0, 0.01, (T, N))
    p = ALParams(window_pca=120, window_ou=60, n_factors=3, min_kappa=0.0)
    a = backtest(r, p)
    r2 = r.copy()
    r2[300:] *= 5  # change the future only
    b = backtest(r2, p)
    # pnl recorded at day t comes from returns of day t; position decided at t-1
    assert np.allclose(a["pnl"][:300], b["pnl"][:300])
    assert np.allclose(a["n_long"][:299], b["n_long"][:299])
    assert (a["cost"] >= 0).all()


def test_build_matrix_membership_and_run_on_synthetic():
    import datetime as dt

    import polars as pl

    from quantlab.statarb.run import build_matrix
    from quantlab.synthetic import make_market

    prices, _, master = make_market(n=20, end=dt.date(2006, 12, 31), seed=7)
    master = master.with_columns(
        pl.when(pl.col("symbol") == "S000")
        .then(pl.lit(dt.date(2005, 6, 1)))
        .otherwise(pl.col("end"))
        .alias("end")
    )
    dates, syms, r, mem = build_matrix(prices, master, dt.date(2005, 1, 1), dt.date(2006, 12, 31))
    j = syms.index("S000")
    d = np.array(dates)
    assert mem[d >= dt.date(2005, 6, 1), j].sum() == 0
    assert mem[(d >= dt.date(2005, 1, 3)) & (d < dt.date(2005, 6, 1)), j].all()
    assert dates[0] < dt.date(2005, 1, 1)  # burn-in for the PCA window
    out = backtest(r, ALParams(window_pca=120, n_factors=3, min_kappa=0.0), active=mem)
    assert np.isfinite(out["net"]).all()
