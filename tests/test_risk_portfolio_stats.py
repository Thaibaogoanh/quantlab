import math

import numpy as np
import polars as pl
import pytest

from quantlab.costs.model import corwin_schultz, trade_cost
from quantlab.evaluation import stats
from quantlab.portfolio.optimize import optimize, score_to_alpha
from quantlab.risk.industry import parse_siccodes, sic_to_industry
from quantlab.risk.model import factor_betas_at, ledoit_wolf_cov, neutralize

SIC_TXT = """ 1 NoDur  Consumer Nondurables -- Food
          0100-0999
          2000-2399

11 Money  Finance
          6000-6999

12 Other  Other -- Mines
"""


def test_ff12_parse_and_map():
    ranges, other = parse_siccodes(SIC_TXT)
    assert other == "Other" and (2000, 2399, "NoDur") in ranges
    df = pl.DataFrame({"sic": [2000, 6500, 1000, None]})
    got = df.select(sic_to_industry(pl.col("sic"), ranges, other).alias("i"))["i"].to_list()
    assert got == ["NoDur", "Money", "Other", None]


def test_neutralize_residual_is_orthogonal():
    rng = np.random.default_rng(0)
    e = rng.normal(size=(300, 4))
    a = e @ np.array([1.0, -2.0, 0.5, 0.0]) + rng.normal(size=300)
    r = neutralize(a, e)
    assert np.abs(e.T @ r).max() < 1e-8 and abs(r.sum()) < 1e-8


def test_factor_betas_recovered():
    rng = np.random.default_rng(1)
    f = rng.normal(0, 0.01, (252, 3))
    true = np.array([[1.2, 0.5, -0.3], [0.8, -0.2, 0.4]])
    r = f @ true.T + rng.normal(0, 0.002, (252, 2))
    b = factor_betas_at(r, f, shrink=0.0)
    assert np.allclose(b, true, atol=0.05)


def test_ledoit_wolf_psd_symmetric_and_thin_columns():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.01, (252, 30))
    r[:200, 5] = np.nan
    c = ledoit_wolf_cov(r)
    assert np.allclose(c, c.T) and np.linalg.eigvalsh(c).min() > -1e-12
    assert np.count_nonzero(c[5]) == 1


def test_optimizer_matches_analytic_solution_when_bounds_slack():
    n = 6
    rng = np.random.default_rng(3)
    s2 = rng.uniform(0.01, 0.04, n)
    sigma = np.diag(s2)
    alpha = rng.normal(0, 1e-4, n)
    lam = 10.0
    res = optimize(alpha, sigma, np.zeros(n), None, risk_aversion=lam, max_weight=1.0, gross=10.0)
    # max a'w - lam w'Sw s.t. 1'w = 0  ->  w = S^-1 (a - mu 1) / (2 lam), mu makes sum zero
    inv = 1 / s2
    mu = (inv * alpha).sum() / inv.sum()
    w_star = inv * (alpha - mu) / (2 * lam)
    assert res.status.startswith("optimal")
    assert np.allclose(res.w, w_star, atol=1e-6)


def test_optimizer_constraints_hold():
    rng = np.random.default_rng(4)
    n = 80
    a = rng.normal(0, 0.01, n)
    e = np.column_stack([rng.uniform(0.5, 1.5, n), rng.integers(0, 2, n).astype(float)])
    x = rng.normal(0, 0.01, (300, n))
    res = optimize(a, ledoit_wolf_cov(x), np.zeros(n), e, max_weight=0.03, gross=2.0)
    assert res.max_constraint_violation < 1e-6
    assert abs(res.w.sum()) < 1e-6 and np.abs(e.T @ res.w).max() < 1e-6


def test_costs_reduce_turnover():
    rng = np.random.default_rng(5)
    n = 40
    a = rng.normal(0, 0.01, n)
    sig = np.diag(rng.uniform(1e-4, 4e-4, n))
    w0 = np.zeros(n)
    cheap = optimize(a, sig, w0, None, max_weight=0.05)
    dear = optimize(
        a,
        sig,
        w0,
        None,
        max_weight=0.05,
        half_spread=np.full(n, 0.002),
        impact_coef=np.full(n, 0.05),
    )
    assert np.abs(dear.w).sum() < np.abs(cheap.w).sum()


def test_corwin_schultz_zero_when_no_range_and_increasing_in_range():
    def cs(h, lo):
        df = pl.DataFrame({"h": h, "l": lo})
        return df.select(corwin_schultz(pl.col("h"), pl.col("l")).alias("s"))["s"][1:].to_list()

    assert cs([10.0, 10.0, 10.0], [10.0, 10.0, 10.0]) == [0.0, 0.0]
    narrow = cs([10.1, 10.1, 10.1], [10.0, 10.0, 10.0])
    wide = cs([10.3, 10.3, 10.3], [10.0, 10.0, 10.0])
    assert wide[0] > narrow[0] > 0


def test_impact_scales_with_sqrt_aum():
    dw = np.array([0.01, -0.01])
    kw = dict(half_spread=np.zeros(2), sigma=np.full(2, 0.02), adv=np.full(2, 1e7))
    c1 = trade_cost(dw, 1e8, **kw)["impact"]
    c4 = trade_cost(dw, 4e8, **kw)["impact"]
    assert c4 == pytest.approx(2 * c1)


def test_score_to_alpha_scale():
    a = score_to_alpha(np.array([1.0, 2.0, 3.0]), ic=0.05, sigma_resid=np.full(3, 0.1))
    assert a.sum() == pytest.approx(0.0) and a[2] == pytest.approx(0.05 * 0.1 * math.sqrt(1.5))


# ------------------------------------------------------------------ PSR / DSR


def test_psr_half_at_own_sharpe_and_matches_formula():
    rng = np.random.default_rng(6)
    r = rng.normal(0.01, 0.05, 240)
    sr = stats.sharpe(r)
    assert stats.psr(r, sr) == pytest.approx(0.5)
    assert 0.5 < stats.psr(r, 0.0) < 1.0


def test_expected_max_sharpe_vs_monte_carlo():
    """False Strategy Theorem check: E[max SR] of N zero-skill trials."""
    rng = np.random.default_rng(7)
    t, n, sims = 120, 50, 400
    maxes = []
    for _ in range(sims):
        r = rng.normal(0, 1, (t, n))
        srs = r.mean(0) / r.std(0, ddof=1)
        maxes.append(srs.max())
    approx = stats.expected_max_sharpe(n, var_sr=1 / (t - 1))
    assert abs(np.mean(maxes) - approx) / np.mean(maxes) < 0.1


def test_dsr_penalises_more_trials():
    rng = np.random.default_rng(8)
    r = rng.normal(0.02, 0.05, 180)
    few = stats.dsr(r, 2, 1 / 179)["dsr"]
    many = stats.dsr(r, 500, 1 / 179)["dsr"]
    assert many < few


@pytest.mark.parametrize(
    ("n", "skew", "kurt", "sr0", "dsr"),
    [
        (100, -3.0, 10.0, 0.1132, 0.9004),  # main example
        (46, -3.0, 10.0, None, 0.9505),  # "after running only N=46 independent trials"
        (88, 0.0, 3.0, None, 0.9505),  # normal returns, N=88
    ],
)
def test_dsr_reproduces_paper_numerical_example(n, skew, kurt, sr0, dsr):
    """Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio", JPM, section
    "A numerical example" (pp. 9-10 of the SSRN 2460551 PDF): annualised SR 2.5 on
    T=1250 daily obs (250/yr), V[SR_n]=1/2 annualised. The paper reports 4 decimals."""
    sr = 2.5 / math.sqrt(250)
    got0 = stats.expected_max_sharpe(n, var_sr=0.5 / 250)
    if sr0 is not None:
        assert got0 == pytest.approx(sr0, abs=5e-5)
    got = stats.psr_from_moments(sr, t=1250, skew=skew, kurt=kurt, sr_star=got0)
    assert got == pytest.approx(dsr, abs=5e-5)


def test_effective_trials_bounds():
    rng = np.random.default_rng(9)
    base = rng.normal(size=(500, 1))
    same = np.repeat(base, 5, axis=1) + 1e-9 * rng.normal(size=(500, 5))
    assert stats.effective_trials(same) == pytest.approx(1.0, abs=0.01)
    indep = rng.normal(size=(500, 5))
    assert 4.5 < stats.effective_trials(indep) <= 5.0


def test_bootstrap_ci_coverage_close_to_nominal():
    """A 95% CI misses the truth ~5% of the time, so test coverage over many samples."""
    rng = np.random.default_rng(10)
    hits = 0
    for i in range(120):
        r = rng.normal(0.1, 1.0, 240)
        lo, hi = stats.block_bootstrap_sharpe_ci(r, n_boot=300, seed=i)
        hits += lo < 0.1 < hi
    assert 0.85 <= hits / 120 <= 0.99


def test_max_drawdown():
    assert stats.max_drawdown(np.array([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
