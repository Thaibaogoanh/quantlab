import datetime as dt

import numpy as np
import polars as pl
import pytest

from quantlab.vn.study import VNCosts, long_only, quintile_ls, rebalance_weights

D = dt.date


def test_rebalance_blocks_buys_at_ceiling_and_sells_at_floor():
    prev = {"A": 0.5, "B": 0.5}
    target = {"B": 0.5, "C": 0.5}
    # A must be sold but is floor-locked; C must be bought but is ceiling-locked
    w = rebalance_weights(prev, target, blocked_buy={"C"}, blocked_sell={"A"})
    assert w["A"] == pytest.approx(0.5)  # stuck holding
    assert w.get("C", 0.0) == 0.0  # not filled -> cash
    assert w["B"] == pytest.approx(0.5)
    assert sum(w.values()) <= 1 + 1e-12


def test_rebalance_scales_unblocked_names_when_stuck_weight_exceeds_room():
    prev = {"A": 0.8, "B": 0.2}
    target = {"B": 0.5, "C": 0.5}
    w = rebalance_weights(prev, target, blocked_buy=set(), blocked_sell={"A"})
    assert w["A"] == pytest.approx(0.8)
    assert w["B"] + w["C"] == pytest.approx(0.2)
    assert w["B"] == pytest.approx(w["C"])


def _panel(n_months=30, n=50, seed=0, plant=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_months):
        date = pl.select(pl.date(2014 + m // 12, m % 12 + 1, 1).dt.month_end()).item()
        sig = rng.normal(size=n)
        lab = plant * sig + rng.normal(0, 0.05, n)
        for i in range(n):
            rows.append(
                {
                    "code": f"S{i:02d}",
                    "date": date,
                    "in_univ": True,
                    "strev_1": sig[i],
                    "label": lab[i],
                    "half_spread": 0.001,
                    "exec_up": False,
                    "exec_dn": False,
                    "exec_traded": True,
                    "hit_up": False,
                    "hit_dn": False,
                }
            )
    return pl.DataFrame(rows)


def test_long_only_costs_and_planted_signal():
    p = _panel(plant=0.02)
    out = long_only(p, "strev_1", VNCosts())
    assert out.height == 30
    assert (out["net"] <= out["gross"] + 1e-12).all()
    assert out["active_gross"].mean() > 0  # planted: top quintile beats the EW universe
    p0 = p.with_columns(pl.lit(0.0).alias("half_spread"))
    zero = long_only(p0, "strev_1", VNCosts(commission=0, sell_tax=0, min_half_spread=0))
    assert zero["net"].to_list() == pytest.approx(zero["gross"].to_list())


def test_sell_tax_only_on_sells():
    p = _panel(n_months=2)
    c = VNCosts(commission=0.0, sell_tax=0.001, min_half_spread=0.0)
    p0 = p.with_columns(pl.lit(0.0).alias("half_spread"))
    out = long_only(p0, "strev_1", c)
    assert out["cost"][0] == pytest.approx(0.0)  # first month: buys only
    assert out["cost"][1] > 0


def test_limit_aware_differs_when_ceiling_locks_buys():
    p = _panel(plant=0.02).with_columns(pl.col("strev_1").rank().over("date").alias("rk"))
    locked = p.with_columns((pl.col("rk") > 45).alias("exec_up"))  # the very best names locked
    a = long_only(locked, "strev_1", VNCosts(), limit_aware=True)
    b = long_only(locked, "strev_1", VNCosts(), limit_aware=False)
    assert a["cash"].max() > 0 and b["cash"].max() == 0


def test_quintile_ls_top_minus_bottom():
    p = _panel(plant=0.03)
    ls = quintile_ls(p, "strev_1")
    assert ls["ls"].mean() > 0
    assert set(ls.columns) >= {"date", "q1", "q5", "ls"}


def test_hold_k_averages_last_k_top_sets():
    from quantlab.vn.study import target_weights

    sets = [["A", "B"], ["C", "D"], ["E", "F"]]
    w = target_weights(sets, hold=3)
    assert w == pytest.approx({k: 1 / 6 for k in "ABCDEF"})
    w1 = target_weights(sets, hold=1)
    assert w1 == pytest.approx({"E": 0.5, "F": 0.5})
    w2 = target_weights([["A", "B"], ["A", "C"]], hold=2)
    assert w2 == pytest.approx({"A": 0.5, "B": 0.25, "C": 0.25})


def test_longer_hold_cuts_turnover():
    p = _panel(n_months=36, plant=0.0)
    t1 = long_only(p, "strev_1", VNCosts(), hold=1)["turnover"].mean()
    t6 = long_only(p, "strev_1", VNCosts(), hold=6)["turnover"].mean()
    assert t6 < 0.5 * t1


def test_impact_grows_with_aum_and_zero_aum_is_unchanged():
    p = _panel(n_months=12).with_columns(
        pl.lit(0.02).alias("vol_63"), pl.lit(5e9).alias("medval63")
    )
    base = long_only(p, "strev_1", VNCosts())
    zero = long_only(p, "strev_1", VNCosts(aum_vnd=0.0))
    small = long_only(p, "strev_1", VNCosts(aum_vnd=1e10))
    big = long_only(p, "strev_1", VNCosts(aum_vnd=1e12))
    assert zero["cost"].to_list() == pytest.approx(base["cost"].to_list())
    assert (small["cost"] >= zero["cost"] - 1e-12).all()
    assert big["cost"].sum() > small["cost"].sum()


def test_by_period_tables():
    from quantlab.vn.study import VN_REGIMES, period_tables

    p = _panel(n_months=30, plant=0.01)
    s = long_only(p, "strev_1", VNCosts())
    t = period_tables(s, "active_net")
    assert set(t["regimes"]) == set(VN_REGIMES)
    assert "2015" in t["by_year"]
    assert "months_to_recover" in t["drawdown"]


def test_vn_holdout_gate_locks():
    from quantlab.vn.run import VN_LOG_HEADER, vn_holdout_gate

    log = f"# log\n| 1 | abc1234 | main |\n\n{VN_LOG_HEADER}\n| 1 | def5678 | pred 0.1 |\n"
    ok = dict(dirty=False, unsealed=True, already_run=False)
    assert vn_holdout_gate(log, "def5678aaaa", **ok) == ""
    assert "HOSE section" in vn_holdout_gate(log, "abc1234zzz", **ok)  # main-study commit only
    assert "dirty" in vn_holdout_gate(log, "def5678aaaa", **{**ok, "dirty": True})
    assert "UNSEAL" in vn_holdout_gate(log, "def5678aaaa", **{**ok, "unsealed": False})
    assert "already" in vn_holdout_gate(log, "def5678aaaa", **{**ok, "already_run": True})
    assert "no" in vn_holdout_gate("# log", "def5678aaaa", **ok)
