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
