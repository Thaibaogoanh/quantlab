import datetime as dt

import numpy as np
import polars as pl
import pytest

from quantlab.data.panel import apply_delisting
from quantlab.evaluation.stats import REGIMES, by_year, drawdown_stats, regime_returns

D = dt.date


def test_drawdown_recovery_hand_example():
    # wealth 1.0 -> 1.1 -> 0.88 -> 0.968 -> 1.1132 : peak at 1, trough at 2, recovered at 4
    r = np.array([0.10, -0.20, 0.10, 0.15])
    d = drawdown_stats(r)
    assert d["max_drawdown"] == pytest.approx(-0.2)
    assert (d["peak_idx"], d["trough_idx"], d["recovery_idx"]) == (0, 1, 3)
    assert d["months_to_recover"] == 2
    assert d["longest_underwater_months"] == 2


def test_drawdown_not_recovered():
    d = drawdown_stats(np.array([0.1, -0.5, 0.1]))
    assert d["recovery_idx"] is None and d["months_to_recover"] is None
    assert d["longest_underwater_months"] == 2


def test_by_year_compounds_within_year():
    dates = [D(2020, 11, 30), D(2020, 12, 31), D(2021, 1, 31)]
    out = by_year(dates, np.array([0.1, 0.1, -0.05]))
    assert out["2020"]["compound"] == pytest.approx(0.21)
    assert out["2021"]["months"] == 1


def test_regimes_cover_named_crises():
    assert {"gfc_2008", "covid_2020", "rates_2022"} <= set(REGIMES)
    dates = [D(2020, 1, 31), D(2020, 3, 31), D(2020, 4, 30), D(2020, 5, 31)]
    out = regime_returns(dates, np.array([0.5, -0.1, 0.2, 0.5]))
    assert out["covid_2020"]["months"] == 2
    assert out["covid_2020"]["compound"] == pytest.approx(0.9 * 1.2 - 1)
    assert out["gfc_2008"]["months"] == 0


def test_apply_delisting_changes_only_delisted_rows():
    p = pl.DataFrame({"ret_fwd": [0.05, 0.05], "delisted_fwd": [True, False]})
    out = apply_delisting(p, -0.3, base=0.0)
    assert out["ret_fwd"].to_list() == pytest.approx([1.05 * 0.7 - 1, 0.05])
    # undo a non-zero base convention first
    back = apply_delisting(apply_delisting(p, -0.3, 0.0), 0.0, base=-0.3)
    assert back["ret_fwd"].to_list() == pytest.approx([0.05, 0.05])
    total = apply_delisting(p, -1.0)
    assert total["ret_fwd"][0] == pytest.approx(-1.0)
