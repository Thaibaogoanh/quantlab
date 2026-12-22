import calendar
import datetime as dt

import numpy as np
import polars as pl
import pytest

from quantlab.evaluation.anomalies import (
    decay_table,
    label_periods,
    pooled_decay,
    realtime_combo,
)


def _months(start_year: int, n: int) -> list[dt.date]:
    out = []
    for i in range(n):
        y, m = start_year + i // 12, i % 12 + 1
        out.append(dt.date(y, m, calendar.monthrange(y, m)[1]))
    return out


META = pl.DataFrame(
    {
        "osap": ["A", "B"],
        "osap_sign": [1.0, -1.0],
        "pub_year": [2000, 2005],
        "sample_start_year": [1990, 1990],
        "sample_end_year": [1995, 2001],
        "category": ["Predictor", "Predictor"],
    }
)


def test_period_boundaries():
    ls = pl.DataFrame(
        {
            "osap": ["A"] * 4,
            "date": [
                dt.date(1995, 12, 31),
                dt.date(1996, 1, 31),
                dt.date(2000, 12, 31),
                dt.date(2001, 1, 31),
            ],
            "osap_ls": [0.0] * 4,
        }
    )
    got = label_periods(ls, META)["period"].to_list()
    assert got == ["in_sample", "oos_pre_pub", "oos_pre_pub", "post_pub"]


def test_pooled_decay_recovers_planted_halving():
    rng = np.random.default_rng(0)
    rows = []
    for name, pub, end in (("A", 2000, 1995), ("B", 2005, 2001)):
        for d in _months(1980, 40 * 12):
            mu = 0.01 if d.year <= end else (0.0075 if d.year <= pub else 0.005)
            rows.append((name, d, mu + rng.normal(0, 0.002)))
    ls = pl.DataFrame(rows, schema=["osap", "date", "osap_ls"], orient="row")
    out = pooled_decay(label_periods(ls, META))
    assert out["b_post"] == pytest.approx(-0.5, abs=0.05)
    assert out["b_pre"] == pytest.approx(-0.25, abs=0.07)
    assert out["n_signals_used"] == 2
    tab = decay_table(label_periods(ls, META))
    assert set(tab["period"]) == {"in_sample", "oos_pre_pub", "post_pub"}


def test_pooled_decay_drops_signals_with_nonpositive_in_sample_mean():
    rows = [("A", d, 0.01 if d.year <= 1995 else 0.0) for d in _months(1990, 240)]
    rows += [("B", d, -0.01) for d in _months(1990, 240)]
    ls = pl.DataFrame(rows, schema=["osap", "date", "osap_ls"], orient="row")
    out = pooled_decay(label_periods(ls, META))
    assert out["n_signals_used"] == 1
    assert out["n_signals_dropped"] == 1


def _toy():
    rng = np.random.default_rng(1)
    dates = _months(1995, 180)
    rows = [(n, d, rng.normal(0.005, 0.03 if n == "A" else 0.01)) for n in "AB" for d in dates]
    return pl.DataFrame(rows, schema=["osap", "date", "osap_ls"], orient="row"), dates


def test_combo_uses_only_published_signals():
    ls, _ = _toy()
    c = realtime_combo(ls, META, "equal")
    r = c.join(ls.pivot(on="osap", index="date", values="osap_ls"), on="date")
    early = r.filter(pl.col("date").dt.year() <= 2005)  # B published 2005 -> usable from 2006
    assert early["n_signals"].max() == 1
    assert np.allclose(early["ret"], early["A"])
    late = r.filter(pl.col("date").dt.year() >= 2006)
    assert late["n_signals"].min() == 2
    assert np.allclose(late["ret"], (late["A"] + late["B"]) / 2)


def test_inverse_variance_weights_use_past_only():
    ls, dates = _toy()
    c = realtime_combo(ls, META, "inv_var", min_hist=60)
    w = ls.pivot(on="osap", index="date", values="osap_ls").sort("date")
    t = dates[150]
    past = w.filter(pl.col("date") < t)
    va, vb = past["A"].var(), past["B"].var()
    now = w.filter(pl.col("date") == t)
    exp = (now["A"].item() / va + now["B"].item() / vb) / (1 / va + 1 / vb)
    assert c.filter(pl.col("date") == t)["ret"].item() == pytest.approx(exp)


def test_combo_future_perturbation_does_not_change_past():
    ls, dates = _toy()
    cut = dates[120]
    base = realtime_combo(ls, META, "inv_var", min_hist=60)
    bumped = ls.with_columns(
        pl.when(pl.col("date") > cut).then(pl.col("osap_ls") * 50 + 1).otherwise(pl.col("osap_ls"))
    )
    alt = realtime_combo(bumped, META, "inv_var", min_hist=60)
    a = base.filter(pl.col("date") <= cut)
    b = alt.filter(pl.col("date") <= cut)
    assert a.equals(b)


def test_study_a0_runs_end_to_end_on_synthetic():
    from quantlab import study_a0
    from quantlab.risk.model import FACTORS

    rng = np.random.default_rng(3)
    dates = _months(1960, 64 * 12)
    meta = pl.DataFrame(
        {
            "osap": ["A", "B", "C"],
            "osap_sign": [1.0, 1.0, -1.0],
            "pub_year": [1970, 1990, 2005],
            "sample_start_year": [1962, 1975, 1990],
            "sample_end_year": [1965, 1985, 2000],
            "paper_return_pct": [0.5, 0.5, 0.5],
            "paper_t": [3.0, 3.0, 3.0],
            "category": ["Predictor"] * 3,
        }
    )
    ls = {
        u: pl.DataFrame(
            [(n, d, rng.normal(0.004, 0.03)) for n in "ABC" for d in dates],
            schema=["osap", "date", "osap_ls"],
            orient="row",
        )
        for u in study_a0.UNIVERSES
    }
    ff = pl.DataFrame({"date": dates, **{f: rng.normal(0, 0.04, len(dates)) for f in FACTORS}})
    res = study_a0.run(ls, meta, ff)
    assert set(res["combos"]) == {"op_equal", "op_inv_var", "large_equal", "large_inv_var"}
    assert res["primary"]["trial"] == "large_equal"
    assert 1.0 <= res["dsr_inputs"]["n_trials_effective"] <= 4.0
    assert res["universes"]["op"]["pooled_decay"]["n_signals_used"] >= 1
    assert max(s["date"].max() for s in res["_series"].values()) <= dt.date(2023, 12, 31)


def test_strict_sample_excludes_years_before_paper_start():
    ls = pl.DataFrame(
        {
            "osap": ["A"] * 3,
            "date": [dt.date(1989, 12, 31), dt.date(1990, 1, 31), dt.date(2001, 1, 31)],
            "osap_ls": [9.0, 0.01, 0.0],
        }
    )
    got = label_periods(ls, META, strict=True)["period"].to_list()
    assert got == ["pre_sample", "in_sample", "post_pub"]
    assert label_periods(ls, META)["period"].to_list()[0] == "in_sample"
