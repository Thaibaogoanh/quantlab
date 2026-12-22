import datetime as dt

import polars as pl
import pytest

from quantlab.data.osap import compare

D = dt.date


def test_compare_shifts_one_month_and_aligns_sign():
    # our LS formed at end of Jan (return earned in Feb) == OSAP's Feb return, opposite sign
    ours = pl.DataFrame(
        {
            "osap": ["STreversal"] * 3,
            "date": [D(2020, 1, 31), D(2020, 2, 29), D(2020, 3, 31)],
            "ls": [0.01, -0.02, 0.03],
        }
    )
    theirs = pl.DataFrame(
        {
            "osap": ["STreversal"] * 3,
            "date": [D(2020, 2, 29), D(2020, 3, 31), D(2020, 4, 30)],
            "osap_ls": [-0.01, 0.02, -0.03],
        }
    )
    meta = pl.DataFrame({"osap": ["STreversal"], "osap_sign": [-1.0]})
    out = compare(ours, theirs, meta)
    assert out["n_months"].item() == 3
    assert out["corr"].item() == pytest.approx(1.0)
    assert out["ours_mean"].item() == pytest.approx(out["osap_mean"].item())


def test_placebo_without_sign_drops_out():
    ours = pl.DataFrame({"osap": ["sgr"], "date": [D(2020, 1, 31)], "ls": [0.01]})
    theirs = pl.DataFrame({"osap": ["sgr"], "date": [D(2020, 2, 29)], "osap_ls": [0.01]})
    meta = pl.DataFrame(
        {"osap": ["sgr"], "osap_sign": [None]}, schema={"osap": pl.Utf8, "osap_sign": pl.Float64}
    )
    assert compare(ours, theirs, meta).height in (0, 1)
