import datetime as dt

import polars as pl
import pytest

from quantlab import holdout
from quantlab.config import holdout_start

D = dt.date
DF = pl.DataFrame({"date": [D(2023, 12, 31), D(2024, 1, 1), D(2025, 6, 30)], "x": [1, 2, 3]})


def test_config_holdout_start_is_frozen_value():
    assert holdout_start() == D(2024, 1, 1)


def test_seal_drops_holdout_rows_by_default():
    assert holdout.seal(DF)["x"].to_list() == [1]


def test_unseal_requires_env_token(monkeypatch):
    monkeypatch.delenv("QUANTLAB_UNSEAL_HOLDOUT", raising=False)
    with pytest.raises(holdout.HoldoutSealedError):
        holdout.seal(DF, unseal=True)
    monkeypatch.setenv("QUANTLAB_UNSEAL_HOLDOUT", "yes")  # wrong token
    with pytest.raises(holdout.HoldoutSealedError):
        holdout.seal(DF, unseal=True)
    monkeypatch.setenv("QUANTLAB_UNSEAL_HOLDOUT", holdout.UNSEAL_TOKEN)
    assert holdout.seal(DF, unseal=True).height == 3


def test_assert_no_holdout():
    holdout.assert_no_holdout(DF.head(1))
    with pytest.raises(holdout.HoldoutSealedError):
        holdout.assert_no_holdout(DF)
