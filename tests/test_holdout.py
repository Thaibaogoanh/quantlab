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


def test_main_study_dsr_ignores_side_study_trials():
    import numpy as np

    from quantlab.evaluation.trials import MAIN_PHASES, trial_sr_stats

    rows = [
        {"phase": "2-ic", "sr_gross_monthly": "0.10", "sr_net_monthly": ""},
        {"phase": "5-bt", "sr_gross_monthly": "0.20", "sr_net_monthly": "0.05"},
        {"phase": "A0-osap", "sr_gross_monthly": "0.30", "sr_net_monthly": ""},
        {"phase": "VN", "sr_gross_monthly": "", "sr_net_monthly": "-0.7"},
        {"phase": "3-cv", "sr_gross_monthly": "nan", "sr_net_monthly": "None"},
    ]
    n, v = trial_sr_stats(rows, MAIN_PHASES)
    assert n == 2.0  # 2-ic (gross) and 5-bt (net preferred); A0/VN excluded; cv row has no SR
    assert v == pytest.approx(np.var([0.10, 0.05], ddof=1))
