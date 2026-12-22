import datetime as dt

import numpy as np
import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.linear_model import Ridge

from quantlab.data.panel import build_price_panel
from quantlab.evaluation.ic import decile_spread, ic_series, newey_west_t
from quantlab.models.combine import ridge_fit, walk_forward_predict
from quantlab.models.cv import label_windows_overlap, walk_forward
from quantlab.signals.normalize import normalize
from quantlab.signals.registry import BY_NAME
from quantlab.synthetic import make_market

D = dt.date


@settings(max_examples=200, deadline=None)
@given(
    n=st.integers(60, 300),
    first=st.integers(40, 120),
    h=st.integers(1, 3),
    e=st.integers(0, 3),
    tl=st.sampled_from([1, 6, 12]),
)
def test_walk_forward_purge_and_embargo(n, first, h, e, tl):
    months = list(range(n))
    for f in walk_forward(months, first, horizon=h, embargo=e, test_len=tl, min_train=12):
        for s in (f.train_end, f.train_end - 1):
            for u in f.test_months:
                assert not label_windows_overlap(s, u, h)
                assert s + h + e <= u


def test_ridge_closed_form_matches_sklearn():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(500, 6))
    y = x @ rng.normal(size=6) + rng.normal(size=500)
    lam = 0.05
    ours = ridge_fit(x, y, lam)
    sk = Ridge(alpha=lam * len(y), fit_intercept=False).fit(x, y).coef_
    assert np.allclose(ours, sk, atol=1e-8)


def test_newey_west_equals_ols_t_without_lags_on_iid():
    rng = np.random.default_rng(1)
    x = rng.normal(0.1, 1.0, 400)
    _, t = newey_west_t(x, lags=0)
    t_iid = x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))
    assert abs(t - t_iid) / t_iid < 0.01


# ---------------------------------------------------------------- synthetic end-to-end

PRICES, FF, MASTER = make_market(n=80, end=D(2008, 12, 31), seed=11)
PANEL = build_price_panel(PRICES, FF, MASTER, last_price_date=D(2008, 12, 31), min_price=0.0)
SIGS = ["mom_12_1", "vol_63", "strev_1"]
PANEL = normalize(PANEL, SIGS, signs={s: BY_NAME[s].sign for s in SIGS})
FEATS = [f"z_{s}" for s in SIGS]


def _oos_ic(pred):
    j = pred.join(PANEL.select("sid", "date", "ret_fwd"), on=["sid", "date"])
    return ic_series(j, "pred")["ic"].mean()


def test_machinery_recovers_planted_momentum():
    ic = ic_series(PANEL, "mom_12_1")["ic"].mean()
    assert ic > 0.05  # planted persistent drift -> positive momentum IC
    ls = decile_spread(PANEL, "mom_12_1")["ls"].mean()
    assert ls > 0


def test_shuffled_signal_has_no_ic():
    rng = np.random.default_rng(5)
    shuf = PANEL.with_columns(pl.Series("noise", rng.permutation(PANEL["mom_12_1"].to_numpy())))
    assert abs(ic_series(shuf, "noise")["ic"].mean()) < 0.03


def _folds():
    months = sorted(PANEL["midx"].unique().to_list())
    return walk_forward(months, first_test=months[0] + 60, test_len=12, min_train=36)


def test_walk_forward_models_produce_oos_predictions():
    for name in ("equal", "ridge", "lgbm"):
        pred, diags = walk_forward_predict(
            PANEL, FEATS, _folds(), name, val_len=24, horizon=1, embargo=1
        )
        assert pred.height > 0 and len(diags) == len(_folds())
        assert _oos_ic(pred) > 0.0, name


def test_test_fold_labels_cannot_leak_into_its_predictions():
    """Scrambling labels from a fold's test start onward must not change that fold's predictions."""
    f = _folds()[1]
    pa, _ = walk_forward_predict(PANEL, FEATS, [f], "ridge", 24, 1, 1)
    scrambled = PANEL.with_columns(
        pl.when(pl.col("midx") >= f.test_start)
        .then(-pl.col("ret_fwd") * 3)
        .otherwise(pl.col("ret_fwd"))
        .alias("ret_fwd")
    )
    pb, _ = walk_forward_predict(scrambled, FEATS, [f], "ridge", 24, 1, 1)
    assert np.allclose(
        pa.sort("sid", "date")["pred"].to_numpy(), pb.sort("sid", "date")["pred"].to_numpy()
    )


def test_purge_matters_mutation():
    """Mutation check: with train_end = test_start (no purge), labels of the last train month
    reach into the test window, so scrambling test-period returns DOES change predictions."""
    from quantlab.models.cv import Fold

    f = _folds()[1]
    leaky = Fold(f.test_start, f.test_end, f.test_start)  # train includes test_start month
    pa, _ = walk_forward_predict(PANEL, FEATS, [leaky], "ridge", 24, 1, 1)
    scrambled = PANEL.with_columns(
        pl.when(pl.col("midx") >= f.test_start)
        .then(-pl.col("ret_fwd") * 3)
        .otherwise(pl.col("ret_fwd"))
        .alias("ret_fwd")
    )
    pb, _ = walk_forward_predict(scrambled, FEATS, [leaky], "ridge", 24, 1, 1)
    assert not np.allclose(
        pa.sort("sid", "date")["pred"].to_numpy(), pb.sort("sid", "date")["pred"].to_numpy()
    )
