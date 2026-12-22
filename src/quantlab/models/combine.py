"""Signal combination: equal-weight (baseline), ridge (closed form), LightGBM (decision D8).

Inputs are the signed, normalised z_ columns; the target is the cross-sectionally ranked forward
return (rank-centred to [-0.5, 0.5]) so every month counts equally and outliers cannot dominate.
Hyper-parameters are chosen on an inner, purged validation window inside each training fold
(never on the test fold).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import polars as pl

from quantlab.models.cv import Fold, inner_split
from quantlab.signals.normalize import rank_centered


def add_target(df: pl.DataFrame, label: str = "ret_fwd", by: str = "date") -> pl.DataFrame:
    return df.with_columns(rank_centered(pl.col(label), by).alias("y"))


def ridge_fit(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """beta = (X'X + lam*n*I)^-1 X'y, no intercept (features and target are centred per date).

    lam is scaled by n so its meaning does not change with sample size.
    """
    n, k = x.shape
    a = x.T @ x + lam * n * np.eye(k)
    return np.linalg.solve(a, x.T @ y)


def mean_ic(df: pl.DataFrame, pred: np.ndarray) -> float:
    d = df.select("date", "y").with_columns(pl.Series("p", pred))
    return float(
        d.with_columns(
            pl.col("p").rank().over("date").alias("rp"), pl.col("y").rank().over("date").alias("ry")
        )
        .group_by("date")
        .agg(pl.corr("rp", "ry").alias("ic"))["ic"]
        .mean()
    )


@dataclass
class Model:
    name: str
    features: list[str]
    params: dict = field(default_factory=dict)
    chosen: dict = field(default_factory=dict)
    _beta: np.ndarray | None = None
    _gbm: object | None = None

    def fit(
        self,
        train: pl.DataFrame,
        fold: Fold,
        train_start: int,
        val_len: int,
        horizon: int,
        embargo: int,
    ) -> Model:
        x, y = train.select(self.features).to_numpy(), train["y"].to_numpy()
        if self.name == "equal":
            return self
        tr_m, va_m = inner_split(fold, train_start, val_len, horizon, embargo)
        itr = train.filter(pl.col("midx").is_in(list(tr_m)))
        iva = train.filter(pl.col("midx").is_in(list(va_m)))
        if self.name == "ridge":
            grid = self.params.get("lambdas", [1e-4, 1e-3, 1e-2, 1e-1, 1.0])
            scores = {}
            for lam in grid:
                b = ridge_fit(itr.select(self.features).to_numpy(), itr["y"].to_numpy(), lam)
                scores[lam] = mean_ic(iva, iva.select(self.features).to_numpy() @ b)
            best = max(scores, key=lambda k: (scores[k], k))  # ties -> stronger shrinkage
            self.chosen = {"lambda": best, "inner_val_ic": scores[best]}
            self._beta = ridge_fit(x, y, best)
            return self
        if self.name == "lgbm":
            import lightgbm as lgb

            p = {
                "objective": "regression",
                "learning_rate": 0.03,
                "num_leaves": 15,
                "min_data_in_leaf": 200,
                "feature_fraction": 0.8,
                "bagging_fraction": 0.8,
                "bagging_freq": 1,
                "lambda_l2": 10.0,
                "verbose": -1,
                "seed": 0,
                "deterministic": True,
                "num_threads": 1,
                **self.params,
            }
            dtr = lgb.Dataset(itr.select(self.features).to_numpy(), itr["y"].to_numpy())
            dva = lgb.Dataset(iva.select(self.features).to_numpy(), iva["y"].to_numpy())
            m = lgb.train(
                p,
                dtr,
                num_boost_round=1000,
                valid_sets=[dva],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            n_iter = max(int(m.best_iteration or 1), 10)
            self.chosen = {"num_boost_round": n_iter}
            self._gbm = lgb.train(p, lgb.Dataset(x, y), num_boost_round=n_iter)
            return self
        raise ValueError(self.name)

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        x = df.select(self.features).to_numpy()
        if self.name == "equal":
            return x.mean(axis=1)
        if self.name == "ridge":
            return x @ self._beta
        return self._gbm.predict(x)


def walk_forward_predict(
    panel: pl.DataFrame,
    features: list[str],
    folds: list[Fold],
    model_name: str,
    val_len: int,
    horizon: int,
    embargo: int,
    params: dict | None = None,
) -> tuple[pl.DataFrame, list[dict]]:
    """Out-of-sample predictions for every test month of every fold + per-fold diagnostics."""
    panel = add_target(panel)
    start = int(panel["midx"].min())
    preds, diags = [], []
    for f in folds:
        train = panel.filter((pl.col("midx") <= f.train_end) & pl.col("y").is_not_null())
        test = panel.filter(pl.col("midx").is_in(list(f.test_months)))
        if train.height == 0 or test.height == 0:
            continue
        m = Model(model_name, features, params or {}).fit(
            train, f, start, val_len, horizon, embargo
        )
        preds.append(
            test.select("date", "midx", "sid").with_columns(pl.Series("pred", m.predict(test)))
        )
        diag = {"test_start": f.test_start, "train_end": f.train_end, **m.chosen}
        if m._beta is not None:
            diag["beta"] = dict(zip(features, map(float, m._beta), strict=True))
        diags.append(diag)
    out = pl.concat(preds) if preds else pl.DataFrame()
    return out, diags
