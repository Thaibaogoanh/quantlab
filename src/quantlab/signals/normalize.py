"""Cross-sectional normalisation, strictly per formation date (validation-protocol B).

clean (non-finite -> null) -> winsorize at (p, 1-p) quantiles of that date -> rank -> map to
[-0.5, 0.5] -> missing = 0 (the cross-sectional median after ranking).
Never uses statistics from other dates.
"""

from __future__ import annotations

import polars as pl


def finite(col: str) -> pl.Expr:
    return pl.when(pl.col(col).is_finite()).then(pl.col(col)).otherwise(None)


def winsorize(e: pl.Expr, p: float, by: str = "date") -> pl.Expr:
    return e.clip(e.quantile(p, "linear").over(by), e.quantile(1 - p, "linear").over(by))


def rank_centered(e: pl.Expr, by: str = "date") -> pl.Expr:
    """Average rank scaled to [-0.5, 0.5]; nulls stay null; a single value -> 0."""
    r = e.rank("average").over(by)
    n = e.count().over(by)
    return (
        pl.when(n > 1).then((r - 1) / (n - 1) - 0.5).otherwise(pl.when(e.is_not_null()).then(0.0))
    )


def normalize(
    df: pl.DataFrame,
    cols: list[str],
    p: float = 0.01,
    fill: float = 0.0,
    signs: dict[str, int] | None = None,
    by: str = "date",
) -> pl.DataFrame:
    """Adds z_<col> for every col: signed, ranked, centred, missing-filled."""
    signs = signs or {}
    exprs = [
        (rank_centered(winsorize(finite(c), p, by), by) * signs.get(c, 1))
        .fill_null(fill)
        .alias(f"z_{c}")
        for c in cols
    ]
    return df.with_columns(exprs)
