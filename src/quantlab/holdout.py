"""Holdout seal (CLAUDE.md hard rule 2, validation-protocol section G).

Every loader that returns dated research data passes it through `seal()`. By default rows on or
after the holdout start are dropped. Unsealing needs BOTH an explicit `unseal=True` argument and
the env var QUANTLAB_UNSEAL_HOLDOUT=I_HAVE_FROZEN_THE_CONFIG, which the holdout stage sets only
after writing the frozen commit and the prediction into docs/research/holdout-log.md.
"""

from __future__ import annotations

import datetime as dt
import os

import polars as pl

from quantlab.config import holdout_start

UNSEAL_TOKEN = "I_HAVE_FROZEN_THE_CONFIG"


class HoldoutSealedError(RuntimeError):
    pass


def unsealed() -> bool:
    return os.environ.get("QUANTLAB_UNSEAL_HOLDOUT") == UNSEAL_TOKEN


def seal(
    df: pl.DataFrame, date_col: str = "date", *, unseal: bool = False, start: dt.date | None = None
) -> pl.DataFrame:
    start = start or holdout_start()
    if unseal:
        if not unsealed():
            raise HoldoutSealedError(
                "holdout requested but QUANTLAB_UNSEAL_HOLDOUT is not set; follow section G first"
            )
        return df
    return df.filter(pl.col(date_col) < start)


def assert_no_holdout(
    df: pl.DataFrame, date_col: str = "date", start: dt.date | None = None
) -> None:
    start = start or holdout_start()
    if df.height and df[date_col].max() >= start:
        raise HoldoutSealedError(f"data reaches into the holdout (>= {start})")
