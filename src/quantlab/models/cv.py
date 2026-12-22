"""Purged walk-forward cross-validation (López de Prado, AFML ch.7; decision D7).

Data are monthly; label at formation month s is the return over (s, s+h]. For a test block of
months [T0, T1]:
  train = months s with s + h + embargo <= T0   (purge: train label windows end before the test
                                                 starts; embargo: extra gap against leakage via
                                                 autocorrelated features)
Only past data are ever used (expanding window), so there is no "train after test" side.
Month indices are integers (12*year + month - 1).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Fold:
    test_start: int
    test_end: int  # inclusive
    train_end: int  # inclusive; last usable formation month for training

    @property
    def test_months(self) -> range:
        return range(self.test_start, self.test_end + 1)


def walk_forward(
    months: list[int],
    first_test: int,
    horizon: int = 1,
    embargo: int = 1,
    test_len: int = 12,
    min_train: int = 36,
    last_month: int | None = None,
) -> list[Fold]:
    """Annual (test_len months) expanding folds starting at `first_test`."""
    if not months:
        return []
    lo, hi = min(months), max(months) if last_month is None else last_month
    folds = []
    t0 = first_test
    while t0 <= hi:
        t1 = min(t0 + test_len - 1, hi)
        train_end = t0 - horizon - embargo
        if train_end - lo + 1 >= min_train:
            folds.append(Fold(t0, t1, train_end))
        t0 = t1 + 1
    return folds


def inner_split(
    fold: Fold, train_start: int, val_len: int, horizon: int = 1, embargo: int = 1
) -> tuple[range, range]:
    """Nested split inside a fold's training window for hyper-parameter selection.

    Returns (inner_train_months, inner_val_months); the same purge+embargo rule applies.
    """
    val_start = fold.train_end - val_len + 1
    inner_train_end = val_start - horizon - embargo
    return range(train_start, inner_train_end + 1), range(val_start, fold.train_end + 1)


def label_windows_overlap(s: int, u: int, horizon: int) -> bool:
    """Do label windows (s, s+h] and (u, u+h] intersect?"""
    return max(s, u) < min(s, u) + horizon
