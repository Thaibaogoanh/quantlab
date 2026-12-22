"""Append-only trial ledger (CLAUDE.md hard rule 3) -> N and Var[SR] for the Deflated Sharpe."""

from __future__ import annotations

import csv
import datetime as dt
from pathlib import Path

from quantlab.config import ROOT
from quantlab.report.provenance import provenance

LEDGER = ROOT / "docs" / "research" / "trials.csv"
FIELDS = [
    "trial_id",
    "date",
    "phase",
    "git_commit",
    "config_hash",
    "description",
    "period",
    "model",
    "n_assets",
    "sr_gross_monthly",
    "sr_net_monthly",
    "ic_mean",
    "turnover",
    "prediction",
    "kept",
    "notes",
]


def append_trial(
    phase: str,
    description: str,
    *,
    period: str,
    model: str,
    n_assets: float,
    sr_gross_monthly: float | None,
    sr_net_monthly: float | None,
    ic_mean: float | None,
    turnover: float | None,
    prediction: str = "",
    kept: bool = False,
    notes: str = "",
    config: dict | None = None,
    ledger: Path = LEDGER,
) -> int:
    rows = list(csv.DictReader(ledger.open(encoding="utf-8"))) if ledger.exists() else []
    tid = 1 + max((int(r["trial_id"]) for r in rows), default=0)
    prov = provenance(config)
    rec = {
        "trial_id": tid,
        "date": dt.date.today().isoformat(),
        "phase": phase,
        "git_commit": prov["git_commit"][:12] + ("+dirty" if prov["git_dirty"] else ""),
        "config_hash": prov["config_hash"],
        "description": description,
        "period": period,
        "model": model,
        "n_assets": n_assets,
        "sr_gross_monthly": sr_gross_monthly,
        "sr_net_monthly": sr_net_monthly,
        "ic_mean": ic_mean,
        "turnover": turnover,
        "prediction": prediction,
        "kept": kept,
        "notes": notes,
    }
    new = not ledger.exists() or ledger.stat().st_size == 0
    with ledger.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow(rec)
    return tid


def read_trials(ledger: Path = LEDGER) -> list[dict]:
    return list(csv.DictReader(ledger.open(encoding="utf-8"))) if ledger.exists() else []
