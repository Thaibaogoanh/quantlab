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


# phases that belong to the main S&P 500 study; side studies (A0-osap, VN, VN2, SA) have their own
# trial sets and must not inflate (or deflate) the main study's Deflated Sharpe
MAIN_PHASES = ("2-ic", "3-cv", "5-bt", "7-holdout")


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v and abs(v) != float("inf") else None


def trial_sr_stats(rows: list[dict], phases: tuple[str, ...]) -> tuple[float, float]:
    """N and Var[SR] (monthly) over the trials of `phases`; a trial's SR is its net SR when
    recorded, else its gross SR. Raw count N (conservative: no clustering)."""
    srs = []
    for t in rows:
        if t.get("phase") not in phases:
            continue
        v = _num(t.get("sr_net_monthly"))
        v = v if v is not None else _num(t.get("sr_gross_monthly"))
        if v is not None:
            srs.append(v)
    n = float(max(len(srs), 1))
    var = 0.0
    if len(srs) > 1:
        m = sum(srs) / len(srs)
        var = sum((x - m) ** 2 for x in srs) / (len(srs) - 1)
    return n, var
