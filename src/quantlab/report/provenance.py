"""Provenance stamped into every results/*.json (honest-numbers.md rule 2)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from quantlab.data.fetch import ROOT

RESULTS = ROOT / "results"


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def provenance(config: dict[str, Any] | None = None, data_snapshot: str | None = None) -> dict:
    cfg = json.dumps(config or {}, sort_keys=True, default=str)
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        # outputs (manifests, results) do not make a run irreproducible; code and config do
        "git_dirty": _git(
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            ".",
            ":(exclude)data/snapshots",
            ":(exclude)results",
            ":(exclude)docs/research/trials.csv",
        )
        != "",
        "config_hash": hashlib.sha256(cfg.encode()).hexdigest()[:16],
        "data_snapshot": data_snapshot,
        "run_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
    }


def write_result(relpath: str, metrics: dict, **prov_kwargs: Any) -> Path:
    out = RESULTS / relpath
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"provenance": provenance(**prov_kwargs), "metrics": metrics}
    out.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", "utf-8", newline="\n"
    )
    return out
