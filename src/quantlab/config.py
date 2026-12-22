"""Load configs/research.toml (read-only)."""

from __future__ import annotations

import datetime as dt
import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "research.toml"


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    with CONFIG_PATH.open("rb") as f:
        return tomllib.load(f)


def holdout_start() -> dt.date:
    return dt.date.fromisoformat(load()["holdout"]["start"])
