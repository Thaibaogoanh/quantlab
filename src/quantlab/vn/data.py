"""Vietnamese daily prices from VNDIRECT's public finfo API (decision D23).

Why this source: `vnstock` is quarantined on PyPI (security review, 2026-12) and is not installed.
The finfo API is public (no key) and gives, per stock and day:
  floor (exchange ON THAT DAY -> point-in-time HOSE membership, incl. transfers to UPCoM/HNX),
  basicPrice / ceilingPrice / floorPrice (reference and daily price limits -> limit-hit flags),
  raw and adjusted OHLC (ad*), matched (nm*) and put-through (pt*) volume / value.
Listings (`stocks`) include delisted codes with listedDate / delistedDate.
Prices are in thousand VND. History starts 2013-01.

Politeness: generic User-Agent, >= 1 s between requests, resumable cache, raw data never committed.
"""

from __future__ import annotations

import csv
import datetime as dt
import time
from collections.abc import Callable
from pathlib import Path

import polars as pl
import requests

from quantlab.data.fetch import GENERIC_UA, RAW

API = "https://api-finfo.vndirect.com.vn/v4"
VN_RAW = RAW / "vndirect"
PRICE_DIR = VN_RAW / "prices"
FETCH_LOG = VN_RAW / "fetch_log.csv"
FLOORS = ("HOSE", "HNX", "UPCOM")
START = "2013-01-01"

PRICE_SCHEMA = {
    "code": pl.Utf8,
    "date": pl.Date,
    "floor": pl.Utf8,
    "basicPrice": pl.Float64,
    "ceilingPrice": pl.Float64,
    "floorPrice": pl.Float64,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "adOpen": pl.Float64,
    "adHigh": pl.Float64,
    "adLow": pl.Float64,
    "adClose": pl.Float64,
    "nmVolume": pl.Float64,
    "nmValue": pl.Float64,
    "ptVolume": pl.Float64,
    "ptValue": pl.Float64,
}
INDEX_SCHEMA = {"code": pl.Utf8, "date": pl.Date, "close": pl.Float64, "nmValue": pl.Float64}


class VNDClient:
    def __init__(
        self,
        session: requests.Session | None = None,
        min_interval: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        retries: int = 4,
    ):
        self.s = session or requests.Session()
        self.s.headers.update({"User-Agent": GENERIC_UA})
        self.min_interval, self.clock, self.sleep, self.retries = (
            min_interval,
            clock,
            sleep,
            retries,
        )
        self._last = -1e18

    def get(self, path: str, params: dict) -> list[dict]:
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (self.clock() - self._last)
            if wait > 0:
                self.sleep(wait)
            self._last = self.clock()
            r = self.s.get(f"{API}/{path}", params=params, timeout=60)
            if r.status_code == 200:
                return r.json().get("data", [])
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                self.sleep(min(60.0, 2.0 ** (attempt + 2)))
                continue
            r.raise_for_status()
        return []

    def listings(self) -> pl.DataFrame:
        rows = []
        for f in FLOORS:
            rows += self.get("stocks", {"q": f"type:STOCK~floor:{f}", "size": 9999})
        return parse_listings(rows)

    def prices(self, code: str, start: str = START, end: str | None = None) -> pl.DataFrame:
        q = f"code:{code}~date:gte:{start}" + (f"~date:lte:{end}" if end else "")
        return parse_prices(self.get("stock_prices", {"q": q, "sort": "date", "size": 20000}))

    def index(self, code: str = "VNINDEX", start: str = START) -> pl.DataFrame:
        rows = self.get(
            "vnmarket_prices", {"q": f"code:{code}~date:gte:{start}", "sort": "date", "size": 20000}
        )
        if not rows:
            return pl.DataFrame(schema=INDEX_SCHEMA)
        df = pl.DataFrame(rows)
        return (
            df.with_columns(pl.col("date").str.to_date("%Y-%m-%d"))
            .select([c for c in INDEX_SCHEMA if c in df.columns])
            .cast({c: t for c, t in INDEX_SCHEMA.items() if c in df.columns})
            .unique("date")
            .sort("date")
        )


def parse_listings(rows: list[dict]) -> pl.DataFrame:
    df = pl.DataFrame(rows, infer_schema_length=None)
    for c in ("delistedDate", "listedDate"):
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, pl.Utf8).alias(c))
    return (
        df.select(
            "code",
            "floor",
            "status",
            "companyName",
            pl.col("listedDate").str.to_date("%Y-%m-%d", strict=False),
            pl.col("delistedDate").str.to_date("%Y-%m-%d", strict=False),
        )
        .unique("code", keep="first")
        .sort("code")
    )


def parse_prices(rows: list[dict]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame(schema=PRICE_SCHEMA)
    df = pl.DataFrame(rows, infer_schema_length=None)
    df = df.with_columns(pl.col("date").str.slice(0, 10).str.to_date("%Y-%m-%d"))
    for c in PRICE_SCHEMA:
        if c not in df.columns:
            df = df.with_columns(pl.lit(None).alias(c))
    # the API repeats a row now and then; keep one row per day
    return df.select(list(PRICE_SCHEMA)).cast(PRICE_SCHEMA).unique("date").sort("date")


def fetch_all(
    codes: list[str],
    client: VNDClient | None = None,
    end: str | None = None,
    max_requests: int | None = None,
    out_dir: Path = PRICE_DIR,
    log: Path = FETCH_LOG,
) -> dict[str, int]:
    """Resumable: codes already fetched OK (or empty) are skipped; errors are retried."""
    client = client or VNDClient()
    out_dir.mkdir(parents=True, exist_ok=True)
    done = (
        {r["code"]: r["status"] for r in csv.DictReader(log.open(encoding="utf-8"))}
        if log.exists()
        else {}
    )
    stats = {"ok": 0, "empty": 0, "error": 0, "skipped": 0}
    new = not log.exists()
    with log.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["code", "status", "rows", "fetched_utc"], lineterminator="\n")
        if new:
            w.writeheader()
        n = 0
        for code in codes:
            if done.get(code) in ("ok", "empty"):
                stats["skipped"] += 1
                continue
            if max_requests is not None and n >= max_requests:
                break
            n += 1
            try:
                df = client.prices(code, end=end)
                status = "ok" if df.height else "empty"
                if df.height:
                    df.write_parquet(out_dir / f"{code}.parquet")
            except requests.RequestException:
                df, status = pl.DataFrame(), "error"
            stats[status] += 1
            w.writerow(
                {
                    "code": code,
                    "status": status,
                    "rows": df.height,
                    "fetched_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                }
            )
            f.flush()
    return stats


def load_prices(price_dir: Path = PRICE_DIR) -> pl.DataFrame:
    files = sorted(price_dir.glob("*.parquet"))
    if not files:
        return pl.DataFrame(schema=PRICE_SCHEMA)
    return pl.concat([pl.read_parquet(f) for f in files], how="vertical_relaxed")
