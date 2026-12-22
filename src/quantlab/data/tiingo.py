"""Tiingo end-of-day prices (decision D1/D1b): free tier, resumable, budget-aware.

- `supported_tickers.zip` is public (no key): ticker, exchange, assetType, currency, start/end.
  Used by the security master to decide which universe intervals Tiingo can cover.
- Prices need TIINGO_API_KEY (env / .env). One request per ticker returns full history.
- Free-tier limits are enforced client-side by `RequestBudget` (hourly + daily). Every fetched
  ticker is cached as Parquet and logged; a re-run skips cached tickers (resume after a stop).
- Tiingo keeps answering for some delisted symbols with "frozen" rows (same close, volume 0)
  after the last real trade. `drop_frozen_tail` removes them.
- Ticker spelling: S&P lists use "BRK.B"; Tiingo uses "BRK-B".
"""

from __future__ import annotations

import datetime as dt
import io
import os
import time
import zipfile
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
import requests

from quantlab.data.fetch import GENERIC_UA, RAW, RawFile

API = "https://api.tiingo.com"
SUPPORTED = RawFile(
    "tiingo",
    "supported_tickers.zip",
    "https://apimedia.tiingo.com/docs/tiingo/daily/supported_tickers.zip",
)
PRICE_DIR = RAW / "tiingo" / "prices"
FETCH_LOG = RAW / "tiingo" / "fetch_log.csv"

PRICE_SCHEMA = {
    "date": pl.Date,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
    "adjOpen": pl.Float64,
    "adjHigh": pl.Float64,
    "adjLow": pl.Float64,
    "adjClose": pl.Float64,
    "adjVolume": pl.Float64,
    "divCash": pl.Float64,
    "splitFactor": pl.Float64,
}


def to_tiingo_symbol(ticker: str) -> str:
    return ticker.strip().upper().replace(".", "-").replace("/", "-")


def read_supported(path: Path) -> pl.DataFrame:
    with zipfile.ZipFile(path) as z:
        (name,) = [n for n in z.namelist() if n.endswith(".csv")]
        raw = z.read(name)
    df = pl.read_csv(io.BytesIO(raw), schema_overrides={"startDate": pl.Utf8, "endDate": pl.Utf8})
    return df.with_columns(
        pl.col("ticker").str.to_uppercase(),
        pl.col("startDate").str.to_date("%Y-%m-%d", strict=False),
        pl.col("endDate").str.to_date("%Y-%m-%d", strict=False),
    ).filter(pl.col("priceCurrency") == "USD")


@dataclass
class RequestBudget:
    """Sliding-window client-side limits. `clock`/`sleep` are injectable for tests."""

    per_hour: int = 50
    per_day: int = 1000
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _hour: deque = field(default_factory=deque)
    _day: deque = field(default_factory=deque)

    def acquire(self) -> None:
        while True:
            now = self.clock()
            for q, span in ((self._hour, 3600.0), (self._day, 86400.0)):
                while q and now - q[0] >= span:
                    q.popleft()
            waits = []
            if len(self._hour) >= self.per_hour:
                waits.append(3600.0 - (now - self._hour[0]))
            if len(self._day) >= self.per_day:
                waits.append(86400.0 - (now - self._day[0]))
            if not waits:
                self._hour.append(now)
                self._day.append(now)
                return
            self.sleep(max(waits) + 0.01)


def drop_frozen_tail(df: pl.DataFrame) -> pl.DataFrame:
    """Remove trailing rows with zero volume and an unchanged close (post-delisting echoes)."""
    if df.height == 0:
        return df
    df = df.sort("date")
    traded = (df["volume"] > 0) | (df["close"] != df["close"].shift(1))
    idx = [i for i, t in enumerate(traded.to_list()) if t]
    if not idx:
        return df.head(0)
    return df.head(idx[-1] + 1)


def parse_prices(payload: list[dict]) -> pl.DataFrame:
    if not payload:
        return pl.DataFrame(schema=PRICE_SCHEMA)
    df = pl.DataFrame(payload)
    df = df.with_columns(pl.col("date").str.slice(0, 10).str.to_date("%Y-%m-%d"))
    cols = [c for c in PRICE_SCHEMA if c in df.columns]
    return df.select(cols).cast({c: PRICE_SCHEMA[c] for c in cols}).sort("date")


class TiingoClient:
    def __init__(
        self,
        api_key: str | None = None,
        budget: RequestBudget | None = None,
        session: requests.Session | None = None,
    ):
        self.api_key = api_key or os.environ.get("TIINGO_API_KEY", "")
        if not self.api_key:
            raise RuntimeError("TIINGO_API_KEY missing: put it in prj/quantlab/.env")
        self.budget = budget or RequestBudget()
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": GENERIC_UA, "Content-Type": "application/json"})

    def _get(self, path: str, params: dict) -> requests.Response:
        self.budget.acquire()
        params = {**params, "token": self.api_key}
        for attempt in range(4):
            r = self.session.get(API + path, params=params, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2**attempt * 5)
                continue
            return r
        return r

    def daily_prices(self, symbol: str, start: str = "1990-01-01") -> tuple[int, pl.DataFrame]:
        r = self._get(f"/tiingo/daily/{symbol}/prices", {"startDate": start, "format": "json"})
        if r.status_code != 200:
            return r.status_code, pl.DataFrame(schema=PRICE_SCHEMA)
        return 200, drop_frozen_tail(parse_prices(r.json()))


def fetch_all(
    symbols: list[str],
    client: TiingoClient,
    start: str = "1990-01-01",
    price_dir: Path = PRICE_DIR,
    log_path: Path = FETCH_LOG,
    max_requests: int | None = None,
) -> dict[str, int]:
    """Fetch every symbol not yet cached. Returns counts by status. Safe to interrupt and rerun."""
    price_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if log_path.exists():
        done = set(pl.read_csv(log_path)["symbol"].to_list())
    counts: dict[str, int] = {"cached": 0, "ok": 0, "empty": 0, "error": 0}
    n_req = 0
    for sym in symbols:
        if sym in done or (price_dir / f"{sym}.parquet").exists():
            counts["cached"] += 1
            continue
        if max_requests is not None and n_req >= max_requests:
            break
        status, df = client.daily_prices(sym, start)
        n_req += 1
        if status == 200:
            df.write_parquet(price_dir / f"{sym}.parquet")
            state = "ok" if df.height else "empty"
        else:
            state = "error"
        counts[state] += 1
        if state != "error":  # errors are retried next run
            line = f"{sym},{state},{status},{df.height},{dt.datetime.now(dt.UTC).isoformat()}\n"
            new = not log_path.exists()
            with log_path.open("a", encoding="utf-8", newline="\n") as f:
                if new:
                    f.write("symbol,state,status,rows,fetched_utc\n")
                f.write(line)
    return counts


def load_prices(symbols: list[str] | None = None, price_dir: Path = PRICE_DIR) -> pl.DataFrame:
    """Long daily table with a `symbol` column, from the Parquet cache."""
    files = sorted(price_dir.glob("*.parquet"))
    if symbols is not None:
        want = set(symbols)
        files = [f for f in files if f.stem in want]
    frames = [pl.read_parquet(f).with_columns(pl.lit(f.stem).alias("symbol")) for f in files]
    if not frames:
        return pl.DataFrame(schema={"symbol": pl.Utf8, **PRICE_SCHEMA})
    return pl.concat(frames, how="diagonal_relaxed")
