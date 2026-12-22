"""SEC EDGAR fundamentals, point-in-time (decision D1; validation-protocol A).

Sources (all free; SEC requires a User-Agent with a contact, read from env SEC_USER_AGENT that the
user sets in .env; we never invent it):
  companyfacts.zip   every XBRL fact with `filed` (date the filing was accepted) -> true PIT
  cik-lookup-data    every entity name EDGAR has ever seen (incl. former names) -> CIK
  company_tickers    current ticker -> CIK (only for live companies)
  submissions/CIK    SIC code, former names

Point-in-time rule: a fact filed on day f is usable from f + LAG_DAYS. On date t the "current"
value of a concept is the newest fiscal period known by t, in its latest version filed by t
(a restatement filed later is invisible before it was filed). Never use the `frames` API: it
returns the latest filing, i.e. the future.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
import zipfile
from pathlib import Path

import polars as pl
import requests

from quantlab.data.fetch import RAW, RawFile

LAG_DAYS = 1
MAX_AGE_DAYS = 550  # older than ~18 months -> stale -> null

COMPANYFACTS = RawFile(
    "edgar",
    "companyfacts.zip",
    "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
)
CIK_LOOKUP = RawFile(
    "edgar", "cik-lookup-data.txt", "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt"
)
COMPANY_TICKERS = RawFile(
    "edgar", "company_tickers.json", "https://www.sec.gov/files/company_tickers.json"
)

# group -> (kind, [(taxonomy, concept), ...] in priority order)
CONCEPTS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "assets": ("stock", [("us-gaap", "Assets")]),
    "liabilities": ("stock", [("us-gaap", "Liabilities")]),
    "equity": (
        "stock",
        [
            ("us-gaap", "StockholdersEquity"),
            ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ],
    ),
    "revenue": (
        "flow",
        [
            ("us-gaap", "Revenues"),
            ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
            ("us-gaap", "SalesRevenueNet"),
        ],
    ),
    "cogs": (
        "flow",
        [
            ("us-gaap", "CostOfRevenue"),
            ("us-gaap", "CostOfGoodsAndServicesSold"),
            ("us-gaap", "CostOfGoodsSold"),
        ],
    ),
    "net_income": ("flow", [("us-gaap", "NetIncomeLoss")]),
    "operating_income": ("flow", [("us-gaap", "OperatingIncomeLoss")]),
    "cfo": ("flow", [("us-gaap", "NetCashProvidedByUsedInOperatingActivities")]),
    "shares": (
        "cover",
        [
            ("dei", "EntityCommonStockSharesOutstanding"),
            ("us-gaap", "CommonStockSharesOutstanding"),
        ],
    ),
}

FACT_SCHEMA = {
    "cik": pl.Int64,
    "group": pl.Utf8,
    "priority": pl.Int32,
    "val": pl.Float64,
    "start": pl.Date,
    "end": pl.Date,
    "form": pl.Utf8,
    "filed": pl.Date,
    "accn": pl.Utf8,
}


# ----------------------------------------------------------------------------- client


class SECClient:
    def __init__(self, user_agent: str | None = None, min_interval: float = 0.12):
        ua = user_agent or os.environ.get("SEC_USER_AGENT", "")
        if not ua or "@" not in ua:
            raise RuntimeError('SEC_USER_AGENT missing: set "Your Name you@example.com" in .env')
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval  # SEC fair-access: <= 10 requests/second
        self._last = 0.0

    def get(self, url: str) -> requests.Response:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()
        r = self.s.get(url, timeout=300, stream=True)
        r.raise_for_status()
        return r

    def download(self, rf: RawFile) -> Path:
        if rf.path.exists():
            return rf.path
        rf.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = rf.path.with_suffix(rf.path.suffix + ".part")
        with self.get(rf.url) as r, tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        os.replace(tmp, rf.path)
        return rf.path

    def submissions(self, cik: int, cache_dir: Path = RAW / "edgar" / "submissions") -> dict:
        cache_dir.mkdir(parents=True, exist_ok=True)
        p = cache_dir / f"CIK{cik:010d}.json"
        if not p.exists():
            r = self.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
            p.write_bytes(r.content)
        return json.loads(p.read_text("utf-8"))


# ----------------------------------------------------------------------------- parsing


def _d(s: str | None) -> dt.date | None:
    return dt.date.fromisoformat(s) if s else None


def facts_from_companyfacts(obj: dict, concepts=CONCEPTS) -> list[dict]:
    """Flatten one companyfacts JSON into FACT_SCHEMA rows for the concepts we use."""
    cik = int(obj["cik"])
    rows = []
    facts = obj.get("facts", {})
    for group, (_kind, aliases) in concepts.items():
        for prio, (tax, concept) in enumerate(aliases):
            node = facts.get(tax, {}).get(concept)
            if not node:
                continue
            for unit, items in node.get("units", {}).items():
                if unit not in ("USD", "shares"):
                    continue
                for it in items:
                    rows.append(
                        {
                            "cik": cik,
                            "group": group,
                            "priority": prio,
                            "val": float(it["val"]),
                            "start": _d(it.get("start")),
                            "end": _d(it.get("end")),
                            "form": it.get("form", ""),
                            "filed": _d(it.get("filed")),
                            "accn": it.get("accn", ""),
                        }
                    )
    return rows


def read_companyfacts_zip(path: Path, ciks: set[int] | None = None) -> pl.DataFrame:
    rows: list[dict] = []
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            m = re.match(r"CIK(\d{10})\.json$", Path(name).name)
            if not m or (ciks is not None and int(m.group(1)) not in ciks):
                continue
            rows.extend(facts_from_companyfacts(json.loads(z.read(name))))
    if not rows:
        return pl.DataFrame(schema=FACT_SCHEMA)
    return pl.DataFrame(rows, schema=FACT_SCHEMA)


def select_kind(facts: pl.DataFrame) -> pl.DataFrame:
    """Keep the fact shapes each group needs and resolve aliases (lowest priority wins).

    flow  : annual 10-K durations (340-390 days)
    stock : instants from 10-K
    cover : instants from 10-K or 10-Q (shares outstanding on the cover page)
    """
    kind = pl.col("group").replace_strict({g: k for g, (k, _) in CONCEPTS.items()}, default=None)
    dur = (pl.col("end") - pl.col("start")).dt.total_days()
    is_10k = pl.col("form").str.starts_with("10-K")
    is_10q = pl.col("form").str.starts_with("10-Q")
    keep = (
        ((kind == "flow") & is_10k & dur.is_between(340, 390))
        | ((kind == "stock") & is_10k & pl.col("start").is_null())
        | ((kind == "cover") & (is_10k | is_10q) & pl.col("start").is_null())
    )
    f = facts.filter(keep & pl.col("filed").is_not_null() & pl.col("end").is_not_null())
    # alias resolution per (cik, group, end, filed): best priority available in that filing
    return (
        f.sort(["cik", "group", "end", "filed", "priority"])
        .unique(["cik", "group", "end", "filed"], keep="first")
        .select("cik", "group", "end", "filed", "val")
    )


# ----------------------------------------------------------------------------- point in time


def knowledge_events(f: pl.DataFrame) -> pl.DataFrame:
    """Rows that change the 'current' value: newest period so far, or a re-filing of it."""
    f = f.sort(["cik", "group", "filed", "end"])
    f = f.with_columns(pl.col("end").cum_max().over(["cik", "group"]).alias("_maxend"))
    ev = f.filter(pl.col("end") == pl.col("_maxend")).drop("_maxend")
    return ev.with_columns((pl.col("filed") + dt.timedelta(days=LAG_DAYS)).alias("avail"))


def asof(
    f: pl.DataFrame, queries: pl.DataFrame, group: str, max_age_days: int = MAX_AGE_DAYS
) -> pl.DataFrame:
    """queries: (cik, date). Returns queries + `<group>`, `<group>_end` (fiscal period end)."""
    ev = knowledge_events(f.filter(pl.col("group") == group)).sort("avail")
    q = queries.sort("date")
    out = q.join_asof(
        ev.select("cik", "avail", "end", "val"),
        left_on="date",
        right_on="avail",
        by="cik",
        strategy="backward",
        check_sortedness=False,  # sorted globally by avail
    )
    stale = (pl.col("date") - pl.col("end")).dt.total_days() > max_age_days
    return out.select(
        *queries.columns,
        pl.when(stale).then(None).otherwise(pl.col("val")).alias(group),
        pl.when(stale).then(None).otherwise(pl.col("end")).alias(f"{group}_end"),
    )


def asof_prior_year(f: pl.DataFrame, current: pl.DataFrame, group: str) -> pl.DataFrame:
    """Value of the fiscal year before `<group>_end`, as known on `date` (latest version filed)."""
    g = f.filter(pl.col("group") == group).select(
        "cik", pl.col("end").alias("_pend"), "filed", pl.col("val").alias("_pval")
    )
    j = (
        current.select("cik", "date", f"{group}_end")
        .join(g, on="cik", how="inner")
        .filter(
            ((pl.col(f"{group}_end") - pl.col("_pend")).dt.total_days().is_between(340, 390))
            & (pl.col("filed") + dt.timedelta(days=LAG_DAYS) <= pl.col("date"))
        )
    )
    best = (
        j.sort("filed").group_by(["cik", "date"]).agg(pl.col("_pval").last().alias(f"{group}_prev"))
    )
    return current.join(best, on=["cik", "date"], how="left")


# ----------------------------------------------------------------------------- name -> CIK

_SUFFIX = re.compile(
    r"\b(INCORPORATED|INC|CORPORATION|CORP|COMPANY|CO|LTD|LIMITED|PLC|LLC|LP|HOLDINGS?|GROUP|"
    r"THE|N\.?V|S\.?A|AG|SE|TRUST)\b"
)


def normalize_name(name: str) -> str:
    s = name.upper().replace("&", " AND ")
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    s = _SUFFIX.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def read_cik_lookup(path: Path) -> pl.DataFrame:
    """'NAME:0000123456:' lines -> (norm, cik). Latin-1 because the file is not pure UTF-8."""
    names, ciks = [], []
    with path.open("r", encoding="latin-1") as fh:
        for line in fh:
            parts = line.rstrip("\n").rsplit(":", 2)
            if len(parts) == 3 and parts[1].isdigit():
                names.append(parts[0])
                ciks.append(int(parts[1]))
    return (
        pl.DataFrame({"name": names, "cik": ciks})
        .with_columns(
            pl.col("name").map_elements(normalize_name, return_dtype=pl.Utf8).alias("norm")
        )
        .unique(["norm", "cik"])
    )


def match_ciks(
    master: pl.DataFrame,
    lookup: pl.DataFrame,
    tickers_now: pl.DataFrame,
    overrides: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Attach `cik` + `cik_source` to each spell.

    Order: manual override > current ticker map (only for spells still open, so the ticker
    is the same issuer) > unique normalized-name match > unmatched/ambiguous.
    """
    m = master.with_columns(
        pl.col("company")
        .fill_null("")
        .map_elements(normalize_name, return_dtype=pl.Utf8)
        .alias("norm")
    )
    by_name = lookup.group_by("norm").agg(pl.col("cik").unique().alias("_ciks"))
    m = m.join(by_name, on="norm", how="left")
    live = tickers_now.select(
        pl.col("ticker").str.to_uppercase().str.replace_all(".", "-", literal=True).alias("symbol"),
        pl.col("cik").alias("_cik_live"),
    )
    m = m.join(live.unique("symbol"), on="symbol", how="left")
    if overrides is not None and overrides.height:
        m = m.join(overrides.select("sid", pl.col("cik").alias("_cik_ovr")), on="sid", how="left")
    else:
        m = m.with_columns(pl.lit(None, pl.Int64).alias("_cik_ovr"))
    n_name = pl.col("_ciks").list.len().fill_null(0)
    return m.with_columns(
        pl.when(pl.col("_cik_ovr").is_not_null())
        .then(pl.col("_cik_ovr"))
        .when(pl.col("end").is_null() & pl.col("_cik_live").is_not_null())
        .then(pl.col("_cik_live"))
        .when(n_name == 1)
        .then(pl.col("_ciks").list.first())
        .otherwise(None)
        .alias("cik"),
        pl.when(pl.col("_cik_ovr").is_not_null())
        .then(pl.lit("override"))
        .when(pl.col("end").is_null() & pl.col("_cik_live").is_not_null())
        .then(pl.lit("ticker_live"))
        .when(n_name == 1)
        .then(pl.lit("name_unique"))
        .when(n_name > 1)
        .then(pl.lit("ambiguous"))
        .otherwise(pl.lit("unmatched"))
        .alias("cik_source"),
    ).drop("norm", "_ciks", "_cik_live", "_cik_ovr")
