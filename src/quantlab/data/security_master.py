"""Security master (decision D14): one row per universe membership interval.

`sid` = "<TICKER>@<start>" identifies a membership spell, not a ticker string, so a recycled
ticker (AAL 1996 vs AAL 2015) can never be silently merged.

Price coverage rule for a spell [start, end) against Tiingo's [t_start, t_end]:
  covered      t_start <= start + START_SLACK and t_end >= (end or last_date) - END_SLACK
  starts_late  t_start >  start + START_SLACK   -> Tiingo's history belongs to a later issuer
               (typical for recycled tickers) or is truncated: unusable for this spell
  ends_early   series stops well before the spell ends -> partial; usable up to t_end only
  missing      symbol absent from Tiingo
Only `covered` spells enter the research panel; the rest are reported as a data limitation.
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from quantlab.data.tiingo import to_tiingo_symbol  # noqa: F401  (reference implementation)

START_SLACK = dt.timedelta(days=31)
END_SLACK = dt.timedelta(days=10)


def tiingo_symbol_expr(e: pl.Expr) -> pl.Expr:
    """Vectorised twin of tiingo.to_tiingo_symbol (a test checks they agree)."""
    return (
        e.str.strip_chars()
        .str.to_uppercase()
        .str.replace_all(".", "-", literal=True)
        .str.replace_all("/", "-", literal=True)
    )


def build(
    intervals: pl.DataFrame,
    company_names: pl.DataFrame,
    supported: pl.DataFrame,
    last_date: dt.date,
) -> pl.DataFrame:
    """intervals: ticker,start,end; company_names: ticker,start,company; supported: Tiingo."""
    spells = intervals.join(
        company_names.select("ticker", "start", "company"), on=["ticker", "start"], how="left"
    ).with_columns(
        (pl.col("ticker") + "@" + pl.col("start").cast(pl.Utf8)).alias("sid"),
        tiingo_symbol_expr(pl.col("ticker")).alias("symbol"),
        pl.col("end").fill_null(last_date).alias("_end_eff"),
    )
    sup = supported.select(
        pl.col("ticker").alias("symbol"),
        pl.col("startDate").alias("t_start"),
        pl.col("endDate").alias("t_end"),
        "exchange",
    ).filter(pl.col("t_start").is_not_null())
    cand = spells.join(sup, on="symbol", how="left").with_columns(
        (pl.min_horizontal("_end_eff", "t_end") - pl.max_horizontal("start", "t_start"))
        .dt.total_days()
        .fill_null(-1)
        .alias("_overlap")
    )
    best = cand.sort(["sid", "_overlap"], descending=[False, True]).unique("sid", keep="first")
    status = (
        pl.when(pl.col("t_start").is_null())
        .then(pl.lit("missing"))
        .when(pl.col("t_start") > pl.col("start") + START_SLACK)
        .then(pl.lit("starts_late"))
        .when(pl.col("t_end") < pl.col("_end_eff") - END_SLACK)
        .then(pl.lit("ends_early"))
        .otherwise(pl.lit("covered"))
    )
    return (
        best.with_columns(status.alias("price_status"))
        .select(
            "sid",
            "ticker",
            "company",
            "start",
            "end",
            "symbol",
            "exchange",
            "t_start",
            "t_end",
            "price_status",
        )
        .sort(["ticker", "start"])
    )


def chain_renames(master: pl.DataFrame) -> pl.DataFrame:
    """Recover spells whose old ticker Tiingo no longer serves after a ticker change.

    Spell A (uncovered) -> spell B if B has a different ticker, starts exactly on A's end date,
    shares the first word of the company name, and B's Tiingo series already started by A's
    start (Tiingo keeps a renamed company's history under the new ticker). A then uses B's
    symbol and gets price_status "covered_renamed". Conservative on purpose: a missed rename
    costs coverage, a false one would splice two different companies.
    """
    first = pl.col("company").str.split(" ").list.first()
    nxt = master.select(
        pl.col("start").alias("end"),
        pl.col("ticker").alias("_nt"),
        first.alias("_nfirst"),
        pl.col("symbol").alias("_nsym"),
        pl.col("t_start").alias("_nts"),
        pl.col("t_end").alias("_nte"),
        pl.col("exchange").alias("_nex"),
    )
    cand = (
        master.filter(pl.col("price_status").is_in(["missing", "starts_late"]))
        .filter(pl.col("end").is_not_null())
        .with_columns(first.alias("_first"))
        .join(nxt, on="end", how="inner")
        .filter(
            (pl.col("_nt") != pl.col("ticker"))
            & (pl.col("_nfirst") == pl.col("_first"))
            & pl.col("_nts").is_not_null()
            & (pl.col("_nts") <= pl.col("start") + START_SLACK)
        )
        .unique("sid", keep="first")
        .select("sid", "_nsym", "_nts", "_nte", "_nex")
    )
    out = master.join(cand, on="sid", how="left")
    hit = pl.col("_nsym").is_not_null()
    return out.with_columns(
        pl.when(hit).then(pl.col("_nsym")).otherwise(pl.col("symbol")).alias("symbol"),
        pl.when(hit).then(pl.col("_nts")).otherwise(pl.col("t_start")).alias("t_start"),
        pl.when(hit).then(pl.col("_nte")).otherwise(pl.col("t_end")).alias("t_end"),
        pl.when(hit).then(pl.col("_nex")).otherwise(pl.col("exchange")).alias("exchange"),
        pl.when(hit)
        .then(pl.lit("covered"))
        .otherwise(pl.col("price_status"))
        .alias("price_status"),
        hit.alias("renamed"),
    ).drop("_nsym", "_nts", "_nte", "_nex")


def research_start_year(report: dict, min_coverage: float) -> int | None:
    """First year from which member-month coverage stays >= min_coverage (pre-registered rule)."""
    years = sorted(report["coverage_by_year"].items())
    for i, (y, _) in enumerate(years):
        if all(c >= min_coverage for _, c in years[i:]):
            return int(y)
    return None


def coverage_report(master: pl.DataFrame, monthly: pl.DataFrame) -> dict:
    """Spell- and member-month-weighted coverage. monthly: (date, ticker) from monthly_universe."""
    by_spell = {k: int(v) for k, v in master.group_by("price_status").len().iter_rows()}
    mm = monthly.join(master.select("ticker", "start", "end", "price_status"), on="ticker")
    mm = mm.filter(
        (pl.col("start") <= pl.col("date"))
        & (pl.col("end").is_null() | (pl.col("end") > pl.col("date")))
    )
    by_mm = {k: int(v) for k, v in mm.group_by("price_status").len().iter_rows()}
    total = sum(by_mm.values())
    by_year = (
        mm.with_columns(pl.col("date").dt.year().alias("year"))
        .group_by("year")
        .agg((pl.col("price_status") == "covered").mean().alias("covered_share"))
        .sort("year")
    )
    return {
        "spells_by_status": by_spell,
        "member_months_by_status": by_mm,
        "member_months_total": total,
        "member_month_coverage": round(by_mm.get("covered", 0) / total, 4) if total else None,
        "coverage_by_year": {int(y): round(s, 4) for y, s in by_year.iter_rows()},
    }
