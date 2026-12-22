"""Phase 1 step 1 + factors: build the point-in-time universe and FF5+UMD, with a quality report.

Run:  uv run python -m quantlab.data.build_universe
Outputs:
  data/processed/{universe_intervals,universe_monthly,ff_daily,ff_monthly}.parquet
  data/snapshots/<SNAPSHOT>/MANIFEST.json            (committed)
  results/data_quality/universe.json, factors.json   (committed; numbers for the README)
  results/data_quality/universe_interval_diffs.csv   (committed; every disagreement, for review)
"""

from __future__ import annotations

import datetime as dt

import polars as pl

from quantlab.data import french
from quantlab.data.fetch import DATA, RawFile, download, write_manifest
from quantlab.data.universe import load_snapshots_csv, monthly_universe, snapshots_to_intervals
from quantlab.report.provenance import RESULTS, write_result

SNAPSHOT = "2026-12-22"
SP500_SHA = "f4ded53582bf937f7c002fb0f27640603f8c841e"  # pinned commit of fja05680/sp500
_RAW_GH = f"https://raw.githubusercontent.com/fja05680/sp500/{SP500_SHA}/"
_SP_HIST = "S%26P%20500%20Historical%20Components.csv"
_SP_IV = "S%26P%20500%20Ticker%20Intervals.csv"
SP500_FILES = [
    RawFile("sp500", "historical_components.csv", _RAW_GH + _SP_HIST),
    RawFile("sp500", "ticker_intervals.csv", _RAW_GH + _SP_IV),
]
PROCESSED = DATA / "processed"
EXPECTED_SIZE = (495, 510)  # S&P 500 has ~503 share classes; outside this band = suspicious


def month_ends(start: dt.date, end: dt.date) -> list[dt.date]:
    out, y, m = [], start.year, start.month
    while True:
        d = dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(days=1)
        if d > end:
            return out
        if d >= start:
            out.append(d)
        y, m = y + (m == 12), m % 12 + 1


def compare_with_published_intervals(ours: pl.DataFrame, theirs_path) -> tuple[dict, pl.DataFrame]:
    """Cross-check our derived intervals with the repo's own 'Ticker Intervals' file.

    status: match | end_differs (same ticker+start) | only_ours | only_theirs.
    """
    theirs = pl.read_csv(theirs_path, schema_overrides={"start_date": pl.Utf8, "end_date": pl.Utf8})
    theirs = theirs.select(
        "ticker",
        "company",
        pl.col("start_date").str.to_date("%Y-%m-%d").alias("start"),
        pl.col("end_date").str.to_date("%Y-%m-%d", strict=False).alias("end"),
    )
    key = ["ticker", "start"]
    both = ours.join(theirs, on=key, how="inner", suffix="_theirs").with_columns(
        pl.when(pl.col("end").eq_missing(pl.col("end_theirs")))
        .then(pl.lit("match"))
        .otherwise(pl.lit("end_differs"))
        .alias("status")
    )
    only_ours = ours.join(theirs, on=key, how="anti").with_columns(
        pl.lit(None, pl.Utf8).alias("company"),
        pl.lit(None, pl.Date).alias("end_theirs"),
        pl.lit("only_ours").alias("status"),
    )
    only_theirs = (
        theirs.join(ours, on=key, how="anti")
        .rename({"end": "end_theirs"})
        .with_columns(pl.lit(None, pl.Date).alias("end"), pl.lit("only_theirs").alias("status"))
    )
    cols = ["ticker", "company", "start", "end", "end_theirs", "status"]
    j = pl.concat([both.select(cols), only_ours.select(cols), only_theirs.select(cols)])
    counts = {k: int(v) for k, v in j.group_by("status").len().iter_rows()}
    diffs = (
        j.filter(pl.col("status") != "match")
        .with_columns((pl.col("end_theirs") - pl.col("end")).dt.total_days().alias("end_diff_days"))
        .sort(key)
    )
    return counts, diffs


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    files = SP500_FILES + french.raw_files()
    for rf in files:
        download(rf)
    write_manifest(SNAPSHOT, files, extra={"sp500_commit": SP500_SHA})

    snaps = load_snapshots_csv(str(SP500_FILES[0].path))
    iv = snapshots_to_intervals(snaps)
    iv.write_parquet(PROCESSED / "universe_intervals.parquet")

    sizes = snaps.with_columns(pl.col("tickers").str.split(",").list.len().alias("n")).select(
        "date", "n"
    )
    first, last = snaps["date"].min(), snaps["date"].max()
    mu = monthly_universe(iv, month_ends(first, last))
    mu.write_parquet(PROCESSED / "universe_monthly.parquet")
    per_month = mu.group_by("date").len()

    reused = (
        pl.read_csv(SP500_FILES[1].path)
        .group_by("ticker")
        .agg(pl.col("company").n_unique())
        .filter(pl.col("company") > 1)
    )
    counts, diffs = compare_with_published_intervals(iv, SP500_FILES[1].path)
    (RESULTS / "data_quality").mkdir(parents=True, exist_ok=True)
    diffs.write_csv(RESULTS / "data_quality" / "universe_interval_diffs.csv")

    lo, hi = EXPECTED_SIZE
    write_result(
        "data_quality/universe.json",
        {
            "n_snapshots": snaps.height,
            "first_snapshot": first,
            "last_snapshot": last,
            "n_unique_tickers": iv["ticker"].n_unique(),
            "n_intervals": iv.height,
            "n_tickers_with_multiple_spells": int((iv.group_by("ticker").len()["len"] > 1).sum()),
            # >1 company name per ticker = true reuse (AAL) OR a rename of the same firm; upper bound
            "n_tickers_with_multiple_company_names": reused.height,
            "snapshot_size_min": int(sizes["n"].min()),
            "snapshot_size_median": float(sizes["n"].median()),
            "snapshot_size_max": int(sizes["n"].max()),
            f"n_snapshots_outside_{lo}_{hi}": int(((sizes["n"] < lo) | (sizes["n"] > hi)).sum()),
            "n_month_ends": per_month.height,
            "monthly_size_min": int(per_month["len"].min()),
            "monthly_size_max": int(per_month["len"].max()),
            "cross_check_vs_published_intervals": counts,
        },
        config={"sp500_commit": SP500_SHA, "expected_size": EXPECTED_SIZE},
        data_snapshot=SNAPSHOT,
    )

    fac = french.build_factors(french.raw_files()[0].path.parent)
    fmeta = {}
    for label, df in fac.items():
        df.write_parquet(PROCESSED / f"ff_{label}.parquet")
        fmeta[label] = {
            "first": df["date"].min(),
            "last": df["date"].max(),
            "rows": df.height,
            "columns": df.columns,
            "null_counts": {
                c: int(v) for c, v in zip(df.columns, df.null_count().row(0), strict=True)
            },
        }
    write_result("data_quality/factors.json", fmeta, data_snapshot=SNAPSHOT)
    print("universe:", (RESULTS / "data_quality/universe.json").read_text("utf-8"))
    print("factors:", (RESULTS / "data_quality/factors.json").read_text("utf-8"))


if __name__ == "__main__":
    main()
