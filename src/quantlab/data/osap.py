"""Open Source Asset Pricing (Chen & Zimmermann) long-short returns, for the replication check.

Files are on Hugging Face, dataset OpenSourceAP/CrossSection, one branch per release (same map
as the official `openassetpricing` package, without its WRDS dependency). We use:
  SignalDoc.csv                       signal names, publication year, sign  (verify registry.osap)
  PredictorPortsFull.parquet          original-paper portfolios (full CRSP universe)
  ..._LiqScreen_ME_gt_NYSE20pct       same predictors, stocks above NYSE 20th pct size (closer to
                                      our S&P 500 universe; the fair comparison)
Note: huggingface.co may be unreachable from some networks; run the `osap` stage with a VPN.
"""

from __future__ import annotations

from urllib.parse import quote

import polars as pl

from quantlab.data.fetch import RawFile

REVISION = "Data-Release-2026.10"
_PREFIX = "https://huggingface.co/datasets/OpenSourceAP/CrossSection/resolve"


def _url(path: str) -> str:
    return f"{_PREFIX}/{quote(REVISION, safe='')}/{quote(path)}"


FILES = {
    "signal_doc": RawFile("osap", "SignalDoc.csv", _url("SignalDoc.csv")),
    "op": RawFile(
        "osap",
        "PredictorPortsFull.parquet",
        _url("Portfolios/Full Sets OP/PredictorPortsFull.parquet"),
    ),
    "large": RawFile(
        "osap",
        "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet",
        _url("Portfolios/Full Sets Alt/PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet"),
    ),
}


def long_short(path, signals: list[str]) -> pl.DataFrame:
    """Monthly LS return per signal (port == 'LS'), returns in decimals, date = month end."""
    df = pl.read_parquet(path).filter(
        pl.col("signalname").is_in(signals) & (pl.col("port") == "LS")
    )
    ret = pl.col("ret")
    # OSAP portfolio returns are in percent
    return df.select(
        pl.col("signalname").alias("osap"),
        pl.col("date").cast(pl.Date).dt.month_end().alias("date"),
        (ret / 100).alias("osap_ls"),
    )


def signal_meta(path) -> pl.DataFrame:
    """osap, osap_sign, pub_year, sample_start/end_year, paper return (%/month) and t, category."""
    doc = pl.read_csv(path, infer_schema_length=2000)
    return doc.select(
        pl.col("Acronym").alias("osap"),
        pl.col("Sign").cast(pl.Float64).alias("osap_sign"),
        pl.col("Year").cast(pl.Int64, strict=False).alias("pub_year"),
        pl.col("SampleStartYear").cast(pl.Int64, strict=False).alias("sample_start_year"),
        pl.col("SampleEndYear").cast(pl.Int64, strict=False).alias("sample_end_year"),
        pl.col("Return").cast(pl.Float64, strict=False).alias("paper_return_pct"),
        pl.col("T-Stat").cast(pl.Float64, strict=False).alias("paper_t"),
        pl.col("Cat.Signal").alias("category"),
    )


def compare(
    ours: pl.DataFrame, theirs: pl.DataFrame, meta: pl.DataFrame | None = None
) -> pl.DataFrame:
    """ours: osap, date, ls = top-minus-bottom decile of the RAW signal, month t+1 return dated
    at formation t.

    Two alignments: (1) OSAP dates a portfolio return by the month it is earned -> shift ours by
    one month; (2) OSAP's LS is long the *expected-high* side (signal x Sign) -> multiply ours by
    OSAP's Sign. Placebos have no Sign and no LS series, so they drop out of the join.
    """
    o = ours.with_columns(pl.col("date").dt.offset_by("1mo").dt.month_end())
    if meta is not None:
        o = (
            o.join(meta.select("osap", "osap_sign"), on="osap", how="inner")
            .with_columns((pl.col("ls") * pl.col("osap_sign")).alias("ls"))
            .drop("osap_sign")
        )
    j = o.join(theirs, on=["osap", "date"], how="inner")
    return (
        j.group_by("osap")
        .agg(
            pl.len().alias("n_months"),
            pl.corr("ls", "osap_ls").alias("corr"),
            pl.col("ls").mean().alias("ours_mean"),
            pl.col("osap_ls").mean().alias("osap_mean"),
        )
        .sort("osap")
    )
