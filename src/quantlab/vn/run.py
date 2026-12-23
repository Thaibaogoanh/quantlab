"""Runner for the HOSE study: sealed data -> panel -> pre-registered study + sensitivities."""

from __future__ import annotations

import datetime as dt

import polars as pl

from quantlab import holdout
from quantlab.vn import data as vn
from quantlab.vn.panel import build_vn_panel
from quantlab.vn.study import PRIMARY, VNCosts, long_only, period_tables, run_study

# last formation month whose exit session (first session of t+2) is before the holdout
DEV = (dt.date(2014, 1, 31), dt.date(2023, 10, 31))


def load_sealed() -> pl.DataFrame:
    return holdout.seal(vn.load_prices(), "date")


def data_quality(daily: pl.DataFrame, panel: pl.DataFrame) -> dict:
    u = panel.filter(pl.col("in_univ"))
    by_year = u.group_by(pl.col("date").dt.year().alias("y")).agg(
        pl.col("code").n_unique().alias("codes"), pl.len().alias("rows")
    )
    hose_codes = daily.filter(pl.col("floor") == "HOSE")["code"].n_unique()
    left = (
        daily.filter(pl.col("floor") == "HOSE")
        .group_by("code")
        .agg(pl.col("date").max().alias("last_hose"))
        .filter(pl.col("last_hose") < daily["date"].max() - dt.timedelta(days=10))
    )
    adj = (
        daily.filter(pl.col("adClose").is_finite() & (pl.col("close") > 0))
        .sort("code", "date")
        .with_columns((pl.col("adClose") / pl.col("close")).alias("k"))
        .with_columns(
            (pl.col("k") / pl.col("k").shift(1) - 1).over("code").alias("dk"),
            (pl.col("basicPrice") / pl.col("close").shift(1) - 1).over("code").alias("gap"),
        )
        .filter(pl.col("dk").is_finite() & (pl.col("dk").abs() > 1e-3))
    )
    # an adjustment step that mirrors the reference-price cut = corporate action / dividend;
    # 1% relative tolerance because reference prices are rounded to the tick
    explained = ((1 + adj["dk"]) * (1 + adj["gap"]) - 1).abs() < 0.01
    hose = (
        daily.filter(pl.col("floor") == "HOSE")
        .sort("code", "date")
        .with_columns((pl.col("adClose") / pl.col("adClose").shift(1) - 1).over("code").alias("r"))
    )
    return {
        "adjustment_steps": int(adj.height),
        "adjustment_steps_explained_by_reference_cut": float(explained.mean())
        if adj.height
        else None,
        "hose_daily_adj_returns_beyond_7.5pct": int((hose["r"].abs() > 0.075).sum()),
        "hose_daily_rows": int(hose.height),
        "daily_rows": daily.height,
        "codes_with_prices": int(daily["code"].n_unique()),
        "codes_ever_on_hose": int(hose_codes),
        "codes_left_hose_before_end": int(left.height),
        "first_date": daily["date"].min(),
        "last_date_sealed": daily["date"].max(),
        "universe_codes_by_year": {
            str(y): {"codes": int(c), "month_rows": int(r)}
            for y, c, r in by_year.sort("y").iter_rows()
        },
        "dev_universe_rows": int(u.height),
        "share_exec_ceiling": float(u["exec_up"].mean()),
        "share_exec_floor": float(u["exec_dn"].mean()),
        "share_formation_limit_hit": float((u["hit_up"] | u["hit_dn"]).mean()),
        "delisted_labels": int(u["delisted"].sum()),
        "null_labels": int(u["label"].null_count()),
    }


def vnindex_monthly(idx: pl.DataFrame) -> pl.DataFrame:
    """First-session-to-first-session VN-Index return, keyed like the panel label (formation t)."""
    f = (
        idx.with_columns((pl.col("date").dt.year() * 12 + pl.col("date").dt.month() - 1).alias("m"))
        .group_by("m")
        .agg(pl.col("close").sort_by("date").first().alias("px"))
        .sort("m")
    )
    f = f.with_columns((pl.col("px").shift(-1) / pl.col("px") - 1).alias("r"))
    return f.select(
        pl.date((pl.col("m") - 1) // 12, (pl.col("m") - 1) % 12 + 1, 1)
        .dt.month_end()
        .alias("date"),
        pl.col("r").alias("vnindex"),
    )


def run(costs: VNCosts | None = None) -> dict:
    costs = costs or VNCosts()
    daily = load_sealed()
    last = daily["date"].max()
    panel = build_vn_panel(daily, last_date=last)
    dev = panel.filter(pl.col("date").is_between(*DEV))
    res = run_study(dev, costs)
    res["data_quality"] = data_quality(daily, dev)
    n, v = res["dsr_inputs"]["n_trials_effective"], res["dsr_inputs"]["var_sr_monthly"]
    from quantlab.vn.study import _sr_block

    sens = {}
    for d in (-0.3, -1.0):
        p = build_vn_panel(daily, last_date=last, delist_return=d)
        p = p.filter(pl.col("date").is_between(*DEV))
        s = long_only(p, PRIMARY, costs)
        sens[f"delist_{d}"] = _sr_block(s["active_net"].to_numpy(), n, v)
    top = dev.with_columns(
        (
            pl.col("in_univ")
            & (pl.col("medval63").rank("ordinal", descending=True).over("date", "in_univ") <= 100)
        ).alias("in_univ")
    )
    for s_ in (PRIMARY, "mom_12_1"):
        s = long_only(top, s_, costs)
        sens[f"top100|{s_}"] = _sr_block(s["active_net"].to_numpy(), n, v)
        res["_series"][f"{s_}|limit|top100"] = s
    res["sensitivity"] = sens
    idx_path = vn.VN_RAW / "vnindex.parquet"
    if idx_path.exists():
        idx = holdout.seal(pl.read_parquet(idx_path), "date")
        vm = vnindex_monthly(idx)
        prim = res["_series"][f"{PRIMARY}|limit"].join(vm, on="date", how="inner")
        res["vs_vnindex_reference"] = {
            "note": "VN-Index is a price index (no dividends): flatters the strategy",
            "ew_universe_mean_monthly": float(prim["bench"].mean()),
            "vnindex_mean_monthly": float(prim["vnindex"].mean()),
            "primary_net_minus_vnindex": _sr_block(
                (prim["net"] - prim["vnindex"]).to_numpy(), n, v
            ),
        }
    res["n_months_dev"] = int(dev["date"].n_unique())
    res["dev_window"] = DEV
    return res


def run_phase2(costs: VNCosts | None = None) -> dict:
    """preregistration-vn2.md: holding periods, 1-month continuation, capacity (dev only)."""
    from quantlab.vn.study import run_phase2 as _p2

    costs = costs or VNCosts()
    daily = load_sealed()
    panel = build_vn_panel(daily, last_date=daily["date"].max())
    dev = panel.filter(pl.col("date").is_between(*DEV))
    phase1 = run_study(dev, costs)["_series"]  # its 12 variants count as trials for the DSR
    res = _p2(dev, costs, prior_series=phase1)
    res["phase1_primary_periods"] = period_tables(phase1[f"{PRIMARY}|limit"], "active_net")
    res["dev_window"] = DEV
    return res
