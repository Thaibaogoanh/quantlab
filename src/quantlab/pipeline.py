"""Command-line pipeline. Every stage writes its numbers to results/ with provenance.

  uv run python -m quantlab.pipeline <stage> [options]

Data stages (no research numbers):
  universe   S&P 500 PIT universe + FF factors              (no key needed)
  master     Tiingo coverage of every spell; CIK matching    (CIK part needs SEC_USER_AGENT)
  prices     Tiingo daily prices, resumable                  (TIINGO_API_KEY)
  edgar      SEC companyfacts + SIC                          (SEC_USER_AGENT)
  osap       OSAP long-short returns                         (huggingface.co reachable)
  statarb    Avellaneda-Lee PCA stat-arb on S&P 500 members  (--prediction, prices)
  vn-study   HOSE momentum / reversal study  (--prediction)
  vn-holdout HOSE sealed run of the frozen phase-2 candidate (once; locks like holdout)
  vn-phase2  HOSE exploratory: holding periods, continuation, capacity  (--prediction)
  vn-data    HOSE side project: VNDIRECT listings, VN-Index, prices (no key, 1 req/s)
  anomalies  study A0 on real OSAP LS: decay, large-cap, combo, DSR  (--prediction)
  panel      monthly research panel (development period only; holdout sealed)
Research stages (need --prediction, logged to docs/research/trials.csv before running):
  ic         per-signal IC table, replication check vs OSAP
  cv         walk-forward equal / ridge / lgbm
  backtest   optimised long-short at several AUM levels, Sharpe / PSR / DSR / FF alpha
  holdout    the single sealed run (validation-protocol section G)
Reporting:
  report     regenerate the README results block from results/
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl
from dotenv import load_dotenv

from quantlab import config, holdout
from quantlab.config import ROOT
from quantlab.data import edgar, osap, security_master, tiingo
from quantlab.data.build_universe import PROCESSED, SNAPSHOT, SP500_FILES
from quantlab.data.build_universe import main as build_universe_main
from quantlab.data.fetch import download, write_manifest
from quantlab.data.panel import build_price_panel, market_daily
from quantlab.evaluation.trials import append_trial, read_trials
from quantlab.report.provenance import RESULTS, write_result
from quantlab.risk.industry import SICCODES12, load_ff12, sic_to_industry
from quantlab.signals.normalize import normalize
from quantlab.signals.registry import BY_NAME, FUND, PRICE, SIGNALS

load_dotenv(ROOT / ".env")
CFG = config.load()


def _p(name: str) -> Path:
    return PROCESSED / name


def _need(path: Path, stage: str) -> None:
    if not path.exists():
        sys.exit(
            f"missing {path.relative_to(ROOT)}: run `python -m quantlab.pipeline {stage}` first"
        )


def _midx(d: dt.date) -> int:
    return d.year * 12 + d.month - 1


# ------------------------------------------------------------------------------- data stages


def stage_master(_: argparse.Namespace) -> None:
    _need(_p("universe_intervals.parquet"), "universe")
    download(tiingo.SUPPORTED)
    write_manifest(SNAPSHOT, [tiingo.SUPPORTED])
    iv = pl.read_parquet(_p("universe_intervals.parquet"))
    names = pl.read_csv(SP500_FILES[1].path, schema_overrides={"start_date": pl.Utf8}).select(
        "ticker", pl.col("start_date").str.to_date("%Y-%m-%d").alias("start"), "company"
    )
    last = iv.select(pl.max_horizontal(pl.col("start").max(), pl.col("end").max())).item()
    master = security_master.build(iv, names, tiingo.read_supported(tiingo.SUPPORTED.path), last)
    before = security_master.coverage_report(
        master, pl.read_parquet(_p("universe_monthly.parquet"))
    )
    master = security_master.chain_renames(master)
    monthly = pl.read_parquet(_p("universe_monthly.parquet"))
    rep = security_master.coverage_report(master, monthly)
    rep["member_month_coverage_before_rename_chaining"] = before["member_month_coverage"]
    rep["spells_recovered_by_rename_chaining"] = int(master["renamed"].sum())
    rep["min_coverage_rule"] = CFG["sample"]["min_coverage"]
    rep["research_start_year"] = security_master.research_start_year(
        rep, CFG["sample"]["min_coverage"]
    )
    if os.environ.get("SEC_USER_AGENT"):
        sec = edgar.SECClient()
        for rf in (edgar.CIK_LOOKUP, edgar.COMPANY_TICKERS):
            sec.download(rf)
        write_manifest(SNAPSHOT, [edgar.CIK_LOOKUP, edgar.COMPANY_TICKERS])
        lookup = edgar.read_cik_lookup(edgar.CIK_LOOKUP.path)
        ct = json.loads(edgar.COMPANY_TICKERS.path.read_text("utf-8"))
        live = pl.DataFrame(
            [{"ticker": v["ticker"], "cik": int(v["cik_str"])} for v in ct.values()]
        )
        ovr_path = ROOT / "configs" / "cik_overrides.csv"
        ovr = pl.read_csv(ovr_path) if ovr_path.exists() else None
        master = edgar.match_ciks(master, lookup, live, ovr)
        rep["cik_by_source"] = {
            k: int(v) for k, v in master.group_by("cik_source").len().iter_rows()
        }
        rep["cik_matched_share_of_covered"] = float(
            master.filter(pl.col("price_status") == "covered")["cik"].is_not_null().mean()
        )
    else:
        rep["cik_by_source"] = "skipped: SEC_USER_AGENT not set"
    master.write_parquet(_p("security_master.parquet"))
    unmatched = master.filter(pl.col("price_status") != "covered")
    (RESULTS / "data_quality").mkdir(parents=True, exist_ok=True)
    unmatched.write_csv(RESULTS / "data_quality" / "price_uncovered_spells.csv")
    out = write_result("data_quality/coverage.json", rep, data_snapshot=SNAPSHOT)
    print(out.read_text("utf-8"))


def stage_prices(a: argparse.Namespace) -> None:
    _need(_p("security_master.parquet"), "master")
    m = pl.read_parquet(_p("security_master.parquet"))
    syms = sorted(
        m.filter(pl.col("price_status").is_in(["covered", "ends_early"]))["symbol"]
        .unique()
        .to_list()
    )
    client = tiingo.TiingoClient(budget=tiingo.RequestBudget(a.per_hour, a.per_day))
    counts = tiingo.fetch_all(
        syms, client, start=CFG["data"]["price_start"], max_requests=a.max_requests
    )
    n_cached = len(list(tiingo.PRICE_DIR.glob("*.parquet")))
    print({"requested_symbols": len(syms), **counts, "cached_files": n_cached})


def stage_edgar(_: argparse.Namespace) -> None:
    _need(_p("security_master.parquet"), "master")
    m = pl.read_parquet(_p("security_master.parquet"))
    if "cik" not in m.columns:
        sys.exit("security master has no CIKs: set SEC_USER_AGENT and rerun `master`")
    ciks = set(m["cik"].drop_nulls().cast(pl.Int64).to_list())
    sec = edgar.SECClient()
    sec.download(edgar.COMPANYFACTS)
    download(SICCODES12)
    write_manifest(SNAPSHOT, [edgar.COMPANYFACTS, SICCODES12])
    facts = edgar.select_kind(edgar.read_companyfacts_zip(edgar.COMPANYFACTS.path, ciks))
    facts.write_parquet(_p("facts.parquet"))
    sic = []
    for c in sorted(ciks):
        s = sec.submissions(c).get("sic")
        sic.append({"cik": c, "sic": int(s) if s and str(s).isdigit() else None})
    ranges, other = load_ff12(SICCODES12.path)
    ind = pl.DataFrame(sic, schema={"cik": pl.Int64, "sic": pl.Int64}).with_columns(
        sic_to_industry(pl.col("sic"), ranges, other).alias("industry")
    )
    ind.write_parquet(_p("industry.parquet"))
    rep = {
        "ciks": len(ciks),
        "ciks_with_any_fact": int(facts["cik"].n_unique()),
        "facts_by_group": {k: int(v) for k, v in facts.group_by("group").len().iter_rows()},
        "first_filed": facts["filed"].min(),
        "ciks_with_sic": int(ind["sic"].is_not_null().sum()),
        "industry_counts": {k: int(v) for k, v in ind.group_by("industry").len().iter_rows()},
    }
    print(write_result("data_quality/fundamentals.json", rep, data_snapshot=SNAPSHOT).read_text())


def stage_osap(_: argparse.Namespace) -> None:
    for rf in osap.FILES.values():
        download(rf, timeout=600)
    write_manifest(SNAPSHOT, list(osap.FILES.values()), extra={"osap_revision": osap.REVISION})
    meta = {
        r["osap"]: r for r in osap.signal_meta(osap.FILES["signal_doc"].path).iter_rows(named=True)
    }
    check = {}
    for s in SIGNALS:
        m = meta.get(s.osap)
        check[s.name] = {
            "osap": s.osap,
            "found_in_signaldoc": m is not None,
            "our_sign": s.sign,
            "osap_sign": m and m["osap_sign"],
            "sign_matches": bool(m and m["osap_sign"] == s.sign),
            "role": s.role,
            "osap_pub_year": m and m["pub_year"],
            "osap_sample_end_year": m and m["sample_end_year"],
            "osap_category": m and m["category"],
        }
    print(write_result("data_quality/osap_names.json", check, data_snapshot=SNAPSHOT).read_text())


def stage_anomalies(a: argparse.Namespace) -> None:
    """Study A0 on real OSAP LS returns (pre-registered: docs/research/preregistration-osap.md)."""
    _require_prediction(a)
    from quantlab import study_a0

    _need(osap.FILES["large"].path, "osap")
    ff = pl.read_parquet(_p("ff_monthly.parquet"))
    ls, meta = study_a0.load([s.osap for s in SIGNALS])
    res = study_a0.run(ls, meta, ff)
    series = res.pop("_series")
    out = RESULTS / "osap"
    out.mkdir(parents=True, exist_ok=True)
    pl.concat([v.with_columns(pl.lit(k).alias("trial")) for k, v in series.items()]).write_csv(
        out / "a0_combo_series.csv", line_terminator="\n"
    )
    for k, c in res["combos"].items():
        append_trial(
            "A0-osap",
            f"real-time {k} combination of published OSAP LS (gross, no costs)",
            period="2011-01..2023-12",
            model=f"osap-combo:{k}",
            n_assets=c["main"]["mean_n_signals"],
            sr_gross_monthly=c["main"]["sr_monthly"],
            sr_net_monthly=None,
            ic_mean=None,
            turnover=None,
            prediction=a.prediction,
            kept="_".join(study_a0.PRIMARY) == k,
            notes="pre-registered in preregistration-osap.md; OSAP LS are gross of costs",
        )
    res["prediction"] = a.prediction
    path = write_result("osap/a0_study.json", res, data_snapshot=SNAPSHOT)
    p = res["primary"]
    print(path)
    print(
        {u: round(v["pooled_decay"]["b_post"], 3) for u, v in res["universes"].items()},
        "primary SR ann",
        round(p["sr_ann"], 3),
        p["sr_ann_ci95"],
        "DSR",
        round(p["dsr"], 3),
    )


def stage_vn_data(a: argparse.Namespace) -> None:
    """HOSE side project: listings (incl. delisted), VN-Index, daily prices for every code."""
    from quantlab.vn import data as vn

    c = vn.VNDClient(min_interval=a.min_interval)
    vn.VN_RAW.mkdir(parents=True, exist_ok=True)
    lst = c.listings()
    lst.write_parquet(vn.VN_RAW / "listings.parquet")
    idx = c.index("VNINDEX")
    idx.write_parquet(vn.VN_RAW / "vnindex.parquet")
    st = vn.fetch_all(lst["code"].to_list(), c, end=SNAPSHOT, max_requests=a.max_requests)
    from quantlab.data.fetch import sha256_file

    rep = {
        "listings": {
            f"{f}|{s}": int(n) for f, s, n in lst.group_by("floor", "status").len().iter_rows()
        },
        "n_codes": lst.height,
        "vnindex_first": idx["date"].min(),
        "vnindex_last": idx["date"].max(),
        "fetch": st,
        "listings_sha256": sha256_file(vn.VN_RAW / "listings.parquet"),
    }
    print(write_result("data_quality/vn_data.json", rep, data_snapshot=SNAPSHOT).read_text())


def stage_vn_study(a: argparse.Namespace) -> None:
    """HOSE momentum / reversal (pre-registered: docs/research/preregistration-vn.md)."""
    _require_prediction(a)
    from quantlab.vn import run as vnrun

    res = vnrun.run()
    series = res.pop("_series")
    out = RESULTS / "vn"
    out.mkdir(parents=True, exist_ok=True)
    pl.concat([v.with_columns(pl.lit(k).alias("variant")) for k, v in series.items()]).write_csv(
        out / "series.csv", line_terminator="\n"
    )
    for k, r in res["portfolios"].items():
        append_trial(
            "VN",
            f"HOSE long-only top quintile {k}",
            period="2014-01..2023-12",
            model=f"vn:{k}",
            n_assets=r["mean_holdings"],
            sr_gross_monthly=None,
            sr_net_monthly=(r["active_net"].get("sr_ann", float("nan")) / np.sqrt(12)),
            ic_mean=None,
            turnover=r["turnover_monthly"],
            prediction=a.prediction,
            kept=k == res["primary"]["variant"],
            notes="active return vs EW universe; preregistration-vn.md",
        )
    res["prediction"] = a.prediction
    path = write_result("vn/study.json", res, data_snapshot=SNAPSHOT)
    p = res["primary"]
    print(path, "primary", p["variant"], "SR", p.get("sr_ann"), p.get("sr_ann_ci95"))


def stage_statarb(a: argparse.Namespace) -> None:
    """Avellaneda-Lee PCA stat-arb (pre-registered: docs/research/preregistration-statarb.md)."""
    _require_prediction(a)
    from quantlab.statarb import run as sa

    _need(_p("security_master.parquet"), "master")
    prices = tiingo.load_prices()
    if prices.height == 0:
        sys.exit("no Tiingo prices cached: run `python -m quantlab.pipeline prices` (needs key)")
    res = sa.run(prices, pl.read_parquet(_p("security_master.parquet")))
    res.pop("_series")
    for w in sa.WINDOWS:
        if w in res:
            append_trial(
                "SA",
                f"Avellaneda-Lee PCA {w}",
                period=w,
                model="al-pca",
                n_assets=res[w]["mean_members"],
                sr_gross_monthly=res[w]["gross"]["sr_ann"] / np.sqrt(12),
                sr_net_monthly=res[w]["net"]["sr_ann"] / np.sqrt(12),
                ic_mean=None,
                turnover=None,
                prediction=a.prediction,
                kept=w == "main",
                notes="daily strategy; monthly SR = annual / sqrt(12)",
            )
    res["prediction"] = a.prediction
    print(write_result("statarb/al_pca.json", res, data_snapshot=SNAPSHOT))


def stage_vn_phase2(a: argparse.Namespace) -> None:
    """HOSE phase 2, exploratory (pre-registered: docs/research/preregistration-vn2.md)."""
    _require_prediction(a)
    from quantlab.vn import run as vnrun

    res = vnrun.run_phase2()
    series = res.pop("_series")
    out = RESULTS / "vn"
    out.mkdir(parents=True, exist_ok=True)
    pl.concat([v.with_columns(pl.lit(k).alias("variant")) for k, v in series.items()]).write_csv(
        out / "phase2_series.csv", line_terminator="\n"
    )
    for k, v in res["variants"].items():
        r = v["aum_100bn"]
        append_trial(
            "VN2",
            f"HOSE phase 2 (exploratory) long-only {k} at 100bn VND",
            period="2014-01..2023-10",
            model=f"vn2:{k}",
            n_assets=np.nan,
            sr_gross_monthly=None,
            sr_net_monthly=r["active_net"].get("sr_ann", float("nan")) / np.sqrt(12),
            ic_mean=None,
            turnover=r["turnover_monthly"],
            prediction=a.prediction,
            kept=k == res["holdout_candidate"]["variant"],
            notes="exploratory, hypotheses suggested by phase-1 dev results",
        )
    res["prediction"] = a.prediction
    print(write_result("vn/phase2.json", res, data_snapshot=SNAPSHOT))
    print(res["holdout_candidate"])


def stage_vn_holdout(_: argparse.Namespace) -> None:
    """HOSE holdout: runs the frozen phase-2 candidate ONCE (preregistration-vn2.md)."""
    from quantlab.report.provenance import provenance
    from quantlab.vn import run as vnrun

    out_dir = RESULTS / "vn" / "holdout"
    p2 = RESULTS / "vn" / "phase2.json"
    _need(p2, "vn-phase2")
    prov = provenance()
    why = vnrun.vn_holdout_gate(
        (ROOT / "docs" / "research" / "holdout-log.md").read_text("utf-8"),
        prov["git_commit"],
        prov["git_dirty"],
        holdout.unsealed(),
        out_dir.exists() and any(out_dir.iterdir()),
    )
    if why:
        sys.exit(why)
    cand = json.loads(p2.read_text("utf-8"))["metrics"]["holdout_candidate"]
    res = vnrun.run_vn_holdout(cand["variant"])
    out_dir.mkdir(parents=True, exist_ok=True)
    res.pop("_series").write_csv(out_dir / "series.csv", line_terminator="\n")
    res["dev_candidate"] = cand
    print(write_result("vn/holdout/result.json", res, data_snapshot=SNAPSHOT).read_text())


def build_panel(unseal: bool = False) -> pl.DataFrame:
    for f, st in (("security_master.parquet", "master"), ("ff_daily.parquet", "universe")):
        _need(_p(f), st)
    master = pl.read_parquet(_p("security_master.parquet"))
    prices = tiingo.load_prices()
    if prices.height == 0:
        sys.exit("no cached prices: run `prices`")
    ff_d = pl.read_parquet(_p("ff_daily.parquet"))
    last_price = prices["date"].max()
    panel = build_price_panel(
        prices,
        ff_d,
        master,
        last_price,
        delist_return=CFG["delisting"]["default_return"],
        min_price=CFG["universe"]["min_price"],
    )
    from quantlab.costs.model import monthly_half_spread

    if {"adjHigh", "adjLow"} <= set(prices.columns):
        hs = monthly_half_spread(prices, CFG["costs"]["default_half_spread"])
        panel = panel.join(hs, on=["symbol", "midx"], how="left")
    have_fund = _p("facts.parquet").exists() and "cik" in panel.columns
    if have_fund:
        from quantlab.signals.fundamental import (
            fundamental_signals,
            market_equity,
            split_adjustment,
        )

        facts = pl.read_parquet(_p("facts.parquet"))
        q = panel.filter(pl.col("cik").is_not_null()).select(
            "sid", "symbol", "cik", "date", "close"
        )
        q = market_equity(
            q.with_columns(pl.col("cik").cast(pl.Int64)), facts, split_adjustment(prices)
        )
        fs = fundamental_signals(q, facts).select("sid", "date", *FUND)
        panel = panel.join(fs, on=["sid", "date"], how="left")
        ind = pl.read_parquet(_p("industry.parquet"))
        panel = panel.join(ind.select("cik", "industry"), on="cik", how="left")
    sigs = PRICE + (FUND if have_fund else [])
    panel = normalize(
        panel,
        sigs,
        p=CFG["signals"]["winsor_pct"],
        fill=CFG["signals"]["missing_fill"],
        signs={s: BY_NAME[s].sign for s in sigs},
    )
    return holdout.seal(panel, "date", unseal=unseal)


def stage_panel(_: argparse.Namespace) -> None:
    panel = build_panel()
    holdout.assert_no_holdout(panel)
    panel.write_parquet(_p("panel_dev.parquet"))
    rep = {
        "rows": panel.height,
        "months": int(panel["date"].n_unique()),
        "first": panel["date"].min(),
        "last": panel["date"].max(),
        "names_per_month_min": int(panel.group_by("date").len()["len"].min()),
        "names_per_month_median": float(panel.group_by("date").len()["len"].median()),
        "label_missing_share": float(panel["ret_fwd"].is_null().mean()),
        "delisted_fwd_rows": int(panel["delisted_fwd"].sum()),
        "signal_coverage": {
            s: float(panel[s].is_not_null().mean()) for s in PRICE + FUND if s in panel.columns
        },
    }
    print(write_result("data_quality/panel.json", rep, data_snapshot=SNAPSHOT).read_text())


# ------------------------------------------------------------------------------- research


def _require_prediction(a: argparse.Namespace) -> None:
    if not a.prediction or len(a.prediction.strip()) < 10:
        sys.exit('research stages need --prediction "<your numeric guess and why>" (mentor-mode 3)')


def research_start_year() -> int:
    cov = RESULTS / "data_quality" / "coverage.json"
    _need(cov, "master")
    y = json.loads(cov.read_text("utf-8"))["metrics"]["research_start_year"]
    if y is None:
        sys.exit("coverage never reaches the pre-registered minimum: no main sample")
    return int(y)


def _dev_panel(sample: str = "main") -> pl.DataFrame:
    """main = from the pre-registered coverage start year; full = 1997+, survivorship-biased."""
    _need(_p("panel_dev.parquet"), "panel")
    p = pl.read_parquet(_p("panel_dev.parquet"))
    holdout.assert_no_holdout(p)
    if sample == "main":
        p = p.filter(pl.col("date") >= dt.date(research_start_year(), 1, 1))
    return p


def stage_ic(a: argparse.Namespace) -> None:
    _require_prediction(a)
    from quantlab.research import ic_stage

    panel = _dev_panel(a.sample)
    sigs = [s for s in PRICE + FUND if s in panel.columns]
    meta = None
    if osap.FILES["signal_doc"].path.exists():
        meta = osap.signal_meta(osap.FILES["signal_doc"].path)
        yr = dict(zip(meta["osap"], meta["pub_year"], strict=True))
        pub = {s.name: int(yr[s.osap]) for s in SIGNALS if yr.get(s.osap)}
    else:
        pub = {s.name: int(s.paper.split()[-1]) for s in SIGNALS if s.paper.split()[-1].isdigit()}
    table, ls = ic_stage(panel, sigs, pub, CFG.get("ic", {}).get("nw_lags", 6))
    icdir = RESULTS / "ic" / a.sample
    icdir.mkdir(parents=True, exist_ok=True)
    table.write_csv(icdir / "ic_table.csv")
    from quantlab.evaluation.stats import sharpe

    for row in table.iter_rows(named=True):
        s = ls.filter(pl.col("signal") == row["signal"])["ls"].to_numpy()
        append_trial(
            "2-ic",
            f"decile LS of single signal {row['signal']}",
            period=f"dev-{a.sample}",
            model=f"signal:{row['signal']}",
            n_assets=np.nan,
            sr_gross_monthly=sharpe(s),
            sr_net_monthly=None,
            ic_mean=row["ic_mean"],
            turnover=None,
            prediction=a.prediction,
        )
    if osap.FILES["large"].path.exists():
        from quantlab.data.osap import compare, long_short

        mp = {s.name: s.osap for s in SIGNALS}
        ours = ls.with_columns(pl.col("signal").replace_strict(mp).alias("osap")).select(
            "osap", "date", "ls"
        )
        cmp = compare(ours, long_short(osap.FILES["large"].path, list(mp.values())), meta)
        cmp.write_csv(icdir / "osap_replication.csv")
    write_result(
        f"ic/{a.sample}/summary.json",
        {"n_signals": table.height, "prediction": a.prediction, "table": table.to_dicts()},
        data_snapshot=SNAPSHOT,
    )
    print(table)


def stage_cv(a: argparse.Namespace) -> None:
    _require_prediction(a)
    from quantlab.research import cv_stage

    panel = _dev_panel(a.sample)
    sigs = [s for s in (PRICE if a.tier == "price" else PRICE + FUND) if s in panel.columns]
    start = int(panel["date"].min().year)
    if a.tier == "all":
        start = max(start, 2010)
        panel = panel.filter(pl.col("date") >= dt.date(start, 1, 1))
    # at least 4 years of history before the first test year (36m inner train + 12m val)
    first_year = max(CFG["cv"]["first_test_year"], start + 4)
    res = cv_stage(
        panel,
        [f"z_{s}" for s in sigs],
        _midx(dt.date(first_year, 1, 1)),
        val_len=CFG["cv"]["inner_val_months"],
        horizon=CFG["cv"]["label_horizon_months"],
        embargo=CFG["cv"]["embargo_months"],
    )
    summary = {}
    for m, r in res.items():
        r["pred"].write_parquet(_p(f"preds_{a.sample}_{a.tier}_{m}.parquet"))
        summary[m] = {k: v for k, v in r.items() if k != "pred"}
        append_trial(
            "3-cv",
            f"walk-forward {m} on {a.tier} signals, {a.sample} sample",
            period="dev-oos",
            model=m,
            n_assets=np.nan,
            sr_gross_monthly=r["ls_sr_monthly"],
            sr_net_monthly=None,
            ic_mean=r["oos_ic_mean"],
            turnover=None,
            prediction=a.prediction,
        )
    write_result(
        f"cv/{a.sample}_{a.tier}.json",
        {"prediction": a.prediction, "models": summary},
        config=CFG["cv"],
        data_snapshot=SNAPSHOT,
    )
    print(
        json.dumps(
            {
                m: {k: summary[m][k] for k in ("oos_ic_mean", "oos_ic_t", "ls_sr_monthly")}
                for m in summary
            },
            indent=2,
        )
    )


def _trial_stats() -> tuple[float, float]:
    srs = [
        float(t["sr_gross_monthly"])
        for t in read_trials()
        if t["sr_gross_monthly"] not in ("", "None", "nan")
    ]
    srs = [s for s in srs if np.isfinite(s)]
    return float(max(len(srs), 1)), float(np.var(srs, ddof=1)) if len(srs) > 1 else 0.0


def _bt_inputs(panel: pl.DataFrame):
    from quantlab.signals.price import daily_features

    ff_d = pl.read_parquet(_p("ff_daily.parquet"))
    ff_m = pl.read_parquet(_p("ff_monthly.parquet"))
    daily = daily_features(
        tiingo.load_prices(panel["symbol"].unique().to_list()), market_daily(ff_d)
    )
    ranges = None
    if _p("industry.parquet").exists():
        ranges = sorted(
            pl.read_parquet(_p("industry.parquet"))["industry"].drop_nulls().unique().to_list()
        )
    return daily, ff_d, ff_m, ranges


def _bt_config():
    from quantlab.backtest import BTConfig

    pc, cc = CFG["portfolio"], CFG["costs"]
    return BTConfig(
        gross=pc["gross_leverage"],
        max_weight=pc["max_weight"],
        risk_aversion=pc["risk_aversion"],
        turnover_penalty=pc["turnover_penalty"],
        impact_eta=cc["impact_eta"],
        default_half_spread=cc["default_half_spread"],
    )


def _with_aum(cfg, aum: float):
    from quantlab.backtest import BTConfig

    return BTConfig(**{**cfg.__dict__, "aum": aum})


def _strip_series(res: dict, tag: str) -> dict:
    out = {}
    for aum, r in res.items():
        r["series"].write_csv(RESULTS / "backtest" / f"{tag}_{aum}.csv")
        out[aum] = {k: v for k, v in r.items() if k != "series"}
    return out


def stage_backtest(a: argparse.Namespace) -> None:
    _require_prediction(a)
    from quantlab.research import bt_stage

    panel = _dev_panel(a.sample)
    pp = _p(f"preds_{a.sample}_{a.tier}_{a.model}.parquet")
    _need(pp, "cv")
    preds = pl.read_parquet(pp)
    holdout.assert_no_holdout(preds)
    daily, ff_d, ff_m, inds = _bt_inputs(panel)
    n, v = _trial_stats()
    base = _bt_config()
    base.mode = a.mode
    (RESULTS / "backtest").mkdir(parents=True, exist_ok=True)
    res = bt_stage(panel, preds, daily, ff_d, ff_m, base, CFG["costs"]["aum_levels"], n, v, inds)
    tag = f"{a.sample}_{a.tier}_{a.model}_{a.mode}"
    summary = _strip_series(res, tag)
    from quantlab.research import bt_sensitivity

    sens = bt_sensitivity(
        panel,
        preds,
        daily,
        ff_d,
        ff_m,
        _with_aum(base, 1e8),  # primary-metric AUM
        delist=[
            d for d in CFG["delisting"]["sensitivity"] if d != CFG["delisting"]["default_return"]
        ],
        delist_base=CFG["delisting"]["default_return"],
        n_trials=n,
        var_sr=v,
        industries=inds,
    )
    for aum, r in summary.items():
        append_trial(
            "5-bt",
            f"backtest {tag} AUM {aum}",
            period="dev-oos",
            model=tag,
            n_assets=np.nan,
            sr_gross_monthly=r["gross"]["sr_monthly"],
            sr_net_monthly=r["net"]["sr_monthly"],
            ic_mean=None,
            turnover=r["turnover_monthly"],
            prediction=a.prediction,
        )
    write_result(
        f"backtest/{tag}.json",
        {
            "prediction": a.prediction,
            "n_trials": n,
            "var_sr_trials": v,
            "by_aum": summary,
            "sensitivity_at_100m": sens,
        },
        config={**CFG["portfolio"], **CFG["costs"]},
        data_snapshot=SNAPSHOT,
    )
    print(
        json.dumps(
            {
                aum: {
                    "sr_ann_gross": r["gross"]["sr_ann"],
                    "sr_ann_net": r["net"]["sr_ann"],
                    "dsr_net": r["net"]["dsr"],
                }
                for aum, r in summary.items()
            },
            indent=2,
        )
    )


def stage_holdout(a: argparse.Namespace) -> None:
    """Section G: frozen commit + written prediction + env token; runs once."""
    from quantlab.models.combine import Model, add_target
    from quantlab.models.cv import Fold
    from quantlab.report.provenance import provenance
    from quantlab.research import bt_stage

    out_dir = RESULTS / "holdout"
    if out_dir.exists() and any(out_dir.iterdir()):
        sys.exit("holdout already run once; results/holdout exists. A rerun is a protocol breach.")
    prov = provenance()
    if prov["git_dirty"]:
        sys.exit("working tree is dirty: commit the frozen configuration first")
    log = (ROOT / "docs" / "research" / "holdout-log.md").read_text("utf-8")
    if prov["git_commit"][:7] not in log:
        sys.exit(
            f"write the frozen commit {prov['git_commit'][:7]} and your prediction into "
            "docs/research/holdout-log.md, commit that, then rerun"
        )
    if not holdout.unsealed():
        sys.exit(f"set QUANTLAB_UNSEAL_HOLDOUT={holdout.UNSEAL_TOKEN} to confirm")
    panel = build_panel(unseal=True)
    panel = panel.filter(pl.col("date") >= dt.date(research_start_year(), 1, 1))  # main sample
    h0 = config.holdout_start()
    sigs = [s for s in (PRICE if a.tier == "price" else PRICE + FUND) if s in panel.columns]
    feats = [f"z_{s}" for s in sigs]
    panel = add_target(panel)
    t0 = _midx(h0)
    hz, em = CFG["cv"]["label_horizon_months"], CFG["cv"]["embargo_months"]
    fold = Fold(t0, int(panel["midx"].max()), t0 - hz - em)
    train = panel.filter((pl.col("midx") <= fold.train_end) & pl.col("y").is_not_null())
    test = panel.filter(pl.col("midx") >= t0)
    m = Model(a.model, feats).fit(
        train, fold, int(panel["midx"].min()), CFG["cv"]["inner_val_months"], hz, em
    )
    preds = test.select("date", "midx", "sid").with_columns(pl.Series("pred", m.predict(test)))
    daily, ff_d, ff_m, inds = _bt_inputs(panel)
    n, v = _trial_stats()
    base = _bt_config()
    base.mode = a.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    (RESULTS / "backtest").mkdir(parents=True, exist_ok=True)
    res = bt_stage(panel, preds, daily, ff_d, ff_m, base, CFG["costs"]["aum_levels"], n, v, inds)
    summary = {}
    for aum, r in res.items():
        r["series"].write_csv(out_dir / f"series_{aum}.csv")
        summary[aum] = {k: val for k, val in r.items() if k != "series"}
    write_result(
        "holdout/result.json",
        {
            "model": a.model,
            "tier": a.tier,
            "mode": a.mode,
            "chosen": m.chosen,
            "n_trials": n,
            "by_aum": summary,
        },
        data_snapshot=SNAPSHOT,
    )
    print(json.dumps({aum: r["net"] for aum, r in summary.items()}, indent=2, default=str))


def stage_report(_: argparse.Namespace) -> None:
    from quantlab.report.readme import render

    print(render())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="quantlab.pipeline")
    sub = ap.add_subparsers(dest="stage", required=True)
    sub.add_parser("universe")
    sub.add_parser("master")
    pr = sub.add_parser("prices")
    pr.add_argument("--max-requests", type=int, default=None)
    pr.add_argument("--per-hour", type=int, default=50)
    pr.add_argument("--per-day", type=int, default=1000)
    for s in ("edgar", "osap", "panel", "report"):
        sub.add_parser(s)
    sub.add_parser("anomalies").add_argument("--prediction", default="")
    sub.add_parser("vn-study").add_argument("--prediction", default="")
    sub.add_parser("vn-phase2").add_argument("--prediction", default="")
    sub.add_parser("vn-holdout")
    sub.add_parser("statarb").add_argument("--prediction", default="")
    vd = sub.add_parser("vn-data")
    vd.add_argument("--max-requests", type=int, default=None)
    vd.add_argument("--min-interval", type=float, default=1.0)
    for s in ("ic", "cv", "backtest", "holdout"):
        p = sub.add_parser(s)
        p.add_argument("--prediction", default="")
        p.add_argument("--tier", choices=["price", "all"], default="price")
        p.add_argument("--sample", choices=["main", "full"], default="main")
        if s in ("backtest", "holdout"):
            p.add_argument("--model", choices=["equal", "ridge", "lgbm"], default="ridge")
            p.add_argument("--mode", choices=["opt", "naive"], default="opt")
    a = ap.parse_args(argv)
    if a.stage == "universe":
        build_universe_main()
        return
    {
        "master": stage_master,
        "prices": stage_prices,
        "edgar": stage_edgar,
        "osap": stage_osap,
        "anomalies": stage_anomalies,
        "vn-data": stage_vn_data,
        "vn-study": stage_vn_study,
        "vn-phase2": stage_vn_phase2,
        "vn-holdout": stage_vn_holdout,
        "statarb": stage_statarb,
        "panel": stage_panel,
        "ic": stage_ic,
        "cv": stage_cv,
        "backtest": stage_backtest,
        "holdout": stage_holdout,
        "report": stage_report,
    }[a.stage](a)


if __name__ == "__main__":
    main()
