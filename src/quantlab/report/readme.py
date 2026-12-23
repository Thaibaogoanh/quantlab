"""Regenerate the README results block from results/*.json (honest-numbers rule 1).

Only the text between the markers is replaced. Missing results render as TBD; numbers from a
run with git_dirty=true are flagged, because they cannot be reproduced from a commit.
"""

from __future__ import annotations

import json
from pathlib import Path

from quantlab.config import ROOT

START, END = "<!-- results:start -->", "<!-- results:end -->"
RESULTS = ROOT / "results"


def _load(rel: str) -> dict | None:
    p = RESULTS / rel
    return json.loads(p.read_text("utf-8")) if p.exists() else None


def _fmt(x, nd=2, pct=False) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return "TBD"
    return f"{x * 100:.{nd}f}%" if pct else f"{x:.{nd}f}"


def _flag(doc: dict | None) -> str:
    if not doc:
        return ""
    p = doc["provenance"]
    dirty = ", **dirty: not reproducible**" if p["git_dirty"] else ""
    return f" (commit `{p['git_commit'][:7]}`{dirty})"


def _cell(name: str) -> str:
    """Variant names use | as a separator, which would split a markdown table cell."""
    return name.replace("|", " / ")


def _a0_block() -> list[str]:
    d = _load("osap/a0_study.json")
    head = [
        "",
        "### Study A0: published anomalies on real OSAP returns (gross of costs, data < 2024-01)",
        "",
    ]
    if not d:
        return head + ["TBD (run `python -m quantlab.pipeline anomalies`)."]
    m = d["metrics"]
    out = head + [
        f"Pre-registered in [`preregistration-osap.md`](docs/research/preregistration-osap.md)"
        f"{_flag(d)}. 23 predictors; `op` = original-paper universe, `large` = stocks above the "
        "NYSE 20th size percentile (closer to the S&P 500).",
        "",
        "| Universe | Post-publication decay b_post (pre-registered) | b_post, paper-sample "
        "in-sample (sensitivity) | Effective # independent anomalies (2011-23) |",
        "|---|---|---|---|",
    ]
    for u, v in m["universes"].items():
        a, b = v["pooled_decay"], v["pooled_decay_strict_sample"]
        out.append(
            f"| {u} | {_fmt(a['b_post'], 0, pct=True)} (t = {_fmt(a['t_post'])}) | "
            f"{_fmt(b['b_post'], 0, pct=True)} (t = {_fmt(b['t_post'])}) | "
            f"{_fmt(v['correlation_main']['effective_n'], 1)} |"
        )
    r = m["large_vs_op"]["main"]
    out += [
        "",
        f"Large-cap keeps a median {_fmt(r['median_ratio_where_op_positive'], 0, pct=True)} of "
        "the all-stock long-short mean over 2011-2023 "
        f"(pooled {_fmt(r['pooled_ratio'], 0, pct=True)}).",
        "",
        "Real-time combination (only anomalies published before the current year; weights from "
        "past returns only). 4 pre-registered trials; DSR uses their effective number "
        f"({_fmt(m['dsr_inputs']['n_trials_effective'], 2)}).",
        "",
        "| Trial | Window | Sharpe (ann.) | 95% CI | DSR | FF5+UMD alpha/mo (t) | Max DD |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, c in m["combos"].items():
        for w, lab in (("main", "2011-2023"), ("full", "1964-2023")):
            x = c[w]
            ci = x["sr_ann_ci95"]
            f = x["ff5_umd"]
            star = " **(primary)**" if k == m["primary"]["trial"] and w == "main" else ""
            out.append(
                f"| {k}{star} | {lab} | {_fmt(x['sr_ann'])} | [{_fmt(ci[0])}, {_fmt(ci[1])}] | "
                f"{_fmt(x['dsr'], 3)} | {_fmt(f['alpha'], 2, pct=True)} ({_fmt(f['alpha_t'])}) | "
                f"{_fmt(x['max_drawdown'], 1, pct=True)} |"
            )
    out += [
        "",
        "Caveats: OSAP long-short returns are gross (no spread or impact) and equal- or "
        "value-weighted as in each paper; the DSR deflates only for the 4 combination trials, "
        "not for the selection of these 23 anomalies by the literature.",
    ]
    return out


def _vn_phase2_rows() -> list[str]:
    d = _load("vn/phase2.json")
    if not d:
        return []
    m = d["metrics"]
    out = [
        "",
        "Phase 2 (exploratory: hypotheses suggested by phase 1, same dev sample, so optimistic; "
        f"[`preregistration-vn2.md`](docs/research/preregistration-vn2.md){_flag(d)}). Active "
        "Sharpe net by AUM, square-root impact with ADV = 63-day median traded value.",
        "",
        "| Variant (signal, holding months) | 10bn VND | 100bn VND | 1,000bn VND | Gross "
        "| Turnover/mo |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in m["variants"].items():
        a, b, c = (v[f"aum_{x}bn"] for x in (10, 100, 1000))
        out.append(
            f"| {_cell(k)} | {_fmt(a['active_net'].get('sr_ann'))} | "
            f"{_fmt(b['active_net'].get('sr_ann'))} | {_fmt(c['active_net'].get('sr_ann'))} | "
            f"{_fmt(b['active_gross'].get('sr_ann'))} | "
            f"{_fmt(b['turnover_monthly'], 0, pct=True)} |"
        )
    h = m["holdout_candidate"]
    hold = _load("vn/holdout/result.json")
    res = (
        f"holdout active Sharpe net {_fmt(hold['metrics']['active_net'].get('sr_ann'))}"
        f"{_flag(hold)}"
        if hold
        else "holdout: TBD (waits for the learner's written prediction)"
    )
    out += [
        "",
        f"Holdout candidate by the pre-registered rule: {_cell(h['variant'])} (dev DSR "
        f"{_fmt(h['dsr_dev'], 3)}; dev {'supports' if h['dev_supports'] else 'does not support'} "
        f"it); {res}.",
    ]
    return out


def _vn_block() -> list[str]:
    d = _load("vn/study.json")
    head = ["", "### Side project 1: momentum and reversal on HOSE (Vietnam), data < 2024-01", ""]
    if not d:
        return head + ["TBD (run `python -m quantlab.pipeline vn-data` then `vn-study`)."]
    m = d["metrics"]
    q = m["data_quality"]
    out = head + [
        f"Pre-registered in [`preregistration-vn.md`](docs/research/preregistration-vn.md)"
        f"{_flag(d)}. Point-in-time HOSE universe from the exchange recorded on each day "
        f"({q['codes_ever_on_hose']} codes ever on HOSE, {q['codes_left_hose_before_end']} left "
        "before the end). Execution one session after formation; buys are not filled at the "
        "ceiling price, sells not at the floor price.",
        "",
        "| Signal | IC mean | IC t (NW) | Q5-Q1 gross Sharpe (theoretical, no shorting) |",
        "|---|---|---|---|",
    ]
    for s_, v in m["signals"].items():
        ls = v["q5_minus_q1_gross"]
        out.append(
            f"| {s_} | {_fmt(v.get('ic_mean'), 3)} | {_fmt(v.get('ic_t_nw'))} | "
            f"{_fmt(ls.get('sr_ann'))} |"
        )
    out += [
        "",
        "Long-only top quintile vs the equal-weight universe (net of commission, sell tax and "
        f"spread). DSR uses {_fmt(m['dsr_inputs']['n_trials_effective'], 1)} effective trials "
        f"out of {m['dsr_inputs']['n_trials_raw']}.",
        "",
        "| Variant | Active Sharpe net | 95% CI | DSR | Active Sharpe gross | Turnover/mo | Cash |",
        "|---|---|---|---|---|---|---|",
    ]
    for k, v in m["portfolios"].items():
        a, g = v["active_net"], v["active_gross"]
        ci = a.get("sr_ann_ci95", [None, None])
        star = " **(primary)**" if k == m["primary"]["variant"] else ""
        out.append(
            f"| {_cell(k)}{star} | {_fmt(a.get('sr_ann'))} | [{_fmt(ci[0])}, {_fmt(ci[1])}] | "
            f"{_fmt(a.get('dsr'), 3)} | {_fmt(g.get('sr_ann'))} | "
            f"{_fmt(v['turnover_monthly'], 0, pct=True)} | {_fmt(v['mean_cash'], 1, pct=True)} |"
        )
    sens = m.get("sensitivity", {})
    out += _vn_phase2_rows()
    if sens:
        out += ["", "| Sensitivity (primary unless named) | Active Sharpe net |", "|---|---|"]
        out += [f"| {_cell(k)} | {_fmt(v.get('sr_ann'))} |" for k, v in sens.items()]
    return out


def block() -> str:
    lines = [
        START,
        "",
        "_Generated by `python -m quantlab.pipeline report`. Do not edit by hand._",
        "",
    ]
    u = _load("data_quality/universe.json")
    c = _load("data_quality/coverage.json")
    lines += ["### Data quality", "", "| Metric | Value |", "|---|---|"]
    if u:
        m = u["metrics"]
        lines += [
            f"| Universe | S&P 500 point-in-time, {m['first_snapshot']} to {m['last_snapshot']}, "
            f"{m['n_unique_tickers']} tickers, {m['n_intervals']} membership spells{_flag(u)} |",
            f"| Members per snapshot | {m['snapshot_size_min']} to {m['snapshot_size_max']} |",
            f"| Cross-check vs source intervals | "
            f"{m['cross_check_vs_published_intervals'].get('match', 0)}/{m['n_intervals']} match |",
        ]
    if c:
        m = c["metrics"]
        cy = m["coverage_by_year"]
        lines += [
            f"| Member-months with a usable price series | "
            f"{_fmt(m['member_month_coverage'], 1, pct=True)}{_flag(c)} |",
            f"| Coverage 1996 / 2005 / 2015 / 2024 | {_fmt(cy.get('1996'), 1, pct=True)} / "
            f"{_fmt(cy.get('2005'), 1, pct=True)} / {_fmt(cy.get('2015'), 1, pct=True)} / "
            f"{_fmt(cy.get('2024'), 1, pct=True)} |",
            f"| Main sample start (coverage >= {m['min_coverage_rule']:.0%} rule) | "
            f"{m['research_start_year']} |",
            f"| Spells recovered by ticker-rename chaining | "
            f"{m['spells_recovered_by_rename_chaining']} |",
        ]
    else:
        lines.append("| Member-months with a usable price series | TBD |")
    lines += ["", "### Results", ""]
    rows = [
        ("Dev OOS (walk-forward, main sample)", "backtest/main_price_ridge_opt.json"),
        ("Holdout (run once)", "holdout/result.json"),
    ]
    lines += [
        "| Sample | AUM | Sharpe gross (ann.) | Sharpe net (ann.) | 95% CI net | DSR net | "
        "FF5+UMD alpha t | Turnover/mo |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, rel in rows:
        d = _load(rel)
        if not d:
            lines.append(f"| {label} | TBD | TBD | TBD | TBD | TBD | TBD | TBD |")
            continue
        for aum, r in d["metrics"]["by_aum"].items():
            ci = r["net"]["sr_ann_ci95"]
            lines.append(
                f"| {label}{_flag(d)} | ${float(aum) / 1e6:,.0f}M | {_fmt(r['gross']['sr_ann'])} | "
                f"{_fmt(r['net']['sr_ann'])} | [{_fmt(ci[0])}, {_fmt(ci[1])}] | "
                f"{_fmt(r['net']['dsr'])} | {_fmt(r['ff_alpha_net']['alpha_t'])} | "
                f"{_fmt(r['turnover_monthly'], 1, pct=True)} |"
            )
    lines += _a0_block()
    lines += _vn_block()
    lines += ["", END]
    return "\n".join(lines)


def render(readme: Path = ROOT / "README.md") -> str:
    text = readme.read_text("utf-8")
    new = block()
    if START in text and END in text:
        pre, rest = text.split(START, 1)
        _, post = rest.split(END, 1)
        text = pre + new + post
    else:
        text = text.rstrip() + "\n\n" + new + "\n"
    readme.write_text(text, "utf-8", newline="\n")
    return new
