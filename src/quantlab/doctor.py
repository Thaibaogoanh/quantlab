"""Read-only checklist: what is still missing and which command comes next.

`uv run python -m quantlab.doctor` reads `.env`, data/processed, results/ and the research logs.
It downloads nothing, writes nothing and never prints secret values (only "set" / "missing").
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass

from dotenv import dotenv_values

from quantlab.config import ROOT

PLACEHOLDER_UA = "Your Name your-email@example.com"
RUN = "uv run python -m quantlab.pipeline"


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    next: str


def env_checks(env: dict) -> list[Check]:
    key = (env.get("TIINGO_API_KEY") or "").strip()
    ua = (env.get("SEC_USER_AGENT") or "").strip().strip('"')
    ua_ok = bool(ua) and ua != PLACEHOLDER_UA and "@" in ua and " " in ua
    if not ua:
        ua_detail = "missing"
    elif ua == PLACEHOLDER_UA:
        ua_detail = "still the .env.example placeholder"
    elif not ua_ok:
        ua_detail = 'set, but SEC wants "Name email" (a space and an @)'
    else:
        ua_detail = "set"
    return [
        Check("TIINGO_API_KEY in .env", bool(key), "set" if key else "missing",
              "copy .env.example to .env, paste your free Tiingo key"),
        Check("SEC_USER_AGENT in .env", ua_ok, ua_detail,
              'put your own "Name email" in .env (SEC fair-access rule)'),
    ]  # fmt: skip


def _table_rows(section: str) -> list[list[str]]:
    rows = []
    for line in section.splitlines():
        s = line.strip()
        if not s.startswith("|") or re.fullmatch(r"\|[\s\-|:]+\|", s):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if cells and cells[0] in ("Lần", "Lan"):
            continue
        rows.append(cells)
    return rows


def holdout_predictions(log_text: str) -> dict[str, bool]:
    """True per section if some row has a non-empty prediction cell (4th column)."""
    main, _, hose = log_text.partition("## HOSE holdout")

    def has(section: str) -> bool:
        return any(len(r) > 3 and r[3] for r in _table_rows(section))

    return {"main": has(main), "hose": has(hose)}


def question_counts(text: str) -> tuple[int, int]:
    """(unanswered, total) over the `> Trả lời:` lines of questions.md."""
    answers = re.findall(r"^\s*> Trả lời:(.*)$", text, flags=re.M)
    return sum(1 for a in answers if not a.strip()), len(answers)


def next_step(checks: list[Check]) -> Check | None:
    return next((c for c in checks if not c.ok), None)


def _exists(rel: str, name: str, cmd: str) -> Check:
    ok = (ROOT / rel).exists()
    return Check(name, ok, rel if ok else f"no {rel}", cmd)


def _master_check() -> Check:
    import polars as pl

    p = ROOT / "data/processed/security_master.parquet"
    if not p.exists():
        return Check("security master", False, "missing", f"{RUN} master")
    has_cik = "cik" in pl.read_parquet_schema(p)
    return Check("security master with CIK", has_cik,
                 "has cik" if has_cik else "built without SEC_USER_AGENT (no cik column)",
                 f"{RUN} master")  # fmt: skip


def _prices_check() -> Check:
    import polars as pl

    from quantlab.data import tiingo

    p = ROOT / "data/processed/security_master.parquet"
    need = 0
    if p.exists():
        m = pl.read_parquet(p, columns=["symbol", "price_status"])
        need = m.filter(pl.col("price_status").is_in(["covered", "ends_early"]))[
            "symbol"
        ].n_unique()
    have = len(list(tiingo.PRICE_DIR.glob("*.parquet"))) if tiingo.PRICE_DIR.exists() else 0
    ok = need > 0 and have >= need
    return Check("Tiingo prices", ok, f"{have}/{need} symbols cached",
                 f"{RUN} prices   (resumable; free tier ~50/h, 1000/day)")  # fmt: skip


def collect(env: dict) -> tuple[list[Check], list[Check], tuple[int, int]]:
    log = (ROOT / "docs/research/holdout-log.md").read_text("utf-8")
    pred = holdout_predictions(log)
    main = [
        *env_checks(env),
        _exists("data/processed/universe_intervals.parquet", "PIT universe", f"{RUN} universe"),
        _master_check(),
        _prices_check(),
        _exists("data/processed/facts.parquet", "EDGAR facts", f"{RUN} edgar"),
        _exists("data/processed/panel_dev.parquet", "dev panel", f"{RUN} panel"),
        _exists("results/ic/main/summary.json", "IC study",
                f'{RUN} ic --prediction "<your guess first>"'),
        _exists("results/cv/main_price.json", "walk-forward CV",
                f'{RUN} cv --prediction "<your guess first>"'),
        Check("backtest", any((ROOT / "results/backtest").glob("*.json")), "results/backtest/",
              f'{RUN} backtest --prediction "<your guess first>"'),
        Check("main holdout prediction", pred["main"], "docs/research/holdout-log.md",
              "freeze config, write your prediction + commit in holdout-log.md"),
        _exists("results/holdout/result.json", "main holdout (once)",
                f"QUANTLAB_UNSEAL_HOLDOUT=... {RUN} holdout"),
    ]  # fmt: skip
    side = [
        _exists("results/osap/a0_study.json", "A0 (OSAP)", f"{RUN} anomalies"),
        _exists("results/vn/phase2.json", "HOSE dev", f"{RUN} vn-phase2"),
        Check("HOSE holdout prediction", pred["hose"], "docs/research/holdout-log.md",
              "write your prediction in the HOSE table, commit"),
        _exists("results/vn/holdout/result.json", "HOSE holdout (once)",
                f"QUANTLAB_UNSEAL_HOLDOUT=... {RUN} vn-holdout"),
        _exists("results/statarb/al_pca.json", "Avellaneda-Lee",
                f'{RUN} statarb --prediction "<your guess first>"  (needs prices)'),
    ]  # fmt: skip
    q = question_counts((ROOT / "docs/reference/questions.md").read_text("utf-8"))
    return main, side, q


def _print(title: str, checks: list[Check]) -> None:
    print(f"\n{title}")
    for c in checks:
        print(f"  [{'x' if c.ok else ' '}] {c.name:<28} {c.detail}")
    n = next_step(checks)
    print(f"  next: {n.next}" if n else "  next: done")


def main() -> None:
    keys = ("TIINGO_API_KEY", "SEC_USER_AGENT")
    env = {**dotenv_values(ROOT / ".env"), **{k: os.environ[k] for k in keys if k in os.environ}}
    main_checks, side, (open_q, total_q) = collect(env)
    _print("Main study (US long-short)", main_checks)
    _print("Side studies", side)
    print(f"\nQuestions: {open_q}/{total_q} unanswered in docs/reference/questions.md")
    sys.exit(0)


if __name__ == "__main__":
    main()
