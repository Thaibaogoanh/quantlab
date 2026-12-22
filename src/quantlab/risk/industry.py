"""Fama-French 12 industries from the official Siccodes12 definition file (Ken French library).

Format: header line "<id> <short> <long name>", then indented "SSSS-EEEE" ranges, blank line.
The last industry (Other) has no ranges: it is the catch-all for every SIC not listed.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

import polars as pl

from quantlab.data.fetch import RawFile
from quantlab.data.french import BASE

SICCODES12 = RawFile("french", "Siccodes12.zip", BASE + "Siccodes12.zip")


def parse_siccodes(text: str) -> tuple[list[tuple[int, int, str]], str]:
    ranges, current, names = [], None, []
    for line in text.replace("\r", "").splitlines():
        if m := re.match(r"^\s*(\d+)\s+(\w+)\s", line):
            current = m.group(2)
            names.append(current)
        elif m := re.match(r"^\s+(\d{4})-(\d{4})", line):
            ranges.append((int(m.group(1)), int(m.group(2)), current))
    listed = {r[2] for r in ranges}
    catch_all = [n for n in names if n not in listed]
    if len(catch_all) != 1:
        raise ValueError(f"expected exactly one catch-all industry, got {catch_all}")
    return ranges, catch_all[0]


def load_ff12(path: Path) -> tuple[list[tuple[int, int, str]], str]:
    with zipfile.ZipFile(path) as z:
        (name,) = [n for n in z.namelist() if n.lower().endswith(".txt")]
        return parse_siccodes(z.read(name).decode("latin-1"))


def sic_to_industry(sic: pl.Expr, ranges: list[tuple[int, int, str]], other: str) -> pl.Expr:
    expr = pl.when(sic.is_null()).then(pl.lit(None, pl.Utf8))
    for lo, hi, name in ranges:
        expr = expr.when(sic.is_between(lo, hi)).then(pl.lit(name))
    return expr.otherwise(pl.lit(other))
