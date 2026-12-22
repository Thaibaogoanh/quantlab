"""Pre-registered signal list (docs/research/preregistration.md is generated from this).

sign: expected direction from the original literature (+1 = high value -> high future return).
Signals are multiplied by sign before combination, so every input is "higher = better".
osap: closest Open Source Asset Pricing acronym, for the replication check against OSAP
long-short returns; all 24 names verified against OSAP SignalDoc (release 2026.10).
Known deliberate difference: beta_252 uses -1 (betting-against-beta, Frazzini & Pedersen 2014)
while OSAP's Beta (Fama & MacBeth 1973) uses +1; the replication check aligns signs.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Signal:
    name: str
    family: str
    tier: str  # "price" (1997+) or "fund" (XBRL, ~2010+)
    sign: int
    osap: str
    paper: str
    verify: bool = True
    role: str = "predictor"  # "predictor" | "negative_control" (expected ~0 IC; strong IC = bug)


SIGNALS: list[Signal] = [
    Signal("mom_12_1", "momentum", "price", +1, "Mom12m", "Jegadeesh & Titman 1993"),
    Signal("mom_6_1", "momentum", "price", +1, "Mom6m", "Jegadeesh & Titman 1993"),
    Signal("strev_1", "reversal", "price", -1, "STreversal", "Jegadeesh 1990"),
    Signal("season", "seasonality", "price", +1, "MomSeason", "Heston & Sadka 2008"),
    Signal("high52", "momentum", "price", +1, "High52", "George & Hwang 2004"),
    Signal("maxret_21", "lottery", "price", -1, "MaxRet", "Bali, Cakici & Whitelaw 2011"),
    Signal("vol_63", "risk", "price", -1, "RealizedVol", "Ang et al. 2006"),
    Signal("idiovol_252", "risk", "price", -1, "IdioVol3F", "Ang et al. 2006"),
    Signal("beta_252", "risk", "price", -1, "Beta", "Frazzini & Pedersen 2014 (BAB)"),
    Signal("amihud", "liquidity", "price", +1, "Illiquidity", "Amihud 2002"),
    Signal(
        "log_dvol_21", "liquidity", "price", -1, "DolVol", "Brennan, Chordia & Subrahmanyam 1998"
    ),
    Signal("size", "size", "fund", -1, "Size", "Banz 1981"),
    Signal("bm", "value", "fund", +1, "BM", "Rosenberg, Reid & Lanstein 1985"),
    Signal("ep", "value", "fund", +1, "EP", "Basu 1977"),
    Signal("sp", "value", "fund", +1, "SP", "Barbee, Mukherji & Raines 1996"),
    Signal("cfp", "value", "fund", +1, "CF", "Lakonishok, Shleifer & Vishny 1994"),
    Signal("gp", "profitability", "fund", +1, "GP", "Novy-Marx 2013"),
    Signal("roe", "profitability", "fund", +1, "RoE", "Haugen & Baker 1996"),
    Signal("opprof", "profitability", "fund", +1, "OperProf", "Fama & French 2015"),
    Signal("agr", "investment", "fund", -1, "AssetGrowth", "Cooper, Gulen & Schill 2008"),
    Signal("accruals", "accruals", "fund", -1, "Accruals", "Sloan 1996"),
    Signal("lev", "leverage", "fund", +1, "Leverage", "Bhandari 1988"),
    Signal(
        "sgr",
        "investment",
        "fund",
        -1,
        "sgr",
        "Lakonishok, Shleifer & Vishny 1994",
        role="negative_control",
    ),  # OSAP classifies sgr as a Placebo
    Signal("nsi", "issuance", "fund", -1, "ShareIss1Y", "Pontiff & Woodgate 2008"),
]

BY_NAME = {s.name: s for s in SIGNALS}
PRICE = [s.name for s in SIGNALS if s.tier == "price"]
FUND = [s.name for s in SIGNALS if s.tier == "fund"]
