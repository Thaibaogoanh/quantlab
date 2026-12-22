import datetime as dt

import pytest

from quantlab.data.french import parse_french_csv

MONTHLY = """This file was created by CMPT_ME_BEME_OP_INV_RETS using the 202410 CRSP database.
The 1-month TBill return is from Ibbotson and Associates Inc.

,Mkt-RF,SMB,HML,RMW,CMA,RF
196307,   -0.39,   -0.48,   -0.81,    0.64,   -1.15,    0.27
196308,    5.07,   -0.80,    1.70,    0.40,   -0.38,    0.25
196312,    1.00,  -99.99,    0.00,    0.00,    0.00,    0.29

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
1964,   10.0,    1.0,    2.0,    3.0,    4.0,    3.5
"""


def test_monthly_first_block_only_month_end_and_percent():
    df = parse_french_csv(MONTHLY, "M")
    assert df.height == 3  # annual block not mixed in
    assert df["date"].to_list() == [
        dt.date(1963, 7, 31),
        dt.date(1963, 8, 31),
        dt.date(1963, 12, 31),
    ]
    assert df["Mkt_RF"][1] == pytest.approx(0.0507)
    assert df["SMB"][2] is None  # -99.99 missing code


def test_daily_keys():
    text = "x\n\n,Mom   \n19630701,   0.10\n19630702,  -0.20\n\nCopyright 2024\n"
    df = parse_french_csv(text, "D")
    assert df.columns == ["date", "Mom"]
    assert df["date"].to_list() == [dt.date(1963, 7, 1), dt.date(1963, 7, 2)]
    assert df["Mom"].to_list() == pytest.approx([0.001, -0.002])
