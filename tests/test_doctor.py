from quantlab import doctor

LOG = """# Holdout log

| Lần | Ngày | Commit đã freeze | Dự đoán trước (SR net/năm, khoảng) | Kết quả | Ghi chú |
|---|---|---|---|---|---|
{main}

## HOSE holdout

| Lần | Ngày | Commit đã freeze | Dự đoán trước của người học | Kết quả | Ghi chú |
|---|---|---|---|---|---|
{hose}
"""


def test_env_checks_missing_placeholder_and_valid():
    missing = doctor.env_checks({})
    assert [c.ok for c in missing] == [False, False]
    placeholder = doctor.env_checks(
        {"TIINGO_API_KEY": "x", "SEC_USER_AGENT": doctor.PLACEHOLDER_UA}
    )
    assert [c.ok for c in placeholder] == [True, False]
    ok = doctor.env_checks({"TIINGO_API_KEY": "abc123", "SEC_USER_AGENT": "A B a@b.org"})
    assert all(c.ok for c in ok)


def test_env_checks_never_echo_secret_values():
    secret = "SUPERSECRETKEY123"
    ua = "Jane Doe jane@example.org"
    for c in doctor.env_checks({"TIINGO_API_KEY": secret, "SEC_USER_AGENT": ua}):
        assert secret not in c.detail and "jane@" not in c.detail


def test_holdout_predictions_per_section():
    empty = LOG.format(main="", hose="")
    assert doctor.holdout_predictions(empty) == {"main": False, "hose": False}
    row = "| 1 | 2027-01-02 | abc1234 | -0.3 [-1.0, 0.4] | | |"
    hose_only = LOG.format(main="", hose=row)
    assert doctor.holdout_predictions(hose_only) == {"main": False, "hose": True}
    # a row with an empty prediction cell does not count
    blank = "| 1 | 2027-01-02 | abc1234 |  | | |"
    assert doctor.holdout_predictions(LOG.format(main=blank, hose="")) == {
        "main": False,
        "hose": False,
    }


def test_question_counts():
    text = "1. a?\n   > Trả lời:\n2. b?\n   > Trả lời: vì purge\n3. c?\n    > Trả lời:   \n"
    assert doctor.question_counts(text) == (2, 3)


def test_next_step_is_first_failing_check():
    checks = [
        doctor.Check("a", True, "", "cmd-a"),
        doctor.Check("b", False, "", "cmd-b"),
        doctor.Check("c", False, "", "cmd-c"),
    ]
    assert doctor.next_step(checks).next == "cmd-b"
    assert doctor.next_step([doctor.Check("a", True, "", "x")]) is None
