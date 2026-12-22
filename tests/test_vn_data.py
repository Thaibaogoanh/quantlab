import requests

from quantlab.vn.data import VNDClient, fetch_all, parse_listings, parse_prices


class FakeResp:
    def __init__(self, status, data=None):
        self.status_code = status
        self._data = data or []

    def json(self):
        return {"data": self._data}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, params))
        return self.responses.pop(0)


ROW = {
    "code": "AAA",
    "date": "2020-01-02",
    "time": "15:00:00",
    "floor": "HOSE",
    "basicPrice": 10.0,
    "ceilingPrice": 10.7,
    "floorPrice": 9.3,
    "open": 10.0,
    "high": 10.7,
    "low": 10.0,
    "close": 10.7,
    "adOpen": 5.0,
    "adHigh": 5.35,
    "adLow": 5.0,
    "adClose": 5.35,
    "nmVolume": 1000.0,
    "nmValue": 1.07e7,
    "ptVolume": 0.0,
    "ptValue": 0.0,
}


def _clock():
    t = [0.0]
    slept = []

    def clock():
        return t[0]

    def sleep(s):
        slept.append(s)
        t[0] += s

    return clock, sleep, slept


def test_client_spaces_requests_and_sends_generic_ua():
    clock, sleep, slept = _clock()
    s = FakeSession([FakeResp(200, [ROW]), FakeResp(200, [ROW])])
    c = VNDClient(session=s, min_interval=1.0, clock=clock, sleep=sleep)
    c.prices("AAA")
    c.prices("AAA")
    assert slept == [1.0]
    assert "quantlab-research" in s.headers["User-Agent"]
    assert "@" not in s.headers["User-Agent"]
    assert "code:AAA~date:gte:2013-01-01" in s.calls[0][1]["q"]


def test_client_retries_on_429():
    clock, sleep, _ = _clock()
    s = FakeSession([FakeResp(429), FakeResp(200, [ROW])])
    df = VNDClient(session=s, clock=clock, sleep=sleep).prices("AAA")
    assert df.height == 1


def test_parse_prices_dedups_and_types():
    df = parse_prices([ROW, ROW, {**ROW, "date": "2020-01-03"}])
    assert df.height == 2
    assert df["date"].is_sorted()
    assert df.schema["close"].is_float()


def test_parse_listings_handles_missing_delisted_column():
    df = parse_listings(
        [
            {
                "code": "B",
                "floor": "HOSE",
                "status": "listed",
                "companyName": "x",
                "listedDate": "2010-01-01",
            }
        ]
    )
    assert df["delistedDate"].null_count() == 1


def test_fetch_all_resumes_and_retries_errors(tmp_path):
    clock, sleep, _ = _clock()

    class Boom(FakeSession):
        def get(self, url, params=None, timeout=None):
            if "BAD" in params["q"]:
                raise requests.ConnectionError("x")
            return super().get(url, params, timeout)

    s = Boom([FakeResp(200, [ROW]), FakeResp(200, []), FakeResp(200, [ROW])])
    c = VNDClient(session=s, clock=clock, sleep=sleep, min_interval=0)
    log = tmp_path / "log.csv"
    st = fetch_all(["AAA", "EMPTY", "BAD"], c, out_dir=tmp_path, log=log)
    assert st == {"ok": 1, "empty": 1, "error": 1, "skipped": 0}
    st2 = fetch_all(["AAA", "EMPTY", "BAD", "CCC"], c, out_dir=tmp_path, log=log)
    assert st2["skipped"] == 2 and st2["error"] == 1 and st2["ok"] == 1
    assert (tmp_path / "CCC.parquet").exists()
