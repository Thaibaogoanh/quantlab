from quantlab.data import fetch
from quantlab.data.fetch import RawFile


def test_manifest_idempotent_and_verify(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch, "RAW", tmp_path / "raw")
    monkeypatch.setattr(fetch, "SNAPSHOTS", tmp_path / "snap")
    rf = RawFile("src", "a.txt", "http://example.invalid/a.txt")
    rf.path.parent.mkdir(parents=True)
    rf.path.write_bytes(b"hello")
    out = fetch.write_manifest("s1", [rf])
    first = out.read_text()
    fetch.write_manifest("s1", [rf])
    assert out.read_text() == first  # same bytes -> file untouched
    assert fetch.verify_manifest("s1") == []
    rf.path.write_bytes(b"tampered")
    assert fetch.verify_manifest("s1") == ["src/a.txt"]
