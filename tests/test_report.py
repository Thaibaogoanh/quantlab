from quantlab.report import readme


def test_missing_results_render_as_tbd(tmp_path, monkeypatch):
    monkeypatch.setattr(readme, "RESULTS", tmp_path)
    md = tmp_path / "README.md"
    body = "# x\n\n<!-- results:start -->\nSTALE_BLOCK\n<!-- results:end -->\ntail\n"
    md.write_text(body, "utf-8")
    out = readme.render(md)
    text = md.read_text("utf-8")
    assert "STALE_BLOCK" not in text and text.endswith("tail\n")
    assert "| Holdout (run once) | TBD |" in out


def test_a0_block_tbd_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(readme, "RESULTS", tmp_path)
    assert any("TBD" in line for line in readme._a0_block())


def test_vn_block_tbd_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(readme, "RESULTS", tmp_path)
    assert any("TBD" in line for line in readme._vn_block())


def test_cell_escapes_pipe():
    assert "|" not in readme._cell("strev_1|limit|top100")
