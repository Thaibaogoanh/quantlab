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
