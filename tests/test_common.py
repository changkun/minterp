"""Where a script finds the result of an earlier step."""
from minterp import common


def test_your_own_result_comes_before_the_record(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RESULTS", str(tmp_path))
    record = "runs/patch/patch-seed0.json"
    assert common.recorded(record) == record  # nothing of your own yet
    common.save(record, {"mine": 1})
    assert common.recorded(record) == str(tmp_path / "patch" / "patch-seed0.json")
