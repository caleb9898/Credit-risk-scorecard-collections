"""Known-answer tests for the comparison of saved metrics with a rerun in a clean clone."""

import json
import subprocess

import pytest

from creditrisk.governance import reproducibility
from creditrisk.governance.reproducibility import compare_folders, differences, visible_changes


def write(folder, name, metrics, sha):
    folder.mkdir(exist_ok=True)
    provenance = {"git_sha": sha, "library_versions": {}}
    payload = {"metrics": metrics, "provenance": provenance}
    (folder / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")


def test_equal_metrics_have_no_differences():
    metrics = {"auc": 0.7, "bands": [{"n": 1, "name": "a"}], "missing": None}
    assert differences(metrics, json.loads(json.dumps(metrics))) == []


def test_differences_name_the_path_and_the_relative_size():
    found = differences({"a": {"b": [1.0, 2.0]}}, {"a": {"b": [1.0, 2.2]}})
    assert [d["path"] for d in found] == ["a.b[1]"]
    assert found[0]["rel_diff"] == pytest.approx(0.1)


def test_keys_lengths_and_types_count_as_differences():
    assert len(differences({"a": 1}, {"b": 1})) == 2  # one key missing, one key new
    assert differences([1, 2], [1])[0]["rel_diff"] is None
    assert differences({"a": True}, {"a": 1})  # a flag is not a number
    assert differences({"a": "x"}, {"a": "y"})[0]["rel_diff"] is None
    assert differences({"a": 0.0}, {"a": 0.1})[0]["rel_diff"] is None  # no relative scale


def test_provenance_is_ignored_but_tells_which_files_were_rerun(tmp_path):
    saved, rerun = tmp_path / "saved", tmp_path / "rerun"
    write(saved, "same", {"x": 1}, "old")
    write(rerun, "same", {"x": 1}, "head")
    write(saved, "changed", {"x": 1}, "old")
    write(rerun, "changed", {"x": 2}, "head")
    write(saved, "untouched", {"x": 1}, "old")
    write(rerun, "untouched", {"x": 1}, "old")
    result = compare_folders(saved, rerun, rerun_sha="head")
    assert result["same"] == {"rerun": True, "identical": True, "n_differences": 0}
    assert result["changed"]["n_differences"] == 1
    assert not result["changed"]["identical"]
    assert result["changed"]["max_abs_diff_up_to_1"] == 1
    assert result["changed"]["changed_sections"] == ["x"]
    assert result["untouched"] == {"rerun": False, "identical": True, "n_differences": 0}


def test_folders_must_hold_the_same_files(tmp_path):
    saved, rerun = tmp_path / "saved", tmp_path / "rerun"
    write(saved, "a", {}, "s")
    write(rerun, "b", {}, "s")
    with pytest.raises(ValueError, match="different files"):
        compare_folders(saved, rerun, rerun_sha="s")


def test_visible_changes_leave_rounding_noise_out():
    saved = {"auc": 0.71774, "psi": 0.0907, "loss": 1000.0, "cost": 1000.0, "name": "a"}
    rerun = {"auc": 0.71775, "psi": 0.0940, "loss": 1000.5, "cost": 1002.0, "name": "b"}
    visible = visible_changes(differences(saved, rerun))
    assert [d["path"] for d in visible] == ["cost", "name", "psi"]
    assert (visible[2]["saved"], visible[2]["rerun"]) == (0.0907, 0.0940)


@pytest.fixture
def clone(tmp_path, monkeypatch):
    """A saved metrics folder, a clone at commit "head" and an evidence file, all temporary."""
    write(tmp_path / "saved", "a", {"x": 1}, "old")
    (tmp_path / "clone" / "reports").mkdir(parents=True)
    monkeypatch.setattr(reproducibility, "METRICS_DIR", tmp_path / "saved")
    monkeypatch.setattr(reproducibility, "EVIDENCE_FILE", tmp_path / "evidence.json")
    head = subprocess.CompletedProcess([], 0, stdout="head\n")
    monkeypatch.setattr(reproducibility.subprocess, "run", lambda *args, **kwargs: head)
    return tmp_path / "clone"


def test_a_clone_where_nothing_was_rerun_is_not_a_success(clone):
    write(clone / "reports" / "metrics", "a", {"x": 1}, "old")
    with pytest.raises(ValueError, match="nothing was checked"):
        reproducibility.main([str(clone), "exact"])
    assert not reproducibility.EVIDENCE_FILE.exists()


def test_each_kind_of_clone_keeps_its_own_evidence(clone):
    write(clone / "reports" / "metrics", "a", {"x": 2}, "head")
    assert reproducibility.main([str(clone), "latest"]) == 1  # a metric differs
    write(clone / "reports" / "metrics", "a", {"x": 1}, "head")
    assert reproducibility.main([str(clone), "exact"]) == 0
    evidence = json.loads(reproducibility.EVIDENCE_FILE.read_text(encoding="utf-8"))
    assert evidence["latest"]["n_rerun_identical"] == 0
    assert evidence["exact"]["n_rerun_identical"] == 1
