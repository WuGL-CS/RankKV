import json
import zipfile

import pytest

from data import longbench
from scripts.run_headroom import _filter_samples_by_ids, _load_sample_ids_file


def test_longbench_local_jsonl(monkeypatch, tmp_path):
    monkeypatch.setenv("RANKKV_LONGBENCH_DIR", str(tmp_path))
    sample = {"_id": "q1", "input": "Who?", "context": "Alice", "answers": ["Alice"]}
    (tmp_path / "qmsum.jsonl").write_text(json.dumps(sample) + "\n")
    assert longbench.load_longbench_samples(n=1, dataset_name="qmsum") == [sample]
    with pytest.raises(FileNotFoundError):
        longbench.load_longbench_dataset("gov_report")


def test_longbench_zip(monkeypatch, tmp_path):
    monkeypatch.delenv("RANKKV_LONGBENCH_DIR", raising=False)
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("data/qmsum.jsonl", '{"_id":"one"}\n{"_id":"two"}\n')
    monkeypatch.setattr(longbench, "hf_hub_download", lambda **kwargs: archive)
    assert longbench.load_longbench_dataset("qmsum") == [{"_id": "one"}, {"_id": "two"}]


def test_sample_list_must_exist_and_be_unique(tmp_path):
    path = tmp_path / "subset.txt"
    with pytest.raises(FileNotFoundError):
        _load_sample_ids_file(path)
    for content in ["", "   ", "one\n one \n"]:
        path.write_text(content)
        with pytest.raises(ValueError):
            _load_sample_ids_file(path)


def test_membership_preserves_dataset_order_and_fails_on_unmatched_ids():
    rows = [{"_id": "one"}, {"_id": "two"}, {"_id": "three"}]
    assert _filter_samples_by_ids(rows, ["three", "one"]) == [rows[0], rows[2]]
    with pytest.raises(ValueError, match="missing"):
        _filter_samples_by_ids(rows, ["one", "missing"])
    with pytest.raises(ValueError, match="Duplicate"):
        _filter_samples_by_ids(rows + [rows[0]], ["one", "two"])
