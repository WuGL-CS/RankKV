"""Offline checks for the published example, control selectors and benchmark flags."""

from pathlib import Path

import numpy as np
import pytest

from criticalkv_policy import critical_selection
from fixed_lambda_policy import fixed_selection
from matrix_common import ARMS, ROOT, read, sha
from run_matrix_arm import command
from transfer.longbench_guard_on.core import production_evidence


def test_summarization_example():
    job = read(Path(__file__).with_name("qmsum_example.json"))
    ids = ROOT / job["ids_file"]
    assert len(set(ids.read_text().splitlines())) == job["n"]
    assert sha(ids) == job["source_sha256"][job["ids_file"]]
    for arm in ARMS:
        args = command(dict(job, arm=arm), "0")
        version = args[args.index("--adaptive-guard-version") + 1]
        if arm == "g4":
            assert version == "2"
            assert args[args.index("--decode-guard-tau-mode") + 1] == "length"
            assert Path(args[args.index("--gini-bins-json") + 1]).is_file()
        else:
            assert version == "1"
            assert "--decode-guard-tau-mode" not in args
    with pytest.raises(ValueError, match="Unknown comparison arm"):
        command(dict(job, arm="unknown"), "0")


def test_control_selection():
    attention = np.arange(1, 25, dtype=float)
    value = attention[::-1]
    fixed, fixed_stats = fixed_selection(attention, value, 10, 2, 3, 0.1)
    critical, critical_stats = critical_selection(attention, value, 10, 2, 3, 0.5)
    for mask in (fixed, critical):
        assert mask.sum() == 10
        assert mask[:2].all() and mask[-3:].all()
    assert fixed_stats["floor_enforced"] is False
    assert critical_stats["solver_calls"] == 0


def test_transfer_guard_configuration():
    details = production_evidence(ROOT)
    assert details["guard"]["tau_mode"] == "length"
    assert details["guard"]["version"] == 2


def test_ruler_reference_semantics(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parent / "transfer"))
    from benchmark_scoring import aggregate_ruler, score

    qa = dict(benchmark="ruler", ruler_task="qa_2", answers=["red", "crimson"])
    retrieval = dict(benchmark="ruler", ruler_task="niah_multivalue", answers=["red", "green", "blue"])
    assert score(qa, "red") == 1
    assert score(retrieval, "red") == 1 / 3
    assert aggregate_ruler("niah_multivalue", ["red"], [retrieval["answers"]]) == 33.33


def test_longbench_scorer_isolates_sibling_imports(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from transfer import longbench_common

    (tmp_path / "metrics.py").write_text("marker = 'official'\n")
    (tmp_path / "eval.py").write_text("from metrics import marker\n")
    monkeypatch.setattr(longbench_common, "VENDOR", tmp_path)
    previous = ModuleType("metrics")
    monkeypatch.setitem(sys.modules, "metrics", previous)
    before = list(sys.path)
    assert longbench_common._load_scorer().marker == "official"
    assert sys.modules["metrics"] is previous
    assert sys.path == before
