"""Check the public runner configuration without loading weights or calling CUDA."""

import sys

import pytest
import torch

from scripts import run_headroom as runner


@pytest.mark.parametrize("error, exit_code", [("", 0), ("failed row", 1)])
def test_guard_and_exit_status(monkeypatch, error, exit_code):
    ids_file = runner.ROOT / "assets/subsets/qmsum_expansion_protocol_smoke3_seed42.txt"
    samples = [{"_id": sid} for sid in ids_file.read_text().split()]
    monkeypatch.setattr(sys, "argv", [
        "run_headroom.py", "--dataset", "qmsum", "--sample-ids-file", str(ids_file),
        "--n-samples", "3", "--strategies", "rankkv_dynamic_per_layer",
        "--adaptive-guard-version", "2", "--decode-guard-tau-mode", "length",
        "--model-path", "test-checkpoint", "--torch-dtype", "float16", "--no-wandb",
    ])
    monkeypatch.setattr(runner, "load_longbench_dataset", lambda dataset_name: samples)
    monkeypatch.setattr(runner, "_log_cuda_device", lambda: None)
    monkeypatch.setattr(runner, "_release_cuda_memory", lambda: None)

    def fake_load(path, **kwargs):
        assert path == "test-checkpoint"
        assert kwargs["dtype"] == torch.float16
        assert kwargs["attn_implementation"] == "eager"
        return object(), object()

    def fake_run(**kwargs):
        assert kwargs["samples"] == samples
        args = kwargs["args"]
        assert args.decode_guard and args.decode_guard_version == 2
        assert args.decode_guard_tau_mode == "length"
        assert args.delta_mode == "adaptive_keep_gini_discrete_v2"
        assert args.gini_bins_json.is_file()
        assert args.gini_bin_edges_resolved == (0.24, 0.28, 0.32)
        assert args.delta_tiers_resolved == (1.00, 0.95, 0.90, 0.85)
        return {args.strategies[0]: [{"error": error}, {"error": ""}, {"error": ""}]}

    monkeypatch.setattr(runner, "load_model_and_tokenizer", fake_load)
    monkeypatch.setattr(runner, "run", fake_run)
    assert runner.main() == exit_code


def test_missing_explicit_bins_fail_before_data_loading(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "argv", ["run_headroom.py", "--gini-bins-json", str(tmp_path / "missing.json")])
    with pytest.raises(FileNotFoundError, match="Missing bin configuration"):
        runner.main()
