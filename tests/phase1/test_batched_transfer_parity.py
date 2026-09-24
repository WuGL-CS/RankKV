"""Semantic-equivalence golden for ``batched_transfer_v1`` decode D2H.

These tests run on CPU (no GPU / model needed). They assert that the deferred,
grouped device->host copy in ``_batched_vecs_to_numpy`` produces **bit-identical**
arrays to the legacy per-layer ``.cpu().numpy()`` path, and that the full decode
reduction chain (mean over heads -> squeeze) matches
``_att_tensor_to_policy_input(att, want_heads=False)`` value-for-value.

The GPU end-to-end parity gate lives in ``test_decode_batched_transfer_e2e.py``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.real_dynamic import (  # noqa: E402
    DynamicRunStats,
    SemanticParityTrace,
    _att_tensor_to_policy_input,
    _attn_col_sum_gpu,
    _attn_col_sum_gpu_tensor,
    _batched_transfer_enabled,
    _batched_vecs_to_numpy,
    _materialize_vnorm_vals,
    _merge_prefill_attn_chunk,
    _parity_trace_enabled,
    _strategy_uses_value_signal,
    bool_mask_sha256,
    frozen_algorithm_fingerprint,
    implementation_variant,
    keep_masks_sha256_by_layer,
)


def _legacy_transfer(vecs_t: dict[int, torch.Tensor]) -> dict[int, np.ndarray]:
    """Reference: one independent ``.cpu().numpy()`` per layer (legacy behaviour)."""
    return {li: t.detach().cpu().numpy() for li, t in vecs_t.items()}


def test_empty_dict_returns_empty():
    assert _batched_vecs_to_numpy({}) == {}


def test_uniform_length_group_matches_legacy():
    rng = np.random.default_rng(0)
    vecs = {
        li: torch.from_numpy(rng.standard_normal(129).astype(np.float32))
        for li in range(64)
    }
    legacy = _legacy_transfer(vecs)
    opt = _batched_vecs_to_numpy(vecs)
    assert set(opt) == set(legacy)
    for li in legacy:
        assert np.array_equal(opt[li], legacy[li]), f"layer {li} mismatch"
        assert opt[li].dtype == legacy[li].dtype


def test_ragged_lengths_group_by_length():
    rng = np.random.default_rng(1)
    vecs: dict[int, torch.Tensor] = {}
    for li in range(20):
        length = 64 if li % 2 == 0 else 128  # two length-groups + a singleton below
        vecs[li] = torch.from_numpy(rng.standard_normal(length).astype(np.float32))
    vecs[99] = torch.from_numpy(rng.standard_normal(7).astype(np.float32))  # singleton
    legacy = _legacy_transfer(vecs)
    opt = _batched_vecs_to_numpy(vecs)
    assert set(opt) == set(legacy)
    for li in legacy:
        assert np.array_equal(opt[li], legacy[li]), f"layer {li} mismatch"


def test_outputs_are_independent_copies():
    vecs = {0: torch.zeros(4), 1: torch.zeros(4)}  # same length -> grouped/stacked
    opt = _batched_vecs_to_numpy(vecs)
    opt[0][0] = 123.0
    assert opt[1][0] == 0.0, "mutating one layer leaked into another (aliasing bug)"


def test_full_decode_reduction_chain_matches_policy_input():
    """[bs, H, q=1, kv] -> mean(heads) -> squeeze; batched value == legacy value."""
    rng = np.random.default_rng(2)
    bs, heads, q, kv = 1, 8, 1, 97
    att = torch.from_numpy(rng.standard_normal((bs, heads, q, kv)).astype(np.float32))
    legacy_vec = _att_tensor_to_policy_input(att, want_heads=False)  # numpy 1-D
    reduced = att.detach().float().mean(dim=1).squeeze(0).squeeze(0)  # deferred D2H
    opt_vec = _batched_vecs_to_numpy({0: reduced})[0]
    assert np.array_equal(opt_vec, legacy_vec)


def test_prefill_colsum_tensor_matches_legacy():
    """Deferred GPU col-sum tensor -> numpy equals the legacy in-loop col-sum numpy."""
    rng = np.random.default_rng(3)
    bs, heads, q, kv = 1, 8, 5, 40
    att = torch.from_numpy(rng.standard_normal((bs, heads, q, kv)).astype(np.float32))
    legacy = _attn_col_sum_gpu(att)
    deferred = _attn_col_sum_gpu_tensor(att).detach().cpu().numpy()
    assert np.array_equal(deferred, legacy)


def test_prefill_batched_merge_replay_matches_interleaved():
    """Replaying deferred per-chunk merges (in order) == interleaved legacy merges."""
    rng = np.random.default_rng(4)
    heads, layer_idx = 8, 0
    prompt_len, chunk = 37, 8
    # legacy: merge each chunk's col-sum immediately
    legacy_scores: dict[int, np.ndarray] = {}
    staged: list[tuple[int, int, np.ndarray]] = []
    for t0 in range(0, prompt_len, chunk):
        q_len = min(chunk, prompt_len - t0)
        kv = t0 + q_len
        att = torch.from_numpy(
            rng.standard_normal((1, heads, q_len, kv)).astype(np.float32)
        )
        payload = _attn_col_sum_gpu(att)
        merged = _merge_prefill_attn_chunk(
            legacy_scores, {layer_idx: payload}, t0=t0, q_len=q_len, want_heads=False
        )
        legacy_scores.clear()
        legacy_scores.update(merged)
        # deferred: keep the identical numpy payload, merge later in the same order
        staged.append((t0, q_len, payload))
    batched_scores: dict[int, np.ndarray] = {}
    for t0, q_len, payload in staged:
        merged = _merge_prefill_attn_chunk(
            batched_scores, {layer_idx: payload}, t0=t0, q_len=q_len, want_heads=False
        )
        batched_scores.clear()
        batched_scores.update(merged)
    assert set(batched_scores) == set(legacy_scores)
    for li in legacy_scores:
        assert np.array_equal(batched_scores[li], legacy_scores[li])


def test_flag_reader_and_variant(monkeypatch=None):
    # Explicit on
    for val in ("1", "true", "yes", "on"):
        os.environ["RANKKV_BATCHED_TRANSFER"] = val
        assert _batched_transfer_enabled() is True, val
        assert implementation_variant() == "batched_transfer_v1"
    # Explicit off / legacy rollback
    for val in ("0", "false", "no", "off", "legacy"):
        os.environ["RANKKV_BATCHED_TRANSFER"] = val
        assert _batched_transfer_enabled() is False, val
        assert implementation_variant() == "legacy"
    # Unset → default ON (semantic-equivalent optimized path)
    os.environ.pop("RANKKV_BATCHED_TRANSFER", None)
    assert _batched_transfer_enabled() is True
    assert implementation_variant() == "batched_transfer_v1"


def test_frozen_algorithm_fingerprint_stable():
    os.environ.pop("RANKKV_BATCHED_TRANSFER", None)
    a = frozen_algorithm_fingerprint(
        budget_tokens=2048,
        sink_size=4,
        local_size=512,
        overflow_ratio=0.10,
        ndcg_mode="set",
        delta_mode="adaptive_keep_gini_discrete_v2",
        decode_guard=True,
        decode_guard_version=2,
        adaptive_guard_version=2,
        decode_guard_tau_mode="length",
    )
    b = frozen_algorithm_fingerprint(
        budget_tokens=2048,
        sink_size=4,
        local_size=512,
        overflow_ratio=0.10,
        ndcg_mode="set",
        delta_mode="adaptive_keep_gini_discrete_v2",
        decode_guard=True,
        decode_guard_version=2,
        adaptive_guard_version=2,
        decode_guard_tau_mode="length",
    )
    assert a == b
    assert a["implementation_variant"] == "batched_transfer_v1"
    os.environ["RANKKV_BATCHED_TRANSFER"] = "0"
    c = frozen_algorithm_fingerprint(
        budget_tokens=2048,
        sink_size=4,
        local_size=512,
        overflow_ratio=0.10,
        ndcg_mode="set",
        delta_mode="adaptive_keep_gini_discrete_v2",
        decode_guard=True,
        decode_guard_version=2,
        adaptive_guard_version=2,
        decode_guard_tau_mode="length",
    )
    assert c["implementation_variant"] == "legacy"
    os.environ.pop("RANKKV_BATCHED_TRANSFER", None)
    assert a["budget_tokens"] == 2048
    assert a["decode_guard"] is True
    keys = set(a)
    assert {
        "budget_tokens",
        "sink_size",
        "local_size",
        "overflow_ratio",
        "ndcg_mode",
        "delta_mode",
        "decode_guard",
        "decode_guard_version",
        "adaptive_guard_version",
        "decode_guard_tau_mode",
        "implementation_variant",
    } <= keys


def test_bool_mask_sha256_stable_and_length_sensitive():
    m1 = np.array([True, False, True, True], dtype=bool)
    m2 = np.array([True, False, True, True], dtype=bool)
    m3 = np.array([True, False, True, True, False], dtype=bool)
    assert bool_mask_sha256(m1) == bool_mask_sha256(m2)
    assert bool_mask_sha256(m1) != bool_mask_sha256(m3)
    by_layer = keep_masks_sha256_by_layer({1: m1, 0: m3})
    assert list(by_layer.keys()) == ["0", "1"]
    assert by_layer["0"] == bool_mask_sha256(m3)
    assert by_layer["1"] == bool_mask_sha256(m1)


def test_parity_trace_disabled_by_default():
    os.environ.pop("RANKKV_PARITY_TRACE", None)
    assert _parity_trace_enabled(False) is False
    # DynamicRunStats default must keep parity_trace None (no collection).
    stats = DynamicRunStats(
        prefill_tokens=0,
        budget_tokens=0,
        strategy="h2o_dynamic_per_layer",
        overflow_ratio=0.1,
        decode_steps=0,
        eviction_events=0,
        evicted_tokens_total=0,
    )
    assert stats.parity_trace is None


def test_parity_trace_env_and_dataclass_roundtrip():
    prev = os.environ.get("RANKKV_PARITY_TRACE")
    try:
        os.environ["RANKKV_PARITY_TRACE"] = "1"
        assert _parity_trace_enabled(False) is True
        assert _parity_trace_enabled(True) is True
        os.environ["RANKKV_PARITY_TRACE"] = "0"
        assert _parity_trace_enabled(False) is False
        assert _parity_trace_enabled(True) is True  # kwarg wins
        fp = frozen_algorithm_fingerprint(
            budget_tokens=64,
            sink_size=4,
            local_size=8,
            overflow_ratio=0.1,
            ndcg_mode="set",
            delta_mode="fixed",
        )
        trace = SemanticParityTrace(
            generated_token_ids=[1, 2, 3],
            prefill_keep_mask_sha256={"0": "abc"},
            decode_evictions=[{"step": 1, "keep_mask_sha256": {"0": "def"}}],
            cache_seq_lens_after_prefill={"0": 32},
            layer_select_stats={"0": {"mu_star": 0.0, "ndcg_final": 1.0}},
            fallback_phase="",
            fallback_step=None,
            algorithm_fingerprint=fp,
        )
        payload = trace.to_dict()
        assert payload["generated_token_ids"] == [1, 2, 3]
        assert payload["algorithm_fingerprint"]["budget_tokens"] == 64
        # JSON-serializable
        import json

        json.dumps(payload)
        stats = DynamicRunStats(
            prefill_tokens=32,
            budget_tokens=64,
            strategy="rankkv_dynamic_per_layer",
            overflow_ratio=0.1,
            decode_steps=3,
            eviction_events=1,
            evicted_tokens_total=10,
            parity_trace=payload,
        )
        assert stats.parity_trace is not None
        assert stats.parity_trace["prefill_keep_mask_sha256"]["0"] == "abc"
    finally:
        if prev is None:
            os.environ.pop("RANKKV_PARITY_TRACE", None)
        else:
            os.environ["RANKKV_PARITY_TRACE"] = prev


def test_materialize_vnorm_matches_legacy_float_list():
    """GPU-tensor hook output → same floats as legacy in-hook .cpu().numpy() list."""
    rng = np.random.default_rng(7)
    arr = rng.standard_normal(128).astype(np.float32)
    # legacy path
    legacy = [float(x) for x in np.asarray(arr, dtype=float).tolist()]
    got = _materialize_vnorm_vals(torch.from_numpy(arr), q_len=128)
    assert len(got) == 128
    assert np.allclose(got, legacy, rtol=0, atol=0)


def test_attention_only_strategies_skip_vnorm():
    assert _strategy_uses_value_signal("h2o_dynamic_per_layer") is False
    assert _strategy_uses_value_signal("random_dynamic_per_layer") is False
    assert _strategy_uses_value_signal("ada_snapkv_dynamic_per_layer") is False
    assert _strategy_uses_value_signal("rankkv_dynamic_per_layer") is True
    assert _strategy_uses_value_signal("rankkv_value_dynamic_per_layer") is True
    assert _strategy_uses_value_signal("ada_snap_rankkv_dynamic_per_layer") is True


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
    print("ALL BATCHED-TRANSFER PARITY TESTS PASSED")
