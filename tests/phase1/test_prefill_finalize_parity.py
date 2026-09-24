"""Prefill finalize parity: batch crop vs per-layer crop with identical init inputs."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.h2o import H2OPolicy
from eval.dynamic_policies import RankKVPolicy
from eval.real_dynamic import (
    _apply_keep_mask_to_cache,
    _cache_seq_len,
    _finalize_prefill_batch,
    _finalize_prefill_per_layer_aux,
    _serial_prefill_initialize,
    _sync_policies_after_crop,
)


def _make_mock_cache(n_layers: int, seq_len: int) -> DynamicCache:
    cache = DynamicCache()
    cache.key_cache = []
    cache.value_cache = []
    for _ in range(n_layers):
        key = torch.randn(1, 4, seq_len, 32)
        val = torch.randn(1, 4, seq_len, 32)
        cache.key_cache.append(key)
        cache.value_cache.append(val)
    return cache


def _synthetic_prefill_scores(n_layers: int, seq_len: int, seed: int) -> dict[int, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {li: rng.random(seq_len) + 0.01 * li for li in range(n_layers)}


def _synthetic_vnorm(n_layers: int, seq_len: int, seed: int) -> dict[int, list[float]]:
    rng = np.random.default_rng(seed + 1)
    return {li: rng.random(seq_len).tolist() for li in range(n_layers)}


def _run_batch_finalize(
    *,
    n_layers: int,
    seq_len: int,
    strategy: str,
    budget: int,
    seed: int,
):
    prefill_scores = _synthetic_prefill_scores(n_layers, seq_len, seed)
    per_layer_vnorm = _synthetic_vnorm(n_layers, seq_len, seed)
    token_ids_l0 = list(range(seq_len))
    idf_counts = {i: 1 for i in range(seq_len)}
    policies = {}
    for layer_idx in range(n_layers):
        if strategy == "h2o_dynamic_per_layer":
            policies[layer_idx] = H2OPolicy(budget=budget, sink_size=4, local_size=16, n_buffer=0.0)
        else:
            policies[layer_idx] = RankKVPolicy(
                budget=budget, sink_size=4, local_size=16, delta=0.85, n_buffer=0.1
            )
    cache = _make_mock_cache(n_layers, seq_len)
    keep_by_layer, _ = _serial_prefill_initialize(
        strategy=strategy,
        policies=policies,
        prefill_scores=prefill_scores,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        idf_total_tokens=seq_len,
        idf_counts=idf_counts,
        alpha_l0=0.7,
        cache=cache,
        n_layers=n_layers,
    )
    evicted = _finalize_prefill_batch(
        cache=cache,
        policies=policies,
        keep_by_layer=keep_by_layer,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
    )
    return dict(
        keep_by_layer={k: v.copy() for k, v in keep_by_layer.items()},
        policies=policies,
        cache=cache,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        evicted=evicted,
    )


def _run_per_layer_finalize(
    *,
    n_layers: int,
    seq_len: int,
    strategy: str,
    budget: int,
    seed: int,
):
    prefill_scores = _synthetic_prefill_scores(n_layers, seq_len, seed)
    per_layer_vnorm = _synthetic_vnorm(n_layers, seq_len, seed)
    token_ids_l0 = list(range(seq_len))
    idf_counts = {i: 1 for i in range(seq_len)}
    policies = {}
    for layer_idx in range(n_layers):
        if strategy == "h2o_dynamic_per_layer":
            policies[layer_idx] = H2OPolicy(budget=budget, sink_size=4, local_size=16, n_buffer=0.0)
        else:
            policies[layer_idx] = RankKVPolicy(
                budget=budget, sink_size=4, local_size=16, delta=0.85, n_buffer=0.1
            )
    cache = _make_mock_cache(n_layers, seq_len)
    keep_by_layer, _ = _serial_prefill_initialize(
        strategy=strategy,
        policies=policies,
        prefill_scores=prefill_scores,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        idf_total_tokens=seq_len,
        idf_counts=idf_counts,
        alpha_l0=0.7,
        cache=cache,
        n_layers=n_layers,
    )
    evicted = 0
    for layer_idx in sorted(keep_by_layer):
        keep = keep_by_layer[layer_idx]
        evicted += _apply_keep_mask_to_cache(cache, {layer_idx: keep})
        _sync_policies_after_crop(policies, {layer_idx: keep})
    _finalize_prefill_per_layer_aux(
        keep_by_layer=keep_by_layer,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
    )
    return dict(
        keep_by_layer={k: v.copy() for k, v in keep_by_layer.items()},
        policies=policies,
        cache=cache,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        evicted=evicted,
    )


def _assert_states_equal(batch, per_layer):
    for layer_idx in batch["keep_by_layer"]:
        np.testing.assert_array_equal(
            batch["keep_by_layer"][layer_idx],
            per_layer["keep_by_layer"][layer_idx],
            err_msg=f"keep_mask layer {layer_idx}",
        )
    assert batch["evicted"] == per_layer["evicted"]
    for layer_idx in batch["policies"]:
        bpol = batch["policies"][layer_idx]
        ppol = per_layer["policies"][layer_idx]
        np.testing.assert_allclose(
            bpol.cumulative,
            ppol.cumulative,
            rtol=1e-9,
            err_msg=f"cumulative layer {layer_idx}",
        )
        np.testing.assert_array_equal(
            bpol.keep_mask,
            ppol.keep_mask,
            err_msg=f"policy keep_mask layer {layer_idx}",
        )
        bseq = _cache_seq_len(batch["cache"], layer_idx)
        pseq = _cache_seq_len(per_layer["cache"], layer_idx)
        assert bseq == pseq, f"cache seq len layer {layer_idx}"
    assert batch["token_ids_l0"] == per_layer["token_ids_l0"]
    for layer_idx in batch["per_layer_vnorm"]:
        assert batch["per_layer_vnorm"][layer_idx] == per_layer["per_layer_vnorm"][layer_idx]


def test_finalize_parity_rankkv_t64():
    batch = _run_batch_finalize(
        n_layers=4, seq_len=64, strategy="rankkv_dynamic_per_layer", budget=32, seed=0
    )
    per_layer = _run_per_layer_finalize(
        n_layers=4, seq_len=64, strategy="rankkv_dynamic_per_layer", budget=32, seed=0
    )
    _assert_states_equal(batch, per_layer)


def test_finalize_parity_h2o_t128():
    batch = _run_batch_finalize(
        n_layers=4, seq_len=128, strategy="h2o_dynamic_per_layer", budget=48, seed=7
    )
    per_layer = _run_per_layer_finalize(
        n_layers=4, seq_len=128, strategy="h2o_dynamic_per_layer", budget=48, seed=7
    )
    _assert_states_equal(batch, per_layer)


def test_finalize_parity_rankkv_uneven_budget():
    batch = _run_batch_finalize(
        n_layers=8, seq_len=96, strategy="rankkv_dynamic_per_layer", budget=40, seed=99
    )
    per_layer = _run_per_layer_finalize(
        n_layers=8, seq_len=96, strategy="rankkv_dynamic_per_layer", budget=40, seed=99
    )
    _assert_states_equal(batch, per_layer)
