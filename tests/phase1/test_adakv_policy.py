"""Unit tests for collapse-faithful Ada-SnapKV (+ RankKV seed)."""

from __future__ import annotations

import time

import numpy as np
import pytest

from baselines.adakv import (
    AdaSnapKVPolicy,
    AdaSnapRankKVPolicy,
    _redistribute_budget_to_target,
    ada_head_budgets,
    ada_snap_collapse_from_heads,
    collapse_ada_scores,
)
from eval.dynamic_policies import RankKVPolicy
from eval.prefill_accum import accumulate_prefill_attn_heads_chunk
from eval.real_dynamic import _sync_aux_after_crop, _sync_policies_after_crop


def _legacy_redistribute(budgets, counts, target_sum, cap):
    """Original O(|diff|) per-unit loop — reference for integer parity."""
    out = np.asarray(budgets, dtype=int).copy()
    diff = int(target_sum) - int(out.sum())
    if diff == 0:
        return out
    prefer = np.argsort(-(np.asarray(counts, dtype=float) + 1e-6))
    step = 1 if diff > 0 else -1
    for _ in range(abs(diff)):
        moved = False
        for hi in prefer:
            nxt = int(out[hi]) + step
            if 0 <= nxt <= cap:
                out[hi] = nxt
                moved = True
                break
        if not moved:
            break
    return out


def test_ada_head_budgets_sum_to_middle():
    rng = np.random.default_rng(0)
    hs = rng.random((8, 40))
    b = 24
    budgets = ada_head_budgets(hs, b, floor_alpha=0.5)
    assert budgets.shape == (8,)
    assert int(budgets.sum()) == b
    assert (budgets >= 0).all() and (budgets <= 40).all()


def test_redistribute_matches_legacy_loop():
    rng = np.random.default_rng(7)
    for _ in range(40):
        h = int(rng.integers(2, 16))
        cap = int(rng.integers(8, 80))
        counts = rng.random(h) * 50
        budgets = rng.integers(0, cap + 1, size=h)
        target = int(rng.integers(0, h * cap + 1))
        got = _redistribute_budget_to_target(budgets, counts, target, cap)
        exp = _legacy_redistribute(budgets, counts, target, cap)
        assert np.array_equal(got, exp), (got, exp, budgets, target)


def test_ada_head_budgets_matches_legacy_on_random():
    rng = np.random.default_rng(11)
    for _ in range(20):
        h, m = 8, 40
        hs = rng.random((h, m))
        b = int(rng.integers(4, 30))
        new = ada_head_budgets(hs, b, floor_alpha=0.5)
        floor_ratio = 0.5
        floor_cap = int(b * floor_ratio)
        sorted_scores = np.take_along_axis(hs, np.argsort(-hs, axis=1), axis=1)
        flat = sorted_scores.reshape(-1)
        k = min(h * b, flat.size)
        top_idx = np.argpartition(-flat, kth=k - 1)[:k]
        head_ids = (top_idx // m).astype(int)
        counts = np.bincount(head_ids, minlength=h).astype(float)
        raw = np.round(counts * (1.0 - floor_ratio) + float(floor_cap)).astype(int)
        raw = np.clip(raw, 0, m)
        exp = _legacy_redistribute(raw, counts, b, m)
        assert np.array_equal(new, exp)


def test_ada_head_budgets_gov_scale_fast_and_parity():
    """Qwen3-32B Gov middle: H=64, M≈14842, B≈7163. Repair used to be ~2s/layer."""
    rng = np.random.default_rng(0)
    h, m, b = 64, 14842, 7163
    hs = rng.random((h, m))
    t0 = time.perf_counter()
    budgets = ada_head_budgets(hs, b, floor_alpha=0.5)
    elapsed = time.perf_counter() - t0
    assert int(budgets.sum()) == b
    assert elapsed < 0.25, f"ada_head_budgets Gov-scale took {elapsed:.3f}s"

    floor_ratio = 0.5
    floor_cap = int(b * floor_ratio)
    sorted_scores = np.take_along_axis(hs, np.argsort(-hs, axis=1), axis=1)
    flat = sorted_scores.reshape(-1)
    k = min(h * b, flat.size)
    top_idx = np.argpartition(-flat, kth=k - 1)[:k]
    counts = np.bincount((top_idx // m).astype(int), minlength=h).astype(float)
    raw = np.clip(
        np.round(counts * (1.0 - floor_ratio) + float(floor_cap)).astype(int), 0, m
    )
    t1 = time.perf_counter()
    legacy = _legacy_redistribute(raw, counts, b, m)
    legacy_s = time.perf_counter() - t1
    assert np.array_equal(budgets, legacy)
    assert legacy_s > elapsed


def test_collapse_64_layers_under_5s():
    """Prefill policy A/B: 64-layer collapse at Gov dims must be << 131s."""
    rng = np.random.default_rng(1)
    h, t = 64, 15358
    sink, local, B = 4, 512, 7679
    heads = rng.random((h, t))
    t0 = time.perf_counter()
    diag = {}
    s = None
    for _ in range(64):
        s, diag = ada_snap_collapse_from_heads(
            heads, sink_size=sink, local_size=local, budget=B, floor_alpha=0.5
        )
    elapsed = time.perf_counter() - t0
    assert s is not None and s.shape == (t,)
    assert int(diag["ada_budget_sum"]) == int(diag["ada_b_eff"])
    assert elapsed < 5.0, (
        f"64-layer Gov collapse took {elapsed:.3f}s (want <5s vs old ~131s)"
    )


def test_collapse_ada_scores_respects_topk():
    hs = np.array(
        [
            [9.0, 1.0, 0.0, 0.0],
            [0.0, 8.0, 1.0, 0.0],
        ],
        dtype=float,
    )
    budgets = np.array([1, 1], dtype=int)
    s = collapse_ada_scores(hs, budgets)
    assert s.shape == (4,)
    assert s[0] == 9.0 and s[1] == 8.0
    assert s[2] == 0.0 and s[3] == 0.0


def test_two_arms_share_s_ada_and_budgets():
    rng = np.random.default_rng(1)
    h, t = 4, 64
    heads = rng.random((h, t))
    sink, local, B = 2, 8, 30
    bare = AdaSnapKVPolicy(budget=B, sink_size=sink, local_size=local, n_buffer=0.0)
    keep_bare = bare.initialize(heads)
    s_bare = bare.last_s_ada.copy()
    bh_bare = list(bare.last_select_stats["ada_head_budgets"])

    inner = RankKVPolicy(
        budget=B,
        sink_size=sink,
        local_size=local,
        delta=0.85,
        n_buffer=0.10,
        ndcg_mode="set",
        delta_mode="fixed",
    )
    wrapped = AdaSnapRankKVPolicy(rankkv_policy=inner)
    v = rng.random(t)
    keep_rk = wrapped.initialize(heads, v_override=v)
    s_rk = wrapped.last_s_ada.copy()
    bh_rk = list(wrapped.last_select_stats["ada_head_budgets"])

    assert np.allclose(s_bare, s_rk)
    assert bh_bare == bh_rk
    assert int(keep_bare.sum()) == B
    assert int(keep_rk.sum()) == B
    raw_mean = heads.mean(axis=0)
    assert not np.allclose(s_rk, raw_mean)
    assert np.allclose(wrapped.inner.cumulative, s_rk)


def test_ada_snap_collapse_budget_diag():
    rng = np.random.default_rng(2)
    heads = rng.random((6, 50))
    s, diag = ada_snap_collapse_from_heads(
        heads, sink_size=2, local_size=6, budget=20, floor_alpha=0.5
    )
    assert s.shape == (50,)
    assert int(diag["ada_budget_sum"]) == int(diag["ada_b_eff"])
    assert s[:2].min() >= s[2:-6].max()


def test_accumulate_prefill_attn_heads_chunk():
    scores: dict[int, np.ndarray] = {}
    c0 = np.ones((2, 4), dtype=float)
    scores = accumulate_prefill_attn_heads_chunk(scores, {0: c0}, t0=0, q_len=4)
    c1 = np.ones((2, 8), dtype=float)
    scores = accumulate_prefill_attn_heads_chunk(scores, {0: c1}, t0=4, q_len=4)
    assert scores[0].shape == (2, 8)
    assert np.allclose(scores[0][:, :4], 2.0)
    assert np.allclose(scores[0][:, 4:], 1.0)


def test_accumulate_heads_grows_without_changing_values():
    pol = AdaSnapKVPolicy(budget=8, sink_size=1, local_size=2, n_buffer=0.1)
    h, t0 = 4, 16
    base = np.arange(h * t0, dtype=float).reshape(h, t0)
    pol.initialize(base)
    acc = pol.cumulative_heads.copy()
    extra = np.ones((h, t0 + 1), dtype=float)
    t = pol._accumulate_heads(extra)
    assert t == t0 + 1
    assert pol.cumulative_heads.shape == (h, t0 + 1)
    assert np.allclose(pol.cumulative_heads[:, :t0], acc + 1.0)
    assert np.allclose(pol.cumulative_heads[:, t0], 1.0)
    extra2 = np.full((h, t0 + 2), 0.5)
    t = pol._accumulate_heads(extra2)
    assert t == t0 + 2
    assert np.allclose(pol.cumulative_heads[:, t0 + 1], 0.5)


def test_identity_keep_skips_policy_and_aux_sync():
    class _Pol:
        def __init__(self):
            self.cumulative_heads = np.arange(12, dtype=float).reshape(3, 4)
            self.cumulative = np.array([1.0, 2.0, 3.0, 4.0])
            self.keep_mask = np.ones(4, dtype=bool)

    pol = _Pol()
    heads_before = pol.cumulative_heads.copy()
    keep = {0: np.ones(4, dtype=bool)}
    _sync_policies_after_crop({0: pol}, keep)
    assert np.array_equal(pol.cumulative_heads, heads_before)
    assert np.array_equal(pol.cumulative, np.array([1.0, 2.0, 3.0, 4.0]))

    vnorm = {0: [0.0, 1.0, 2.0, 3.0]}
    tokens = [10, 11, 12, 13]
    _sync_aux_after_crop(
        keep_by_layer=keep, per_layer_vnorm=vnorm, token_ids_l0=tokens
    )
    assert vnorm[0] == [0.0, 1.0, 2.0, 3.0]
    assert tokens == [10, 11, 12, 13]


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("torch") is None, reason="torch required"
)
def test_accumulate_heads_torch_grows():
    import torch

    pol = AdaSnapKVPolicy(budget=8, sink_size=1, local_size=2, n_buffer=0.1)
    h, t0 = 4, 16
    base = np.ones((h, t0), dtype=float)
    pol.initialize(base)
    new = torch.ones((h, t0 + 1), dtype=torch.float32)
    t = pol._accumulate_heads(new)
    assert t == t0 + 1
    assert pol.cumulative_heads_t.shape == (h, t0 + 1)
    new2 = torch.ones((h, t0 + 2), dtype=torch.float32)
    t = pol._accumulate_heads(new2)
    assert t == t0 + 2
    assert pol.cumulative_heads_t.shape == (h, t0 + 2)
