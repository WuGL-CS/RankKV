"""Unit tests for border-rho foam gate (base-agnostic API + H2O adapter)."""
from __future__ import annotations

import numpy as np
import pytest

from rankkv.adaptive_delta import rho_to_delta_discrete_v1
from rankkv.foam_rho import (
    H2OAttentionPartitionScore,
    PyramidPartitionScore,
    SnapKVPartitionScore,
    border_rho_middle,
)


def test_border_rho_unequal_keep_evict():
    # n=10, B=7 → |S*|=7, |E|=3, k=3
    s = np.array([10.0, 9, 8, 7, 6, 5, 4, 3, 2, 1], dtype=float)
    rho, meta = border_rho_middle(s, B_mid=7)
    assert meta["k"] == 3
    assert meta["n_keep"] == 7
    assert meta["n_evict"] == 3
    # KeepTail = smallest 3 in top-7 = indices of 4,5,6 → scores 4+5+6=15
    # EvictHead = largest 3 in bottom-3 = 3+2+1=6
    assert meta["sum_tail"] == pytest.approx(15.0)
    assert meta["sum_head"] == pytest.approx(6.0)
    assert rho == pytest.approx(6.0 / 15.0)


def test_border_rho_near_one_when_border_flat():
    # Uniform scores → KeepTail mass == EvictHead mass → ρ = 1
    s = np.full(20, 2.0, dtype=float)
    rho, meta = border_rho_middle(s, B_mid=10)
    assert meta["k"] == 10
    assert rho == pytest.approx(1.0)
    # Tiny gradient still near 1 when cut is nearly tied
    s2 = np.linspace(1.0, 1.05, 20)
    rho2, _ = border_rho_middle(s2, B_mid=10)
    assert abs(rho2 - 1.0) < 0.05


def test_border_rho_low_when_keep_tail_heavy():
    # Strong keep-tail mass, weak evict-head → low ρ (conservative)
    s = np.zeros(20, dtype=float)
    s[:10] = np.linspace(5.0, 10.0, 10)  # keep candidates (will be top-10)
    s[10:] = np.linspace(0.1, 0.5, 10)  # evict
    rho, _ = border_rho_middle(s, B_mid=10)
    assert rho < 0.2


def test_border_rho_with_non_greedy_keep_idx():
    # Prove API is not tied to top-B: force a non-greedy keep set
    s = np.array([1.0, 100.0, 2.0, 90.0, 3.0, 80.0], dtype=float)
    # Non-greedy: keep the *smallest* three instead of top-3
    keep_idx = np.array([0, 2, 4], dtype=int)
    rho_forced, meta = border_rho_middle(s, keep_idx=keep_idx)
    assert meta["n_keep"] == 3
    assert meta["n_evict"] == 3
    # KeepTail = all three keep (k=3): 1+2+3=6
    # EvictHead = all three evict: 100+90+80=270
    assert meta["sum_tail"] == pytest.approx(6.0)
    assert meta["sum_head"] == pytest.approx(270.0)
    assert rho_forced == pytest.approx(270.0 / 6.0)

    # Contrast with greedy top-B path
    rho_greedy, _ = border_rho_middle(s, B_mid=3)
    assert rho_greedy < rho_forced


def test_h2o_adapter_matches_top_b_path():
    s = np.random.default_rng(0).random(40) * 10
    adapter = H2OAttentionPartitionScore()
    s_base = adapter.middle_score(s)
    rho_a, meta_a = border_rho_middle(s_base, B_mid=15)
    rho_b, meta_b = border_rho_middle(s, B_mid=15)
    assert rho_a == pytest.approx(rho_b)
    assert meta_a["k"] == meta_b["k"]


def test_degenerate_tail_returns_one():
    s = np.array([0.0, 0.0, 0.0, 5.0, 4.0, 3.0], dtype=float)
    # Keep top-3 = {5,4,3}; KeepTail of k=3 is all of them with positive mass — not degenerate.
    # Force zero-mass keep via keep_idx on zero scores:
    keep_idx = np.array([0, 1, 2], dtype=int)
    rho, meta = border_rho_middle(s, keep_idx=keep_idx)
    assert meta["branch"] == "degenerate_tail"
    assert rho == 1.0


def test_rho_to_delta_mirrors_v2_semantics():
    edges = (0.4, 0.55, 0.7)
    assert rho_to_delta_discrete_v1(0.1, edges) == 1.00
    assert rho_to_delta_discrete_v1(0.45, edges) == 0.95
    assert rho_to_delta_discrete_v1(0.60, edges) == 0.90
    assert rho_to_delta_discrete_v1(0.90, edges) == 0.85


def test_pyramid_snap_stubs_raise():
    with pytest.raises(NotImplementedError):
        PyramidPartitionScore().middle_score(np.ones(4))
    with pytest.raises(NotImplementedError):
        SnapKVPartitionScore().middle_score(np.ones(4))
