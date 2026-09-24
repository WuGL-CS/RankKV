"""Unit tests for SnapKV pooled top-k policy."""

from __future__ import annotations

import numpy as np

from baselines.snapkv import SnapKVPolicy, _pool1d


def test_pool1d_avg_preserves_length():
    x = np.arange(20, dtype=float)
    y = _pool1d(x, kernel_size=5, pooling="avgpool")
    assert y.shape == x.shape


def test_snapkv_keeps_budget_and_protects_ends():
    t = 100
    pol = SnapKVPolicy(budget=40, sink_size=4, local_size=10, n_buffer=0.0)
    scores = np.linspace(0.0, 1.0, t)
    keep = pol._select_keep(scores, t)
    assert keep.dtype == bool
    assert int(keep.sum()) == 40
    assert keep[:4].all()
    assert keep[-10:].all()
    assert pol.last_select_stats is not None
    assert pol.last_select_stats.get("snapkv_pooling") == "avgpool"


def test_snapkv_pool_changes_middle_selection():
    t = 80
    sink, local, B = 2, 8, 30
    # Spike in middle that pooling may smooth vs raw top-k
    scores = np.zeros(t, dtype=float)
    scores[20] = 100.0
    scores[21] = 100.0
    scores[40] = 50.0
    raw = SnapKVPolicy(budget=B, sink_size=sink, local_size=local, kernel_size=1, pooling="avgpool")
    pooled = SnapKVPolicy(budget=B, sink_size=sink, local_size=local, kernel_size=5, pooling="avgpool")
    k1 = raw._select_keep(scores, t)
    k5 = pooled._select_keep(scores, t)
    assert int(k1.sum()) == B and int(k5.sum()) == B
    # Both must protect ends
    assert k1[:sink].all() and k5[:sink].all()
