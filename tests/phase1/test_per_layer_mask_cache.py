"""Decode mask must follow per-layer KV length (Pyramid + RankKV buffer)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.real_dynamic import _PerLayerMaskCache, _SingleLayerMaskCache  # noqa: E402


def test_per_layer_mask_cache_honors_layer_idx():
    cache = _PerLayerMaskCache()
    # Simulate heterogeneous lengths: L0 short, L1 long (Pyramid+buffer inversion).
    k0 = torch.zeros(1, 1, 100, 8)
    v0 = torch.zeros(1, 1, 100, 8)
    k1 = torch.zeros(1, 1, 110, 8)
    v1 = torch.zeros(1, 1, 110, 8)
    cache.update(k0, v0, 0)
    cache.update(k1, v1, 1)
    pos = torch.arange(1)
    kv0, _ = cache.get_mask_sizes(pos, 0)
    kv1, _ = cache.get_mask_sizes(pos, 1)
    assert kv0 == 101, kv0
    assert kv1 == 111, kv1
    # Stock DynamicCache would report L0 length for every layer_idx.


def test_single_layer_mask_cache_ignores_arg_uses_active():
    cache = _SingleLayerMaskCache(0)
    k0 = torch.zeros(1, 1, 50, 8)
    v0 = torch.zeros(1, 1, 50, 8)
    cache.update(k0, v0, 0)
    pos = torch.arange(2)
    kv, _ = cache.get_mask_sizes(pos, layer_idx=99)
    assert kv == 52
