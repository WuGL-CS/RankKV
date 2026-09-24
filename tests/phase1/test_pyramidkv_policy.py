from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from baselines.pyramidkv import (  # noqa: E402
    PyramidKVPolicy,
    official_pyramidkv_layer_budget,
    pyramidkv_layer_budget,
)
from eval.dynamic_policies import RankKVPolicy  # noqa: E402
from eval.real_dynamic import _policy_factory  # noqa: E402


def test_official_schedule_mean_near_base_budget():
    C, L, window = 4000, 32, 512
    caps = [
        official_pyramidkv_layer_budget(C, li, L, local_size=window, sink_size=4)
        for li in range(L)
    ]
    assert caps[0] > caps[-1]
    # Cross-layer mean ≈ C (official construction).
    assert abs(sum(caps) / L - C) < 2.0


def test_official_shallow_nearly_double_middle_pool():
    C, L, window = 4000, 32, 8
    caps = [official_pyramidkv_layer_budget(C, li, L, local_size=window) for li in range(L)]
    # Layer-0 ≈ (C-window)*1.95 + window
    assert caps[0] > 1.8 * C
    assert caps[-1] < 0.1 * C


def test_linear_schedule_raises_on_policy_kwargs():
    with pytest.raises(ValueError, match="deprecated"):
        PyramidKVPolicy(
            budget=20,
            sink_size=1,
            local_size=1,
            layer_idx=0,
            num_layers=4,
            max_multiplier=1.5,
        )


def test_deprecated_linear_dispatcher_warns():
    with pytest.warns(DeprecationWarning, match="DEPRECATED"):
        b = pyramidkv_layer_budget(
            100, 0, 4, schedule="linear", max_multiplier=1.5, min_multiplier=0.5
        )
    assert b == 150


def test_pyramid_rankkv_shares_official_macro_budget():
    common = dict(
        budget=2000,
        sink_size=4,
        local_size=512,
        overflow_ratio=0.1,
        delta=0.85,
        seed=0,
        layer_idx=0,
        num_layers=32,
        delta_mode="adaptive_keep_gini_discrete_v2",
    )
    pyr = _policy_factory(strategy="pyramidkv_dynamic_per_layer", **common)
    combo = _policy_factory(strategy="pyramid_rankkv_dynamic_per_layer", **common)
    expect = official_pyramidkv_layer_budget(2000, 0, 32, sink_size=4, local_size=512)
    assert isinstance(pyr, PyramidKVPolicy)
    assert isinstance(combo, RankKVPolicy)
    assert pyr.B == combo.B == expect
    assert combo.delta_mode == "adaptive_keep_gini_discrete_v2"
