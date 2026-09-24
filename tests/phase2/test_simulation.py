import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.simulation import (
    LayerSignals,
    _apply_key_keep_mask,
    context_keep_to_token_mask,
    select_global_keep,
    select_layerwise_keep,
)


def _signals() -> LayerSignals:
    surf = np.linspace(0.0, 1.0, 10)
    return LayerSignals(
        context_mask=np.array([False, True, True, True, True, True, True, True, True, True, True, False]),
        token_ids=np.arange(10),
        surf=surf,
        layer_a={
            0: np.array([0.30, 0.25, 0.20, 0.10, 0.05, 0.04, 0.03, 0.02, 0.01, 0.00]),
            1: np.array([0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.10, 0.20, 0.25, 0.30]),
        },
        layer_vnorm={
            0: surf,
            1: surf[::-1],
        },
    )


def test_global_h2o_keeps_budgeted_context_tokens():
    keep = select_global_keep(
        _signals(),
        budget_ratio=0.5,
        strategy="h2o_global",
        sink_size=1,
        local_size=1,
    )
    assert keep.dtype == bool
    assert keep.shape == (10,)
    assert keep.sum() == 5


def test_rankkv_global_keeps_budgeted_context_tokens():
    keep = select_global_keep(
        _signals(),
        budget_ratio=0.5,
        strategy="rankkv_global",
        alpha=0.5,
        sink_size=1,
        local_size=1,
    )
    assert keep.dtype == bool
    assert keep.shape == (10,)
    assert keep.sum() == 5


def test_layerwise_returns_independent_layer_masks():
    keep_sets = select_layerwise_keep(
        _signals(),
        budget_ratio=0.5,
        strategy="h2o_layerwise",
        sink_size=1,
        local_size=1,
    )
    assert sorted(keep_sets) == [0, 1]
    assert all(mask.shape == (10,) for mask in keep_sets.values())
    assert all(mask.sum() == 5 for mask in keep_sets.values())
    assert not np.array_equal(keep_sets[0], keep_sets[1])


def test_context_keep_to_token_mask_preserves_non_context_tokens():
    signals = _signals()
    context_keep = np.array([True, False, True, False, True, False, True, False, True, False])
    token_keep = context_keep_to_token_mask(signals.context_mask, context_keep)
    assert token_keep.shape == signals.context_mask.shape
    assert token_keep[0]
    assert token_keep[-1]
    assert np.array_equal(token_keep[signals.context_mask], context_keep)


def test_layerwise_key_mask_keeps_generated_tokens():
    token_keep = torch.tensor([True, False, True])
    base_mask = torch.zeros((1, 1, 1, 5), dtype=torch.float32)
    mask = _apply_key_keep_mask(base_mask, token_keep, torch.float32, query_length=1)
    assert mask.shape == base_mask.shape
    assert mask[0, 0, 0, 0] == 0
    assert mask[0, 0, 0, 1] < -1e20
    assert mask[0, 0, 0, 2] == 0
    assert mask[0, 0, 0, 3] == 0
    assert mask[0, 0, 0, 4] == 0
