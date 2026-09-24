"""Tests for adaptive keep-Gini discrete v5 (safer dense, rare 0.85)."""
from __future__ import annotations

import pytest

from rankkv.adaptive_delta import DELTA_TIERS_V5, gini_to_delta_discrete_v5


def test_v5_tiers_include_rare_085_no_080():
    assert DELTA_TIERS_V5 == (1.00, 0.99, 0.97, 0.95, 0.90, 0.85)
    assert 0.80 not in DELTA_TIERS_V5
    assert DELTA_TIERS_V5[-1] == 0.85


def test_v5_mapping_monotonic():
    edges = (0.20, 0.25, 0.30, 0.35, 0.40)
    gs = [0.10, 0.22, 0.27, 0.32, 0.37, 0.50]
    deltas = [gini_to_delta_discrete_v5(g, edges) for g in gs]
    assert deltas == [1.00, 0.99, 0.97, 0.95, 0.90, 0.85]
    # Non-increasing in delta as gini rises
    for a, b in zip(deltas, deltas[1:]):
        assert a >= b


def test_v5_rejects_bad_edges():
    with pytest.raises(ValueError):
        gini_to_delta_discrete_v5(0.3, (0.2, 0.3, 0.4, 0.5))  # need 5
    with pytest.raises(ValueError):
        gini_to_delta_discrete_v5(0.3, (0.4, 0.3, 0.2, 0.1, 0.0))  # not ascending
