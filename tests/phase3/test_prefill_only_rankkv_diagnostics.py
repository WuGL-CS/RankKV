"""Prefill-only (max_new_tokens=0) must retain keep_div / Pareto diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.real_dynamic import _rankkv_event_diagnostic_fields  # noqa: E402


def test_rankkv_event_diagnostic_fields_keep_div_prefill():
    events = [
        {
            "ndcg_mean": 0.91,
            "ndcg_min": 0.88,
            "mu_star_mean": 0.5,
            "mu_star_min": 0.1,
            "rerank_iters_mean": 3.0,
            "rerank_iters_min": 2,
            "ndcg_violation_count": 0,
            "swap_count_mean": 10.0,
            "swap_count_min": 5,
            "swap_count_max": 15,
            "swap_ratio_mean": 0.2,
            "pool_size_mean": 50.0,
            "keep_gini_mean": 0.3,
            "border_rho_mean": 0.4,
            "w_ratio_mean": 0.15,
            "set_ndcg_mean": 0.92,
            "keep_div_mean": 0.159,
            "swap_yield_mean": 0.2,
            "pareto_candidate_count_mean": 8.0,
            "pareto_frontier_count_mean": 4.0,
            "pareto_feasible_count_mean": 3.0,
            "pareto_value_gain_mean": 0.05,
            "pareto_attention_distortion_mean": 0.02,
        }
    ]
    fields = _rankkv_event_diagnostic_fields(events)
    assert fields["keep_div_prefill_mean"] == 0.159
    assert fields["keep_div_mean"] == 0.159
    assert fields["pareto_value_gain_prefill_mean"] == 0.05
    assert fields["ndcg_prefill_event"] == 0.91


def test_rankkv_event_diagnostic_fields_empty():
    fields = _rankkv_event_diagnostic_fields([])
    assert fields["keep_div_prefill_mean"] is None
    assert fields["eviction_layer_stats_json"] == "[]"
