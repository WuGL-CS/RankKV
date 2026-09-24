import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.h2o import H2OPolicy
from baselines.v2o import V2OPolicy
from eval.dynamic_policies import RankKVPolicy, permute_middle_v
from eval.real_dynamic import _make_policies, _policy_factory


def _uniform_attn(length: int) -> np.ndarray:
    x = np.ones(length, dtype=float)
    return x / x.sum()


def test_h2o_triggers_immediately_over_b():
    policy = H2OPolicy(budget=4, sink_size=1, local_size=1, n_buffer=0.0)
    keep = policy.initialize(_uniform_attn(4))
    assert keep.sum() == 4

    # append one token during decode => length 5; H2O should evict back to B=4 immediately
    keep = policy.step(_uniform_attn(5))
    assert keep.sum() == 4


def test_rankkv_triggers_at_high_waterline():
    # B=4, overflow_ratio=0.25 => B_high=floor(5.0)=5
    policy = RankKVPolicy(
        budget=4,
        sink_size=1,
        local_size=1,
        n_buffer=0.25,
        delta=0.9,
    )
    keep = policy.initialize(_uniform_attn(4), v_override=np.zeros(4, dtype=float))
    assert keep.sum() == 4

    # grow to 5: should NOT evict yet (<= B_high)
    keep = policy.step(_uniform_attn(5))
    assert keep.sum() == 5

    # grow to 6: now > B_high, should evict back to B=4
    policy.set_value_scores(np.zeros(5, dtype=float))
    keep = policy.step(_uniform_attn(6))
    assert keep.sum() == 4


def test_v2o_triggers_like_h2o():
    policy = V2OPolicy(budget=4, sink_size=1, local_size=1, n_buffer=0.0)
    keep = policy.initialize(_uniform_attn(4), v_override=np.arange(4, dtype=float))
    assert keep.sum() == 4
    keep = policy.step(_uniform_attn(5))
    assert keep.sum() == 4


def test_v2o_selects_by_v_not_a():
  # sink=1, local=1 => middle indices {1,2} for t=4, keep 1 of 2 by v
    policy = V2OPolicy(budget=3, sink_size=1, local_size=1, n_buffer=0.0)
    attn = np.array([0.9, 0.05, 0.03, 0.02], dtype=float)
    v = np.array([0.1, 0.2, 0.9, 0.3], dtype=float)
    keep = policy.initialize(attn, v_override=v)
    assert keep[0] and keep[3]  # protected sink + local
    assert keep[2] and not keep[1]  # middle: index 2 has higher v


def test_v2o_records_attention_ndcg_not_trivial_one():
    policy = V2OPolicy(budget=3, sink_size=1, local_size=1, n_buffer=0.0)
    attn = np.array([0.9, 0.08, 0.01, 0.01], dtype=float)
    v = np.array([0.1, 0.1, 0.95, 0.3], dtype=float)
    policy.initialize(attn, v_override=v)
    assert policy.last_select_stats is not None
    assert policy.last_select_stats["ndcg_final"] < 1.0 - 1e-6


def test_random_records_attention_ndcg():
    from eval.dynamic_policies import RandomPolicy

    policy = RandomPolicy(budget=3, sink_size=1, local_size=1, n_buffer=0.0, seed=0)
    attn = np.array([0.9, 0.08, 0.01, 0.01], dtype=float)
    policy.initialize(attn)
    assert policy.last_select_stats is not None
    ndcg = float(policy.last_select_stats["ndcg_final"])
    assert 0.0 < ndcg <= 1.0


def test_h2o_records_attention_ndcg():
    policy = H2OPolicy(budget=3, sink_size=1, local_size=1, n_buffer=0.0)
    attn = np.array([0.9, 0.08, 0.01, 0.01], dtype=float)
    policy.initialize(attn)
    assert policy.last_select_stats is not None
    assert float(policy.last_select_stats["ndcg_final"]) == 1.0


def test_v2o_differs_from_h2o_same_inputs():
    attn = np.array([0.9, 0.08, 0.01, 0.01], dtype=float)
    v = np.array([0.1, 0.1, 0.95, 0.3], dtype=float)
    h2o = H2OPolicy(budget=3, sink_size=1, local_size=1, n_buffer=0.0)
    v2o = V2OPolicy(budget=3, sink_size=1, local_size=1, n_buffer=0.0)
    keep_h = h2o.initialize(attn)
    keep_v = v2o.initialize(attn, v_override=v)
    assert keep_h.sum() == keep_v.sum()
    assert not np.array_equal(keep_h, keep_v)


def test_v2o_respects_sink_local():
    policy = V2OPolicy(budget=4, sink_size=2, local_size=1, n_buffer=0.0)
    attn = np.ones(6, dtype=float)
    v = np.zeros(6, dtype=float)
    v[3] = 1.0
    keep = policy.initialize(attn, v_override=v)
    assert keep[0] and keep[1]
    assert keep[5]


def test_v2o_value_length_mismatch_raises():
    policy = V2OPolicy(budget=4, sink_size=1, local_size=1, n_buffer=0.0)
    try:
        policy.initialize(np.ones(4, dtype=float), v_override=np.ones(3, dtype=float))
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_rankkv_value_dynamic_uses_rankkv_buffer():
    policy = _policy_factory(
        strategy="rankkv_value_dynamic_per_layer",
        budget=4,
        sink_size=1,
        local_size=1,
        overflow_ratio=0.25,
        delta=0.9,
        seed=42,
    )
    assert isinstance(policy, V2OPolicy)
    assert policy.B == 4
    assert policy.B_max == 5


def test_pareto_controller_factory_wires_frozen_action_limits():
    policies = _make_policies(
        strategy="rankkv_dynamic_per_layer",
        n_layers=3,
        budget_tokens=8,
        sink_size=1,
        local_size=2,
        overflow_ratio=0.10,
        delta=0.9,
        seed=42,
        freq_gamma=0.0,
        ndcg_mode="set",
        delta_mode="pareto_swap_cap_v1",
        pareto_min_ndcg=0.85,
        pareto_swap_cap=0.39,
    )
    assert len(policies) == 3
    for policy in policies.values():
        assert isinstance(policy, RankKVPolicy)
        assert policy.delta_mode == "pareto_swap_cap_v1"
        assert policy.pareto_min_ndcg == 0.85
        assert policy.pareto_swap_cap == 0.39


def test_rankkv_freq_gamma0_matches_canonical():
    attn = np.array([0.9, 0.8, 0.7, 0.1, 0.05, 0.01], dtype=float)
    value = np.array([0.0, 0.1, 0.9, 0.2, 0.3, 0.0], dtype=float)
    base = RankKVPolicy(budget=4, sink_size=1, local_size=1, n_buffer=0.0, delta=0.85)
    freq0 = RankKVPolicy(
        budget=4,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        freq_gamma=0.0,
    )
    keep_base = base.initialize(attn, v_override=value)
    keep_freq0 = freq0.initialize(attn, v_override=value)
    assert np.array_equal(keep_base, keep_freq0)


def test_rankkv_freq_gamma_records_stats_and_budget():
    policy = RankKVPolicy(
        budget=4,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        freq_gamma=1.0,
    )
    attn = np.array([0.0, 100.0, 2.0, 1.0, 0.5, 0.0], dtype=float)
    value = np.array([0.0, 0.0, 0.9, 0.8, 0.7, 0.0], dtype=float)
    keep = policy.initialize(attn, v_override=value)
    assert keep.sum() == 4
    assert keep[0] and keep[5]
    assert policy.last_select_stats is not None
    assert policy.last_select_stats["freq_gamma"] == 1.0


def test_rankkv_freq_strategy_factory_roundtrip():
    policy = _policy_factory(
        strategy="rankkv_freq_dynamic_per_layer",
        budget=4,
        sink_size=1,
        local_size=1,
        overflow_ratio=0.25,
        delta=0.9,
        seed=42,
        freq_gamma=1.5,
    )
    assert isinstance(policy, RankKVPolicy)
    assert policy.B == 4
    assert policy.B_max == 5
    assert policy.freq_gamma == 1.5


def test_rankkv_pos_mode_factory_and_stats():
    policy = _policy_factory(
        strategy="rankkv_dynamic_per_layer",
        budget=4,
        sink_size=1,
        local_size=1,
        overflow_ratio=0.25,
        delta=0.9,
        seed=42,
        ndcg_mode="pos",
    )
    assert isinstance(policy, RankKVPolicy)
    assert policy.ndcg_mode == "pos"
    # Monopoly-style inputs: high-a tokens have low v.
    attn = np.array([0.9, 0.08, 0.05, 0.02, 0.01, 0.01], dtype=float)
    value = np.array([0.0, 0.1, 0.2, 0.9, 0.8, 0.0], dtype=float)
    keep = policy.initialize(attn, v_override=value)
    assert keep.sum() == 4
    stats = policy.last_select_stats
    assert stats["ndcg_mode"] == "pos"
    assert stats["ndcg_final"] >= 0.9 - 1e-6
    assert "swap_count" in stats and "pool_size" in stats and "swap_ratio" in stats
    assert 0 <= stats["swap_count"] <= stats["pool_size"]


def test_rankkv_adaptive_keep_gini_discrete_tiers():
    edges = (0.2, 0.3, 0.4, 0.5)
    # Uniform attention -> low Gini -> delta tier 1.00 (pure H2O, zero swap).
    policy = RankKVPolicy(
        budget=4,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        delta_mode="adaptive_keep_gini_discrete",
        gini_bin_edges=edges,
    )
    attn = np.ones(6, dtype=float) / 6.0
    value = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)
    policy.initialize(attn, v_override=value)
    stats = policy.last_select_stats
    assert stats["delta_layer"] == 1.0
    assert stats["swap_count"] == 0
    assert "keep_gini" in stats and "keep_div" in stats and "swap_yield" in stats

    # Skewed middle attention -> high keep-Gini -> aggressive delta tier (0.80).
    policy2 = RankKVPolicy(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        delta_mode="adaptive_keep_gini_discrete",
        gini_bin_edges=edges,
    )
    attn2 = np.array([0.01, 0.92, 0.04, 0.02, 0.01, 0.01], dtype=float)
    policy2.initialize(attn2, v_override=value)
    stats2 = policy2.last_select_stats
    assert stats2 is not None
    assert stats2["delta_layer"] == 0.8
    assert stats2["keep_gini"] > edges[3]


def test_rankkv_adaptive_keep_gini_discrete_v2_tiers():
    edges = (0.2, 0.3, 0.4)
    policy = RankKVPolicy(
        budget=4,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        delta_mode="adaptive_keep_gini_discrete_v2",
        gini_bin_edges=edges,
    )
    attn = np.ones(6, dtype=float) / 6.0
    value = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)
    policy.initialize(attn, v_override=value)
    stats = policy.last_select_stats
    assert stats["delta_layer"] == 1.0
    assert stats["swap_count"] == 0

    policy2 = RankKVPolicy(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        delta_mode="adaptive_keep_gini_discrete_v2",
        gini_bin_edges=edges,
    )
    attn2 = np.array([0.01, 0.92, 0.04, 0.02, 0.01, 0.01], dtype=float)
    policy2.initialize(attn2, v_override=value)
    stats2 = policy2.last_select_stats
    assert stats2 is not None
    assert stats2["delta_layer"] == 0.85
    assert stats2["keep_gini"] > edges[2]


def test_rankkv_adaptive_keep_gini_discrete_v3_tiers():
    edges = (0.2, 0.35)
    policy = RankKVPolicy(
        budget=4,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        delta_mode="adaptive_keep_gini_discrete_v3",
        gini_bin_edges=edges,
    )
    attn = np.ones(6, dtype=float) / 6.0
    value = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)
    policy.initialize(attn, v_override=value)
    stats = policy.last_select_stats
    assert stats["delta_layer"] == 1.0

    policy2 = RankKVPolicy(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        delta_mode="adaptive_keep_gini_discrete_v3",
        gini_bin_edges=edges,
    )
    attn2 = np.array([0.01, 0.92, 0.04, 0.02, 0.01, 0.01], dtype=float)
    policy2.initialize(attn2, v_override=value)
    stats2 = policy2.last_select_stats
    assert stats2 is not None
    assert stats2["delta_layer"] == 0.90
    assert stats2["keep_gini"] > edges[1]


def test_rankkv_adaptive_keep_gini_discrete_v4_tiers():
    edges = (0.2, 0.3, 0.4, 0.5)
    policy = RankKVPolicy(
        budget=4,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        delta_mode="adaptive_keep_gini_discrete_v4",
        gini_bin_edges=edges,
    )
    attn = np.ones(6, dtype=float) / 6.0
    value = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5], dtype=float)
    policy.initialize(attn, v_override=value)
    stats = policy.last_select_stats
    assert stats["delta_layer"] == 1.0

    policy2 = RankKVPolicy(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta=0.85,
        delta_mode="adaptive_keep_gini_discrete_v4",
        gini_bin_edges=edges,
    )
    attn2 = np.array([0.01, 0.92, 0.04, 0.02, 0.01, 0.01], dtype=float)
    policy2.initialize(attn2, v_override=value)
    stats2 = policy2.last_select_stats
    assert stats2 is not None
    assert stats2["delta_layer"] == 0.80
    assert stats2["keep_gini"] > edges[3]


def test_rankkv_set_delta_updates_floor():
    policy = RankKVPolicy(budget=4, sink_size=1, local_size=1, n_buffer=0.0, delta=0.99)
    assert policy.delta == 0.99
    policy.set_delta(0.85)
    assert policy.delta == 0.85
    try:
        policy.set_delta(0.0)
        assert False, "expected ValueError for delta=0"
    except ValueError:
        pass


def test_rankkv_pos_mode_swap_zero_at_delta_one():
    policy = RankKVPolicy(
        budget=4, sink_size=1, local_size=1, n_buffer=0.0, delta=1.0, ndcg_mode="pos"
    )
    attn = np.array([0.9, 0.08, 0.05, 0.02, 0.01, 0.01], dtype=float)
    value = np.array([0.0, 0.1, 0.2, 0.9, 0.8, 0.0], dtype=float)
    policy.initialize(attn, v_override=value)
    # delta=1.0 => pos-NDCG admits mu*>0 up to the membership-flip point while
    # the kept SET stays equal to S* (zero KV swap) -- the high-delta safe band.
    assert policy.last_select_stats["swap_count"] == 0
    assert policy.last_select_stats["ndcg_final"] >= 1.0 - 1e-6


def test_rankkv_pos_mode_swap_positive_at_low_delta():
    # Same inputs, lower delta => swaps begin (set diverges from S*).
    policy = RankKVPolicy(
        budget=4, sink_size=1, local_size=1, n_buffer=0.0, delta=0.5, ndcg_mode="pos"
    )
    attn = np.array([0.9, 0.08, 0.05, 0.02, 0.01, 0.01], dtype=float)
    value = np.array([0.0, 0.1, 0.2, 0.9, 0.8, 0.0], dtype=float)
    policy.initialize(attn, v_override=value)
    stats = policy.last_select_stats
    assert stats["swap_count"] > 0
    assert stats["ndcg_final"] >= 0.5 - 1e-6


def test_permute_middle_v_is_bijection_seeded():
    rng = np.random.default_rng(0)
    v = rng.random(64)
    out = permute_middle_v(v, seed=42, event=0)
    assert out.shape == v.shape
    assert not np.array_equal(out, v)
    np.testing.assert_allclose(np.sort(out), np.sort(v))
    again = permute_middle_v(v, seed=42, event=0)
    np.testing.assert_array_equal(out, again)
    other = permute_middle_v(v, seed=42, event=1)
    assert not np.array_equal(out, other)


def test_shuffle_v_leaves_a_unchanged_and_mu0_returns_s_star():
    t, sink, local, b_mid = 48, 2, 4, 12
    budget = b_mid + sink + local
    rng = np.random.default_rng(7)
    a = rng.random(t)
    v = rng.random(t)
    # High-v on low-a tokens so aligned v actually moves keep when δ < 1.
    order = np.argsort(a)
    v[order[:16]] = 0.99
    v[order[-16:]] = 0.01
    a_copy = a.copy()

    kwargs = dict(
        budget=budget,
        sink_size=sink,
        local_size=local,
        n_buffer=0.0,
        delta_mode="fixed",
        ndcg_mode="set",
    )
    pol_h2o = RankKVPolicy(delta=1.0, shuffle_v=False, **kwargs)
    keep_star = pol_h2o.initialize(a.copy(), v_override=v.copy())

    pol_sh_mu0 = RankKVPolicy(delta=1.0, shuffle_v=True, shuffle_v_seed=42, **kwargs)
    keep_sh_mu0 = pol_sh_mu0.initialize(a.copy(), v_override=v.copy())
    np.testing.assert_array_equal(keep_sh_mu0, keep_star)
    np.testing.assert_allclose(pol_sh_mu0.cumulative, a_copy)
    assert pol_sh_mu0.last_select_stats["shuffle_v"] is True
    assert int(pol_sh_mu0.last_select_stats["mu_star"]) == 0 or float(
        pol_sh_mu0.last_select_stats["mu_star"]
    ) == 0.0

    pol_al = RankKVPolicy(delta=0.85, shuffle_v=False, **kwargs)
    keep_al = pol_al.initialize(a.copy(), v_override=v.copy())
    pol_sh = RankKVPolicy(delta=0.85, shuffle_v=True, shuffle_v_seed=42, **kwargs)
    keep_sh = pol_sh.initialize(a.copy(), v_override=v.copy())
    np.testing.assert_allclose(pol_sh.cumulative, a_copy)
    np.testing.assert_allclose(pol_sh.value_scores, pol_al.value_scores)
    assert keep_al.sum() == keep_sh.sum() == budget
    assert not np.array_equal(keep_al, keep_sh)
    # Protected sink/local never shuffled out.
    assert keep_sh[:sink].all() and keep_sh[-local:].all()
    assert keep_al[:sink].all() and keep_al[-local:].all()

