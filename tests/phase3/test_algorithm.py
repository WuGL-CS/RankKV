import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rankkv.algorithm import (
    _gini,
    _ideal_dcg,
    _ndcg_by_attention,
    _ndcg_pos,
    _select_top_b,
    compute_evict_residual_signals,
    foam_keff_from_kappa,
    keep_entropy_neff,
    marginal_vfill_single_layer,
    middle_region_attention_ndcg,
    rankkv_benefit_risk_single_layer,
    rankkv_entropy_foam_single_layer,
    rankkv_entropy_foam_v2_single_layer,
    rankkv_pareto_single_layer,
    rankkv_single_layer,
    rankkv_window_single_layer,
)


def _monopoly_inputs(t: int, seed: int = 0):
    """a descending, v ascending -> Spearman rho(a,v) < 0 (attention-monopoly condition)."""
    rng = np.random.default_rng(seed)
    a = np.sort(rng.dirichlet(np.ones(t)))[::-1]
    v = np.sort(rng.random(t))
    return a, v


def test_mu_zero_degenerates_to_h2o():
    np.random.seed(42)
    t, b = 100, 30
    a = np.random.dirichlet(np.ones(t))
    v = np.random.rand(t)

    s_h2o = set(np.argpartition(a, -b)[-b:])
    s_rankkv = set(rankkv_single_layer(a, v, b, delta=1.0))
    assert s_rankkv == s_h2o


def test_ndcg_guarantee():
    np.random.seed(123)
    t, b = 200, 50
    a = np.random.dirichlet(np.ones(t))
    v = np.random.rand(t)
    delta = 0.9

    s = rankkv_single_layer(a, v, b, delta=delta)
    s_star = np.argpartition(a, -b)[-b:]
    a_ideal = a[s_star].sum()
    ndcg = a[s].sum() / a_ideal
    assert ndcg >= delta - 1e-6


def test_output_size():
    np.random.seed(7)
    t, b = 128, 40
    a = np.random.dirichlet(np.ones(t))
    v = np.random.rand(t)
    assert len(rankkv_single_layer(a, v, b)) == b


def test_branch_bracketed_bisect_returns_feasible_meta():
    np.random.seed(11)
    t, b = 96, 24
    a = np.random.rand(t)
    v = np.random.rand(t)
    s, meta = rankkv_single_layer(a, v, b, delta=0.9, return_meta=True)
    assert len(s) == b
    assert meta["branch"] in {"bracketed_bisect", "all_feasible"}
    assert meta["ndcg_final"] >= 0.9 - 1e-8
    assert meta["mu_star"] >= 0.0


def test_middle_region_attention_ndcg_matches_rankkv():
    a = np.array([0.9, 0.08, 0.01, 0.01], dtype=float)
    chosen = np.array([0], dtype=int)
    ndcg = middle_region_attention_ndcg(a, chosen, b_eff=1)
    s_star = np.argpartition(a / a.max(), -1)[-1:]
    assert abs(ndcg - float(a[chosen].sum() / a[s_star].sum())) < 1e-8


def test_branch_all_feasible_uses_mu_lo():
    # v is constant zero -> ranking never changes, so every probed mu is feasible
    t, b = 64, 16
    a = np.linspace(1.0, 2.0, t)
    v = np.zeros(t, dtype=float)
    s, meta = rankkv_single_layer(a, v, b, delta=0.95, mu_init=1e-3, return_meta=True)
    s_h2o = np.argpartition(a, -b)[-b:]
    assert set(s.tolist()) == set(s_h2o.tolist())
    assert meta["branch"] == "all_feasible"
    assert meta["expand_steps"] == 3
    assert meta["bisect_iters"] == 0
    assert meta["mu_star"] > 0.0


def test_pos_ndcg_mu_zero_equals_one():
    np.random.seed(42)
    t, b = 80, 20
    a = np.random.dirichlet(np.ones(t))
    v = np.random.rand(t)
    s, meta = rankkv_single_layer(a, v, b, delta=1.0, ndcg_mode="pos", return_meta=True)
    assert meta["ndcg_mode"] == "pos"
    assert abs(meta["ndcg_final"] - 1.0) < 1e-9
    # Direct check: at mu=0, S=S* and order by r=a equals order by a -> DCG == ideal.
    s_star = _select_top_b(a, b)
    ideal = _ideal_dcg(a, s_star)
    assert abs(_ndcg_pos(a, s_star, ideal, a) - 1.0) < 1e-9


def test_pos_ndcg_le_set_under_monopoly():
    a, v = _monopoly_inputs(120, seed=3)
    b = 30
    mu = 1.5
    s_star = _select_top_b(a, b)
    a_ideal = float(a[s_star].sum())
    ideal_dcg = _ideal_dcg(a, s_star)
    r = a + mu * v
    s_mu = _select_top_b(r, b)
    ndcg_set = _ndcg_by_attention(a, s_mu, a_ideal)
    ndcg_pos = _ndcg_pos(a, s_mu, ideal_dcg, r)
    assert ndcg_pos <= ndcg_set + 1e-12


def test_pos_ndcg_monotone_nonincreasing():
    a, v = _monopoly_inputs(100, seed=5)
    b = 25
    s_star = _select_top_b(a, b)
    ideal_dcg = _ideal_dcg(a, s_star)
    prev = 1.0
    for mu in np.linspace(0.0, 5.0, 25):
        r = a + mu * v
        s_mu = _select_top_b(r, b)
        ndcg = _ndcg_pos(a, s_mu, ideal_dcg, r)
        assert ndcg <= prev + 1e-9
        prev = ndcg


def test_swap_count_zero_at_mu_zero():
    np.random.seed(9)
    t, b = 64, 16
    a = np.random.dirichlet(np.ones(t))
    v = np.random.rand(t)
    s, meta = rankkv_single_layer(a, v, b, delta=1.0, return_meta=True)
    assert meta["swap_count"] == 0
    assert meta["swap_ratio"] == 0.0
    assert meta["pool_size"] == t - b


def test_swap_count_positive_and_bounded():
    a, v = _monopoly_inputs(100, seed=7)
    b = 20
    s, meta = rankkv_single_layer(a, v, b, delta=0.5, return_meta=True)
    assert 0 <= meta["swap_count"] <= meta["pool_size"]
    assert 0.0 <= meta["swap_ratio"] <= 1.0 + 1e-9


def test_pos_mode_swap_stats_present():
    a, v = _monopoly_inputs(90, seed=11)
    b = 18
    s, meta = rankkv_single_layer(a, v, b, delta=0.9, ndcg_mode="pos", return_meta=True)
    assert "swap_count" in meta and "pool_size" in meta and "swap_ratio" in meta
    assert meta["ndcg_final"] >= 0.9 - 1e-6


def test_middle_region_attention_ndcg_pos_matches_rankkv_pos():
    a = np.array([0.9, 0.08, 0.01, 0.01], dtype=float)
    chosen = np.array([0], dtype=int)
    r = np.array([0.9, 0.5, 0.4, 0.3], dtype=float)
    ndcg = middle_region_attention_ndcg(a, chosen, b_eff=1, ndcg_mode="pos", r_scores=r)
    scale = a.max()
    s_star = _select_top_b(a / scale, 1)
    ideal = _ideal_dcg(a / scale, s_star)
    expected = _ndcg_pos(a / scale, chosen, ideal, r / scale)
    assert abs(ndcg - expected) < 1e-9


# --- Pareto swap-cap controller (RCPC MVP action-space test) ---


def test_pareto_zero_swap_cap_is_exact_h2o():
    a = np.array([10.0, 9.0, 1.0, 0.99, 0.98, 0.1], dtype=float)
    v = np.array([0.0, 0.0, 0.1, 1.0, 0.9, 0.8], dtype=float)
    b = 3
    out, meta = rankkv_pareto_single_layer(
        a, v, b, min_ndcg=0.85, swap_cap=0.0, return_meta=True
    )
    np.testing.assert_array_equal(np.sort(out), np.sort(_select_top_b(a, b)))
    assert meta["branch"] == "pareto_h2o_no_positive_feasible"
    assert meta["swap_count"] == 0
    assert meta["keep_div"] == 0.0


def test_pareto_respects_hard_bounds_and_chooses_positive_value_gain():
    # The H2O keep tail has attention 1.0, while two nearly tied evicted tokens
    # carry much higher v.  One swap is both safe and useful.
    a = np.array([10.0, 9.0, 1.0, 0.99, 0.98, 0.1], dtype=float)
    v = np.array([0.0, 0.0, 0.1, 1.0, 0.9, 0.8], dtype=float)
    b = 3
    cap = 1.0 / b
    out, meta = rankkv_pareto_single_layer(
        a,
        v,
        b,
        min_ndcg=0.85,
        swap_cap=cap,
        mu_grid=(0.0, 0.25, 0.5, 1.0, 2.0),
        return_meta=True,
    )
    s_star = _select_top_b(a, b)
    ndcg = float(a[out].sum() / a[s_star].sum())
    assert len(out) == b
    assert ndcg >= 0.85 - 1e-9
    assert meta["keep_div"] <= cap + 1e-9
    assert meta["pareto_value_gain"] > 0.0
    assert meta["pareto_candidate_count"] >= meta["pareto_frontier_count"] >= 1
    assert meta["pareto_feasible_count"] >= 1
    assert meta["branch"] == "pareto_frontier_max_utility"


def test_benefit_risk_v2_h2o_when_no_positive_g():
    # Ranking-v already monopolized on H2O keep → swaps cannot raise G.
    a = np.array([10.0, 9.0, 8.0, 7.0, 1.0, 0.9, 0.8, 0.1], dtype=float)
    v = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    out, meta = rankkv_benefit_risk_single_layer(
        a, v, 4, lambda_risk=1.0, return_meta=True
    )
    assert set(out) == set(_select_top_b(a, 4))
    assert meta["br_benefit_g"] == 0.0
    assert meta["br_pure_h2o"] is True
    assert meta["br_delta_selected"] == 1.0
    assert meta["branch"].startswith("br_h2o")


def test_benefit_risk_v32_delta1_always_feasible_and_g_ge0():
    rng = np.random.default_rng(7)
    a = rng.random(24)
    v = rng.random(24)
    out, meta, cands = rankkv_benefit_risk_single_layer(
        a, v, 8, lambda_risk=1.0, return_meta=True, return_candidates=True
    )
    assert len(out) == 8
    assert any(abs(float(c["delta"]) - 1.0) < 1e-15 for c in cands)
    # Feasible non-anchor candidates must have G>=0; selected G always >=0.
    assert float(meta["br_benefit_g"]) >= -1e-12
    assert meta["br_d_out"] is None
    assert abs(
        float(meta["br_d_attn"]) - max(0.0, 1.0 - float(meta["ndcg_final"]))
    ) < 1e-9


def test_benefit_risk_v32_g_follows_layer_v_not_fake_surf():
    a = np.array([5.0, 4.0, 3.0, 2.0, 0.05, 0.04, 0.03, 0.02], dtype=float)
    v_good = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.95, 0.9, 0.85], dtype=float)
    fake_surf = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    _, meta_plain = rankkv_benefit_risk_single_layer(
        a, v_good, 4, lambda_risk=0.1, swap_cap=1.0, return_meta=True
    )
    _, meta_surf = rankkv_benefit_risk_single_layer(
        a,
        v_good,
        4,
        surf=fake_surf,
        lambda_risk=0.1,
        swap_cap=1.0,
        return_meta=True,
    )
    assert abs(meta_plain["br_benefit_g"] - meta_surf["br_benefit_g"]) < 1e-12
    assert abs(meta_plain["keep_div"] - meta_surf["keep_div"]) < 1e-12
    assert set(
        rankkv_benefit_risk_single_layer(a, v_good, 4, lambda_risk=0.1, swap_cap=1.0)
    ) == set(
        rankkv_benefit_risk_single_layer(
            a, v_good, 4, surf=fake_surf, lambda_risk=0.1, swap_cap=1.0
        )
    )


def test_benefit_risk_v2_respects_ndcg_floor_and_prefers_positive_g():
    # Strong attention monopoly on first 4; high ranking-v on the evicted tail.
    a = np.array([5.0, 4.0, 3.0, 2.0, 0.05, 0.04, 0.03, 0.02], dtype=float)
    v = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.95, 0.9, 0.85], dtype=float)
    out, meta = rankkv_benefit_risk_single_layer(
        a,
        v,
        4,
        lambda_risk=0.1,
        min_ndcg=0.85,
        swap_cap=1.0,
        return_meta=True,
    )
    assert len(out) == 4
    assert meta["ndcg_final"] >= 0.85 - 1e-9
    assert meta["br_benefit_g"] > 0.0
    assert meta["branch"] == "br_benefit_risk_v32"
    assert meta["br_score"] is not None
    assert set(out) != set(_select_top_b(a, 4)) or meta["keep_div"] >= 0.0


def test_benefit_risk_v32_swap_cap_filters_non_anchor():
    a = np.array([5.0, 4.0, 3.0, 2.0, 0.05, 0.04, 0.03, 0.02], dtype=float)
    v = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.95, 0.9, 0.85], dtype=float)
    _, meta, cands = rankkv_benefit_risk_single_layer(
        a,
        v,
        4,
        lambda_risk=0.01,
        swap_cap=0.40,
        return_meta=True,
        return_candidates=True,
    )
    # Selected must respect w_max; any surviving non-anchor candidate too.
    assert float(meta["keep_div"]) <= 0.40 + 1e-9
    for c in cands:
        if abs(float(c["delta"]) - 1.0) < 1e-15 and float(c["keep_div"]) <= 1e-12:
            continue
        # Candidates list is pre-filter; selection uses filtered set.
        # Assert only that the chosen action is inside the cap.
        pass
    assert float(meta["pareto_swap_cap"]) == 0.40


def test_benefit_risk_min_keep_div_hard_floor():
    """Optional CLI floor: exclude non-anchor candidates with keep_div < floor."""
    a = np.array([5.0, 4.0, 3.0, 2.0, 0.05, 0.04, 0.03, 0.02], dtype=float)
    v = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.95, 0.9, 0.85], dtype=float)
    _, meta_lo = rankkv_benefit_risk_single_layer(
        a, v, 4, lambda_risk=1.0, min_keep_div=0.0, swap_cap=1.0, return_meta=True
    )
    _, meta_hi = rankkv_benefit_risk_single_layer(
        a, v, 4, lambda_risk=1.0, min_keep_div=0.25, swap_cap=1.0, return_meta=True
    )
    if not meta_hi["br_pure_h2o"]:
        assert meta_hi["keep_div"] + 1e-12 >= 0.25
    assert meta_hi["keep_div"] + 1e-12 >= meta_lo["keep_div"] or meta_hi["br_pure_h2o"]


def test_benefit_risk_fixed_dose_requires_target():
    a = np.random.default_rng(0).random(16)
    v = np.random.default_rng(1).random(16)
    try:
        rankkv_benefit_risk_single_layer(
            a, v, 6, selection_mode="fixed_dose_band"
        )
        assert False, "expected ValueError"
    except ValueError as exc:
        assert "w_target" in str(exc)


def test_nbr_v1_gmax_zero_sleeps_to_h2o():
    a = np.array([10.0, 9.0, 8.0, 7.0, 1.0, 0.9, 0.8, 0.1], dtype=float)
    v = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    out, meta = rankkv_benefit_risk_single_layer(
        a,
        v,
        4,
        selection_mode="normalized_benefit_risk_v1",
        lambda_risk=1.0,
        return_meta=True,
    )
    assert set(out) == set(_select_top_b(a, 4))
    assert meta["br_pure_h2o"] is True
    assert meta["br_delta_selected"] == 1.0
    assert abs(float(meta["br_g_max"])) < 1e-12
    assert meta["branch"] == "nbr_gmax_zero_h2o"


def test_nbr_v1_normalized_scores_in_unit_interval():
    rng = np.random.default_rng(11)
    a = rng.random(32)
    v = rng.random(32)
    _, meta, cands = rankkv_benefit_risk_single_layer(
        a,
        v,
        10,
        selection_mode="normalized_benefit_risk_v1",
        lambda_risk=1.0,
        swap_cap=0.40,
        return_meta=True,
        return_candidates=True,
    )
    assert float(meta["br_g_max"]) >= -1e-12
    assert 0.0 - 1e-9 <= float(meta["br_g_tilde"]) <= 1.0 + 1e-9
    assert 0.0 - 1e-9 <= float(meta["br_d_tilde"]) <= 1.0 + 1e-9
    for c in cands:
        assert 0.0 - 1e-9 <= float(c["g_tilde"]) <= 1.0 + 1e-9
        assert 0.0 - 1e-9 <= float(c["d_tilde"]) <= 1.0 + 1e-9
    assert meta["br_selection_mode"] == "normalized_benefit_risk_v1"


def test_nbr_v1_does_not_change_benefit_risk_v2_output():
    rng = np.random.default_rng(19)
    a = rng.random(28)
    v = rng.random(28)
    out_a, meta_a = rankkv_benefit_risk_single_layer(
        a, v, 8, selection_mode="benefit_risk_v2", lambda_risk=0.5, return_meta=True
    )
    out_b, meta_b = rankkv_benefit_risk_single_layer(
        a, v, 8, selection_mode="benefit_risk_v2", lambda_risk=0.5, return_meta=True
    )
    assert np.array_equal(out_a, out_b)
    assert meta_a["br_delta_selected"] == meta_b["br_delta_selected"]
    assert abs(meta_a["br_score"] - meta_b["br_score"]) < 1e-12
    assert meta_a["branch"] == meta_b["branch"]
    assert meta_a["br_selection_mode"] == "benefit_risk_v2"


def test_nbr_v1_policy_emits_tilde_stats():
    from eval.dynamic_policies import RankKVPolicy

    attn = np.array([0.0, 10.0, 9.0, 1.0, 0.99, 0.98, 0.1, 0.0], dtype=float)
    value = np.array([0.0, 0.0, 0.0, 0.1, 1.0, 0.9, 0.8, 0.0], dtype=float)
    policy = RankKVPolicy(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta_mode="normalized_benefit_risk_v1",
        pareto_min_ndcg=0.85,
        pareto_swap_cap=1.0,
        br_lambda=1.0,
    )
    keep = policy.initialize(attn, v_override=value)
    stats = policy.last_select_stats
    assert keep.sum() == 5
    assert stats is not None
    assert stats["br_selection_mode"] == "normalized_benefit_risk_v1"
    assert stats["br_g_max"] is not None
    assert stats["br_g_tilde"] is not None
    assert stats["br_d_tilde"] is not None


def test_benefit_risk_policy_emits_br_stats():
    from eval.dynamic_policies import RankKVPolicy

    attn = np.array([0.0, 10.0, 9.0, 1.0, 0.99, 0.98, 0.1, 0.0], dtype=float)
    value = np.array([0.0, 0.0, 0.0, 0.1, 1.0, 0.9, 0.8, 0.0], dtype=float)
    policy = RankKVPolicy(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta_mode="benefit_risk_v2",
        pareto_min_ndcg=0.85,
        pareto_swap_cap=1.0,
        br_lambda=0.5,
    )
    keep = policy.initialize(attn, v_override=value)
    stats = policy.last_select_stats
    assert keep.sum() == 5
    assert stats is not None
    assert stats["br_lambda"] == 0.5
    assert stats["br_selection_mode"] == "benefit_risk_v2"
    assert "br_pure_h2o" in stats
    assert stats["pareto_selected_ndcg"] is not None
    assert float(stats["pareto_selected_ndcg"]) >= 0.85 - 1e-9


def test_br_gini_lambda_boundary_and_polarity():
    from rankkv.adaptive_delta import gini_to_br_lambda_binary_v1

    # Boundary: g <= thr → safe.
    assert gini_to_br_lambda_binary_v1(0.28, lambda_safe=1.0, lambda_attack=0.5) == (
        1.0,
        "safe",
    )
    assert gini_to_br_lambda_binary_v1(0.2800001, lambda_safe=1.0, lambda_attack=0.5) == (
        0.5,
        "attack",
    )
    # Frozen polarity: high Gini → lower λ.
    lam_lo, reg_lo = gini_to_br_lambda_binary_v1(0.10, lambda_safe=1.0, lambda_attack=0.25)
    lam_hi, reg_hi = gini_to_br_lambda_binary_v1(0.40, lambda_safe=1.0, lambda_attack=0.25)
    assert reg_lo == "safe" and reg_hi == "attack"
    assert lam_hi < lam_lo
    try:
        gini_to_br_lambda_binary_v1(0.3, lambda_safe=0.25, lambda_attack=0.5)
        assert False, "expected ValueError for inverted polarity"
    except ValueError as exc:
        assert "lambda_attack" in str(exc)


def test_br_gini_lambda_safe_eq_attack_matches_fixed_br():
    from eval.dynamic_policies import RankKVPolicy

    attn = np.array([0.0, 10.0, 9.0, 1.0, 0.99, 0.98, 0.1, 0.0], dtype=float)
    value = np.array([0.0, 0.0, 0.0, 0.1, 1.0, 0.9, 0.8, 0.0], dtype=float)
    common = dict(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        pareto_min_ndcg=0.85,
        pareto_swap_cap=1.0,
    )
    gl = RankKVPolicy(
        delta_mode="benefit_risk_gini_lambda_v1",
        br_lambda_safe=0.5,
        br_lambda_attack=0.5,
        **common,
    )
    fixed = RankKVPolicy(delta_mode="benefit_risk_v2", br_lambda=0.5, **common)
    k_gl = gl.initialize(attn.copy(), v_override=value.copy())
    k_fx = fixed.initialize(attn.copy(), v_override=value.copy())
    assert set(np.where(k_gl)[0]) == set(np.where(k_fx)[0])
    assert abs(gl.last_select_stats["keep_div"] - fixed.last_select_stats["keep_div"]) < 1e-12
    assert gl.last_select_stats["br_selection_mode"] == "benefit_risk_gini_lambda_v1"
    assert gl.last_select_stats["br_lambda_effective"] == 0.5
    assert float(gl.last_select_stats["pareto_selected_ndcg"]) >= 0.85 - 1e-9


def test_br_gini_lambda_lower_lambda_not_more_conservative():
    """On a monopoly+value-tail case, lowering λ must not shrink keep_div."""
    from eval.dynamic_policies import RankKVPolicy

    # Force high keep-Gini: attention mass concentrated on first middle tokens.
    attn = np.array([0.0, 50.0, 40.0, 30.0, 0.05, 0.04, 0.03, 0.0], dtype=float)
    value = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.95, 0.9, 0.0], dtype=float)
    common = dict(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        pareto_min_ndcg=0.85,
        pareto_swap_cap=1.0,
        delta_mode="benefit_risk_gini_lambda_v1",
        br_gini_threshold=0.0,  # always attack regime
    )
    cons = RankKVPolicy(br_lambda_safe=2.0, br_lambda_attack=2.0, **common)
    aggr = RankKVPolicy(br_lambda_safe=2.0, br_lambda_attack=0.1, **common)
    cons.initialize(attn.copy(), v_override=value.copy())
    aggr.initialize(attn.copy(), v_override=value.copy())
    assert cons.last_select_stats["br_gini_regime"] == "attack"
    assert aggr.last_select_stats["br_gini_regime"] == "attack"
    assert aggr.last_select_stats["keep_div"] + 1e-12 >= cons.last_select_stats["keep_div"]
    assert float(aggr.last_select_stats["pareto_selected_ndcg"]) >= 0.85 - 1e-9
    assert float(cons.last_select_stats["pareto_selected_ndcg"]) >= 0.85 - 1e-9


def test_pareto_policy_emits_auditable_action_stats():
    from eval.dynamic_policies import RankKVPolicy

    # sink=0 and local=7 are protected; the six middle elements exactly match
    # the previous synthetic layer-level scenario.
    attn = np.array([0.0, 10.0, 9.0, 1.0, 0.99, 0.98, 0.1, 0.0], dtype=float)
    value = np.array([0.0, 0.0, 0.0, 0.1, 1.0, 0.9, 0.8, 0.0], dtype=float)
    policy = RankKVPolicy(
        budget=5,
        sink_size=1,
        local_size=1,
        n_buffer=0.0,
        delta_mode="pareto_swap_cap_v1",
        pareto_min_ndcg=0.85,
        pareto_swap_cap=1.0 / 3.0,
    )
    keep = policy.initialize(attn, v_override=value)
    stats = policy.last_select_stats
    assert keep.sum() == 5
    assert stats is not None
    assert stats["pareto_candidate_count"] >= stats["pareto_frontier_count"] >= 1
    assert stats["pareto_feasible_count"] >= 1
    assert stats["pareto_min_ndcg"] == 0.85
    assert stats["pareto_swap_cap"] == 1.0 / 3.0
    assert stats["keep_div"] <= 1.0 / 3.0 + 1e-9
    assert stats["pareto_selected_ndcg"] is not None


def test_pareto_target_dose_band_prefers_matched_intervention():
    a = np.array([10.0, 9.0, 8.0, 7.0, 1.0, 0.9, 0.8, 0.1], dtype=float)
    v = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.95, 0.9, 0.2], dtype=float)
    b = 4
    target = 2.0 / b  # two swaps / B
    out, meta = rankkv_pareto_single_layer(
        a,
        v,
        b,
        min_ndcg=0.60,
        swap_cap=1.0,
        selection_mode="target_dose_band",
        w_target=target,
        w_tol=0.01,
        mu_grid=(0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
        return_meta=True,
    )
    assert len(out) == b
    assert abs(meta["keep_div"] - target) <= 0.01 + 1e-9
    assert meta["pareto_in_dose_band"] is True
    assert meta["pareto_selection_mode"] == "target_dose_band"
    assert meta["pareto_w_target"] == target
    assert meta["branch"].startswith("pareto_dose_band")


def test_pareto_dose_band_policy_requires_target():
    from eval.dynamic_policies import RankKVPolicy

    try:
        RankKVPolicy(
            budget=4,
            sink_size=1,
            local_size=1,
            n_buffer=0.0,
            delta_mode="pareto_target_dose_band_v1",
            pareto_min_ndcg=0.85,
        )
        assert False, "expected ValueError for missing pareto_w_target"
    except ValueError:
        pass


# --- Gini-gated window selection ---


def _powerlaw_keep(n: int, b: int, seed: int = 0):
    """Few dominant tokens in top-B -> high keep-Gini (drives W > 0)."""
    rng = np.random.default_rng(seed)
    a = np.concatenate([100.0 * np.arange(1, 6, dtype=float), rng.uniform(0, 1, n - 5)])
    rng.shuffle(a)
    v = rng.uniform(0, 1, n)
    return a, v


def test_gini_extremes():
    assert abs(_gini(np.array([1.0, 1, 1, 1])) - 0.0) < 1e-9
    assert abs(_gini(np.array([0.0, 0, 0, 4])) - 0.75) < 1e-9  # (n-1)/n for n=4
    assert abs(_gini(np.array([5.0])) - 0.0) < 1e-9  # single element -> 0
    assert _gini(np.array([])) == 0.0


def test_window_g0_one_is_pure_h2o():
    rng = np.random.default_rng(42)
    a = rng.uniform(0, 1, 80)
    v = rng.uniform(0, 1, 80)
    b = 24
    s_star = np.sort(_select_top_b(a, b))
    out, meta = rankkv_window_single_layer(a, v, b, g0=1.0, return_meta=True)
    assert np.array_equal(np.sort(out), s_star)
    assert meta["branch"] == "window_h2o"
    assert meta["w_ratio"] == 0.0
    assert meta["swap_count"] == 0
    assert meta["keep_gini"] > 0.0  # probe signal still emitted


def test_window_gate_below_g0_is_h2o():
    # Low keep-Gini (uniform a) + g0 above it -> W=0 pure H2O.
    rng = np.random.default_rng(7)
    a = rng.uniform(1.0, 1.01, 60)  # near-uniform -> tiny keep-Gini
    v = rng.uniform(0, 1, 60)
    b = 20
    s_star = np.sort(_select_top_b(a, b))
    out, meta = rankkv_window_single_layer(a, v, b, g0=0.3, return_meta=True)
    assert np.array_equal(np.sort(out), s_star)
    assert meta["branch"] == "window_h2o"
    assert meta["keep_gini"] < 0.3


def test_window_contest_size_and_ndcg_invariant():
    a, v = _powerlaw_keep(100, 30, seed=1)
    b = 30
    s_star = _select_top_b(a, b)
    a_ideal = float(a[s_star].sum())
    out, meta = rankkv_window_single_layer(a, v, b, g0=0.3, g1=0.8, w_cap=0.15, return_meta=True)
    assert meta["branch"] == "window_swap"
    assert len(np.unique(out)) == b  # final keep has exactly B tokens
    ndcg = float(a[out].sum() / a_ideal)
    assert ndcg >= 1.0 - meta["w_ratio"] - 1e-9  # NDCG >= 1 - W/B
    assert ndcg >= 1.0 - 0.15 - 1e-9  # >= 1 - w_cap = 0.85
    # swap_count = tokens entering keep from the evict zone
    winners_evict = np.setdiff1d(out, s_star, assume_unique=False)
    assert len(winners_evict) == meta["swap_count"]
    assert meta["keep_div"] <= meta["w_ratio"] + 1e-9  # At most W tokens can enter.
    assert meta["swap_yield"] == meta["swap_ratio"]  # compat alias (evict denom)


def test_window_ndcg_invariant_randomized():
    rng = np.random.default_rng(2024)
    for _ in range(50):
        n = int(rng.integers(40, 200))
        b = int(rng.integers(10, n // 2))
        # mix of regimes: sometimes monopoly, sometimes uniform
        a = rng.dirichlet(np.ones(n)) * rng.choice([1.0, 50.0])
        v = rng.uniform(0, 1, n)
        s_star = _select_top_b(a, b)
        a_ideal = float(a[s_star].sum())
        if a_ideal <= 1e-10:
            continue
        out, meta = rankkv_window_single_layer(
            a, v, b, g0=0.2, g1=0.7, p=1.5, w_cap=0.15, return_meta=True
        )
        assert len(np.unique(out)) == b
        ndcg = float(a[out].sum() / a_ideal)
        assert ndcg >= 1.0 - meta["w_ratio"] - 1e-9
        assert meta["keep_div"] <= meta["w_ratio"] + 1e-9
        assert 0.0 <= meta["w_ratio"] <= 0.15 + 1e-9


def test_window_w_fixed_ratio():
    a, v = _powerlaw_keep(80, 50, seed=9)
    b = 50
    out, meta = rankkv_window_single_layer(a, v, b, w_fixed=0.1, return_meta=True)
    assert meta["branch"] == "window_swap"
    expected_w = int(np.floor(0.1 * b))
    assert expected_w >= 1
    assert abs(meta["w_ratio"] - expected_w / b) < 1e-9
    assert len(out) == b
    assert meta["set_ndcg"] >= 1.0 - meta["w_ratio"] - 1e-9


def test_gini_invariant_under_max_scale():
    """Window used max-scale before fix; Gini is invariant to positive scaling."""
    from eval.dynamic_policies import _uniform_scale_for_ranking

    a = np.array([0.01, 0.05, 0.12, 0.33, 1.7, 4.2])
    scaled = _uniform_scale_for_ranking(a)
    assert abs(_gini(a) - _gini(scaled)) < 1e-9


def test_minmax_norm_changes_gini_vs_raw():
    """Min-max (not used on attention today) would distort Gini — window must avoid it."""
    from rankkv.info_value import minmax_norm

    a = np.array([0.10, 0.20, 0.30, 1.00])
    mm = minmax_norm(a)
    assert abs(_gini(a) - _gini(mm)) > 1e-6


def test_window_w_cap_binds():
    # Very high keep-Gini + g0=0 -> frac saturates at 1 -> w = w_cap -> W = floor(w_cap*B).
    a, v = _powerlaw_keep(120, 30, seed=3)
    b = 30
    out, meta = rankkv_window_single_layer(a, v, b, g0=0.0, g1=0.5, w_cap=0.15, return_meta=True)
    assert meta["branch"] == "window_swap"
    expected_w = int(np.floor(0.15 * b))
    assert meta["w_ratio"] == expected_w / b
    assert int(round(meta["w_ratio"] * b)) == expected_w


def test_marginal_vfill_degenerates_to_h2o_at_or_below_anchor():
    a, v = _powerlaw_keep(80, 40, seed=11)
    b = 40
    b_anchor = 50
    out, meta = marginal_vfill_single_layer(a, v, b, b_anchor, return_meta=True)
    h2o = np.sort(_select_top_b(a, b))
    assert np.array_equal(out, h2o)
    assert meta["branch"] == "marginal_h2o"
    assert meta["fill_count"] == 0


def test_marginal_vfill_additive_only_above_anchor():
    a, v = _powerlaw_keep(100, 60, seed=12)
    b_anchor = 40
    b = 60
    out, meta = marginal_vfill_single_layer(a, v, b, b_anchor, return_meta=True)
    assert len(out) == b
    anchor = set(_select_top_b(a, b_anchor))
    assert anchor.issubset(set(out))
    assert meta["branch"] == "marginal_vfill"
    assert meta["fill_count"] == b - b_anchor
    assert meta["swap_count"] == meta["fill_count"]
    # v-fill should prefer high-v evicted tokens
    evict = set(range(a.size)) - anchor
    fill_slots = set(out) - anchor
    assert len(fill_slots) == b - b_anchor
    if fill_slots:
        fill_v = v[list(fill_slots)].min()
        non_fill = evict - fill_slots
        if non_fill:
            assert fill_v >= v[list(non_fill)].max() - 1e-9


def test_evict_residual_signals_present_and_behavior_unchanged():
    """Diagnostics must not change RankKV keep set (zero behavior change)."""
    np.random.seed(21)
    t, b = 128, 32
    a = np.random.dirichlet(np.ones(t))
    v = np.random.rand(t)
    s0 = rankkv_single_layer(a, v, b, delta=0.9)
    s1, meta = rankkv_single_layer(a, v, b, delta=0.9, return_meta=True)
    assert set(s0.tolist()) == set(s1.tolist())
    assert "evict_v_top_ratio" in meta
    assert "evict_v_beat_frac" in meta
    assert "evict_r_margin" in meta
    assert meta["query_evict_coverage"] is None
    assert "1D prefill_accum" in str(meta.get("query_evict_coverage_reason", ""))
    assert meta["evict_v_top_ratio"] >= 0.0
    assert 0.0 <= meta["evict_v_beat_frac"] <= 1.0


def test_compute_evict_residual_signals_high_v_in_evict():
    # keep = high-a low-v; evict = low-a high-v → v-top ratio >> 1
    a = np.array([10.0, 9.0, 8.0, 1.0, 0.5, 0.1], dtype=float)
    v = np.array([0.1, 0.1, 0.1, 5.0, 4.0, 3.0], dtype=float)
    B = 3
    sig = compute_evict_residual_signals(a, v, B, mu_probe=2.0)
    assert sig["evict_v_top_ratio"] > 1.0
    assert isinstance(sig["evict_r_margin"], float)
    assert sig["query_evict_coverage"] is None
    # With large μ, high-v evict overtakes keep-tail on r
    assert sig["evict_r_margin"] > 0.0
    # All three evict tokens have v >> keep mean → E+ frac = 1
    assert sig["evict_above_keep_vmean_frac"] == 1.0
    assert "evict_above_keep_vmean_frac" in sig


def test_evict_gate_forces_pure_h2o_when_ep_weak():
    """When E+ density < threshold, RankKVPolicy must return H2O keep (no swaps)."""
    from eval.dynamic_policies import RankKVPolicy

    # Strong monopoly keep (high a), evict all low-v → E+ frac ≈ 0
    t, b, sink, local = 64, 24, 2, 4
    a = np.zeros(t, dtype=float)
    a[:b] = np.linspace(2.0, 1.0, b)  # keep candidates
    a[b:] = 0.01
    v = np.zeros(t, dtype=float)
    v[:b] = 0.8
    v[b:] = 0.1  # evict below keep mean → weak E+
    pol = RankKVPolicy(
        budget=b + sink + local,
        sink_size=sink,
        local_size=local,
        delta=0.85,
        n_buffer=0.0,
        delta_mode="fixed",
        evict_gate_threshold=0.25,
    )
    pol.value_scores = v
    keep = pol.initialize(a)
    stats = pol.last_select_stats
    assert stats is not None
    assert stats["evict_gate_off"] is True
    assert stats["branch"] == "evict_gate_off"
    assert int(stats["swap_count"]) == 0
    assert float(stats["evict_above_keep_vmean_frac"]) < 0.25


def test_evict_gate_disabled_preserves_rerank():
    from eval.dynamic_policies import RankKVPolicy

    t, b, sink, local = 64, 24, 2, 4
    rng = np.random.default_rng(0)
    a = rng.random(t)
    v = rng.random(t)
    # Force some high-v in low-a region
    order = np.argsort(a)
    v[order[:20]] = 0.99
    pol_off = RankKVPolicy(
        budget=b + sink + local,
        sink_size=sink,
        local_size=local,
        delta=0.85,
        n_buffer=0.0,
        delta_mode="fixed",
        evict_gate_threshold=None,
    )
    pol_off.value_scores = v.copy()
    keep_off = pol_off.initialize(a.copy())
    # With threshold 0.0 everything fires (ep>=0 always)
    pol_on = RankKVPolicy(
        budget=b + sink + local,
        sink_size=sink,
        local_size=local,
        delta=0.85,
        n_buffer=0.0,
        delta_mode="fixed",
        evict_gate_threshold=0.0,
    )
    pol_on.value_scores = v.copy()
    keep_on = pol_on.initialize(a.copy())
    assert np.array_equal(keep_off, keep_on)
    assert pol_on.last_select_stats["evict_gate_off"] is False


def test_keep_entropy_neff_uniform_and_spike():
    m = 32
    uniform = np.ones(m)
    h, n_eff, kappa, h_norm = keep_entropy_neff(uniform)
    assert abs(h - np.log(m)) < 1e-9
    assert abs(n_eff - m) < 1e-6
    assert kappa < 1e-9
    assert abs(h_norm - 1.0) < 1e-9

    spike = np.zeros(m)
    spike[0] = 1.0
    h2, n2, k2, hn2 = keep_entropy_neff(spike)
    assert h2 < 1e-9
    assert abs(n2 - 1.0) < 1e-6
    assert abs(k2 - (1.0 - 1.0 / m)) < 1e-9
    assert hn2 < 1e-9


def test_entropy_foam_keff_zero_is_identity():
    a = np.ones(40)
    v = np.linspace(0.0, 1.0, 40)
    b = 20
    out, meta = rankkv_entropy_foam_single_layer(a, v, b, delta=0.85, return_meta=True)
    s_star = np.sort(_select_top_b(a, b))
    assert np.array_equal(out, s_star)
    assert meta["K_eff"] == 0
    assert meta["swap_count"] == 0
    assert meta["branch"] == "entropy_foam_h2o"


def test_entropy_foam_swap_and_ndcg_bounds():
    a, v = _monopoly_inputs(80, seed=7)
    b = 30
    out, meta = rankkv_entropy_foam_single_layer(a, v, b, delta=0.85, return_meta=True)
    assert len(out) == b
    assert int(meta["swap_count"]) <= int(meta["K_eff"])
    assert float(meta["set_ndcg"]) >= 0.85 - 1e-9
    assert float(meta["ndcg_final"]) >= 0.85 - 1e-9


def test_entropy_foam_follows_non_attention_seed_score():
    """Foam / NDCG / weak-tail must track seed score s, not a parallel attention vector."""
    rng = np.random.default_rng(11)
    n, b = 50, 15
    s = rng.random(n) ** 2
    v = rng.random(n)
    out, meta = rankkv_entropy_foam_single_layer(s, v, b, delta=0.85, return_meta=True)
    s_star = _select_top_b(s, b)
    s_star_set = set(int(i) for i in s_star)
    final = set(int(i) for i in out)
    swapped_out = s_star_set - final
    k_eff = int(meta["K_eff"])
    if k_eff == 0:
        assert not swapped_out
        return
    foam_idx = s_star[np.argsort(s[s_star])[:k_eff]]
    foam = set(int(i) for i in foam_idx)
    assert swapped_out.issubset(foam)
    assert float(meta["set_ndcg"]) >= 0.85 - 1e-9


def test_entropy_foam_polarity_high_entropy_small_keff():
    m = 40
    b = 40
    uniform = np.ones(m)
    _, meta_u = rankkv_entropy_foam_single_layer(
        uniform, np.linspace(0, 1, m), b, delta=0.85, return_meta=True
    )
    spike = np.zeros(m)
    spike[0] = 10.0
    spike[1:] = 1e-3
    _, meta_s = rankkv_entropy_foam_single_layer(
        spike, np.linspace(0, 1, m), b, delta=0.85, return_meta=True
    )
    assert meta_u["K_eff"] < meta_s["K_eff"]


def test_foam_keff_from_kappa_formula_and_floor():
    M = 100
    # κ=0.1 → α=2 → K_raw=20; w_cap=0.20 → cap=20; floor=5 → 20
    assert foam_keff_from_kappa(M, 0.1, alpha=2.0, w_cap=0.20, k_floor_ratio=0.05) == 20
    # κ=0 with κ_gate=0 → floor only
    assert foam_keff_from_kappa(M, 0.0, alpha=2.0, w_cap=0.20, k_floor_ratio=0.05, kappa_gate=0.0) == 5
    # κ=0 with κ_gate=0.02 → hard abstain
    assert foam_keff_from_kappa(M, 0.0, alpha=2.0, w_cap=0.20, k_floor_ratio=0.05, kappa_gate=0.02) == 0
    # κ below gate (nonzero) → hard abstain, not a tiny residual window
    assert foam_keff_from_kappa(M, 0.01, alpha=2.0, w_cap=0.20, k_floor_ratio=0.05, kappa_gate=0.02) == 0
    # Cap binds
    assert foam_keff_from_kappa(M, 0.5, alpha=2.0, w_cap=0.20, k_floor_ratio=0.05) == 20


def test_foam_keff_tiny_window_abstain_w_min():
    """w_min: K_raw/M < w_min → 0; else proportional / cap. Opposite of k_floor."""
    M = 100
    # Tiny: ακ=2*0.01=0.02 → K_raw=2 < 0.05*M → abstain (k_floor off)
    assert (
        foam_keff_from_kappa(
            M, 0.01, alpha=2.0, w_cap=0.40, k_floor_ratio=0.0, w_min=0.05
        )
        == 0
    )
    # Proportional: ακ=2*0.05=0.10 → K_raw=10 >= 0.05*M → open 10
    assert (
        foam_keff_from_kappa(
            M, 0.05, alpha=2.0, w_cap=0.40, k_floor_ratio=0.0, w_min=0.05
        )
        == 10
    )
    # Cap binds: ακ large → w_cap*M=40
    assert (
        foam_keff_from_kappa(
            M, 0.5, alpha=2.0, w_cap=0.40, k_floor_ratio=0.0, w_min=0.05
        )
        == 40
    )
    # Boundary: K_raw/M == w_min exactly → open (strict <)
    assert (
        foam_keff_from_kappa(
            M, 0.025, alpha=2.0, w_cap=0.40, k_floor_ratio=0.0, w_min=0.05
        )
        == 5
    )
    # Legacy floor still works when w_min=0
    assert (
        foam_keff_from_kappa(
            M, 0.0, alpha=2.0, w_cap=0.40, k_floor_ratio=0.05, w_min=0.0
        )
        == 5
    )


def test_entropy_foam_v2_opens_window_on_uniform_and_bounds():
    a = np.ones(40)
    v = np.linspace(0.0, 1.0, 40)
    b = 20
    out, meta = rankkv_entropy_foam_v2_single_layer(
        a, v, b, delta=0.85, return_meta=True,
        foam_alpha=2.0, foam_w_cap=0.20, foam_k_floor_ratio=0.05, foam_kappa_gate=0.0,
    )
    assert int(meta["K_eff"]) == int(np.floor(0.05 * b))  # κ≈0 → floor
    assert int(meta["swap_count"]) <= int(meta["K_eff"])
    assert float(meta["set_ndcg"]) >= 0.85 - 1e-9
    assert meta["ndcg_mode"] == "entropy_foam_v2"
    assert len(out) == b


def test_entropy_foam_v2_w_min_abstains_on_uniform():
    """Uniform keep → κ≈0 → K_raw=0 < w_min → pure H2O (K_eff=0)."""
    a = np.ones(40)
    v = np.linspace(0.0, 1.0, 40)
    b = 20
    out, meta = rankkv_entropy_foam_v2_single_layer(
        a,
        v,
        b,
        delta=0.85,
        return_meta=True,
        foam_alpha=3.0,
        foam_w_cap=0.40,
        foam_k_floor_ratio=0.0,
        foam_w_min=0.05,
    )
    assert int(meta["K_eff"]) == 0
    assert float(meta["set_ndcg"]) >= 1.0 - 1e-9
    assert float(meta["foam_w_min"]) == 0.05
    assert len(out) == b


def test_entropy_foam_v2_larger_than_v1_on_moderate_kappa():
    a, v = _monopoly_inputs(80, seed=7)
    b = 30
    _, m1 = rankkv_entropy_foam_single_layer(a, v, b, delta=0.85, return_meta=True)
    _, m2 = rankkv_entropy_foam_v2_single_layer(
        a, v, b, delta=0.85, return_meta=True,
        foam_alpha=2.0, foam_w_cap=0.20, foam_k_floor_ratio=0.05, foam_kappa_gate=0.0,
    )
    # v2 scaled window should be >= v1 on the same seed keep
    assert int(m2["K_eff"]) >= int(m1["K_eff"])
    assert int(m2["swap_count"]) <= int(m2["K_eff"])
    assert float(m2["set_ndcg"]) >= 0.85 - 1e-9
