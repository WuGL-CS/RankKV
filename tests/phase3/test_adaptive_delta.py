import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis.gini import attention_monopoly_index, sample_monopoly_signal
from rankkv.adaptive_delta import (
    DELTA_TIERS,
    DELTA_TIERS_D9,
    DELTA_TIERS_ENTROPY_V2,
    DELTA_TIERS_ENTROPY_V5,
    DELTA_TIERS_V2,
    DELTA_TIERS_V3,
    ONLINE_BAND_STEP,
    OnlineKeepGiniBandScheduler,
    OnlineKeepGiniQuantileScheduler,
    _band_edges_from_q25,
    entropy_to_delta_discrete_v2,
    entropy_to_delta_discrete_v5,
    gini_to_br_lambda_binary_v1,
    gini_to_delta,
    gini_to_delta_discrete,
    gini_to_delta_discrete_d9,
    gini_to_delta_discrete_v2,
    gini_to_delta_discrete_v3,
    gini_to_delta_discrete_v4,
    rank_percentile_to_delta_v2,
)
from rankkv.algorithm import _gini, _shannon_entropy_norm


def test_gini_to_delta_discrete_tiers():
    edges = (0.2, 0.3, 0.4, 0.5)
    assert gini_to_delta_discrete(0.0, edges) == DELTA_TIERS[0]
    assert gini_to_delta_discrete(0.2, edges) == DELTA_TIERS[0]
    assert gini_to_delta_discrete(0.25, edges) == DELTA_TIERS[1]
    assert gini_to_delta_discrete(0.35, edges) == DELTA_TIERS[2]
    assert gini_to_delta_discrete(0.45, edges) == DELTA_TIERS[3]
    assert gini_to_delta_discrete(0.9, edges) == DELTA_TIERS[4]


def test_gini_to_delta_discrete_v2_tiers():
    edges = (0.2, 0.3, 0.4)
    assert gini_to_delta_discrete_v2(0.0, edges) == DELTA_TIERS_V2[0]
    assert gini_to_delta_discrete_v2(0.2, edges) == DELTA_TIERS_V2[0]
    assert gini_to_delta_discrete_v2(0.25, edges) == DELTA_TIERS_V2[1]
    assert gini_to_delta_discrete_v2(0.35, edges) == DELTA_TIERS_V2[2]
    assert gini_to_delta_discrete_v2(0.9, edges) == DELTA_TIERS_V2[3]


def test_gini_to_delta_discrete_v2_monotone():
    edges = (0.2, 0.3, 0.4)
    prev = 2.0
    for g in np.linspace(0.0, 1.0, 20):
        d = gini_to_delta_discrete_v2(float(g), edges)
        assert d <= prev + 1e-9
        prev = d


def test_gini_to_br_lambda_binary_v1_polarity_and_boundary():
    assert gini_to_br_lambda_binary_v1(0.0)[1] == "safe"
    assert gini_to_br_lambda_binary_v1(0.28) == (1.0, "safe")
    assert gini_to_br_lambda_binary_v1(0.29) == (0.5, "attack")
    # High Gini → lower λ (G4-aligned polarity).
    assert (
        gini_to_br_lambda_binary_v1(0.4, lambda_safe=1.0, lambda_attack=0.25)[0]
        < gini_to_br_lambda_binary_v1(0.1, lambda_safe=1.0, lambda_attack=0.25)[0]
    )


def test_gini_to_delta_discrete_v2_rev_polarity():
    from rankkv.adaptive_delta import gini_to_delta_discrete_v2_rev

    edges = (0.24, 0.28, 0.32)
    # Low Gini → aggressive (0.85); high Gini → conservative (1.00)
    assert gini_to_delta_discrete_v2_rev(0.0, edges) == DELTA_TIERS_V2[3]
    assert gini_to_delta_discrete_v2_rev(0.9, edges) == DELTA_TIERS_V2[0]
    assert gini_to_delta_discrete_v2_rev(0.0, edges) == gini_to_delta_discrete_v2(0.9, edges)
    assert gini_to_delta_discrete_v2_rev(0.9, edges) == gini_to_delta_discrete_v2(0.0, edges)
    prev = -1.0
    for g in np.linspace(0.0, 1.0, 20):
        d = gini_to_delta_discrete_v2_rev(float(g), edges)
        assert d >= prev - 1e-9
        prev = d


def test_gini_to_delta_discrete_d9_tiers():
    edges = (0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34)
    assert len(DELTA_TIERS_D9) == 9
    assert gini_to_delta_discrete_d9(0.0, edges) == DELTA_TIERS_D9[0]
    assert gini_to_delta_discrete_d9(0.20, edges) == DELTA_TIERS_D9[0]
    assert gini_to_delta_discrete_d9(0.21, edges) == DELTA_TIERS_D9[1]
    assert gini_to_delta_discrete_d9(0.25, edges) == DELTA_TIERS_D9[3]
    assert gini_to_delta_discrete_d9(0.33, edges) == DELTA_TIERS_D9[7]
    assert gini_to_delta_discrete_d9(0.9, edges) == DELTA_TIERS_D9[8]
    assert DELTA_TIERS_D9 == (1.00, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.85)


def test_gini_to_delta_discrete_d9_monotone():
    edges = (0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34)
    prev = 2.0
    for g in np.linspace(0.0, 1.0, 40):
        d = gini_to_delta_discrete_d9(float(g), edges)
        assert d <= prev + 1e-9
        prev = d


def test_gini_to_delta_discrete_v3_tiers():
    edges = (0.25, 0.35)
    assert gini_to_delta_discrete_v3(0.0, edges) == DELTA_TIERS_V3[0]
    assert gini_to_delta_discrete_v3(0.25, edges) == DELTA_TIERS_V3[0]
    assert gini_to_delta_discrete_v3(0.30, edges) == DELTA_TIERS_V3[1]
    assert gini_to_delta_discrete_v3(0.9, edges) == DELTA_TIERS_V3[2]


def test_gini_to_delta_discrete_v4_tiers():
    edges = (0.2, 0.3, 0.4, 0.5)
    assert gini_to_delta_discrete_v4(0.0, edges) == DELTA_TIERS[0]
    assert gini_to_delta_discrete_v4(0.25, edges) == DELTA_TIERS[1]
    assert gini_to_delta_discrete_v4(0.35, edges) == DELTA_TIERS[2]
    assert gini_to_delta_discrete_v4(0.45, edges) == DELTA_TIERS[3]
    assert gini_to_delta_discrete_v4(0.9, edges) == DELTA_TIERS[4]


def test_gini_to_delta_discrete_v4_monotone():
    edges = (0.2, 0.3, 0.4, 0.5)
    prev = 2.0
    for g in np.linspace(0.0, 1.0, 20):
        d = gini_to_delta_discrete_v4(float(g), edges)
        assert d <= prev + 1e-9
        prev = d


def test_gini_to_delta_discrete_v3_monotone():
    edges = (0.25, 0.35)
    prev = 2.0
    for g in np.linspace(0.0, 1.0, 20):
        d = gini_to_delta_discrete_v3(float(g), edges)
        assert d <= prev + 1e-9
        prev = d


def test_gini_to_delta_discrete_monotone():
    edges = (0.2, 0.3, 0.4, 0.5)
    prev = 2.0
    for g in np.linspace(0.0, 1.0, 20):
        d = gini_to_delta_discrete(float(g), edges)
        assert d <= prev + 1e-9
        prev = d


def test_gini_to_delta_endpoints():
    # Low monopoly -> conservative (delta_hi).
    assert abs(gini_to_delta(0.10, g_lo=0.30, g_hi=0.70, delta_hi=0.99, delta_lo=0.85) - 0.99) < 1e-9
    # High monopoly -> aggressive (delta_lo).
    assert abs(gini_to_delta(0.90, g_lo=0.30, g_hi=0.70, delta_hi=0.99, delta_lo=0.85) - 0.85) < 1e-9


def test_gini_to_delta_monotone_decreasing():
    prev = 1.0
    for g in np.linspace(0.0, 1.0, 25):
        d = gini_to_delta(float(g), g_lo=0.30, g_hi=0.70, delta_hi=0.99, delta_lo=0.85)
        assert d <= prev + 1e-9
        prev = d


def test_gini_to_delta_clamped():
    # Below g_lo -> delta_hi; above g_hi -> delta_lo.
    assert abs(gini_to_delta(-1.0, 0.30, 0.70, 0.99, 0.85) - 0.99) < 1e-9
    assert abs(gini_to_delta(2.0, 0.30, 0.70, 0.99, 0.85) - 0.85) < 1e-9


def test_gini_to_delta_midpoint():
    d = gini_to_delta(0.50, g_lo=0.30, g_hi=0.70, delta_hi=0.99, delta_lo=0.85)
    assert abs(d - (0.99 + 0.85) / 2) < 1e-9


def test_sample_monopoly_signal_layer0_only():
    # Concentrated layer 0 (one token dominates) vs uniform layer 1.
    t, sink, local, budget = 64, 4, 8, 32
    a0 = np.zeros(t); a0[10] = 1.0  # extreme monopoly
    a1 = np.ones(t)
    g0 = sample_monopoly_signal({0: a0}, sink, local, budget)
    g1 = sample_monopoly_signal({0: a1}, sink, local, budget)
    assert g0 > g1
    # Direct cross-check on layer-0-only (the streaming injection signal).
    mid0 = a0[sink:t - local]
    assert abs(g0 - attention_monopoly_index(mid0, budget - sink - local)) < 1e-9
    # Cross-layer mean when both layers present.
    mid1 = a1[sink:t - local]
    g_expected = float(np.mean([
        attention_monopoly_index(mid0, budget - sink - local),
        attention_monopoly_index(mid1, budget - sink - local),
    ]))
    assert abs(sample_monopoly_signal({0: a0, 1: a1}, sink, local, budget) - g_expected) < 1e-9


def test_sample_monopoly_signal_empty_returns_zero():
    assert sample_monopoly_signal({}, 4, 8, 32) == 0.0
    # Too-small middle region -> skip -> 0.0
    assert sample_monopoly_signal({0: np.ones(10)}, 4, 8, 32) == 0.0


def test_entropy_to_delta_discrete_v2_tiers():
    edges = (0.979, 0.983, 0.986)
    assert entropy_to_delta_discrete_v2(0.99, edges) == DELTA_TIERS_ENTROPY_V2[0]
    assert entropy_to_delta_discrete_v2(0.985, edges) == DELTA_TIERS_ENTROPY_V2[1]
    assert entropy_to_delta_discrete_v2(0.981, edges) == DELTA_TIERS_ENTROPY_V2[2]
    assert entropy_to_delta_discrete_v2(0.90, edges) == DELTA_TIERS_ENTROPY_V2[3]


def test_entropy_to_delta_discrete_v2_monotone_increasing_in_h():
    edges = (0.979, 0.983, 0.986)
    prev = -1.0
    for h in np.linspace(0.90, 1.0, 25):
        d = entropy_to_delta_discrete_v2(float(h), edges)
        assert d >= prev - 1e-9
        prev = d


def test_shannon_entropy_anticorrelated_with_gini():
    rng = np.random.default_rng(0)
    gs, hs = [], []
    for _ in range(40):
        x = rng.random(64) ** rng.uniform(0.5, 4.0)
        gs.append(_gini(x))
        hs.append(_shannon_entropy_norm(x))
    corr = float(np.corrcoef(gs, hs)[0, 1])
    assert corr < -0.5


def test_entropy_to_delta_discrete_v5_tiers():
    edges = (0.976, 0.979, 0.982, 0.985, 0.988)
    assert entropy_to_delta_discrete_v5(0.995, edges) == DELTA_TIERS_ENTROPY_V5[0]
    assert entropy_to_delta_discrete_v5(0.9865, edges) == DELTA_TIERS_ENTROPY_V5[1]
    assert entropy_to_delta_discrete_v5(0.9835, edges) == DELTA_TIERS_ENTROPY_V5[2]
    assert entropy_to_delta_discrete_v5(0.9805, edges) == DELTA_TIERS_ENTROPY_V5[3]
    assert entropy_to_delta_discrete_v5(0.9775, edges) == DELTA_TIERS_ENTROPY_V5[4]
    assert entropy_to_delta_discrete_v5(0.90, edges) == DELTA_TIERS_ENTROPY_V5[5]
    assert DELTA_TIERS_ENTROPY_V5 == (1.00, 0.99, 0.97, 0.95, 0.90, 0.85)


def test_entropy_to_delta_discrete_v5_monotone_increasing_in_h():
    edges = (0.976, 0.979, 0.982, 0.985, 0.988)
    prev = -1.0
    for h in np.linspace(0.90, 1.0, 40):
        d = entropy_to_delta_discrete_v5(float(h), edges)
        assert d >= prev - 1e-9
        prev = d


def test_online_quantile_cold_start_medium():
    sched = OnlineKeepGiniQuantileScheduler()
    d = sched.map(0.55)
    assert abs(d - DELTA_TIERS_V2[1]) < 1e-12  # 0.95
    assert sched.last_p is not None and abs(sched.last_p - 0.5) < 1e-12
    assert sched.diagnostics()["online_n"] == 1


def test_online_quantile_monotone_in_batch():
    """Within one growing history, higher g → lower or equal δ (after all mapped)."""
    # Feed ascending ginies one-by-one; each map sees different n, so compare
    # a final simultaneous ranking via rank_percentile on fixed batch.
    vals = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    deltas = []
    for g in vals:
        n_le = sum(1 for x in vals if x <= g)
        p = (n_le - 0.5) / len(vals)
        deltas.append(rank_percentile_to_delta_v2(p))
    for i in range(1, len(deltas)):
        assert deltas[i] <= deltas[i - 1] + 1e-12


def test_online_quantile_scheduler_relative_monotone():
    sched = OnlineKeepGiniQuantileScheduler()
    # Seed with a spread so later high-g gets aggressive tier
    for g in [0.2, 0.3, 0.4, 0.5]:
        sched.map(g)
    d_low = OnlineKeepGiniQuantileScheduler()
    for g in [0.2, 0.3, 0.4, 0.5]:
        d_low.map(g)
    # Fresh schedulers with same prefix, then low vs high
    s1 = OnlineKeepGiniQuantileScheduler()
    s2 = OnlineKeepGiniQuantileScheduler()
    for g in [0.25, 0.35, 0.45]:
        s1.map(g)
        s2.map(g)
    d_lo = s1.map(0.20)  # lowest relative
    d_hi = s2.map(0.90)  # highest relative
    assert d_lo >= d_hi - 1e-12


def test_online_quantile_equal_mass_on_uniform():
    sched = OnlineKeepGiniQuantileScheduler()
    # 40 distinct ascending values → four bins of ~10 each at end
    from collections import Counter

    counts: Counter[float] = Counter()
    for i in range(40):
        d = sched.map(0.01 * (i + 1))
        counts[d] += 1
    # After all 40, last observation is highest → 0.85; but counts accumulate
    # over the path. Check final-batch equal-mass via rank on full set:
    vals = [0.01 * (i + 1) for i in range(40)]
    final_counts: Counter[float] = Counter()
    for g in vals:
        n_le = sum(1 for x in vals if x <= g)
        p = (n_le - 0.5) / len(vals)
        final_counts[rank_percentile_to_delta_v2(p)] += 1
    assert all(9 <= final_counts[t] <= 11 for t in DELTA_TIERS_V2)


def test_online_quantile_matches_v2_on_aligned_edges():
    """When edges = empirical quartiles of a fixed set, v2 absolute map matches rank map."""
    vals = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    arr = np.sort(np.asarray(vals, dtype=float))
    n = len(arr)

    def q(p: float) -> float:
        idx = p * (n - 1)
        lo = int(np.floor(idx))
        hi = int(np.ceil(idx))
        if lo == hi:
            return float(arr[lo])
        w = idx - lo
        return float(arr[lo] * (1.0 - w) + arr[hi] * w)

    edges = (q(0.25), q(0.5), q(0.75))
    for g in vals:
        n_le = sum(1 for x in vals if x <= g)
        p = (n_le - 0.5) / n
        d_rank = rank_percentile_to_delta_v2(p)
        d_abs = gini_to_delta_discrete_v2(g, edges)
        # Boundary ties may differ by one tier; allow adjacent
        assert abs(d_rank - d_abs) < 0.06 or d_rank == d_abs


def test_online_quantile_reset():
    sched = OnlineKeepGiniQuantileScheduler()
    sched.map(0.4)
    sched.map(0.6)
    assert len(sched.history) == 2
    sched.reset()
    assert len(sched.history) == 0
    d = sched.map(0.9)
    assert abs(d - 0.95) < 1e-12


def _band_sample(sched: OnlineKeepGiniBandScheduler, ginies: list[float]) -> list[float]:
    sched.begin_sample()
    deltas = [sched.map(g) for g in ginies]
    sched.end_prefill()
    sched.end_sample()
    return deltas


def test_online_band_cold_start_all_delta_one():
    sched = OnlineKeepGiniBandScheduler(mode="band", min_samples=4, window_samples=8)
    deltas = _band_sample(sched, [0.10, 0.20, 0.50, 0.80])
    assert all(abs(d - 1.00) < 1e-12 for d in deltas)
    assert sched.n_commits == 0
    assert sched.policy_edges is None


def test_online_band_no_commit_before_min_samples():
    sched = OnlineKeepGiniBandScheduler(mode="band", min_samples=4, window_samples=8)
    ginies = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34]
    for _ in range(3):
        _band_sample(sched, ginies)
    assert sched.n_commits == 0
    assert sched.policy_edges is None


def test_online_band_first_commit_when_stable():
    sched = OnlineKeepGiniBandScheduler(mode="band", min_samples=4, window_samples=8)
    ginies = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34]
    for _ in range(4):
        _band_sample(sched, ginies)
    assert sched.n_commits == 1
    assert sched.policy_edges is not None
    assert sched.stable is True
    e0, e1, e2 = sched.policy_edges
    assert abs(e1 - e0 - ONLINE_BAND_STEP) < 1e-12
    assert abs(e2 - e0 - 2 * ONLINE_BAND_STEP) < 1e-12


def test_online_band_small_delta_no_recut():
    sched = OnlineKeepGiniBandScheduler(
        mode="band", min_samples=4, window_samples=4, commit_tau=0.02
    )
    base = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34]
    for _ in range(4):
        _band_sample(sched, base)
    assert sched.n_commits == 1
    committed = sched.policy_edges
    shifted = [g + 0.004 for g in base]
    for _ in range(4):
        _band_sample(sched, shifted)
    assert sched.n_commits == 1
    assert sched.policy_edges == committed


def test_online_band_commit_tau_recut():
    sched = OnlineKeepGiniBandScheduler(
        mode="band", min_samples=4, window_samples=4, commit_tau=0.02
    )
    low = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34]
    for _ in range(4):
        _band_sample(sched, low)
    assert sched.n_commits == 1
    e0_old = sched.policy_edges[0]
    high = [g + 0.08 for g in low]
    for _ in range(5):
        _band_sample(sched, high)
    assert sched.n_commits >= 2
    assert abs(sched.policy_edges[0] - e0_old) + 1e-12 >= 0.02


def test_online_band_window_eviction():
    sched = OnlineKeepGiniBandScheduler(mode="band", min_samples=2, window_samples=2)
    a = [0.20, 0.21, 0.22, 0.23]
    b = [0.30, 0.31, 0.32, 0.33]
    c = [0.40, 0.41, 0.42, 0.43]
    _band_sample(sched, a)
    _band_sample(sched, b)
    assert sched.diagnostics()["online_n_samples"] == 2
    n_after_b = sched.diagnostics()["online_n"]
    _band_sample(sched, c)
    assert sched.diagnostics()["online_n_samples"] == 2
    # Sample a dropped; remaining b+c, not a+b+c.
    assert sched.diagnostics()["online_n"] == n_after_b - len(a) + len(c)


def test_online_band_step_grid():
    edges = _band_edges_from_q25(0.241)
    assert abs(edges[0] - 0.24) < 1e-12
    assert abs(edges[1] - 0.28) < 1e-12
    assert abs(edges[2] - 0.32) < 1e-12
    edges2 = _band_edges_from_q25(0.2635)
    assert abs(edges2[1] - edges2[0] - 0.04) < 1e-12
    assert abs(edges2[2] - edges2[0] - 0.08) < 1e-12


def test_online_band_polarity_high_gini_low_delta():
    sched = OnlineKeepGiniBandScheduler(mode="band", min_samples=4, window_samples=8)
    ginies = [0.20, 0.22, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34]
    for _ in range(4):
        _band_sample(sched, ginies)
    sched.begin_sample()
    d_lo = sched.map(0.05)
    d_hi = sched.map(0.90)
    sched.end_prefill()
    sched.end_sample()
    assert d_lo >= d_hi - 1e-12
    assert abs(d_lo - 1.00) < 1e-12
    assert abs(d_hi - 0.85) < 1e-12


def test_online_band_decode_gini_not_in_window():
    sched = OnlineKeepGiniBandScheduler(mode="band", min_samples=4, window_samples=8)
    prefill = [0.20, 0.22, 0.24, 0.26]
    sched.begin_sample()
    for g in prefill:
        sched.map(g)
    sched.end_prefill()
    for _ in range(10):
        sched.map(0.99)
    sched.end_sample()
    assert sched.diagnostics()["online_n"] == len(prefill)


def test_online_quartile_uses_empirical_edges():
    sched = OnlineKeepGiniBandScheduler(
        mode="quartile", min_samples=4, window_samples=4
    )
    ginies = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]
    for _ in range(4):
        _band_sample(sched, ginies)
    assert sched.n_commits == 1
    assert sched.policy_edges is not None
    e0, e1, e2 = sched.policy_edges
    assert e0 < e1 < e2
    # Equal-width band would be round(Q25,2)+{0,0.04,0.08}; quartile should
    # keep Q50/Q75 rather than the 0.04 grid.
    band = _band_edges_from_q25(e0)
    assert abs(e2 - band[2]) > 1e-6 or abs(e1 - band[1]) > 1e-6


if __name__ == "__main__":
    test_gini_to_delta_discrete_tiers()
    test_gini_to_delta_discrete_v2_tiers()
    test_gini_to_delta_discrete_v2_monotone()
    test_gini_to_delta_discrete_v2_rev_polarity()
    test_gini_to_delta_discrete_d9_tiers()
    test_gini_to_delta_discrete_d9_monotone()
    test_gini_to_delta_discrete_v3_tiers()
    test_gini_to_delta_discrete_v3_monotone()
    test_gini_to_delta_discrete_v4_tiers()
    test_gini_to_delta_discrete_v4_monotone()
    test_gini_to_delta_discrete_monotone()
    test_gini_to_delta_endpoints()
    test_gini_to_delta_monotone_decreasing()
    test_gini_to_delta_clamped()
    test_gini_to_delta_midpoint()
    test_sample_monopoly_signal_layer0_only()
    test_sample_monopoly_signal_empty_returns_zero()
    test_entropy_to_delta_discrete_v2_tiers()
    test_entropy_to_delta_discrete_v2_monotone_increasing_in_h()
    test_shannon_entropy_anticorrelated_with_gini()
    test_entropy_to_delta_discrete_v5_tiers()
    test_entropy_to_delta_discrete_v5_monotone_increasing_in_h()
    test_online_quantile_cold_start_medium()
    test_online_quantile_monotone_in_batch()
    test_online_quantile_scheduler_relative_monotone()
    test_online_quantile_equal_mass_on_uniform()
    test_online_quantile_matches_v2_on_aligned_edges()
    test_online_quantile_reset()
    test_online_band_cold_start_all_delta_one()
    test_online_band_no_commit_before_min_samples()
    test_online_band_first_commit_when_stable()
    test_online_band_small_delta_no_recut()
    test_online_band_commit_tau_recut()
    test_online_band_window_eviction()
    test_online_band_step_grid()
    test_online_band_polarity_high_gini_low_delta()
    test_online_band_decode_gini_not_in_window()
    test_online_quartile_uses_empirical_edges()
    print("adaptive_delta tests OK")
