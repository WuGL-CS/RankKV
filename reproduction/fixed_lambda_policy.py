"""Isolated fixed a + lambda*v selector on the production G4 score scales.

No coverage solver, Gini mapping or guard is used. Lambda=0 uses the raw
attention argpartition of matched H2O, preserving its treatment of ties.
"""
import numpy as np


def fixed_selection(scores, values, budget, sink_size, local_size, weight):
    a = np.asarray(scores, dtype=float)
    v = np.asarray(values, dtype=float)
    if a.ndim != 1 or v.ndim != 1 or budget <= 0:
        raise ValueError('Invalid fixed-lambda inputs')
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(v)) or np.any(a < 0) or np.any(v < 0):
        raise ValueError('Nonfinite or negative selector inputs')
    if not np.isfinite(weight) or weight < 0:
        raise ValueError('Lambda must be finite and nonnegative')
    t = len(a)
    protected = set(range(min(sink_size, t))) | set(range(max(0, t-local_size), t))
    middle = np.array([i for i in range(t) if i not in protected], dtype=int)
    # Production refreshes v just before step appends the newest token to a.
    # That new token is protected by local_size; only eligible middle values
    # participate in ranking, exactly as in RankKVPolicy._select_keep.
    if len(middle) and middle[-1] >= len(v):
        raise ValueError('Missing value for an eligible token')
    keep = np.zeros(t, dtype=bool)
    keep[list(protected)] = True
    b = max(0, int(budget)-len(protected))
    if not b or not len(middle):
        return keep, None
    if len(middle) <= b:
        keep[middle] = True
        return keep, None
    am, vm = a[middle], v[middle]
    # These are exactly the independent max scalings used by RankKVPolicy.
    scaled_a = am / max(float(am.max()), 1e-12)
    scaled_v = vm / max(float(vm.max()), 1e-12)
    combined = scaled_a + weight*scaled_v
    original = np.argpartition(am, -b)[-b:]
    chosen = original if weight == 0 else np.argpartition(combined, -b)[-b:]
    keep[middle[chosen]] = True
    other = np.ones(len(middle), dtype=bool)
    other[chosen] = False
    # Check the optimization objective without relying on a second argpartition.
    if combined[chosen].min() + 1e-12 < combined[other].max():
        raise ValueError('Selected tokens are not top-B under the fixed objective')
    coverage = float(am[chosen].sum()/am[original].sum()) if am[original].sum() > 0 else 1.0
    swaps = len(np.setdiff1d(chosen, original))
    stats = dict(mu_star=float(weight), fixed_lambda=float(weight), fixed_lambda_calls=1,
                 ndcg_final=coverage, set_ndcg=coverage, ndcg_violation_flag=False,
                 bisect_iters=0, expand_steps=0, branch='fixed_lambda', ndcg_mode='fixed_lambda',
                 budget_eff=b, middle_size=len(middle), pool_size=len(middle)-b,
                 swap_count=swaps, swap_ratio=swaps/(len(middle)-b),
                 swap_yield=swaps/(len(middle)-b), keep_div=swaps/b,
                 selected_min_score=float(combined[chosen].min()),
                 unselected_max_score=float(combined[other].max()),
                 protected_count=len(protected), selected_count=int(keep.sum()),
                 floor_enforced=False, score_scale='independent_middle_max_as_production_G4')
    if keep.sum() != budget or not all(keep[i] for i in protected):
        raise ValueError('Budget/protection mismatch')
    return keep, stats


def install(weight, callback):
    import eval.dynamic_policies as dp

    def select(self, scores, t):
        if t != len(scores) or self.freq_gamma or self.shuffle_v:
            raise ValueError('Unexpected production modifier')
        if self.value_scores is None:
            raise ValueError('Missing production value signal')
        keep, stats = fixed_selection(scores, self.value_scores, self.B,
                                      self.sink_size, self.local_size, weight)
        self.last_select_stats = stats
        if stats is not None:
            callback(stats)
        return keep

    def forbidden(*args, **kwargs):
        raise RuntimeError('Coverage solver called by fixed-lambda arm')

    dp.RankKVPolicy._select_keep = select
    dp.rankkv_single_layer = forbidden

