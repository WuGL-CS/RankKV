import numpy as np


def _select_top_b(scores: np.ndarray, b: int) -> np.ndarray:
    return np.argpartition(scores, -b)[-b:]


def _gini(x: np.ndarray) -> float:
    """Gini coefficient of non-negative values ``x`` in ``[0, 1)``.

    0 = uniform, -> 1 = monopoly. Mean-normalized standard form on sorted values.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n == 0:
        return 0.0
    s = float(x.sum())
    if s <= 1e-12:
        return 0.0
    xs = np.sort(x)
    idx = np.arange(1, n + 1, dtype=float)
    return float((2.0 * float((idx * xs).sum()) - (n + 1.0) * s) / (n * s))


def _shannon_entropy_norm(x: np.ndarray) -> float:
    """Normalized Shannon entropy of non-negative masses ``x`` in ``[0, 1]``.

    ``H_norm = H / log(n)`` with ``p_i = x_i / sum(x)``.
    1 = uniform (no monopoly), 0 = single-mass monopoly.
    Anti-correlated with :func:`_gini` on typical keep-attention shapes.
    """
    x = np.asarray(x, dtype=float)
    n = int(x.size)
    if n <= 1:
        return 1.0
    s = float(x.sum())
    if s <= 1e-12:
        return 0.0
    p = x / s
    p = p[p > 1e-12]
    if p.size == 0:
        return 0.0
    h = float(-np.sum(p * np.log(p)))
    return float(h / np.log(n))


def keep_entropy_neff(s_keep: np.ndarray) -> tuple[float, float, float, float]:
    """Seed-score entropy diagnostics on a keep set (nats, not 0-1).

    ``p_i = s_i / sum(s)`` over the keep masses. Returns
    ``(H_nats, N_eff, kappa, H_norm)`` where:

    - ``H_nats = -sum p ln p`` ∈ ``[0, ln M]`` (natural log; do **not** ``exp`` a 0-1 norm)
    - ``N_eff = exp(H_nats)`` ∈ ``[1, M]`` (effective support / perplexity)
    - ``kappa = 1 - N_eff / M`` ∈ ``[0, 1)``
    - ``H_norm = H_nats / ln M`` ∈ ``[0, 1]``

    Degenerate empty / zero-mass keep → ``(0, 1, 0, 0)`` with ``M`` treated as 1.
    """
    x = np.asarray(s_keep, dtype=float)
    m = int(x.size)
    if m <= 0:
        return 0.0, 1.0, 0.0, 0.0
    if m == 1:
        return 0.0, 1.0, 0.0, 0.0
    total = float(x.sum())
    if total <= 1e-12:
        return 0.0, 1.0, 0.0, 0.0
    p = x / total
    p = p[p > 1e-12]
    if p.size == 0:
        return 0.0, 1.0, 0.0, 0.0
    h = float(-np.sum(p * np.log(p)))
    # Numerical clamp into the theoretical range for finite M.
    h = float(min(max(h, 0.0), float(np.log(m))))
    n_eff = float(np.exp(h))
    n_eff = float(min(max(n_eff, 1.0), float(m)))
    kappa = float(1.0 - n_eff / float(m))
    h_norm = float(h / np.log(m))
    return h, n_eff, kappa, h_norm


# EntropyFoam v2 window defaults (DESIGN-locked on QMSum n=20 offline calib).
DEFAULT_FOAM_ALPHA = 2.0
DEFAULT_FOAM_W_CAP = 0.20
DEFAULT_FOAM_K_FLOOR_RATIO = 0.05
DEFAULT_FOAM_KAPPA_GATE = 0.0  # 0 → always apply K_floor (v1 zeros have κ≈0)
DEFAULT_FOAM_W_MIN = 0.0  # 0 → disabled; >0 → tiny-window abstain (pure H2O)


def foam_keff_from_kappa(
    M: int,
    kappa: float,
    *,
    alpha: float = DEFAULT_FOAM_ALPHA,
    w_cap: float = DEFAULT_FOAM_W_CAP,
    k_floor_ratio: float = DEFAULT_FOAM_K_FLOOR_RATIO,
    kappa_gate: float = DEFAULT_FOAM_KAPPA_GATE,
    w_min: float = DEFAULT_FOAM_W_MIN,
) -> int:
    """Calibrated foam window: ``K_raw = floor(min(α κ M, w_cap M))``, then floor / w_min.

    When ``kappa_gate <= 0``, ``K_floor`` is always applied (including ``κ=0``), so
    near-uniform keeps still open a minimum contest window.

    When ``kappa_gate > 0`` and ``κ <= kappa_gate``, return ``K_eff=0`` (true
    abstention / pure H2O). Above the gate, floor applies as usual.

    When ``w_min > 0`` and ``K_raw / M < w_min``, return ``K_eff=0`` (tiny-window
    abstain — opposite of ``k_floor``). Prefer ``k_floor_ratio=0`` with ``w_min>0``.
    """
    m = int(M)
    if m <= 0:
        return 0
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if not (0.0 <= w_cap <= 1.0):
        raise ValueError(f"w_cap must be in [0, 1], got {w_cap}")
    if not (0.0 <= k_floor_ratio <= 1.0):
        raise ValueError(f"k_floor_ratio must be in [0, 1], got {k_floor_ratio}")
    if kappa_gate < 0:
        raise ValueError(f"kappa_gate must be >= 0, got {kappa_gate}")
    if not (0.0 <= w_min <= 1.0):
        raise ValueError(f"w_min must be in [0, 1], got {w_min}")
    k = float(min(max(kappa, 0.0), 1.0))
    # Hard abstention: below the gate, do not open any contest window.
    if float(kappa_gate) > 0.0 and k <= float(kappa_gate):
        return 0
    k_raw = int(np.floor(min(float(alpha) * k * float(m), float(w_cap) * float(m))))
    # Tiny-window abstain: mapped ratio too small → pure H2O (before k_floor).
    if float(w_min) > 0.0 and (float(k_raw) / float(m)) < float(w_min):
        return 0
    k_eff = max(k_raw, int(np.floor(float(k_floor_ratio) * float(m))))
    return int(min(max(k_eff, 0), m))


def _ndcg_by_attention(a: np.ndarray, s_idx: np.ndarray, a_ideal: float) -> float:
    """Set-level NDCG: attention mass coverage of ``s_idx`` vs ideal top-B."""
    return float(a[s_idx].sum() / a_ideal)


def _discounts(b: int) -> np.ndarray:
    """FairSort-style position discount ``1 / log2(rank + 1)`` with rank >= 1."""
    pos = np.arange(1, b + 1)
    return 1.0 / np.log2(pos + 1)


def _ideal_dcg(a: np.ndarray, s_star: np.ndarray) -> float:
    """DCG of the attention-greedy ideal set ``s_star`` sorted by ``a`` descending."""
    if s_star.size == 0:
        return 0.0
    order = np.argsort(a[s_star])[::-1]
    s_sorted = s_star[order]
    d = _discounts(s_sorted.size)
    return float((a[s_sorted] * d).sum())


def _ndcg_pos(
    a: np.ndarray,
    s_idx: np.ndarray,
    ideal_dcg: float,
    r_scores: np.ndarray,
) -> float:
    """Position-discounted NDCG: gain = ``a``, position = rank within ``s_idx`` by ``r``."""
    if s_idx.size == 0 or ideal_dcg <= 0:
        return 1.0
    order = np.argsort(r_scores[s_idx])[::-1]
    s_sorted = s_idx[order]
    d = _discounts(s_sorted.size)
    return float((a[s_sorted] * d).sum() / ideal_dcg)


def _eval_ndcg(
    ndcg_mode: str,
    a: np.ndarray,
    s_idx: np.ndarray,
    a_ideal: float,
    ideal_dcg: float,
    r_scores: np.ndarray,
) -> float:
    if ndcg_mode == "pos":
        return _ndcg_pos(a, s_idx, ideal_dcg, r_scores)
    return _ndcg_by_attention(a, s_idx, a_ideal)


def _swap_stats(s_star: np.ndarray, s: np.ndarray, pool_size: int) -> tuple[int, int, float]:
    """Swap diagnostics vs attention-greedy baseline ``s_star``.

    Returns (swap_count, pool_size, swap_ratio):
    - swap_count = |S(mu) \\ S*| = tokens that entered from the eviction zone
      (equal to |S* \\ S(mu)| since both sets have size B).
    - pool_size  = eviction-zone size = len(a) - B (candidates available to swap in).
    - swap_ratio = swap_count / pool_size.
    swap_count == 0 with mu_star > 0 indicates pure reordering (no KV swap),
    the signature of the position-NDCG high-delta safe band.
    """
    swap_count = int(len(s) - len(np.intersect1d(s, s_star, assume_unique=False)))
    ratio = float(swap_count / pool_size) if pool_size > 0 else 0.0
    return swap_count, int(pool_size), ratio


def _attach_swap_meta(
    meta: dict,
    s_star: np.ndarray,
    s: np.ndarray,
    pool_size: int,
    b_eff: int,
    a: np.ndarray | None = None,
    v: np.ndarray | None = None,
) -> None:
    _swap = _swap_stats(s_star, s, pool_size)
    meta["swap_count"], meta["pool_size"], meta["swap_ratio"] = _swap
    sw, _, sy = _swap
    meta["swap_yield"] = sy
    meta["keep_div"] = float(sw / b_eff) if b_eff > 0 else 0.0
    if a is not None and v is not None:
        _attach_evict_residual_meta(meta, a, v, b_eff, s_star)


def compute_evict_residual_signals(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    s_star: np.ndarray | None = None,
    *,
    w_frac: float = 0.1,
    mu_probe: float = 0.1,
) -> dict:
    """Pre-decision foam-axis diagnostics on the H2O eviction zone (zero selection effect).

    Computed **before** RankKV re-ranking from ``(a, v, B)`` and H2O keep ``S*``:

    - ``evict_v_top_ratio``: mean(top-W ``v`` in evict) / (mean(top-W ``v`` in keep) + ε)
    - ``evict_v_beat_frac``: fraction of evict tokens whose ``v`` exceeds median ``a`` of keep-tail W
    - ``evict_r_margin``: mean(``r=a+μv`` of top-W evict by ``r``) − mean(``r`` of keep-tail W), μ=``mu_probe``
    - ``evict_above_keep_vmean_frac``: fraction of evict tokens with ``v > mean(v[S*])`` (E+ density;
      foam on/off candidate — fire when large, pure H2O when small)

    ``query_evict_coverage`` is reserved for a task-aware SnapKV-style signal; under the
    1D prefill_accum fast path only full-column attention sums are available, so it is
    left ``None`` with an explicit reason (no streaming-path change).
    """
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    n = int(a.shape[0])
    B = int(B)
    out: dict = {
        "evict_v_top_ratio": 0.0,
        "evict_v_beat_frac": 0.0,
        "evict_r_margin": 0.0,
        "evict_above_keep_vmean_frac": 0.0,
        "keep_v_mean": 0.0,
        "query_evict_coverage": None,
        "query_evict_coverage_reason": (
            "deferred: requires query-window attention rows; "
            "1D prefill_accum fast path only stores full-column sums "
            "(do not touch streaming causal mask / 1D fast path)"
        ),
        "evict_signal_w": 0,
        "evict_signal_mu_probe": float(mu_probe),
    }
    if n <= 0 or B <= 0 or B >= n:
        return out
    if s_star is None:
        s_star = _select_top_b(a, B)
    else:
        s_star = np.asarray(s_star, dtype=int)
    keep_mask = np.zeros(n, dtype=bool)
    keep_mask[s_star] = True
    evict_idx = np.flatnonzero(~keep_mask)
    keep_idx = np.asarray(s_star, dtype=int)
    if evict_idx.size == 0 or keep_idx.size == 0:
        return out

    W = int(np.floor(float(w_frac) * B))
    W = max(1, min(W, int(keep_idx.size), int(evict_idx.size)))
    out["evict_signal_w"] = int(W)

    # top-W by v in keep / evict
    keep_v = v[keep_idx]
    evict_v = v[evict_idx]
    keep_v_mean = float(np.mean(keep_v))
    out["keep_v_mean"] = keep_v_mean
    out["evict_above_keep_vmean_frac"] = float(np.mean(evict_v > keep_v_mean))
    if W >= keep_idx.size:
        keep_top_v = keep_v
    else:
        keep_top_v = keep_v[np.argpartition(keep_v, -W)[-W:]]
    if W >= evict_idx.size:
        evict_top_v = evict_v
    else:
        evict_top_v = evict_v[np.argpartition(evict_v, -W)[-W:]]
    keep_top_mean = float(np.mean(keep_top_v))
    evict_top_mean = float(np.mean(evict_top_v))
    out["evict_v_top_ratio"] = float(evict_top_mean / (keep_top_mean + 1e-12))

    # keep-tail W = W smallest-a in keep; beat-frac uses median a of that tail as threshold on evict v
    if W >= keep_idx.size:
        keep_tail = keep_idx
    else:
        keep_tail = keep_idx[np.argpartition(a[keep_idx], W - 1)[:W]]
    thr = float(np.median(a[keep_tail]))
    out["evict_v_beat_frac"] = float(np.mean(evict_v > thr)) if evict_v.size else 0.0

    # r-margin at fixed small μ: top-W evict by r vs keep-tail mean r
    r = a + float(mu_probe) * v
    r_evict = r[evict_idx]
    if W >= evict_idx.size:
        evict_top_r = r_evict
    else:
        evict_top_r = r_evict[np.argpartition(r_evict, -W)[-W:]]
    out["evict_r_margin"] = float(np.mean(evict_top_r) - np.mean(r[keep_tail]))
    return out


def _attach_evict_residual_meta(
    meta: dict,
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    s_star: np.ndarray,
) -> None:
    sig = compute_evict_residual_signals(a, v, B, s_star=s_star)
    meta.update(sig)


def middle_region_attention_ndcg(
    a_mid_raw: np.ndarray,
    chosen_local: np.ndarray,
    b_eff: int,
    ndcg_mode: str = "set",
    r_scores: np.ndarray | None = None,
) -> float:
    """NDCG@B on middle-region attention (uniform-scaled), matching RankKV ``rankkv_single_layer``.

    ``ndcg_mode="pos"`` requires ``r_scores`` (the re-ranking scores used to order
    the chosen set); otherwise falls back to set-level NDCG.
    """
    a = np.asarray(a_mid_raw, dtype=float)
    chosen = np.asarray(chosen_local, dtype=int)
    if b_eff <= 0 or a.size == 0:
        return 1.0
    scale = max(float(a.max()), 1e-12)
    a_scaled = a / scale
    s_star = _select_top_b(a_scaled, b_eff)
    a_ideal = float(a_scaled[s_star].sum())
    if a_ideal <= 0:
        return 1.0
    if ndcg_mode == "pos" and r_scores is not None:
        r_scaled = np.asarray(r_scores, dtype=float) / scale
        ideal_dcg = _ideal_dcg(a_scaled, s_star)
        return _ndcg_pos(a_scaled, chosen, ideal_dcg, r_scaled)
    return _ndcg_by_attention(a_scaled, chosen, a_ideal)


def rankkv_single_layer(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    delta: float = 0.9,
    max_iter: int = 6,
    mu_init: float = 2.0,
    max_expand_steps: int = 3,
    mu_max_hint: float | None = None,
    ndcg_mode: str = "set",
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)

    if a.ndim != 1 or v.ndim != 1:
        raise ValueError("a and v must be 1D arrays")
    if a.shape != v.shape:
        raise ValueError("a and v must have the same shape")
    if not (0 < B <= len(a)):
        raise ValueError(f"B must be in [1, {len(a)}], got {B}")
    if not (0 < delta <= 1.0):
        raise ValueError(f"delta must be in (0, 1], got {delta}")
    if max_iter < 0:
        raise ValueError(f"max_iter must be >= 0, got {max_iter}")
    if mu_init <= 0:
        raise ValueError(f"mu_init must be > 0, got {mu_init}")
    if max_expand_steps < 0:
        raise ValueError(f"max_expand_steps must be >= 0, got {max_expand_steps}")
    if ndcg_mode not in {"set", "pos"}:
        raise ValueError(f"ndcg_mode must be 'set' or 'pos', got {ndcg_mode}")

    pool_size = len(a) - B
    s_star = _select_top_b(a, B)
    a_ideal = float(a[s_star].sum())
    ideal_dcg = _ideal_dcg(a, s_star) if ndcg_mode == "pos" else 0.0
    meta = {
        "mu_star": 0.0,
        "expand_steps": 0,
        "bisect_iters": 0,
        "ndcg_final": 1.0,
        "ndcg_violation_flag": False,
        "branch": "degenerate",
        "ndcg_mode": ndcg_mode,
        "swap_count": 0,
        "pool_size": int(pool_size),
        "swap_ratio": 0.0,
    }
    if a_ideal < 1e-10:
        out = np.sort(s_star)
        if return_meta:
            _attach_swap_meta(meta, s_star, s_star, pool_size, B, a=a, v=v)
            return out, meta
        return out

    def _ndcg_at(mu: float) -> tuple[float, np.ndarray, np.ndarray]:
        r = a + mu * v
        s_mu = _select_top_b(r, B)
        ndcg = _eval_ndcg(ndcg_mode, a, s_mu, a_ideal, ideal_dcg, r)
        return ndcg, s_mu, r

    mu_lo = 0.0
    mu_hi = float(mu_max_hint) if mu_max_hint is not None else float(mu_init)
    if mu_hi <= 0:
        raise ValueError(f"mu_hi must be > 0, got {mu_hi}")
    s = s_star.copy()
    ndcg_best = 1.0

    # Fast bracket discovery with fixed budget:
    # 1) probe mu_hi directly (default=2.0)
    # 2) if still feasible, do at most 3 upward doublings
    # 3) if never infeasible, return left endpoint immediately
    found_infeasible = False
    expand_steps = 0
    upward_trials_used = 0
    ndcg_hi, s_hi, _ = _ndcg_at(mu_hi)
    if ndcg_hi >= delta:
        mu_lo = mu_hi
        s = s_hi
        ndcg_best = ndcg_hi
        while upward_trials_used < max_expand_steps:
            mu_probe = mu_hi * 2.0
            upward_trials_used += 1
            ndcg_probe, s_probe, _ = _ndcg_at(mu_probe)
            if ndcg_probe >= delta:
                mu_lo = mu_probe
                mu_hi = mu_probe
                s = s_probe
                ndcg_best = ndcg_probe
                expand_steps += 1
                continue
            mu_hi = mu_probe
            found_infeasible = True
            break
    else:
        found_infeasible = True

    if not found_infeasible:
        meta.update(
            {
                "mu_star": float(mu_lo),
                "expand_steps": int(expand_steps),
                "bisect_iters": 0,
                "ndcg_final": float(ndcg_best),
                "ndcg_violation_flag": bool(ndcg_best < delta),
                "branch": "all_feasible",
            }
        )
        out = np.sort(s)
        if return_meta:
            _attach_swap_meta(meta, s_star, s, pool_size, B, a=a, v=v)
            return out, meta
        return out

    # Reallocate unused upward-search budget to bisection.
    # Base budget uses `max_iter` halvings (default=6); unused upward budget
    # is added to bisection for finer search under the same fixed-resource rule.
    extra_bisect = max(0, max_expand_steps - upward_trials_used)
    bisect_budget = int(max_iter) + int(extra_bisect)
    bisect_iters = 0
    for _ in range(bisect_budget):
        mu = (mu_lo + mu_hi) / 2.0
        ndcg_mu, s_mu, _ = _ndcg_at(mu)
        bisect_iters += 1
        if ndcg_mu >= delta:
            mu_lo = mu
            s = s_mu
            ndcg_best = ndcg_mu
        else:
            mu_hi = mu

    meta.update(
        {
            "mu_star": float(mu_lo),
            "expand_steps": int(expand_steps),
            "bisect_iters": int(bisect_iters),
            "ndcg_final": float(ndcg_best),
            "ndcg_violation_flag": bool(ndcg_best < delta),
            "branch": "bracketed_bisect",
        }
    )
    out = np.sort(s)
    if return_meta:
        _attach_swap_meta(meta, s_star, s, pool_size, B, a=a, v=v)
        return out, meta
    return out


DEFAULT_PARETO_MU_GRID: tuple[float, ...] = (
    0.0,
    0.0625,
    0.125,
    0.25,
    0.5,
    0.75,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    8.0,
    12.0,
    16.0,
)


def rankkv_pareto_single_layer(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    *,
    min_ndcg: float = 0.85,
    swap_cap: float = 0.40,
    mu_grid: tuple[float, ...] = DEFAULT_PARETO_MU_GRID,
    ndcg_mode: str = "set",
    selection_mode: str = "cap_max_u",
    w_target: float | None = None,
    w_tol: float = 0.025,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Select a risk-bounded RankKV candidate from a finite action-space frontier.

    This is the action-space component of the proposed RCPC controller.  It deliberately
    does *not* map a prefill scalar such as Gini to a hand-tuned delta tier.  Instead, it
    enumerates a fixed-cost set of ``r=a+mu*v`` candidates and measures each candidate's:

    - intervention ``w = |S(mu) \\ S*| / B``;
    - attention distortion ``d = 1 - NDCG_a(S(mu), S*)``;
    - internal correction opportunity
      ``u = (sum(v[S(mu)]) - sum(v[S*])) / B``.

    ``selection_mode``:

    - ``cap_max_u`` (MVP-0): maximize ``u`` on the nondominated frontier subject to
      ``NDCG >= min_ndcg`` and ``w <= swap_cap``.  This is *not* equal-dose vs G4.
    - ``target_dose_band`` (MVP-1): first restrict to candidates with
      ``NDCG >= min_ndcg`` and ``|w - w_target| <= w_tol`` (and optional hard
      ``w <= swap_cap``); among that band maximize ``u``.  If the band is empty,
      pick the feasible candidate closest to ``w_target``, then higher ``u``,
      lower distortion, smaller ``μ``.  This is the equal-dose screen.

    H2O's attention-top-k anchor is always available.  ``swap_cap`` / ``w`` use the
    *keep-set* denominator, unlike the historical ``swap_ratio`` diagnostic.

    The finite ``mu_grid`` keeps runtime deterministic and bounded.  This function is
    intentionally only a candidate/action selector: calibrating a decode-risk certificate
    is a separate RCPC stage and must not be claimed from this local controller alone.
    """
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    if a.ndim != 1 or v.ndim != 1:
        raise ValueError("a and v must be 1D arrays")
    if a.shape != v.shape:
        raise ValueError("a and v must have the same shape")
    if not (0 < B <= len(a)):
        raise ValueError(f"B must be in [1, {len(a)}], got {B}")
    if not (0 < min_ndcg <= 1.0):
        raise ValueError(f"min_ndcg must be in (0, 1], got {min_ndcg}")
    if not (0.0 <= swap_cap <= 1.0):
        raise ValueError(f"swap_cap must be in [0, 1], got {swap_cap}")
    if ndcg_mode not in {"set", "pos"}:
        raise ValueError(f"ndcg_mode must be 'set' or 'pos', got {ndcg_mode}")
    if selection_mode not in {"cap_max_u", "target_dose_band"}:
        raise ValueError(
            f"selection_mode must be 'cap_max_u' or 'target_dose_band', got {selection_mode}"
        )
    if not (0.0 <= w_tol <= 1.0):
        raise ValueError(f"w_tol must be in [0, 1], got {w_tol}")
    if selection_mode == "target_dose_band":
        if w_target is None:
            raise ValueError("w_target is required for selection_mode='target_dose_band'")
        if not (0.0 <= float(w_target) <= 1.0):
            raise ValueError(f"w_target must be in [0, 1], got {w_target}")

    mus = sorted({float(mu) for mu in mu_grid} | {0.0})
    if not mus or any(not np.isfinite(mu) or mu < 0.0 for mu in mus):
        raise ValueError("mu_grid must contain finite non-negative values")

    pool_size = len(a) - B
    s_star = _select_top_b(a, B)
    a_ideal = float(a[s_star].sum())
    ideal_dcg = _ideal_dcg(a, s_star) if ndcg_mode == "pos" else 0.0
    v_anchor = float(v[s_star].sum())
    w_target_f = None if w_target is None else float(w_target)

    def _pure_h2o_meta(branch: str) -> dict:
        meta = {
            "mu_star": 0.0,
            "expand_steps": 0,
            "bisect_iters": 0,
            "ndcg_final": 1.0,
            "set_ndcg": 1.0,
            "ndcg_violation_flag": False,
            "branch": branch,
            "ndcg_mode": ndcg_mode,
            "pareto_candidate_count": 1,
            "pareto_frontier_count": 1,
            "pareto_feasible_count": 1,
            "pareto_value_gain": 0.0,
            "pareto_attention_distortion": 0.0,
            "pareto_swap_cap": float(swap_cap),
            "pareto_min_ndcg": float(min_ndcg),
            "pareto_selected_frontier": True,
            "pareto_selected_ndcg": 1.0,
            "pareto_selection_mode": selection_mode,
            "pareto_w_target": w_target_f,
            "pareto_w_tol": float(w_tol),
            "pareto_in_dose_band": True if selection_mode == "target_dose_band" else None,
        }
        _attach_swap_meta(meta, s_star, s_star, pool_size, B, a=a, v=v)
        return meta

    if a_ideal < 1e-10:
        out = np.sort(s_star)
        if return_meta:
            return out, _pure_h2o_meta("pareto_degenerate_h2o")
        return out

    # Deduplicate candidates by their set.  A ranking path often produces the same set at
    # several mu values; retaining the smallest mu gives deterministic audit metadata.
    by_set: dict[tuple[int, ...], dict] = {}
    for mu in mus:
        r = a + mu * v
        s_mu = _select_top_b(r, B)
        key = tuple(np.sort(s_mu).tolist())
        if key in by_set:
            continue
        ndcg = _eval_ndcg(ndcg_mode, a, s_mu, a_ideal, ideal_dcg, r)
        swaps, _, _ = _swap_stats(s_star, s_mu, pool_size)
        by_set[key] = {
            "mu": float(mu),
            "set": s_mu,
            "ndcg": float(ndcg),
            "distortion": float(max(0.0, 1.0 - ndcg)),
            "swap_count": int(swaps),
            "keep_div": float(swaps / B),
            "value_gain": float((float(v[s_mu].sum()) - v_anchor) / B),
        }
    candidates = list(by_set.values())

    # Keep only candidates that are not jointly worse in distortion, intervention, and
    # opportunity.  The anchor necessarily remains on the frontier.
    eps = 1e-12
    frontier: list[dict] = []
    for candidate in candidates:
        dominated = False
        for challenger in candidates:
            if challenger is candidate:
                continue
            no_worse = (
                challenger["distortion"] <= candidate["distortion"] + eps
                and challenger["keep_div"] <= candidate["keep_div"] + eps
                and challenger["value_gain"] >= candidate["value_gain"] - eps
            )
            strictly_better = (
                challenger["distortion"] < candidate["distortion"] - eps
                or challenger["keep_div"] < candidate["keep_div"] - eps
                or challenger["value_gain"] > candidate["value_gain"] + eps
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(candidate)

    in_dose_band = None
    if selection_mode == "cap_max_u":
        feasible = [
            candidate
            for candidate in frontier
            if candidate["ndcg"] >= min_ndcg - eps and candidate["keep_div"] <= swap_cap + eps
        ]
        positive = [candidate for candidate in feasible if candidate["value_gain"] > eps]
        if positive:
            selected = min(
                positive,
                key=lambda c: (-c["value_gain"], c["distortion"], c["keep_div"], c["mu"]),
            )
            branch = "pareto_frontier_max_utility"
        else:
            selected = next(candidate for candidate in candidates if candidate["mu"] == 0.0)
            branch = "pareto_h2o_no_positive_feasible"
    else:
        assert w_target_f is not None
        # Hard safety: NDCG floor + optional absolute swap ceiling (default: target+tol).
        hard_cap = min(float(swap_cap), w_target_f + float(w_tol) + eps)
        feasible = [
            candidate
            for candidate in frontier
            if candidate["ndcg"] >= min_ndcg - eps and candidate["keep_div"] <= hard_cap + eps
        ]
        band = [
            candidate
            for candidate in feasible
            if abs(candidate["keep_div"] - w_target_f) <= float(w_tol) + eps
        ]
        if band:
            positive = [candidate for candidate in band if candidate["value_gain"] > eps]
            pool = positive if positive else band
            selected = min(
                pool,
                key=lambda c: (
                    -c["value_gain"],
                    c["distortion"],
                    abs(c["keep_div"] - w_target_f),
                    c["mu"],
                ),
            )
            branch = (
                "pareto_dose_band_max_utility"
                if positive
                else "pareto_dose_band_no_positive"
            )
            in_dose_band = True
        elif feasible:
            selected = min(
                feasible,
                key=lambda c: (
                    abs(c["keep_div"] - w_target_f),
                    -c["value_gain"],
                    c["distortion"],
                    c["mu"],
                ),
            )
            branch = "pareto_dose_nearest_feasible"
            in_dose_band = False
        else:
            selected = next(candidate for candidate in candidates if candidate["mu"] == 0.0)
            branch = "pareto_h2o_no_feasible_dose"
            in_dose_band = False

    s = np.asarray(selected["set"], dtype=int)
    meta = {
        "mu_star": float(selected["mu"]),
        "expand_steps": 0,
        "bisect_iters": 0,
        "ndcg_final": float(selected["ndcg"]),
        "set_ndcg": float(selected["ndcg"]) if ndcg_mode == "set" else _ndcg_by_attention(a, s, a_ideal),
        "ndcg_violation_flag": bool(selected["ndcg"] < min_ndcg - eps),
        "branch": branch,
        "ndcg_mode": ndcg_mode,
        "pareto_candidate_count": int(len(candidates)),
        "pareto_frontier_count": int(len(frontier)),
        "pareto_feasible_count": int(len(feasible)),
        "pareto_value_gain": float(selected["value_gain"]),
        "pareto_attention_distortion": float(selected["distortion"]),
        "pareto_swap_cap": float(swap_cap),
        "pareto_min_ndcg": float(min_ndcg),
        "pareto_selected_frontier": True,
        "pareto_selected_ndcg": float(selected["ndcg"]),
        "pareto_selection_mode": selection_mode,
        "pareto_w_target": w_target_f,
        "pareto_w_tol": float(w_tol),
        "pareto_in_dose_band": in_dose_band,
    }
    _attach_swap_meta(meta, s_star, s, pool_size, B, a=a, v=v)
    out = np.sort(s)
    if return_meta:
        return out, meta
    return out


DEFAULT_BENEFIT_RISK_DELTA_LATTICE: tuple[float, ...] = (
    1.0,
    0.97,
    0.94,
    0.90,
    0.85,
)

BENEFIT_RISK_SELECTION_MODES = frozenset(
    {
        "benefit_risk_v2",
        "normalized_benefit_risk_v1",
        "fixed_dose_band",
        "max_u_conditional",
        "teacher_dose_band",
    }
)


def build_surface_carrier_signal(
    token_ids: list[int] | np.ndarray,
    total_tokens: int,
    counts: dict[int, int],
    *,
    digit_boost: float = 0.15,
    lowfreq_boost: float = 0.10,
    lowfreq_count_max: int = 2,
) -> np.ndarray:
    """Factual-carrier surface prior for benefit G (independent of ranking ``v``).

    Base = min-max IDF.  Additive boosts for digit-like token ids (heuristic: token
    id often encodes digit pieces in SentencePiece/BPE; we also boost rare tokens
    with corpus count ``<= lowfreq_count_max``).  Output is min-max normalized to
    ``[0, 1]``.  This signal is synced across layers by position; it is *not* mixed
    into G4's ranking ``v``.
    """
    if token_ids is None:
        return np.array([], dtype=float)
    ids = [int(t) for t in list(token_ids)]
    if not ids:
        return np.array([], dtype=float)
    t = max(int(total_tokens), 1)
    idf = np.array(
        [np.log(t / max(1, int(counts.get(tok, 0)))) for tok in ids],
        dtype=float,
    )
    # Digits 0-9 as standalone UTF-8 bytes are rare as raw token ids; use a light
    # printable-digit heuristic on the *count* rarity + a modulo probe that is
    # stable across tokenizers without requiring the tokenizer object online.
    digit_flag = np.array([(tok % 10 == tok % 100 % 10) and (0 <= tok % 256 <= 57) for tok in ids], dtype=float)
    # Stronger, tokenizer-free rarity flag:
    rare_flag = np.array(
        [1.0 if int(counts.get(tok, 0)) <= int(lowfreq_count_max) else 0.0 for tok in ids],
        dtype=float,
    )
    # Prefer rarity; keep a tiny digit probe only as secondary.
    raw = idf + float(lowfreq_boost) * rare_flag + float(digit_boost) * 0.25 * digit_flag
    return _minmax_unit(raw)


def _minmax_unit(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return arr
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo < eps:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


def rankkv_benefit_risk_single_layer(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    *,
    surf: np.ndarray | None = None,
    risk_mass: np.ndarray | None = None,
    delta_lattice: tuple[float, ...] = DEFAULT_BENEFIT_RISK_DELTA_LATTICE,
    min_ndcg: float = 0.85,
    swap_cap: float = 0.40,
    lambda_risk: float = 1.0,
    selection_mode: str = "benefit_risk_v2",
    w_target: float | None = None,
    w_tol: float = 0.025,
    min_keep_div: float = 0.0,
    ndcg_mode: str = "set",
    return_meta: bool = False,
    return_candidates: bool = False,
) -> np.ndarray | tuple:
    """δ-indexed benefit–risk controller (RCPC v3.2).

    Enumerate a δ lattice via :func:`rankkv_single_layer` (NDCG≥δ guaranteed by
    bisection — not re-checked as a soft filter). Score candidates by

        G = (Σ v[S] − Σ v[S*]) / B     # same-layer ranking-v gain
        D = 1 − NDCG_a(S, S*)           # attention distortion only
        score = G − λ · D

    Feasible set always includes δ=1 (H2O, G=0, D=0). Other candidates need
    ``G ≥ 0`` and ``w=|S\\S*|/B ≤ swap_cap``. No empty-set fallback.

    ``surf`` / ``risk_mass`` are accepted for API compatibility but **ignored**
    on the main path (v3.2 dropped cross-layer surf-G and D_out).

    ``min_keep_div`` defaults to 0 (disabled). If ``>0``, only applied to
    non-anchor candidates in ``benefit_risk_v2`` (MVP leaves it off).

    ``selection_mode``:

    - ``benefit_risk_v2``: free geometry + ``G−λD``.
    - ``normalized_benefit_risk_v1``: same lattice/feasible set; score
      ``G̃−λ̃D̃`` with ``G̃=G/G_max`` (``G_max`` = top-B-by-v gain over ``S*``)
      and ``D̃=D/(1−min_ndcg)``. If ``G_max≈0``, return pure H2O.
    - ``fixed_dose_band`` / ``teacher_dose_band``: dose-band then ``G−λD``.
    - ``max_u_conditional``: maximize ``value_gain`` (=G under v3.2) in feasible set.
    """
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    # Deprecated kwargs kept for call-site compatibility.
    _ = surf
    _ = risk_mass
    if a.ndim != 1 or v.ndim != 1:
        raise ValueError("a and v must be 1D arrays")
    if a.shape != v.shape:
        raise ValueError("a and v must have the same shape")
    if not (0 < B <= len(a)):
        raise ValueError(f"B must be in [1, {len(a)}], got {B}")
    if not (0 < min_ndcg <= 1.0):
        raise ValueError(f"min_ndcg must be in (0, 1], got {min_ndcg}")
    if not (0.0 <= swap_cap <= 1.0):
        raise ValueError(f"swap_cap must be in [0, 1], got {swap_cap}")
    if not np.isfinite(lambda_risk) or float(lambda_risk) < 0.0:
        raise ValueError(f"lambda_risk must be finite and >= 0, got {lambda_risk}")
    if selection_mode not in BENEFIT_RISK_SELECTION_MODES:
        raise ValueError(
            f"selection_mode must be one of {sorted(BENEFIT_RISK_SELECTION_MODES)}, "
            f"got {selection_mode}"
        )
    if ndcg_mode not in {"set", "pos"}:
        raise ValueError(f"ndcg_mode must be 'set' or 'pos', got {ndcg_mode}")
    if not (0.0 <= w_tol <= 1.0):
        raise ValueError(f"w_tol must be in [0, 1], got {w_tol}")
    if not (0.0 <= float(min_keep_div) <= 1.0):
        raise ValueError(f"min_keep_div must be in [0, 1], got {min_keep_div}")
    needs_target = selection_mode in {"fixed_dose_band", "teacher_dose_band"}
    if needs_target:
        if w_target is None:
            raise ValueError(f"w_target is required for selection_mode={selection_mode}")
        if not (0.0 <= float(w_target) <= 1.0):
            raise ValueError(f"w_target must be in [0, 1], got {w_target}")
    min_kd = float(min_keep_div)
    use_nbr = selection_mode == "normalized_benefit_risk_v1"
    d_budget = float(max(1.0 - float(min_ndcg), 1e-12))

    deltas = sorted({float(d) for d in delta_lattice}, reverse=True)
    if not deltas or any(not (0.0 < d <= 1.0) for d in deltas):
        raise ValueError("delta_lattice must contain values in (0, 1]")
    if abs(max(deltas) - 1.0) > 1e-15 and 1.0 not in deltas:
        # Anchor δ=1 is always materialized from S* even if omitted from lattice.
        pass

    pool_size = len(a) - B
    s_star = _select_top_b(a, B)
    a_ideal = float(a[s_star].sum())
    ideal_dcg = _ideal_dcg(a, s_star) if ndcg_mode == "pos" else 0.0
    v_anchor = float(v[s_star].sum())
    s_v = _select_top_b(v, B)
    g_max = float((float(v[s_v].sum()) - v_anchor) / B)
    w_target_f = None if w_target is None else float(w_target)
    lambda_f = float(lambda_risk)
    eps = 1e-12

    def _pure_h2o_meta(branch: str) -> dict:
        meta = {
            "mu_star": 0.0,
            "expand_steps": 0,
            "bisect_iters": 0,
            "ndcg_final": 1.0,
            "set_ndcg": 1.0,
            "ndcg_violation_flag": False,
            "branch": branch,
            "ndcg_mode": ndcg_mode,
            "pareto_candidate_count": 1,
            "pareto_frontier_count": 1,
            "pareto_feasible_count": 1,
            "pareto_value_gain": 0.0,
            "pareto_attention_distortion": 0.0,
            "pareto_swap_cap": float(swap_cap),
            "pareto_min_ndcg": float(min_ndcg),
            "pareto_selected_frontier": True,
            "pareto_selected_ndcg": 1.0,
            "pareto_selection_mode": selection_mode,
            "pareto_w_target": w_target_f,
            "pareto_w_tol": float(w_tol),
            "pareto_in_dose_band": True if needs_target else None,
            "br_lambda": lambda_f,
            "br_min_keep_div": min_kd,
            "br_benefit_g": 0.0,
            "br_d_attn": 0.0,
            "br_d_out": None,
            "br_score": 0.0,
            "br_delta_selected": 1.0,
            "br_selection_mode": selection_mode,
            "br_pure_h2o": True,
            "br_g_max": float(g_max),
            "br_g_tilde": 0.0,
            "br_d_tilde": 0.0,
        }
        _attach_swap_meta(meta, s_star, s_star, pool_size, B, a=a, v=v)
        return meta

    if a_ideal < 1e-10:
        out = np.sort(s_star)
        meta = _pure_h2o_meta("br_degenerate_h2o")
        if return_candidates:
            return (out, meta, []) if return_meta else (out, [])
        if return_meta:
            return out, meta
        return out

    # NBR: no achievable value gain over H2O → sleep (δ=1 only).
    if use_nbr and g_max < eps:
        out = np.sort(s_star)
        meta = _pure_h2o_meta("nbr_gmax_zero_h2o")
        if return_candidates:
            return (out, meta, []) if return_meta else (out, [])
        if return_meta:
            return out, meta
        return out

    by_set: dict[tuple[int, ...], dict] = {}
    # Always include the H2O anchor (δ=1 / μ=0); keeps feasible set non-empty.
    key0 = tuple(np.sort(s_star).tolist())
    by_set[key0] = {
        "delta": 1.0,
        "mu": 0.0,
        "set": np.sort(s_star),
        "ndcg": 1.0,
        "distortion": 0.0,
        "swap_count": 0,
        "keep_div": 0.0,
        "value_gain": 0.0,
        "benefit_g": 0.0,
        "score": 0.0,
        "g_tilde": 0.0,
        "d_tilde": 0.0,
        "bisect_iters": 0,
    }

    for delta in deltas:
        if abs(delta - 1.0) < 1e-15:
            continue
        s_mu, smeta = rankkv_single_layer(
            a,
            v,
            B,
            delta=float(delta),
            ndcg_mode=ndcg_mode,
            return_meta=True,
        )
        key = tuple(np.sort(s_mu).tolist())
        if key in by_set:
            if float(delta) > float(by_set[key]["delta"]):
                by_set[key]["delta"] = float(delta)
            continue
        ndcg = float(
            smeta.get(
                "ndcg_final",
                _ndcg_by_attention(a, s_mu, a_ideal)
                if ndcg_mode == "set"
                else _eval_ndcg(
                    ndcg_mode,
                    a,
                    s_mu,
                    a_ideal,
                    ideal_dcg,
                    a + float(smeta.get("mu_star", 0.0)) * v,
                ),
            )
        )
        swaps, _, _ = _swap_stats(s_star, s_mu, pool_size)
        value_gain = float((float(v[s_mu].sum()) - v_anchor) / B)
        benefit_g = value_gain  # v3.2: G = Δv / B (same-layer ranking v)
        d_attn = float(max(0.0, 1.0 - ndcg))
        # Default absolute score (benefit_risk_v2 / dose-band). NBR overwrites below.
        score = float(benefit_g - lambda_f * d_attn)
        g_tilde = 0.0
        d_tilde = 0.0
        if use_nbr:
            g_tilde = float(max(0.0, benefit_g) / g_max)
            d_tilde = float(d_attn / d_budget)
            score = float(g_tilde - lambda_f * d_tilde)
        by_set[key] = {
            "delta": float(delta),
            "mu": float(smeta.get("mu_star", 0.0)),
            "set": np.sort(s_mu),
            "ndcg": ndcg,
            "distortion": d_attn,
            "swap_count": int(swaps),
            "keep_div": float(swaps / B),
            "value_gain": value_gain,
            "benefit_g": benefit_g,
            "score": score,
            "g_tilde": g_tilde,
            "d_tilde": d_tilde,
            "bisect_iters": int(smeta.get("bisect_iters", 0)),
        }

    candidates = list(by_set.values())
    # Feasible: always keep anchor; others need G≥0 and w≤swap_cap.
    # NDCG floor is trusted from bisection (δ≥min_ndcg on lattice).
    hard = []
    for c in candidates:
        if abs(c["delta"] - 1.0) < 1e-15 and c["keep_div"] <= eps:
            hard.append(c)
            continue
        if c["benefit_g"] + eps < 0.0:
            continue
        if c["keep_div"] > float(swap_cap) + eps:
            continue
        if min_kd > eps and c["keep_div"] + eps < min_kd:
            continue
        hard.append(c)
    if not hard:
        # Should be unreachable (anchor always present); belt-and-suspenders.
        hard = [by_set[key0]]

    in_dose_band = None
    if selection_mode == "benefit_risk_v2":
        selected = min(
            hard,
            key=lambda c: (-c["score"], c["distortion"], -c["benefit_g"], -c["delta"], c["mu"]),
        )
        branch = "br_benefit_risk_v32"
        if abs(selected["delta"] - 1.0) < 1e-15 and selected["keep_div"] <= eps:
            branch = "br_h2o_anchor"
    elif selection_mode == "normalized_benefit_risk_v1":
        selected = min(
            hard,
            key=lambda c: (
                -c["score"],
                c["d_tilde"],
                -c["g_tilde"],
                -c["delta"],
                c["mu"],
            ),
        )
        branch = "nbr_normalized_benefit_risk_v1"
        if abs(selected["delta"] - 1.0) < 1e-15 and selected["keep_div"] <= eps:
            branch = "nbr_h2o_anchor"
    elif selection_mode == "max_u_conditional":
        selected = min(
            hard,
            key=lambda c: (-c["value_gain"], c["distortion"], -c["delta"], c["mu"]),
        )
        branch = "br_max_u_conditional"
        if abs(selected["delta"] - 1.0) < 1e-15 and selected["keep_div"] <= eps:
            branch = "br_h2o_anchor"
    else:
        assert w_target_f is not None
        hard_cap = min(float(swap_cap), w_target_f + float(w_tol) + eps)
        band = [
            c
            for c in hard
            if abs(c["keep_div"] - w_target_f) <= float(w_tol) + eps
            and c["keep_div"] <= hard_cap + eps
        ]
        # Always allow anchor so F never empty.
        pool_src = band if band else [
            c for c in hard if c["keep_div"] <= hard_cap + eps or c["keep_div"] <= eps
        ]
        if not pool_src:
            pool_src = [by_set[key0]]
        selected = min(
            pool_src,
            key=lambda c: (
                -c["score"],
                abs(c["keep_div"] - w_target_f),
                c["distortion"],
                -c["delta"],
                c["mu"],
            ),
        )
        branch = (
            "br_teacher_dose"
            if selection_mode == "teacher_dose_band"
            else "br_fixed_dose"
        )
        in_dose_band = bool(band)
        if abs(selected["delta"] - 1.0) < 1e-15 and selected["keep_div"] <= eps:
            branch = "br_h2o_anchor"

    s = np.asarray(selected["set"], dtype=int)
    pure_h2o = bool(abs(selected["delta"] - 1.0) < 1e-15 and selected["keep_div"] <= eps)
    meta = {
        "mu_star": float(selected["mu"]),
        "expand_steps": 0,
        "bisect_iters": int(selected.get("bisect_iters", 0)),
        "ndcg_final": float(selected["ndcg"]),
        "set_ndcg": float(selected["ndcg"]) if ndcg_mode == "set" else _ndcg_by_attention(a, s, a_ideal),
        "ndcg_violation_flag": bool(selected["ndcg"] < min_ndcg - eps),
        "branch": branch,
        "ndcg_mode": ndcg_mode,
        "pareto_candidate_count": int(len(candidates)),
        "pareto_frontier_count": int(len(candidates)),
        "pareto_feasible_count": int(len(hard)),
        "pareto_value_gain": float(selected["value_gain"]),
        "pareto_attention_distortion": float(selected["distortion"]),
        "pareto_swap_cap": float(swap_cap),
        "pareto_min_ndcg": float(min_ndcg),
        "pareto_selected_frontier": True,
        "pareto_selected_ndcg": float(selected["ndcg"]),
        "pareto_selection_mode": selection_mode,
        "pareto_w_target": w_target_f,
        "pareto_w_tol": float(w_tol),
        "pareto_in_dose_band": in_dose_band,
        "br_lambda": lambda_f,
        "br_min_keep_div": min_kd,
        "br_benefit_g": float(selected["benefit_g"]),
        "br_d_attn": float(selected["distortion"]),
        "br_d_out": None,
        "br_score": float(selected["score"]),
        "br_delta_selected": float(selected["delta"]),
        "br_selection_mode": selection_mode,
        "br_pure_h2o": pure_h2o,
        "br_g_max": float(g_max),
        "br_g_tilde": float(selected.get("g_tilde", 0.0)),
        "br_d_tilde": float(selected.get("d_tilde", 0.0)),
    }
    _attach_swap_meta(meta, s_star, s, pool_size, B, a=a, v=v)
    out = np.sort(s)
    cand_audit = None
    if return_candidates:
        cand_audit = [
            {
                "delta": float(c["delta"]),
                "mu": float(c["mu"]),
                "ndcg": float(c["ndcg"]),
                "keep_div": float(c["keep_div"]),
                "benefit_g": float(c["benefit_g"]),
                "value_gain": float(c["value_gain"]),
                "d_attn": float(c["distortion"]),
                "d_out": None,
                "score": float(c["score"]),
                "g_tilde": float(c.get("g_tilde", 0.0)),
                "d_tilde": float(c.get("d_tilde", 0.0)),
                "selected": bool(np.array_equal(np.sort(c["set"]), out)),
            }
            for c in candidates
        ]
        meta["br_candidates"] = cand_audit
    if return_meta and return_candidates:
        return out, meta, cand_audit
    if return_meta:
        return out, meta
    if return_candidates:
        return out, cand_audit
    return out


def rankkv_window_single_layer(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    g0: float = 1.0,
    g1: float = 0.8,
    p: float = 1.0,
    w_cap: float = 0.15,
    w_fixed: float | None = None,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Rerank a per-layer candidate window without a delta threshold or bisection.

    keep = top-B by attention ``a`` (H2O S*). ``a`` must be **raw cumulative attention**
    on the middle region (not min-max normalized). ``g = Gini(a[keep])`` (keep-region monopoly).
    - ``w_fixed`` set: ``W = floor(w_fixed * B)`` (fixed window ratio, skips Gini scaling).
    - else ``g < g0`` -> ``W = 0`` (keep the H2O selection).
    - else ``w = w_cap * clip((g - g0) / (g1 - g0), 0, 1) ** p``, ``W = floor(w * B)``.

    The W retained tokens with the lowest attention compete with all evicted
    tokens for W slots. Select the W candidates with the highest ``v`` scores.

    NDCG guarantee (no delta): displaced tokens are the smallest-``a`` W of keep, so their
    attention mass ≤ (W/B)·Σ_{S*}; thus ``set_ndcg = a[final].sum() / a_ideal ≥ 1 - W/B ≥ 1 - w_cap``.

    Diagnostics meta: ``keep_gini``, ``w_ratio = W/B``, ``set_ndcg``, ``swap_count`` (tokens
    entering keep from evict), ``swap_yield = swap_count / evict`` (also returned as
    ``swap_ratio``), ``keep_div = swap_count / B`` (final-vs-S* divergence).
    """
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    n = a.size
    if a.ndim != 1 or v.ndim != 1:
        raise ValueError("a and v must be 1D arrays")
    if a.shape != v.shape:
        raise ValueError("a and v must have the same shape")
    if not (0 < B <= n):
        raise ValueError(f"B must be in [1, {n}], got {B}")
    if not (0.0 <= g0 <= 1.0):
        raise ValueError(f"g0 must be in [0, 1], got {g0}")
    if not (0.0 < w_cap <= 0.5):
        raise ValueError(f"w_cap must be in (0, 0.5], got {w_cap}")
    if w_fixed is not None and not (0.0 < float(w_fixed) <= 0.5):
        raise ValueError(f"w_fixed must be in (0, 0.5], got {w_fixed}")

    pool_size = n - B  # evict zone = R - B_mid
    s_star = _select_top_b(a, B)  # keep = H2O S*
    a_ideal = float(a[s_star].sum())
    keep_gini = _gini(a[s_star])

    def _meta_pure_h2o(branch: str) -> dict:
        set_ndcg = float(a[s_star].sum() / a_ideal) if a_ideal > 0 else 1.0
        m = {
            "mu_star": 0.0,
            "bisect_iters": 0,
            "ndcg_final": set_ndcg,
            "set_ndcg": set_ndcg,
            "ndcg_violation_flag": False,
            "branch": branch,
            "ndcg_mode": "window",
            "keep_gini": float(keep_gini),
            "w_ratio": 0.0,
            "swap_count": 0,
            "pool_size": int(pool_size),
            "swap_ratio": 0.0,
            "swap_yield": 0.0,
            "keep_div": 0.0,
        }
        _attach_evict_residual_meta(m, a, v, B, s_star)
        return m

    # Gate: W = 0 below g0 (pure H2O) or degenerate attention (skipped when w_fixed set).
    if w_fixed is None and (keep_gini < g0 or a_ideal < 1e-10):
        out = np.sort(s_star)
        if return_meta:
            return out, _meta_pure_h2o("window_h2o")
        return out

    # Window size: fixed ratio or Gini-scaled.
    if w_fixed is not None:
        W = int(np.floor(float(w_fixed) * B))
        w_ratio = float(W / B) if B > 0 else 0.0
    else:
        g1_eff = g1 if g1 > g0 else g0 + 1e-6
        frac = min(max((keep_gini - g0) / (g1_eff - g0), 0.0), 1.0) ** p
        W = int(np.floor(w_cap * frac * B))
        w_ratio = float(W / B) if B > 0 else 0.0
    if W <= 0:
        out = np.sort(s_star)
        if return_meta:
            m = _meta_pure_h2o("window_h2o")
            m["w_ratio"] = w_ratio
            return out, m
        return out

    # Rerank the bottom W retained tokens and all evicted tokens by v.
    keep_idx = s_star
    evict_mask = np.ones(n, dtype=bool)
    evict_mask[keep_idx] = False
    evict_idx = np.flatnonzero(evict_mask)
    keep_tail = keep_idx[np.argsort(a[keep_idx])[:W]]  # W smallest-a in keep
    cand = np.concatenate([keep_tail, evict_idx])
    if W >= cand.size:
        winners = cand
    else:
        winners = cand[np.argpartition(v[cand], -W)[-W:]]
    # final keep = (keep − keep_tail) ∪ winners  (disjoint: keep\keep_tail ∩ winners = ∅)
    base = np.setdiff1d(keep_idx, keep_tail, assume_unique=False)
    final = np.concatenate([base, winners])

    out = np.sort(final)
    set_ndcg = float(a[final].sum() / a_ideal) if a_ideal > 0 else 1.0
    swap_count = int(np.setdiff1d(winners, keep_idx, assume_unique=False).size)
    swap_yield = float(swap_count / pool_size) if pool_size > 0 else 0.0
    keep_div = float(swap_count / B) if B > 0 else 0.0
    meta = {
        "mu_star": 0.0,
        "bisect_iters": 0,
        "ndcg_final": set_ndcg,
        "set_ndcg": set_ndcg,
        "ndcg_violation_flag": False,
        "branch": "window_swap",
        "ndcg_mode": "window",
        "keep_gini": float(keep_gini),
        "w_ratio": w_ratio,
        "swap_count": swap_count,
        "pool_size": int(pool_size),
        "swap_ratio": swap_yield,  # compat: evict-denom swap_ratio = swap_yield
        "swap_yield": swap_yield,
        "keep_div": keep_div,
    }
    _attach_evict_residual_meta(meta, a, v, B, s_star)
    if return_meta:
        return out, meta
    return out


def _rankkv_entropy_foam_core(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    *,
    delta: float,
    max_iter: int,
    mu_init: float,
    max_expand_steps: int,
    mu_max_hint: float | None,
    s_star: np.ndarray | None,
    return_meta: bool,
    ndcg_mode_label: str,
    k_eff: int,
    h_nats: float,
    n_eff: float,
    kappa: float,
    h_norm: float,
    extra_meta: dict | None = None,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Shared EntropyFoam contest + constrained μ bisection (v1/v2)."""
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    n = a.size
    pool_size = n - B
    if s_star is None:
        s_star = _select_top_b(a, B)
    else:
        s_star = np.asarray(s_star, dtype=int)
        if s_star.size != B:
            raise ValueError(f"s_star size must equal B={B}, got {s_star.size}")
    a_ideal = float(a[s_star].sum())
    k_eff = int(min(max(int(k_eff), 0), B))
    if k_eff > 0 and a_ideal > 1e-12:
        foam_masses = np.sort(a[s_star])[:k_eff]
        l_keff = float(foam_masses.sum() / a_ideal)
    else:
        l_keff = 0.0
    branch_prefix = ndcg_mode_label

    def _meta_pure(
        branch: str,
        s_out: np.ndarray,
        *,
        mu_star: float = 0.0,
        bisect_iters: int = 0,
        expand_steps: int = 0,
        ndcg: float | None = None,
    ) -> dict:
        if ndcg is None:
            ndcg = float(a[s_out].sum() / a_ideal) if a_ideal > 1e-12 else 1.0
        swap_count, _, swap_ratio = _swap_stats(s_star, s_out, pool_size)
        unused = int(max(0, k_eff - swap_count))
        m = {
            "mu_star": float(mu_star),
            "expand_steps": int(expand_steps),
            "bisect_iters": int(bisect_iters),
            "ndcg_final": float(ndcg),
            "set_ndcg": float(ndcg),
            "ndcg_violation_flag": bool(ndcg < delta - 1e-12),
            "branch": branch,
            "ndcg_mode": ndcg_mode_label,
            "keep_entropy": float(h_norm),
            "keep_entropy_nats": float(h_nats),
            "N_eff": float(n_eff),
            "kappa": float(kappa),
            "K_eff": int(k_eff),
            "L_Keff": float(l_keff),
            "unused_quota": unused,
            "w_ratio": float(k_eff / B) if B > 0 else 0.0,
            "swap_count": int(swap_count),
            "pool_size": int(pool_size),
            "swap_ratio": float(swap_ratio),
            "swap_yield": float(swap_ratio),
            "keep_div": float(swap_count / B) if B > 0 else 0.0,
            "delta_floor": float(delta),
        }
        if extra_meta:
            m.update(extra_meta)
        _attach_evict_residual_meta(m, a, v, B, s_star)
        return m

    if a_ideal < 1e-10 or k_eff <= 0:
        out = np.sort(s_star)
        if return_meta:
            return out, _meta_pure(f"{branch_prefix}_h2o", out)
        return out

    keep_idx = s_star
    evict_mask = np.ones(n, dtype=bool)
    evict_mask[keep_idx] = False
    evict_idx = np.flatnonzero(evict_mask)
    foam = keep_idx[np.argsort(a[keep_idx])[:k_eff]]
    core = np.setdiff1d(keep_idx, foam, assume_unique=False)
    cand = np.concatenate([foam, evict_idx])

    def _select_at(mu: float) -> tuple[float, np.ndarray]:
        r = a + float(mu) * v
        if k_eff >= cand.size:
            winners = cand
        else:
            winners = cand[np.argpartition(r[cand], -k_eff)[-k_eff:]]
        final = np.concatenate([core, winners])
        ndcg = float(a[final].sum() / a_ideal) if a_ideal > 1e-12 else 1.0
        return ndcg, final

    ndcg0, s0 = _select_at(0.0)
    if ndcg0 < delta - 1e-9:
        out = np.sort(s_star)
        if return_meta:
            m = _meta_pure(f"{branch_prefix}_mu0_infeasible", out, ndcg=ndcg0)
            m["ndcg_violation_flag"] = True
            return out, m
        return out

    mu_lo = 0.0
    mu_hi = float(mu_max_hint) if mu_max_hint is not None else float(mu_init)
    if mu_hi <= 0:
        raise ValueError(f"mu_hi must be > 0, got {mu_hi}")
    s = s0
    ndcg_best = ndcg0
    found_infeasible = False
    expand_steps = 0
    upward_trials_used = 0

    ndcg_hi, s_hi = _select_at(mu_hi)
    if ndcg_hi >= delta:
        mu_lo = mu_hi
        s = s_hi
        ndcg_best = ndcg_hi
        while upward_trials_used < max_expand_steps:
            mu_probe = mu_hi * 2.0
            upward_trials_used += 1
            ndcg_probe, s_probe = _select_at(mu_probe)
            if ndcg_probe >= delta:
                mu_lo = mu_probe
                mu_hi = mu_probe
                s = s_probe
                ndcg_best = ndcg_probe
                expand_steps += 1
                continue
            mu_hi = mu_probe
            found_infeasible = True
            break
    else:
        found_infeasible = True

    if not found_infeasible:
        out = np.sort(s)
        if return_meta:
            return out, _meta_pure(
                f"{branch_prefix}_all_feasible",
                out,
                mu_star=mu_lo,
                expand_steps=expand_steps,
                ndcg=ndcg_best,
            )
        return out

    extra_bisect = max(0, max_expand_steps - upward_trials_used)
    bisect_budget = int(max_iter) + int(extra_bisect)
    bisect_iters = 0
    for _ in range(bisect_budget):
        mu = (mu_lo + mu_hi) / 2.0
        ndcg_mu, s_mu = _select_at(mu)
        bisect_iters += 1
        if ndcg_mu >= delta:
            mu_lo = mu
            s = s_mu
            ndcg_best = ndcg_mu
        else:
            mu_hi = mu

    out = np.sort(s)
    if return_meta:
        return out, _meta_pure(
            f"{branch_prefix}_bracketed_bisect",
            out,
            mu_star=mu_lo,
            bisect_iters=bisect_iters,
            expand_steps=expand_steps,
            ndcg=ndcg_best,
        )
    return out


def rankkv_entropy_foam_single_layer(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    delta: float = 0.85,
    max_iter: int = 6,
    mu_init: float = 2.0,
    max_expand_steps: int = 3,
    mu_max_hint: float | None = None,
    s_star: np.ndarray | None = None,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Entropy-foam quota + constrained RankKV bisection (v1; G4 alternative).

    ``a`` is the **seed retention score** ``s`` of the object being post-processed
    (H2O cumulative attention, Ada-Snap collapsed score, …) — not hard-coded to
    attention-greedy. ``v`` is RankKV's value signal.

    1. ``S*`` = ``s_star`` if given, else ``top-B(a)``.
    2. ``K_eff = floor(|S*| - N_eff)`` with ``N_eff = exp(H(p))``, ``p`` = normalize
       ``a`` on ``S*`` (nats; zero hyper-parameters).
    3. ``F`` = weakest ``K_eff`` tokens of ``S*`` by ``a``; ``S_core`` locked.
    4. Candidates = ``F ∪ Evict``; winners = top-``K_eff`` by ``r = a + μ v``.
    5. Bisect largest feasible ``μ`` s.t. set-NDCG under the same ``a`` vs ``S*``
       is ``≥ delta`` (default ``δ₀=0.85``).

    Guarantees: ``swap_count ≤ K_eff`` and ``NDCG_a(S, S*) ≥ delta`` for the
    returned left endpoint (set-NDCG).
    """
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    n = a.size
    if a.ndim != 1 or v.ndim != 1:
        raise ValueError("a and v must be 1D arrays")
    if a.shape != v.shape:
        raise ValueError("a and v must have the same shape")
    if not (0 < B <= n):
        raise ValueError(f"B must be in [1, {n}], got {B}")
    if not (0 < delta <= 1.0):
        raise ValueError(f"delta must be in (0, 1], got {delta}")
    if max_iter < 0:
        raise ValueError(f"max_iter must be >= 0, got {max_iter}")
    if mu_init <= 0:
        raise ValueError(f"mu_init must be > 0, got {mu_init}")
    if max_expand_steps < 0:
        raise ValueError(f"max_expand_steps must be >= 0, got {max_expand_steps}")

    if s_star is None:
        s_star_local = _select_top_b(a, B)
    else:
        s_star_local = np.asarray(s_star, dtype=int)
        if s_star_local.size != B:
            raise ValueError(f"s_star size must equal B={B}, got {s_star_local.size}")
    h_nats, n_eff, kappa, h_norm = keep_entropy_neff(a[s_star_local])
    k_eff = int(min(max(int(np.floor(float(B) - n_eff)), 0), B))
    return _rankkv_entropy_foam_core(
        a,
        v,
        B,
        delta=delta,
        max_iter=max_iter,
        mu_init=mu_init,
        max_expand_steps=max_expand_steps,
        mu_max_hint=mu_max_hint,
        s_star=s_star_local,
        return_meta=return_meta,
        ndcg_mode_label="entropy_foam",
        k_eff=k_eff,
        h_nats=h_nats,
        n_eff=n_eff,
        kappa=kappa,
        h_norm=h_norm,
    )


def rankkv_entropy_foam_v2_single_layer(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    delta: float = 0.85,
    max_iter: int = 6,
    mu_init: float = 2.0,
    max_expand_steps: int = 3,
    mu_max_hint: float | None = None,
    s_star: np.ndarray | None = None,
    return_meta: bool = False,
    foam_alpha: float = DEFAULT_FOAM_ALPHA,
    foam_w_cap: float = DEFAULT_FOAM_W_CAP,
    foam_k_floor_ratio: float = DEFAULT_FOAM_K_FLOOR_RATIO,
    foam_kappa_gate: float = DEFAULT_FOAM_KAPPA_GATE,
    foam_w_min: float = DEFAULT_FOAM_W_MIN,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """EntropyFoam v2: calibrated window ``K_eff=floor(min(α κ M, w_cap M))`` + floor/w_min.

    Same contest geometry as v1 (weak-``s`` foam, ``r=s+μv``, set-NDCG@δ₀). Only the
    ``K_eff`` mapping changes — see ``foam_keff_from_kappa``.
    """
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    n = a.size
    if a.ndim != 1 or v.ndim != 1:
        raise ValueError("a and v must be 1D arrays")
    if a.shape != v.shape:
        raise ValueError("a and v must have the same shape")
    if not (0 < B <= n):
        raise ValueError(f"B must be in [1, {n}], got {B}")
    if not (0 < delta <= 1.0):
        raise ValueError(f"delta must be in (0, 1], got {delta}")
    if max_iter < 0:
        raise ValueError(f"max_iter must be >= 0, got {max_iter}")
    if mu_init <= 0:
        raise ValueError(f"mu_init must be > 0, got {mu_init}")
    if max_expand_steps < 0:
        raise ValueError(f"max_expand_steps must be >= 0, got {max_expand_steps}")

    if s_star is None:
        s_star_local = _select_top_b(a, B)
    else:
        s_star_local = np.asarray(s_star, dtype=int)
        if s_star_local.size != B:
            raise ValueError(f"s_star size must equal B={B}, got {s_star_local.size}")
    h_nats, n_eff, kappa, h_norm = keep_entropy_neff(a[s_star_local])
    k_eff = foam_keff_from_kappa(
        B,
        kappa,
        alpha=foam_alpha,
        w_cap=foam_w_cap,
        k_floor_ratio=foam_k_floor_ratio,
        kappa_gate=foam_kappa_gate,
        w_min=foam_w_min,
    )
    return _rankkv_entropy_foam_core(
        a,
        v,
        B,
        delta=delta,
        max_iter=max_iter,
        mu_init=mu_init,
        max_expand_steps=max_expand_steps,
        mu_max_hint=mu_max_hint,
        s_star=s_star_local,
        return_meta=return_meta,
        ndcg_mode_label="entropy_foam_v2",
        k_eff=k_eff,
        h_nats=h_nats,
        n_eff=n_eff,
        kappa=kappa,
        h_norm=h_norm,
        extra_meta={
            "foam_alpha": float(foam_alpha),
            "foam_w_cap": float(foam_w_cap),
            "foam_k_floor_ratio": float(foam_k_floor_ratio),
            "foam_kappa_gate": float(foam_kappa_gate),
            "foam_w_min": float(foam_w_min),
        },
    )


def marginal_vfill_single_layer(
    a: np.ndarray,
    v: np.ndarray,
    B: int,
    B_anchor: int,
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict]:
    """Marginal v-fill per-layer selection (foam capacity curve / Figure 2).

    At ``B <= B_anchor``: pure H2O top-``B`` by attention ``a``.
    At ``B > B_anchor``: keep H2O@``B_anchor`` anchor set, add ``B - B_anchor`` tokens
    from the evicted pool by max ``v`` only (no displacement from anchor).

    Diagnostics: ``fill_count``, ``swap_count`` (= fill_count), ``set_ndcg``, ``anchor_ratio``.
    """
    a = np.asarray(a, dtype=float)
    v = np.asarray(v, dtype=float)
    n = a.size
    if a.ndim != 1 or v.ndim != 1:
        raise ValueError("a and v must be 1D arrays")
    if a.shape != v.shape:
        raise ValueError("a and v must have the same shape")
    if not (0 < B <= n):
        raise ValueError(f"B must be in [1, {n}], got {B}")
    if not (0 < B_anchor <= n):
        raise ValueError(f"B_anchor must be in [1, {n}], got {B_anchor}")

    B_anchor_eff = min(int(B_anchor), int(B))
    s_ideal = _select_top_b(a, B)
    a_ideal = float(a[s_ideal].sum())
    pool_size = n - B

    if B <= B_anchor_eff:
        out = np.sort(s_ideal)
        set_ndcg = float(a[out].sum() / a_ideal) if a_ideal > 0 else 1.0
        meta = {
            "mu_star": 0.0,
            "bisect_iters": 0,
            "ndcg_final": set_ndcg,
            "set_ndcg": set_ndcg,
            "ndcg_violation_flag": False,
            "branch": "marginal_h2o",
            "ndcg_mode": "marginal_vfill",
            "anchor_ratio": float(B_anchor_eff / B) if B > 0 else 1.0,
            "fill_count": 0,
            "swap_count": 0,
            "pool_size": int(pool_size),
            "swap_ratio": 0.0,
            "swap_yield": 0.0,
            "keep_div": 0.0,
            "w_ratio": 0.0,
            "keep_gini": 0.0,
        }
        if return_meta:
            return out, meta
        return out

    s_anchor = _select_top_b(a, B_anchor_eff)
    fill_n = int(B - B_anchor_eff)
    evict_mask = np.ones(n, dtype=bool)
    evict_mask[s_anchor] = False
    evict_idx = np.flatnonzero(evict_mask)
    if fill_n >= evict_idx.size:
        fill_winners = evict_idx
    else:
        fill_winners = evict_idx[np.argpartition(v[evict_idx], -fill_n)[-fill_n:]]
    final = np.sort(np.concatenate([s_anchor, fill_winners]))
    set_ndcg = float(a[final].sum() / a_ideal) if a_ideal > 0 else 1.0
    fill_count = int(fill_winners.size)
    swap_yield = float(fill_count / pool_size) if pool_size > 0 else 0.0
    keep_div = float(fill_count / B) if B > 0 else 0.0
    meta = {
        "mu_star": 0.0,
        "bisect_iters": 0,
        "ndcg_final": set_ndcg,
        "set_ndcg": set_ndcg,
        "ndcg_violation_flag": False,
        "branch": "marginal_vfill",
        "ndcg_mode": "marginal_vfill",
        "anchor_ratio": float(B_anchor_eff / B) if B > 0 else 1.0,
        "fill_count": fill_count,
        "swap_count": fill_count,
        "pool_size": int(pool_size),
        "swap_ratio": swap_yield,
        "swap_yield": swap_yield,
        "keep_div": keep_div,
        "w_ratio": keep_div,
        "keep_gini": 0.0,
    }
    if return_meta:
        return final, meta
    return final
