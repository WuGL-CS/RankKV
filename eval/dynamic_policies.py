"""Dynamic eviction policies for real per-layer KV eviction.

Three policies share the same `initialize / step` interface so the decode
loop can swap them transparently:

- ``H2OPolicy`` (in ``rankkv.baselines.h2o``): heavy-hitter oracle.
- ``RankKVPolicy``: NDCG-bounded re-ranking with ``r_i = a_i + μ * v_i``.
- ``V2OPolicy`` (in ``rankkv.baselines.v2o``): pure v-greedy (H2O dual pole).
- ``RandomPolicy``: noise control.

Policies are layer-local and operate on per-layer cumulative attention signals.
The actual KV cache surgery is performed by ``real_dynamic.py`` via index_select.
"""

from __future__ import annotations

import os

import numpy as np
from numpy.random import SeedSequence

from rankkv.algorithm import (
    DEFAULT_BENEFIT_RISK_DELTA_LATTICE,
    DEFAULT_FOAM_ALPHA,
    DEFAULT_FOAM_K_FLOOR_RATIO,
    DEFAULT_FOAM_KAPPA_GATE,
    DEFAULT_FOAM_W_CAP,
    DEFAULT_FOAM_W_MIN,
    _gini,
    _shannon_entropy_norm,
    compute_evict_residual_signals,
    middle_region_attention_ndcg,
    rankkv_benefit_risk_single_layer,
    rankkv_entropy_foam_single_layer,
    rankkv_entropy_foam_v2_single_layer,
    rankkv_pareto_single_layer,
    rankkv_single_layer,
    rankkv_window_single_layer,
)

BENEFIT_RISK_DELTA_MODES = frozenset(
    {
        "benefit_risk_v2",
        "benefit_risk_fixed_dose_v2",
        "benefit_risk_max_u_v2",
        "benefit_risk_teacher_dose_v2",
        "benefit_risk_gini_lambda_v1",
        "normalized_benefit_risk_v1",
    }
)
from rankkv.adaptive_delta import (
    DELTA_TIERS,
    DELTA_TIERS_D9,
    DELTA_TIERS_ENTROPY_V2,
    DELTA_TIERS_ENTROPY_V5,
    DELTA_TIERS_V2,
    DELTA_TIERS_V3,
    DELTA_TIERS_V4,
    DELTA_TIERS_V5,
    DEFAULT_BR_GINI_LAMBDA_THRESHOLD,
    DEFAULT_BR_LAMBDA_ATTACK,
    DEFAULT_BR_LAMBDA_SAFE,
    OnlineKeepGiniBandScheduler,
    OnlineKeepGiniQuantileScheduler,
    entropy_to_delta_discrete_v2,
    entropy_to_delta_discrete_v5,
    gini_to_br_lambda_binary_v1,
    gini_to_delta_discrete,
    gini_to_delta_discrete_d9,
    gini_to_delta_discrete_v2,
    gini_to_delta_discrete_v2_rev,
    gini_to_delta_discrete_v3,
    gini_to_delta_discrete_v4,
    gini_to_delta_discrete_v5,
    rho_to_delta_discrete_v1,
)
from rankkv.foam_rho import (
    BasePartitionScore,
    border_rho_middle,
    default_partition_score_for_delta_mode,
)
from rankkv.info_value import minmax_norm


def _uniform_scale_for_ranking(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.size == 0:
        return arr
    scale = max(float(arr.max()), float(eps))
    return arr / scale


def permute_middle_v(
    v_mid: np.ndarray,
    *,
    seed: int = 42,
    event: int = 0,
) -> np.ndarray:
    """Permute production ``v`` among middle-region tokens (bijection).

    Same empirical marginal, destroyed token pairing. Does not touch ``a``.
    ``event`` increments per select so layers / eviction events differ while
    remaining reproducible for ``(seed, event)``.
    """
    arr = np.asarray(v_mid, dtype=float).copy()
    if arr.size <= 1:
        return arr
    rng = np.random.default_rng(SeedSequence([int(seed), int(event)]))
    rng.shuffle(arr)
    return arr


def _env_shuffle_v_enabled() -> bool:
    return os.environ.get("RANKKV_SHUFFLE_V", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _env_shuffle_v_seed(default: int = 42) -> int:
    raw = os.environ.get("RANKKV_SHUFFLE_V_SEED", "").strip()
    if not raw:
        return int(default)
    return int(raw)


def build_rankkv_value_signal(
    *,
    layer_idx: int,
    att_len: int,
    surf: np.ndarray,
    vnorm: np.ndarray,
    alpha_l0: float,
) -> tuple[np.ndarray, str]:
    vnorm_arr = np.asarray(vnorm, dtype=float)
    if vnorm_arr.shape[0] < att_len:
        vnorm_arr = np.append(vnorm_arr, np.zeros(att_len - vnorm_arr.shape[0], dtype=float))
    vnorm_arr = vnorm_arr[:att_len]
    if layer_idx == 0:
        surf_arr = np.asarray(surf, dtype=float)[:att_len]
        v = alpha_l0 * surf_arr + (1.0 - alpha_l0) * vnorm_arr
        return v, "mix_l0"
    return vnorm_arr, "vnorm_only"


class _BasePolicy:
    name: str = "base"

    def __init__(self, budget: int, sink_size: int, local_size: int, n_buffer: float = 0.1):
        if budget <= 0:
            raise ValueError("budget must be > 0")
        self.B = int(budget)
        self.B_max = int(budget * (1.0 + n_buffer))
        self.sink_size = int(sink_size)
        self.local_size = int(local_size)
        self.cumulative: np.ndarray | None = None
        self.keep_mask: np.ndarray | None = None
        self.last_select_stats: dict | None = None

    def _record_middle_ndcg(
        self,
        scores: np.ndarray,
        middle: list[int],
        chosen_local: np.ndarray,
        b_eff: int,
        *,
        branch: str,
    ) -> None:
        a_mid_raw = np.asarray(scores, dtype=float)[middle]
        ndcg = middle_region_attention_ndcg(a_mid_raw, chosen_local, b_eff)
        self.last_select_stats = {
            "mu_star": 0.0,
            "ndcg_final": float(ndcg),
            "bisect_iters": 0,
            "expand_steps": 0,
            "ndcg_violation_flag": False,
            "branch": branch,
            "ndcg_mode": "set",
            "swap_count": 0,
            "pool_size": int(b_eff),
            "swap_ratio": 0.0,
        }

    def _protected_indices(self, t: int) -> set[int]:
        sink = set(range(min(self.sink_size, t)))
        local = set(range(max(0, t - self.local_size), t))
        return sink | local

    def _seed_keep_from_score(self, scores: np.ndarray, t: int) -> np.ndarray:
        protected = self._protected_indices(t)
        middle = [i for i in range(t) if i not in protected]
        keep = np.zeros(t, dtype=bool)
        for idx in protected:
            keep[idx] = True
        b_eff = max(0, self.B - len(protected))
        if b_eff <= 0 or not middle:
            return keep
        if len(middle) <= b_eff:
            for idx in middle:
                keep[idx] = True
            return keep
        mid_scores = np.asarray(scores, dtype=float)[middle]
        top_local = np.argpartition(mid_scores, -b_eff)[-b_eff:]
        self._record_middle_ndcg(
            scores, middle, top_local, b_eff, branch=f"{self.name}_topk",
        )
        for j in top_local:
            keep[middle[int(j)]] = True
        return keep

    def initialize(self, prefill_attn_per_key: np.ndarray, **_) -> np.ndarray:
        attn = np.asarray(prefill_attn_per_key, dtype=float)
        self.cumulative = attn.copy()
        keep = np.ones_like(attn, dtype=bool)
        if attn.shape[0] > self.B_max:
            keep = self._select_keep(self.cumulative, attn.shape[0])
        self.keep_mask = keep
        return keep

    def step(self, new_attn_to_cache: np.ndarray) -> np.ndarray:
        if self.cumulative is None or self.keep_mask is None:
            raise RuntimeError("policy not initialized")
        new_attn = np.asarray(new_attn_to_cache, dtype=float)
        prev = self.cumulative.shape[0]
        if new_attn.shape[0] == prev + 1:
            self.cumulative = np.append(self.cumulative, 0.0)
        elif new_attn.shape[0] != prev:
            raise ValueError(
                f"attention length {new_attn.shape[0]} != cache {self.cumulative.shape[0]}"
            )
        self.cumulative = self.cumulative + new_attn
        if self.keep_mask.shape[0] < self.cumulative.shape[0]:
            self.keep_mask = np.append(self.keep_mask, True)
        if int(self.keep_mask.sum()) > self.B_max:
            self.keep_mask = self._select_keep(self.cumulative, self.cumulative.shape[0])
        return self.keep_mask

    def _select_keep(self, scores: np.ndarray, t: int) -> np.ndarray:
        return self._seed_keep_from_score(scores, t)


class RankKVPolicy(_BasePolicy):
    """RankKV decode-time eviction: r_i(μ) = a_i + μ v_i with NDCG≥δ.

    ``value_scores`` are externally provided by caller (real_dynamic),
    enabling lazy layer-0 IDF construction and per-step vnorm updates.
    """

    name = "rankkv"

    def __init__(
        self,
        budget: int,
        sink_size: int,
        local_size: int,
        delta: float = 0.9,
        n_buffer: float = 0.1,
        mu_max_hint: float | None = None,
        freq_gamma: float = 0.0,
        ndcg_mode: str = "set",
        g0: float = 1.0,
        g1: float = 0.8,
        window_p: float = 1.0,
        w_cap: float = 0.15,
        w_fixed: float | None = None,
        foam_alpha: float = DEFAULT_FOAM_ALPHA,
        foam_w_cap: float = DEFAULT_FOAM_W_CAP,
        foam_k_floor_ratio: float = DEFAULT_FOAM_K_FLOOR_RATIO,
        foam_kappa_gate: float = DEFAULT_FOAM_KAPPA_GATE,
        foam_w_min: float = DEFAULT_FOAM_W_MIN,
        foam_abstain_gini: float | None = None,
        delta_mode: str = "fixed",
        pareto_min_ndcg: float = 0.85,
        pareto_swap_cap: float = 0.40,
        pareto_w_target: float | None = None,
        pareto_w_tol: float = 0.025,
        pareto_mu_grid: tuple[float, ...] | None = None,
        br_lambda: float = 1.0,
        br_delta_lattice: tuple[float, ...] | None = None,
        br_min_keep_div: float = 0.0,
        br_lambda_safe: float = DEFAULT_BR_LAMBDA_SAFE,
        br_lambda_attack: float = DEFAULT_BR_LAMBDA_ATTACK,
        br_gini_threshold: float = DEFAULT_BR_GINI_LAMBDA_THRESHOLD,
        gini_bin_edges: tuple[float, ...] | None = None,
        delta_tiers: tuple[float, ...] | None = None,
        partition_score: BasePartitionScore | None = None,
        rho_bin_edges: tuple[float, ...] | None = None,
        evict_gate_threshold: float | None = None,
        online_gini_scheduler: (
            OnlineKeepGiniQuantileScheduler | OnlineKeepGiniBandScheduler | None
        ) = None,
        shuffle_v: bool | None = None,
        shuffle_v_seed: int = 42,
    ):
        super().__init__(budget=budget, sink_size=sink_size, local_size=local_size, n_buffer=n_buffer)
        if not (0 < delta <= 1.0):
            raise ValueError("delta must be in (0, 1]")
        if freq_gamma < 0:
            raise ValueError("freq_gamma must be >= 0")
        if ndcg_mode not in {"set", "pos", "window", "entropy_foam", "entropy_foam_v2"}:
            raise ValueError(
                "ndcg_mode must be 'set', 'pos', 'window', 'entropy_foam' or "
                f"'entropy_foam_v2', got {ndcg_mode}"
            )
        if delta_mode not in {
            "fixed",
            "pareto_swap_cap_v1",
            "pareto_target_dose_band_v1",
            "benefit_risk_v2",
            "benefit_risk_fixed_dose_v2",
            "benefit_risk_max_u_v2",
            "benefit_risk_teacher_dose_v2",
            "benefit_risk_gini_lambda_v1",
            "normalized_benefit_risk_v1",
            "adaptive_keep_gini_discrete",
            "adaptive_keep_gini_discrete_v2",
            "adaptive_keep_gini_discrete_v2_rev",
            "adaptive_keep_gini_discrete_v3",
            "adaptive_keep_gini_discrete_v4",
            "adaptive_keep_gini_discrete_v5",
            "adaptive_keep_gini_discrete_d9",
            "adaptive_keep_gini_online_quantile_v1",
            "adaptive_keep_gini_online_band_v1",
            "adaptive_keep_gini_online_quartile_v2",
            "adaptive_keep_entropy_discrete_v2",
            "adaptive_keep_entropy_discrete_v5",
            "adaptive_border_rho_discrete_v1",
        }:
            raise ValueError(
                "delta_mode must be 'fixed', 'adaptive_keep_gini_discrete', "
                "'pareto_swap_cap_v1', 'pareto_target_dose_band_v1', "
                "'benefit_risk_v2', 'benefit_risk_fixed_dose_v2', "
                "'benefit_risk_max_u_v2', 'benefit_risk_teacher_dose_v2', "
                "'benefit_risk_gini_lambda_v1', 'normalized_benefit_risk_v1', "
                "'adaptive_keep_gini_discrete_v2', 'adaptive_keep_gini_discrete_v2_rev', "
                "'adaptive_keep_gini_discrete_v3', "
                "'adaptive_keep_gini_discrete_v4', 'adaptive_keep_gini_discrete_v5', "
                "'adaptive_keep_gini_discrete_d9', "
                "'adaptive_keep_gini_online_quantile_v1', "
                "'adaptive_keep_gini_online_band_v1', "
                "'adaptive_keep_gini_online_quartile_v2', "
                "'adaptive_keep_entropy_discrete_v2', 'adaptive_keep_entropy_discrete_v5', "
                "or 'adaptive_border_rho_discrete_v1', "
                f"got {delta_mode}"
            )
        if delta_mode in {
            "pareto_swap_cap_v1",
            "pareto_target_dose_band_v1",
            *BENEFIT_RISK_DELTA_MODES,
        } and ndcg_mode in {"window", "entropy_foam", "entropy_foam_v2"}:
            raise ValueError(f"{delta_mode} supports set/pos NDCG, not {ndcg_mode} mode")
        if not (0 < pareto_min_ndcg <= 1.0):
            raise ValueError("pareto_min_ndcg must be in (0, 1]")
        if not (0.0 <= pareto_swap_cap <= 1.0):
            raise ValueError("pareto_swap_cap must be in [0, 1]")
        if not (0.0 <= pareto_w_tol <= 1.0):
            raise ValueError("pareto_w_tol must be in [0, 1]")
        if not np.isfinite(br_lambda) or float(br_lambda) < 0.0:
            raise ValueError("br_lambda must be finite and >= 0")
        if not (0.0 <= float(br_min_keep_div) <= 1.0):
            raise ValueError("br_min_keep_div must be in [0, 1]")
        # Validate BR-Gλ mapping even when mode is inactive (fail-fast on bad CLI).
        gini_to_br_lambda_binary_v1(
            0.0,
            lambda_safe=float(br_lambda_safe),
            lambda_attack=float(br_lambda_attack),
            threshold=float(br_gini_threshold),
        )
        if delta_mode == "pareto_target_dose_band_v1":
            if pareto_w_target is None:
                raise ValueError("pareto_target_dose_band_v1 requires pareto_w_target")
            if not (0.0 <= float(pareto_w_target) <= 1.0):
                raise ValueError("pareto_w_target must be in [0, 1]")
        if delta_mode in {"benefit_risk_fixed_dose_v2", "benefit_risk_teacher_dose_v2"}:
            if pareto_w_target is None:
                raise ValueError(f"{delta_mode} requires pareto_w_target (dose anchor)")
            if not (0.0 <= float(pareto_w_target) <= 1.0):
                raise ValueError("pareto_w_target must be in [0, 1]")
        self.delta = float(delta)
        self.delta_mode = str(delta_mode)
        self.pareto_min_ndcg = float(pareto_min_ndcg)
        self.pareto_swap_cap = float(pareto_swap_cap)
        self.pareto_w_target = (
            None if pareto_w_target is None else float(pareto_w_target)
        )
        self.pareto_w_tol = float(pareto_w_tol)
        self.pareto_mu_grid = (
            tuple(float(mu) for mu in pareto_mu_grid)
            if pareto_mu_grid is not None
            else None
        )
        self.br_lambda = float(br_lambda)
        self.br_min_keep_div = float(br_min_keep_div)
        self.br_lambda_safe = float(br_lambda_safe)
        self.br_lambda_attack = float(br_lambda_attack)
        self.br_gini_threshold = float(br_gini_threshold)
        self.br_delta_lattice = (
            tuple(float(d) for d in br_delta_lattice)
            if br_delta_lattice is not None
            else DEFAULT_BENEFIT_RISK_DELTA_LATTICE
        )
        self.gini_bin_edges = gini_bin_edges
        self.rho_bin_edges = rho_bin_edges
        if delta_tiers is not None:
            self.delta_tiers = delta_tiers
        elif delta_mode == "adaptive_keep_gini_discrete_d9":
            self.delta_tiers = DELTA_TIERS_D9
        elif delta_mode == "adaptive_keep_gini_discrete_v5":
            self.delta_tiers = DELTA_TIERS_V5
        elif delta_mode == "adaptive_keep_entropy_discrete_v5":
            self.delta_tiers = DELTA_TIERS_ENTROPY_V5
        elif delta_mode == "adaptive_keep_entropy_discrete_v2":
            self.delta_tiers = DELTA_TIERS_ENTROPY_V2
        elif delta_mode == "adaptive_keep_gini_discrete_v3":
            self.delta_tiers = DELTA_TIERS_V3
        elif delta_mode == "adaptive_keep_gini_discrete_v4":
            self.delta_tiers = DELTA_TIERS_V4
        elif delta_mode == "adaptive_keep_gini_discrete":
            self.delta_tiers = DELTA_TIERS
        else:
            # v2 Gini, online quantile, and border-rho v1 share DELTA_TIERS_V2
            self.delta_tiers = DELTA_TIERS_V2
        self.online_gini_scheduler = online_gini_scheduler
        if (
            delta_mode == "adaptive_keep_gini_online_quantile_v1"
            and self.online_gini_scheduler is None
        ):
            # Fallback for unit tests that construct a single policy; production
            # paths inject a sample-shared scheduler via _make_policies.
            self.online_gini_scheduler = OnlineKeepGiniQuantileScheduler(
                delta_tiers=self.delta_tiers
            )
        if (
            delta_mode in {
                "adaptive_keep_gini_online_band_v1",
                "adaptive_keep_gini_online_quartile_v2",
            }
            and self.online_gini_scheduler is None
        ):
            self.online_gini_scheduler = OnlineKeepGiniBandScheduler(
                mode="band" if delta_mode.endswith("band_v1") else "quartile",
                delta_tiers=self.delta_tiers,
            )
        self.partition_score = partition_score or default_partition_score_for_delta_mode(
            self.delta_mode
        )
        self.mu_max_hint = mu_max_hint
        self.freq_gamma = float(freq_gamma)
        self.ndcg_mode = str(ndcg_mode)
        self.g0 = float(g0)
        self.g1 = float(g1)
        self.window_p = float(window_p)
        self.w_cap = float(w_cap)
        self.w_fixed = (float(w_fixed) if w_fixed is not None else None)
        self.foam_alpha = float(foam_alpha)
        self.foam_w_cap = float(foam_w_cap)
        self.foam_k_floor_ratio = float(foam_k_floor_ratio)
        self.foam_kappa_gate = float(foam_kappa_gate)
        self.foam_w_min = float(foam_w_min)
        # Layer abstention for EntropyFoam: keep_gini <= threshold → pure H2O.
        # None disables. DESIGN probe uses 0.26 to match G4 e026 δ=1 edge on QMSum n=20.
        if foam_abstain_gini is not None:
            if not (0.0 <= float(foam_abstain_gini) <= 1.0):
                raise ValueError(
                    f"foam_abstain_gini must be in [0, 1] or None, got {foam_abstain_gini}"
                )
            self.foam_abstain_gini = float(foam_abstain_gini)
        else:
            self.foam_abstain_gini = None
        # Foam on/off: fire RankKV only when evict_above_keep_vmean_frac >= threshold.
        # None disables the gate (G4-only). Threshold in [0, 1]; typical probe 0.25.
        if evict_gate_threshold is not None:
            thr = float(evict_gate_threshold)
            if not (0.0 <= thr <= 1.0):
                raise ValueError(f"evict_gate_threshold must be in [0, 1], got {thr}")
            self.evict_gate_threshold: float | None = thr
        else:
            self.evict_gate_threshold = None
        self.value_scores: np.ndarray | None = None
        self.surf_scores: np.ndarray | None = None
        self.risk_scores: np.ndarray | None = None
        self.last_select_stats: dict | None = None
        if shuffle_v is None:
            shuffle_v = _env_shuffle_v_enabled()
        self.shuffle_v = bool(shuffle_v)
        self.shuffle_v_seed = _env_shuffle_v_seed(shuffle_v_seed)
        self._shuffle_v_event = 0

    def set_delta(self, delta: float) -> None:
        """Update the NDCG floor post-construction (enables per-sample adaptive delta)."""
        if not (0 < delta <= 1.0):
            raise ValueError(f"delta must be in (0, 1], got {delta}")
        self.delta = float(delta)

    def initialize(
        self,
        prefill_attn_per_key: np.ndarray,
        v_override: np.ndarray | None = None,
        surf_override: np.ndarray | None = None,
        risk_override: np.ndarray | None = None,
        **_,
    ) -> np.ndarray:
        attn = np.asarray(prefill_attn_per_key, dtype=float)
        if v_override is not None:
            value = np.asarray(v_override, dtype=float)
        else:
            value = np.zeros_like(attn)
        if value.shape[0] != attn.shape[0]:
            raise ValueError(f"value length {value.shape[0]} != attn length {attn.shape[0]}")
        self.value_scores = minmax_norm(np.asarray(value, dtype=float))
        if surf_override is not None:
            self.set_surf_scores(surf_override)
        if risk_override is not None:
            self.set_risk_scores(risk_override)
        return super().initialize(attn)

    def step(self, new_attn_to_cache: np.ndarray) -> np.ndarray:
        return super().step(new_attn_to_cache)

    def set_value_scores(self, value_scores: np.ndarray | None) -> None:
        if value_scores is None:
            self.value_scores = None
            return
        arr = np.asarray(value_scores, dtype=float)
        if self.cumulative is not None and arr.shape[0] != self.cumulative.shape[0]:
            raise ValueError(
                f"value length {arr.shape[0]} != cumulative length {self.cumulative.shape[0]}"
            )
        self.value_scores = arr

    def set_surf_scores(self, surf_scores: np.ndarray | None) -> None:
        if surf_scores is None:
            self.surf_scores = None
            return
        arr = np.asarray(surf_scores, dtype=float)
        if self.cumulative is not None and arr.shape[0] != self.cumulative.shape[0]:
            raise ValueError(
                f"surf length {arr.shape[0]} != cumulative length {self.cumulative.shape[0]}"
            )
        self.surf_scores = arr

    def set_risk_scores(self, risk_scores: np.ndarray | None) -> None:
        if risk_scores is None:
            self.risk_scores = None
            return
        arr = np.asarray(risk_scores, dtype=float)
        if self.cumulative is not None and arr.shape[0] != self.cumulative.shape[0]:
            raise ValueError(
                f"risk length {arr.shape[0]} != cumulative length {self.cumulative.shape[0]}"
            )
        self.risk_scores = arr

    def _select_keep(self, scores: np.ndarray, t: int) -> np.ndarray:
        protected = self._protected_indices(t)
        middle = [i for i in range(t) if i not in protected]
        keep = np.zeros(t, dtype=bool)
        for idx in protected:
            keep[idx] = True
        b_eff = max(0, self.B - len(protected))
        if b_eff <= 0 or not middle:
            return keep
        if len(middle) <= b_eff:
            for idx in middle:
                keep[idx] = True
            return keep

        a_mid_raw = np.asarray(scores, dtype=float)[middle]
        # Window-mode: Gini gate, H2O keep, keep-tail, and set_ndcg must use raw cumulative
        # attention masses (not max-scaled). NDCG bisection still uses uniform max-scale for
        # numerical stability. Rankings are scale-invariant, but raw masses preserve the
        # intended semantics and avoid coupling to NDCG's scaling path.
        a_for_window = a_mid_raw if self.ndcg_mode == "window" else None
        # Entropy-foam: entropy / weak-tail / set-NDCG must use raw seed masses
        # (same scale-invariance rationale as window-mode).
        a_for_foam = (
            a_mid_raw
            if self.ndcg_mode in {"entropy_foam", "entropy_foam_v2"}
            else None
        )
        a_mid = _uniform_scale_for_ranking(a_mid_raw)
        if self.freq_gamma > 0.0:
            mean_a = float(a_mid_raw.mean()) if a_mid_raw.size else 0.0
            if mean_a > 1e-12:
                relative = a_mid_raw / mean_a
                penalty = 1.0 + self.freq_gamma * np.clip(relative - 1.0, 0.0, None)
                a_mid = _uniform_scale_for_ranking(a_mid_raw / np.clip(penalty, 1e-12, None))
        v_mid_raw = self.value_scores[middle] if self.value_scores is not None else np.zeros_like(a_mid)
        if self.shuffle_v:
            v_mid_raw = permute_middle_v(
                v_mid_raw,
                seed=self.shuffle_v_seed,
                event=self._shuffle_v_event,
            )
            self._shuffle_v_event += 1
        v_mid = _uniform_scale_for_ranking(v_mid_raw)

        s_star_local = np.argpartition(a_mid_raw, -b_eff)[-b_eff:]
        keep_gini = float(_gini(a_mid_raw[s_star_local]))
        keep_entropy = float(_shannon_entropy_norm(a_mid_raw[s_star_local]))
        # Border-rho diagnostic (always): H2O-compatible top-B on raw middle attention,
        # or via BasePartitionScore when rho gate is active / adapter injected.
        if self.partition_score is not None:
            s_base = self.partition_score.middle_score(a_mid_raw)
        else:
            s_base = a_mid_raw
        border_rho, rho_meta = border_rho_middle(s_base, B_mid=b_eff, keep_idx=s_star_local)
        if self.delta_mode == "adaptive_border_rho_discrete_v1":
            delta_layer = float(
                rho_to_delta_discrete_v1(
                    border_rho,
                    self.rho_bin_edges or self.gini_bin_edges,  # type: ignore[arg-type]
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_entropy_discrete_v5":
            delta_layer = float(
                entropy_to_delta_discrete_v5(
                    keep_entropy,
                    self.gini_bin_edges,  # type: ignore[arg-type]
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_entropy_discrete_v2":
            delta_layer = float(
                entropy_to_delta_discrete_v2(
                    keep_entropy,
                    self.gini_bin_edges,  # type: ignore[arg-type]  # reuse edges slot for H_norm
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_gini_discrete_d9":
            delta_layer = float(
                gini_to_delta_discrete_d9(
                    keep_gini,
                    self.gini_bin_edges,
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_gini_discrete_v5":
            delta_layer = float(
                gini_to_delta_discrete_v5(
                    keep_gini,
                    self.gini_bin_edges,  # type: ignore[arg-type]
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_gini_discrete_v4":
            delta_layer = float(
                gini_to_delta_discrete_v4(
                    keep_gini,
                    self.gini_bin_edges,  # type: ignore[arg-type]
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_gini_discrete_v3":
            delta_layer = float(
                gini_to_delta_discrete_v3(
                    keep_gini,
                    self.gini_bin_edges,  # type: ignore[arg-type]
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_gini_discrete_v2":
            delta_layer = float(
                gini_to_delta_discrete_v2(
                    keep_gini,
                    self.gini_bin_edges,  # type: ignore[arg-type]
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_gini_discrete_v2_rev":
            delta_layer = float(
                gini_to_delta_discrete_v2_rev(
                    keep_gini,
                    self.gini_bin_edges,  # type: ignore[arg-type]
                    self.delta_tiers,
                )
            )
        elif self.delta_mode == "adaptive_keep_gini_online_quantile_v1":
            assert self.online_gini_scheduler is not None
            delta_layer = float(self.online_gini_scheduler.map(keep_gini))
        elif self.delta_mode in {
            "adaptive_keep_gini_online_band_v1",
            "adaptive_keep_gini_online_quartile_v2",
        }:
            assert self.online_gini_scheduler is not None
            delta_layer = float(self.online_gini_scheduler.map(keep_gini))
        elif self.delta_mode == "adaptive_keep_gini_discrete":
            delta_layer = float(gini_to_delta_discrete(keep_gini, self.gini_bin_edges))  # type: ignore[arg-type]
        else:
            delta_layer = float(self.delta)

        if self.delta_mode in BENEFIT_RISK_DELTA_MODES:
            if self.delta_mode == "benefit_risk_v2":
                br_sel = "benefit_risk_v2"
            elif self.delta_mode == "normalized_benefit_risk_v1":
                br_sel = "normalized_benefit_risk_v1"
            elif self.delta_mode == "benefit_risk_gini_lambda_v1":
                br_sel = "benefit_risk_v2"
            elif self.delta_mode == "benefit_risk_max_u_v2":
                br_sel = "max_u_conditional"
            elif self.delta_mode == "benefit_risk_teacher_dose_v2":
                br_sel = "teacher_dose_band"
            else:
                br_sel = "fixed_dose_band"
            br_lambda_eff = float(self.br_lambda)
            br_gini_regime = None
            if self.delta_mode == "benefit_risk_gini_lambda_v1":
                br_lambda_eff, br_gini_regime = gini_to_br_lambda_binary_v1(
                    keep_gini,
                    lambda_safe=self.br_lambda_safe,
                    lambda_attack=self.br_lambda_attack,
                    threshold=self.br_gini_threshold,
                )
            # v3.2/v3.3: G=Δv/B on same-layer ranking v; D=1-NDCG only (no surf-G / D_out).
            chosen_local, select_meta = rankkv_benefit_risk_single_layer(
                a_mid,
                v_mid,
                b_eff,
                delta_lattice=self.br_delta_lattice,
                min_ndcg=self.pareto_min_ndcg,
                swap_cap=self.pareto_swap_cap,
                lambda_risk=br_lambda_eff,
                selection_mode=br_sel,
                w_target=self.pareto_w_target,
                w_tol=self.pareto_w_tol,
                min_keep_div=self.br_min_keep_div,
                ndcg_mode=self.ndcg_mode,
                return_meta=True,
            )
            delta_layer = float(select_meta["ndcg_final"])
            evict_sig = compute_evict_residual_signals(a_mid, v_mid, b_eff, s_star=s_star_local)
            ep_frac = float(evict_sig.get("evict_above_keep_vmean_frac", 0.0))
            gate_off = False
            select_meta = dict(select_meta)
            select_meta["keep_gini"] = keep_gini
            select_meta["keep_entropy"] = keep_entropy
            select_meta["border_rho"] = float(border_rho)
            select_meta["k_mid"] = int(rho_meta.get("k", 0))
            select_meta["br_lambda_effective"] = float(br_lambda_eff)
            select_meta["br_gini_regime"] = br_gini_regime
            select_meta["br_lambda_safe"] = float(self.br_lambda_safe)
            select_meta["br_lambda_attack"] = float(self.br_lambda_attack)
            select_meta["br_gini_threshold"] = float(self.br_gini_threshold)
            if self.delta_mode == "benefit_risk_gini_lambda_v1":
                select_meta["br_selection_mode"] = "benefit_risk_gini_lambda_v1"
            select_meta.update(evict_sig)
        elif self.delta_mode in {"pareto_swap_cap_v1", "pareto_target_dose_band_v1"}:
            selection_mode = (
                "target_dose_band"
                if self.delta_mode == "pareto_target_dose_band_v1"
                else "cap_max_u"
            )
            chosen_local, select_meta = rankkv_pareto_single_layer(
                a_mid,
                v_mid,
                b_eff,
                min_ndcg=self.pareto_min_ndcg,
                swap_cap=self.pareto_swap_cap,
                mu_grid=(
                    self.pareto_mu_grid
                    if self.pareto_mu_grid is not None
                    else (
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
                ),
                ndcg_mode=self.ndcg_mode,
                selection_mode=selection_mode,
                w_target=self.pareto_w_target,
                w_tol=self.pareto_w_tol,
                return_meta=True,
            )
            # Keep legacy delta_layer for G4 compatibility; Pareto also emits
            # pareto_selected_ndcg as the auditable selected NDCG.
            delta_layer = float(select_meta["ndcg_final"])
            evict_sig = compute_evict_residual_signals(a_mid, v_mid, b_eff, s_star=s_star_local)
            ep_frac = float(evict_sig.get("evict_above_keep_vmean_frac", 0.0))
            gate_off = False
            select_meta = dict(select_meta)
            select_meta["keep_gini"] = keep_gini
            select_meta["keep_entropy"] = keep_entropy
            select_meta["border_rho"] = float(border_rho)
            select_meta["k_mid"] = int(rho_meta.get("k", 0))
            select_meta.update(evict_sig)
        elif self.ndcg_mode == "window":
            chosen_local, select_meta = rankkv_window_single_layer(
                a_for_window,
                v_mid,
                b_eff,
                g0=self.g0,
                g1=self.g1,
                p=self.window_p,
                w_cap=self.w_cap,
                w_fixed=self.w_fixed,
                return_meta=True,
            )
            evict_sig = compute_evict_residual_signals(a_mid, v_mid, b_eff, s_star=s_star_local)
            ep_frac = float(evict_sig.get("evict_above_keep_vmean_frac", 0.0))
            gate_off = False
            select_meta = dict(select_meta)
            select_meta.update(evict_sig)
        elif self.ndcg_mode in {"entropy_foam", "entropy_foam_v2"}:
            # Opt-in G4 alternative: seed-score entropy → K_eff, constrained μ@δ.
            # Uses raw seed masses; delta_mode is ignored (floor = self.delta).
            # Optional keep-Gini abstention: low monopoly → pure H2O (NDCG=1).
            evict_sig = compute_evict_residual_signals(
                a_mid_raw,
                v_mid_raw,
                b_eff,
                s_star=s_star_local,
            )
            ep_frac = float(evict_sig.get("evict_above_keep_vmean_frac", 0.0))
            gate_off = False
            if (
                self.foam_abstain_gini is not None
                and keep_gini <= float(self.foam_abstain_gini)
            ):
                chosen_local = s_star_local
                a_ideal = float(a_mid_raw[s_star_local].sum()) if s_star_local.size else 0.0
                set_ndcg = (
                    float(a_mid_raw[chosen_local].sum() / a_ideal) if a_ideal > 1e-12 else 1.0
                )
                pool_size = len(middle) - b_eff
                select_meta = {
                    "mu_star": 0.0,
                    "ndcg_final": set_ndcg,
                    "set_ndcg": set_ndcg,
                    "bisect_iters": 0,
                    "expand_steps": 0,
                    "ndcg_violation_flag": False,
                    "branch": "entropy_foam_abstain_gini",
                    "ndcg_mode": self.ndcg_mode,
                    "swap_count": 0,
                    "pool_size": int(pool_size),
                    "swap_ratio": 0.0,
                    "swap_yield": 0.0,
                    "keep_div": 0.0,
                    "w_ratio": 0.0,
                    "K_eff": 0,
                    "keep_gini": keep_gini,
                    "keep_entropy": keep_entropy,
                    "border_rho": float(border_rho),
                    "k_mid": int(rho_meta.get("k", 0)),
                    "foam_abstain_gini": float(self.foam_abstain_gini),
                }
                select_meta.update(evict_sig)
                delta_layer = 1.0
            else:
                v_foam = v_mid_raw
                foam_fn = (
                    rankkv_entropy_foam_v2_single_layer
                    if self.ndcg_mode == "entropy_foam_v2"
                    else rankkv_entropy_foam_single_layer
                )
                foam_kwargs = {
                    "delta": float(self.delta),
                    "mu_max_hint": self.mu_max_hint,
                    "s_star": s_star_local,
                    "return_meta": True,
                }
                if self.ndcg_mode == "entropy_foam_v2":
                    foam_kwargs.update(
                        {
                            "foam_alpha": self.foam_alpha,
                            "foam_w_cap": self.foam_w_cap,
                            "foam_k_floor_ratio": self.foam_k_floor_ratio,
                            "foam_kappa_gate": self.foam_kappa_gate,
                            "foam_w_min": self.foam_w_min,
                        }
                    )
                chosen_local, select_meta = foam_fn(
                    a_for_foam,
                    _uniform_scale_for_ranking(v_foam),
                    b_eff,
                    **foam_kwargs,
                )
                select_meta = dict(select_meta)
                select_meta["keep_gini"] = keep_gini
                select_meta["keep_entropy"] = keep_entropy
                select_meta["border_rho"] = float(border_rho)
                select_meta["k_mid"] = int(rho_meta.get("k", 0))
                if self.foam_abstain_gini is not None:
                    select_meta["foam_abstain_gini"] = float(self.foam_abstain_gini)
                select_meta.update(evict_sig)
                delta_layer = float(self.delta)
        else:
            # Foam on/off: E+ density = frac(evict v > mean keep v).
            # Weak E+ → pure H2O; strong E+ → Gini-chosen delta_layer.
            evict_sig = compute_evict_residual_signals(a_mid, v_mid, b_eff, s_star=s_star_local)
            ep_frac = float(evict_sig.get("evict_above_keep_vmean_frac", 0.0))
            gate_off = bool(
                self.evict_gate_threshold is not None
                and ep_frac < float(self.evict_gate_threshold)
            )
            if gate_off or delta_layer >= 1.0 - 1e-9:
                chosen_local = s_star_local
                a_ideal = float(a_mid[s_star_local].sum()) if s_star_local.size else 0.0
                set_ndcg = float(a_mid[chosen_local].sum() / a_ideal) if a_ideal > 1e-12 else 1.0
                pool_size = len(middle) - b_eff
                select_meta = {
                    "mu_star": 0.0,
                    "ndcg_final": set_ndcg,
                    "set_ndcg": set_ndcg,
                    "bisect_iters": 0,
                    "expand_steps": 0,
                    "ndcg_violation_flag": False,
                    "branch": "evict_gate_off" if gate_off else "pure_h2o_delta_tier",
                    "swap_count": 0,
                    "pool_size": int(pool_size),
                    "swap_ratio": 0.0,
                    "swap_yield": 0.0,
                    "keep_div": 0.0,
                    "keep_gini": keep_gini,
                    "keep_entropy": keep_entropy,
                    "border_rho": float(border_rho),
                    "k_mid": int(rho_meta.get("k", 0)),
                }
                select_meta.update(evict_sig)
                if gate_off:
                    select_meta["delta_layer_gini"] = float(delta_layer)
                    delta_layer = 1.0
            else:
                chosen_local, select_meta = rankkv_single_layer(
                    a_mid,
                    v_mid,
                    b_eff,
                    delta=delta_layer,
                    mu_max_hint=self.mu_max_hint,
                    ndcg_mode=self.ndcg_mode,
                    return_meta=True,
                )
                select_meta = dict(select_meta)
                select_meta["keep_gini"] = keep_gini
                select_meta["keep_entropy"] = keep_entropy
                select_meta["border_rho"] = float(border_rho)
                select_meta["k_mid"] = int(rho_meta.get("k", 0))
                select_meta.update(evict_sig)
        self.last_select_stats = {
            "mu_star": float(select_meta.get("mu_star", 0.0)),
            "ndcg_final": float(select_meta.get("ndcg_final", 1.0)),
            "set_ndcg": float(select_meta.get("set_ndcg", select_meta.get("ndcg_final", 1.0))),
            "bisect_iters": int(select_meta.get("bisect_iters", 0)),
            "expand_steps": int(select_meta.get("expand_steps", 0)),
            "ndcg_violation_flag": bool(select_meta.get("ndcg_violation_flag", False)),
            "branch": str(select_meta.get("branch", "")),
            "budget_eff": int(b_eff),
            "middle_size": int(len(middle)),
            "freq_gamma": float(self.freq_gamma),
            "ndcg_mode": str(self.ndcg_mode),
            "delta_layer": float(delta_layer),
            "shuffle_v": bool(self.shuffle_v),
            "shuffle_v_seed": int(self.shuffle_v_seed),
            "shuffle_v_event": int(self._shuffle_v_event),
            "swap_count": int(select_meta.get("swap_count", 0)),
            "pool_size": int(select_meta.get("pool_size", len(middle) - b_eff)),
            "swap_ratio": float(select_meta.get("swap_ratio", 0.0)),
            "keep_gini": float(select_meta.get("keep_gini", keep_gini)),
            "keep_entropy": float(select_meta.get("keep_entropy", keep_entropy)),
            "border_rho": float(select_meta.get("border_rho", border_rho)),
            "k_mid": int(select_meta.get("k_mid", rho_meta.get("k", 0))),
            "w_ratio": float(select_meta.get("w_ratio", 0.0)),
            "swap_yield": float(select_meta.get("swap_yield", select_meta.get("swap_ratio", 0.0))),
            "keep_div": float(select_meta.get("keep_div", 0.0)),
            "K_eff": int(select_meta.get("K_eff", 0)),
            "N_eff": float(select_meta.get("N_eff", 0.0)),
            "kappa": float(select_meta.get("kappa", 0.0)),
            "L_Keff": float(select_meta.get("L_Keff", 0.0)),
            "unused_quota": int(select_meta.get("unused_quota", 0)),
            "keep_entropy_nats": float(select_meta.get("keep_entropy_nats", 0.0)),
            "evict_v_top_ratio": float(select_meta.get("evict_v_top_ratio", 0.0)),
            "evict_v_beat_frac": float(select_meta.get("evict_v_beat_frac", 0.0)),
            "evict_r_margin": float(select_meta.get("evict_r_margin", 0.0)),
            "evict_above_keep_vmean_frac": float(
                select_meta.get("evict_above_keep_vmean_frac", ep_frac)
            ),
            "keep_v_mean": float(select_meta.get("keep_v_mean", 0.0)),
            "evict_gate_threshold": (
                float(self.evict_gate_threshold) if self.evict_gate_threshold is not None else None
            ),
            "evict_gate_off": bool(gate_off),
            "query_evict_coverage": select_meta.get("query_evict_coverage", None),
            "query_evict_coverage_reason": str(
                select_meta.get("query_evict_coverage_reason", "") or ""
            ),
            "online_n": (
                int(self.online_gini_scheduler.diagnostics()["online_n"])
                if self.online_gini_scheduler is not None
                and self.delta_mode in {
                    "adaptive_keep_gini_online_quantile_v1",
                    "adaptive_keep_gini_online_band_v1",
                    "adaptive_keep_gini_online_quartile_v2",
                }
                else None
            ),
            "online_p": (
                getattr(self.online_gini_scheduler, "last_p", None)
                if self.online_gini_scheduler is not None
                and self.delta_mode == "adaptive_keep_gini_online_quantile_v1"
                else None
            ),
            "online_edges": (
                (
                    self.online_gini_scheduler.diagnostics().get("online_edges")
                    if self.delta_mode in {
                        "adaptive_keep_gini_online_band_v1",
                        "adaptive_keep_gini_online_quartile_v2",
                    }
                    else getattr(self.online_gini_scheduler, "last_edges", None)
                )
                if self.online_gini_scheduler is not None
                and self.delta_mode in {
                    "adaptive_keep_gini_online_quantile_v1",
                    "adaptive_keep_gini_online_band_v1",
                    "adaptive_keep_gini_online_quartile_v2",
                }
                else None
            ),
            "online_n_commits": (
                int(self.online_gini_scheduler.diagnostics().get("online_n_commits") or 0)
                if self.online_gini_scheduler is not None
                and self.delta_mode in {
                    "adaptive_keep_gini_online_band_v1",
                    "adaptive_keep_gini_online_quartile_v2",
                }
                else None
            ),
            "online_stable": (
                bool(self.online_gini_scheduler.diagnostics().get("online_stable"))
                if self.online_gini_scheduler is not None
                and self.delta_mode in {
                    "adaptive_keep_gini_online_band_v1",
                    "adaptive_keep_gini_online_quartile_v2",
                }
                else None
            ),
            "pareto_candidate_count": int(select_meta.get("pareto_candidate_count", 0)),
            "pareto_frontier_count": int(select_meta.get("pareto_frontier_count", 0)),
            "pareto_feasible_count": int(select_meta.get("pareto_feasible_count", 0)),
            "pareto_value_gain": float(select_meta.get("pareto_value_gain", 0.0)),
            "pareto_attention_distortion": float(
                select_meta.get("pareto_attention_distortion", 0.0)
            ),
            "pareto_swap_cap": (
                float(select_meta["pareto_swap_cap"])
                if select_meta.get("pareto_swap_cap") is not None
                else None
            ),
            "pareto_min_ndcg": (
                float(select_meta["pareto_min_ndcg"])
                if select_meta.get("pareto_min_ndcg") is not None
                else None
            ),
            "pareto_selected_ndcg": (
                float(select_meta["pareto_selected_ndcg"])
                if select_meta.get("pareto_selected_ndcg") is not None
                else (
                    float(select_meta["ndcg_final"])
                    if self.delta_mode
                    in {
                        "pareto_swap_cap_v1",
                        "pareto_target_dose_band_v1",
                        *BENEFIT_RISK_DELTA_MODES,
                    }
                    else None
                )
            ),
            "pareto_selection_mode": select_meta.get("pareto_selection_mode"),
            "pareto_w_target": (
                float(select_meta["pareto_w_target"])
                if select_meta.get("pareto_w_target") is not None
                else self.pareto_w_target
            ),
            "pareto_w_tol": (
                float(select_meta["pareto_w_tol"])
                if select_meta.get("pareto_w_tol") is not None
                else self.pareto_w_tol
            ),
            "pareto_in_dose_band": select_meta.get("pareto_in_dose_band"),
            "pareto_selected_frontier": bool(
                select_meta.get("pareto_selected_frontier", False)
            ),
            "br_lambda": (
                float(select_meta["br_lambda"])
                if select_meta.get("br_lambda") is not None
                else (float(self.br_lambda) if self.delta_mode in BENEFIT_RISK_DELTA_MODES else None)
            ),
            "br_lambda_effective": (
                float(select_meta["br_lambda_effective"])
                if select_meta.get("br_lambda_effective") is not None
                else (
                    float(select_meta["br_lambda"])
                    if select_meta.get("br_lambda") is not None
                    else None
                )
            ),
            "br_gini_regime": select_meta.get("br_gini_regime"),
            "br_lambda_safe": (
                float(select_meta["br_lambda_safe"])
                if select_meta.get("br_lambda_safe") is not None
                else (
                    float(self.br_lambda_safe)
                    if self.delta_mode == "benefit_risk_gini_lambda_v1"
                    else None
                )
            ),
            "br_lambda_attack": (
                float(select_meta["br_lambda_attack"])
                if select_meta.get("br_lambda_attack") is not None
                else (
                    float(self.br_lambda_attack)
                    if self.delta_mode == "benefit_risk_gini_lambda_v1"
                    else None
                )
            ),
            "br_gini_threshold": (
                float(select_meta["br_gini_threshold"])
                if select_meta.get("br_gini_threshold") is not None
                else (
                    float(self.br_gini_threshold)
                    if self.delta_mode == "benefit_risk_gini_lambda_v1"
                    else None
                )
            ),
            "br_benefit_g": (
                float(select_meta["br_benefit_g"])
                if select_meta.get("br_benefit_g") is not None
                else None
            ),
            "br_d_attn": (
                float(select_meta["br_d_attn"])
                if select_meta.get("br_d_attn") is not None
                else None
            ),
            "br_d_out": (
                float(select_meta["br_d_out"])
                if select_meta.get("br_d_out") is not None
                else None
            ),
            "br_score": (
                float(select_meta["br_score"])
                if select_meta.get("br_score") is not None
                else None
            ),
            "br_delta_selected": (
                float(select_meta["br_delta_selected"])
                if select_meta.get("br_delta_selected") is not None
                else None
            ),
            "br_selection_mode": select_meta.get("br_selection_mode"),
            "br_pure_h2o": bool(select_meta.get("br_pure_h2o", False)),
            "br_min_keep_div": (
                float(select_meta["br_min_keep_div"])
                if select_meta.get("br_min_keep_div") is not None
                else float(self.br_min_keep_div)
                if self.delta_mode in BENEFIT_RISK_DELTA_MODES
                else None
            ),
            "br_g_max": (
                float(select_meta["br_g_max"])
                if select_meta.get("br_g_max") is not None
                else None
            ),
            "br_g_tilde": (
                float(select_meta["br_g_tilde"])
                if select_meta.get("br_g_tilde") is not None
                else None
            ),
            "br_d_tilde": (
                float(select_meta["br_d_tilde"])
                if select_meta.get("br_d_tilde") is not None
                else None
            ),
        }
        for j in chosen_local:
            keep[middle[int(j)]] = True
        return keep


class RandomPolicy(_BasePolicy):
    """Random eviction: uniform random from middle region (sink/local protected).

    Decisions are reproducible via seed and re-rolled each time |kept| > B_max.
    """

    name = "random"

    def __init__(self, budget: int, sink_size: int, local_size: int, n_buffer: float = 0.1, seed: int = 42):
        super().__init__(budget=budget, sink_size=sink_size, local_size=local_size, n_buffer=n_buffer)
        self.rng = np.random.default_rng(int(seed))

    def _select_keep(self, scores: np.ndarray, t: int) -> np.ndarray:
        protected = self._protected_indices(t)
        middle = [i for i in range(t) if i not in protected]
        keep = np.zeros(t, dtype=bool)
        for idx in protected:
            keep[idx] = True
        b_eff = max(0, self.B - len(protected))
        if b_eff <= 0 or not middle:
            return keep
        if len(middle) <= b_eff:
            for idx in middle:
                keep[idx] = True
            return keep
        picks = self.rng.choice(len(middle), size=b_eff, replace=False)
        self._record_middle_ndcg(scores, middle, picks, b_eff, branch="random_uniform")
        for j in picks:
            keep[middle[int(j)]] = True
        return keep
