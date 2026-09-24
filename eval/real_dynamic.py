from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from types import SimpleNamespace
from typing import Literal

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from baselines.h2o import H2OPolicy
from baselines.marginal_vfill import MarginalVFillPolicy
from baselines.pyramidkv import PyramidKVPolicy, pyramidkv_layer_budget
from baselines.snapkv import SnapKVPolicy
from baselines.adakv import AdaSnapKVPolicy, AdaSnapRankKVPolicy, OFFICIAL_ADA_FLOOR_ALPHA
from baselines.v2o import V2OPolicy
from rankkv.info_value import minmax_norm
from rankkv.algorithm import build_surface_carrier_signal
from analysis.gini import sample_monopoly_signal
from rankkv.adaptive_delta import (
    DELTA_TIERS_V2,
    ONLINE_BAND_DELTA_MODES,
    OnlineKeepGiniBandScheduler,
    OnlineKeepGiniQuantileScheduler,
    gini_to_delta,
    load_entropy_bins_config,
    load_gini_bin_edges,
    load_gini_bins_config,
    load_rho_bins_config,
)
from eval.ab_metrics import (
    compute_repetition_stats,
    DEFAULT_REP4_TAU,
    DEFAULT_DECODE_GUARD_TAU_BETA,
    DEFAULT_DECODE_GUARD_TAU_L_REF,
    DEFAULT_DECODE_GUARD_TAU_MAX,
    decode_guard_tau_at_check,
)

from .dynamic_policies import BENEFIT_RISK_DELTA_MODES, RandomPolicy, RankKVPolicy
from .eviction_viz import EvictionVizCollector
from .prefill_accum import (
    accumulate_prefill_attn_chunk,
    accumulate_prefill_attn_heads_chunk,
)

PrefillEvictionSchedule = Literal["batch", "per_layer"]


def _record_prefill_viz_layers(
    collector: EvictionVizCollector | None,
    policies: dict[int, object],
    keep_by_layer: dict[int, np.ndarray],
    token_ids: list[int],
    *,
    sink_size: int,
    local_size: int,
    budget_tokens: int,
) -> None:
    if collector is None:
        return
    for layer_idx, keep in keep_by_layer.items():
        pol = policies.get(layer_idx)
        if pol is None:
            continue
        collector.record_layer(
            layer_idx=int(layer_idx),
            policy=pol,
            keep_mask=np.asarray(keep, dtype=bool),
            token_ids=list(token_ids),
            sink_size=int(sink_size),
            local_size=int(local_size),
            budget=int(budget_tokens),
        )


@dataclass
class DynamicRunStats:
    prefill_tokens: int
    budget_tokens: int
    strategy: str
    overflow_ratio: float
    decode_steps: int
    eviction_events: int
    evicted_tokens_total: int
    ndcg_mean_after_eviction: float | None = None
    ndcg_min_after_eviction: float | None = None
    # NDCG of the prefill-compression event only (rankkv_events[0]); the single
    # budget-binding event comparable across strategies. Decode micro-evictions
    # (1 token under n_buffer=0) inflate the all-events mean toward 1.0, so for
    # μ→∞ / Random this is the apples-to-apples number vs RankKV (events=1).
    ndcg_prefill_event: float | None = None
    ndcg_prefill_event_min: float | None = None
    mu_star_mean: float | None = None
    mu_star_min: float | None = None
    rerank_iters_mean: float | None = None
    rerank_iters_min: int | None = None
    ndcg_violation_count: int = 0
    # KV-swap diagnostics vs attention-greedy baseline S* (per re-rank event):
    # swap_count = |S(mu) \ S*| (tokens entering from the eviction zone).
    # pool_size  = eviction-zone size (candidates available to swap in).
    # swap_ratio = swap_count / pool_size (per-event mean of layer ratios).
    # _prefill_* variants are for rankkv_events[0] (the budget-binding event).
    swap_count_mean: float | None = None
    swap_count_min: int | None = None
    swap_count_max: int | None = None
    swap_ratio_mean: float | None = None
    swap_count_prefill_mean: float | None = None
    swap_count_prefill_max: int | None = None
    swap_ratio_prefill_mean: float | None = None
    pool_size_mean: float | None = None
    ndcg_mode: str = "set"
    delta_mode: str = "fixed"
    gini_sample: float | None = None
    delta_sample: float | None = None
    # Window-mode (ndcg_mode="window") diagnostics, per re-rank event then averaged:
    # keep_gini = Gini(a[keep]) (keep-region monopoly, the gate signal);
    # w_ratio = W/B_mid; set_ndcg = attention coverage of final keep vs S* (>= 1 - w_ratio);
    # keep_div = swap_count / B_mid (final-vs-S* divergence, collapse-correlation proxy).
    # swap_yield reuses swap_ratio (evict-denom). _prefill_* = rankkv_events[0].
    keep_gini_mean: float | None = None
    keep_gini_prefill_mean: float | None = None
    rho_sample: float | None = None
    rho_prefill_mean: float | None = None
    w_ratio_mean: float | None = None
    w_ratio_prefill_mean: float | None = None
    set_ndcg_mean: float | None = None
    set_ndcg_prefill_mean: float | None = None
    keep_div_mean: float | None = None
    keep_div_prefill_mean: float | None = None
    swap_yield_mean: float | None = None
    swap_yield_prefill_mean: float | None = None
    delta_layer_mean: float | None = None
    delta_layer_prefill_mean: float | None = None
    # Pareto-controller audit fields.  They are zero/None for frozen G4 and
    # other historical policies, preserving their existing logs bit-for-bit.
    pareto_candidate_count_mean: float | None = None
    pareto_candidate_count_prefill_mean: float | None = None
    pareto_frontier_count_mean: float | None = None
    pareto_frontier_count_prefill_mean: float | None = None
    pareto_feasible_count_mean: float | None = None
    pareto_feasible_count_prefill_mean: float | None = None
    pareto_value_gain_mean: float | None = None
    pareto_value_gain_prefill_mean: float | None = None
    pareto_attention_distortion_mean: float | None = None
    pareto_attention_distortion_prefill_mean: float | None = None
    # BR-Gλ v3.3 diagnostics (None for non-Gλ modes).
    br_lambda_effective_mean: float | None = None
    br_gini_attack_frac: float | None = None
    br_gini_safe_frac: float | None = None
    # NBR v1 diagnostics (None for non-NBR modes).
    br_g_max_mean: float | None = None
    br_g_tilde_mean: float | None = None
    br_d_tilde_mean: float | None = None
    # E+ density foam gate diagnostics (evict_above_keep_vmean_frac).
    evict_above_keep_vmean_frac_mean: float | None = None
    evict_gate_off_frac: float | None = None
    decode_fallback_triggered: bool = False
    decode_fallback_step: int | None = None
    decode_guard_rep4_peak: float | None = None
    adaptive_guard_version: int = 1
    decode_guard_version: int = 1
    decode_guard_phase: str = ""
    decode_guard_rep4_mid: float | None = None
    decode_guard_rep4_final: float | None = None
    decode_guard_tau_mid: float | None = None
    decode_guard_tau_final: float | None = None
    # Cross-sample hysteresis scheduler (band/quartile). None for G4 / other modes.
    online_n: int | None = None
    online_n_commits: int | None = None
    online_stable: bool | None = None
    online_edges_policy: str | None = None
    online_edges_shadow: str | None = None
    eviction_layer_stats_json: str = "[]"
    layer_parallel: bool = False
    # Wall-time breakdown (seconds), CUDA-synchronized when profiling on GPU
    profile_prefill_forward_s: float | None = None
    profile_prefill_post_s: float | None = None
    profile_decode_forward_s: float | None = None
    profile_decode_policy_s: float | None = None
    profile_decode_cache_s: float | None = None
    rerank_policy_total_s: float | None = None
    rerank_policy_prefill_s: float | None = None
    rerank_policy_decode_s: float | None = None
    rerank_policy_by_layer_json: str = "{}"
    attention_prefill_path_actual: str = ""
    prefill_eviction_schedule: str = ""
    # Opt-in semantic-equivalence trace (RANKKV_PARITY_TRACE=1 / parity_trace=True).
    # JSON-serializable dict; None when tracing is off (zero behavior change).
    parity_trace: dict | None = None


@dataclass
class PrefillParitySnapshot:
    keep_by_layer: dict[int, np.ndarray]
    cache_seq_lens: dict[int, int]
    policy_cumulative_hash: str
    last_logits_argmax: int
    ndcg_prefill_aggregate: float | None


@dataclass
class PrefillPhaseResult:
    cache: DynamicCache
    policies: dict[int, object]
    keep_by_layer: dict[int, np.ndarray]
    last_logits: torch.Tensor | None
    layer_policy_prefill_s: dict[int, float]
    prefill_evicted: int
    attention_prefill_path_actual: str
    t_pf_fwd: float
    t_pf_post: float
    rerank_prefill_total: float
    rerank_by_layer_total: dict[int, float]
    per_layer_vnorm: dict[int, list[float]]
    token_ids_l0: list[int]
    idf_total_tokens: int
    idf_counts: dict[int, int]
    surf_by_layer: dict[int, list[float]] | None = None
    gini_sample: float | None = None
    delta_sample: float | None = None


def _policy_factory(
    strategy: str,
    budget: int,
    sink_size: int,
    local_size: int,
    overflow_ratio: float,
    delta: float,
    seed: int,
    freq_gamma: float = 0.0,
    ndcg_mode: str = "set",
    g0: float = 1.0,
    g1: float = 0.8,
    window_p: float = 1.0,
    w_cap: float = 0.15,
    w_fixed: float | None = None,
    foam_alpha: float = 2.0,
    foam_w_cap: float = 0.20,
    foam_k_floor_ratio: float = 0.05,
    foam_kappa_gate: float = 0.0,
    foam_w_min: float = 0.0,
    foam_abstain_gini: float | None = None,
    pareto_min_ndcg: float = 0.85,
    pareto_swap_cap: float = 0.40,
    pareto_w_target: float | None = None,
    pareto_w_tol: float = 0.025,
    br_lambda: float = 1.0,
    br_min_keep_div: float = 0.0,
    br_lambda_safe: float = 1.0,
    br_lambda_attack: float = 0.5,
    br_gini_threshold: float = 0.28,
    br_delta_lattice: tuple[float, ...] | None = None,
    anchor_budget: int | None = None,
    delta_mode: str = "fixed",
    gini_bin_edges: tuple[float, ...] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
    evict_gate_threshold: float | None = None,
    layer_idx: int | None = None,
    num_layers: int | None = None,
    online_gini_scheduler=None,
):
    if strategy == "h2o_dynamic_per_layer":
        # H2O decode behavior: trigger eviction as soon as cache exceeds B.
        return H2OPolicy(budget=budget, sink_size=sink_size, local_size=local_size, n_buffer=0.0)
    if strategy == "h2o_matched_dynamic_per_layer":
        # Matched-scheduler H2O: same high-water line as RankKV/Random (overflow_ratio),
        # selection still pure attention top-k. Causal post-process control.
        return H2OPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=overflow_ratio,
        )
    if strategy == "pyramidkv_dynamic_per_layer":
        if layer_idx is None or num_layers is None:
            raise ValueError("pyramidkv_dynamic_per_layer requires layer_idx and num_layers")
        return PyramidKVPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            layer_idx=int(layer_idx),
            num_layers=int(num_layers),
            n_buffer=0.0,
        )
    if strategy == "pyramid_rankkv_dynamic_per_layer":
        # Macro: PyramidKV layer budgets; micro: latest RankKV (adaptive δ / guard).
        if layer_idx is None or num_layers is None:
            raise ValueError("pyramid_rankkv_dynamic_per_layer requires layer_idx and num_layers")
        layer_budget = pyramidkv_layer_budget(
            budget,
            int(layer_idx),
            int(num_layers),
            sink_size=sink_size,
            local_size=local_size,
        )
        return RankKVPolicy(
            budget=layer_budget,
            sink_size=sink_size,
            local_size=local_size,
            delta=delta,
            n_buffer=overflow_ratio,
            ndcg_mode=ndcg_mode,
            g0=g0,
            g1=g1,
            window_p=window_p,
            w_cap=w_cap,
            w_fixed=w_fixed,
            foam_alpha=foam_alpha,
            foam_w_cap=foam_w_cap,
            foam_k_floor_ratio=foam_k_floor_ratio,
            foam_kappa_gate=foam_kappa_gate,
            foam_w_min=foam_w_min,
            foam_abstain_gini=foam_abstain_gini,
            pareto_min_ndcg=pareto_min_ndcg,
            pareto_swap_cap=pareto_swap_cap,
            pareto_w_target=pareto_w_target,
            pareto_w_tol=pareto_w_tol,
            br_lambda=br_lambda,
            br_min_keep_div=br_min_keep_div,
            br_lambda_safe=br_lambda_safe,
            br_lambda_attack=br_lambda_attack,
            br_gini_threshold=br_gini_threshold,
            br_delta_lattice=br_delta_lattice,
            delta_mode=delta_mode,
            gini_bin_edges=gini_bin_edges,
            delta_tiers=delta_tiers,
            evict_gate_threshold=evict_gate_threshold,
            online_gini_scheduler=online_gini_scheduler,
        )
    if strategy == "snapkv_dynamic_per_layer":
        return SnapKVPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=0.0,
        )
    if strategy == "snap_rankkv_dynamic_per_layer":
        return RankKVPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            delta=delta,
            n_buffer=overflow_ratio,
            ndcg_mode=ndcg_mode,
            g0=g0,
            g1=g1,
            window_p=window_p,
            w_cap=w_cap,
            w_fixed=w_fixed,
            foam_alpha=foam_alpha,
            foam_w_cap=foam_w_cap,
            foam_k_floor_ratio=foam_k_floor_ratio,
            foam_kappa_gate=foam_kappa_gate,
            foam_w_min=foam_w_min,
            foam_abstain_gini=foam_abstain_gini,
            pareto_min_ndcg=pareto_min_ndcg,
            pareto_swap_cap=pareto_swap_cap,
            pareto_w_target=pareto_w_target,
            pareto_w_tol=pareto_w_tol,
            br_lambda=br_lambda,
            br_min_keep_div=br_min_keep_div,
            br_lambda_safe=br_lambda_safe,
            br_lambda_attack=br_lambda_attack,
            br_gini_threshold=br_gini_threshold,
            br_delta_lattice=br_delta_lattice,
            delta_mode=delta_mode,
            gini_bin_edges=gini_bin_edges,
            delta_tiers=delta_tiers,
            evict_gate_threshold=evict_gate_threshold,
            online_gini_scheduler=online_gini_scheduler,
        )
    if strategy == "ada_snapkv_dynamic_per_layer":
        # Matched watermark with +G4 (overflow_ratio). n_buffer=0 would force a full
        # Ada collapse on every decode step × every layer (O(H·T) CPU), which starves
        # the GPU and makes bare ~50–100× slower than +G4 for no fairness gain.
        return AdaSnapKVPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=overflow_ratio,
            floor_alpha=OFFICIAL_ADA_FLOOR_ALPHA,
        )
    if strategy == "ada_snap_rankkv_dynamic_per_layer":
        inner = RankKVPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            delta=delta,
            n_buffer=overflow_ratio,
            ndcg_mode=ndcg_mode,
            g0=g0,
            g1=g1,
            window_p=window_p,
            w_cap=w_cap,
            w_fixed=w_fixed,
            foam_alpha=foam_alpha,
            foam_w_cap=foam_w_cap,
            foam_k_floor_ratio=foam_k_floor_ratio,
            foam_kappa_gate=foam_kappa_gate,
            foam_w_min=foam_w_min,
            foam_abstain_gini=foam_abstain_gini,
            pareto_min_ndcg=pareto_min_ndcg,
            pareto_swap_cap=pareto_swap_cap,
            pareto_w_target=pareto_w_target,
            pareto_w_tol=pareto_w_tol,
            br_lambda=br_lambda,
            br_min_keep_div=br_min_keep_div,
            br_lambda_safe=br_lambda_safe,
            br_lambda_attack=br_lambda_attack,
            br_gini_threshold=br_gini_threshold,
            br_delta_lattice=br_delta_lattice,
            delta_mode=delta_mode,
            gini_bin_edges=gini_bin_edges,
            delta_tiers=delta_tiers,
            evict_gate_threshold=evict_gate_threshold,
            online_gini_scheduler=online_gini_scheduler,
        )
        return AdaSnapRankKVPolicy(
            rankkv_policy=inner,
            floor_alpha=OFFICIAL_ADA_FLOOR_ALPHA,
        )
    if strategy == "rankkv_dynamic_per_layer":
        return RankKVPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            delta=delta,
            n_buffer=overflow_ratio,
            ndcg_mode=ndcg_mode,
            g0=g0,
            g1=g1,
            window_p=window_p,
            w_cap=w_cap,
            w_fixed=w_fixed,
            foam_alpha=foam_alpha,
            foam_w_cap=foam_w_cap,
            foam_k_floor_ratio=foam_k_floor_ratio,
            foam_kappa_gate=foam_kappa_gate,
            foam_w_min=foam_w_min,
            foam_abstain_gini=foam_abstain_gini,
            pareto_min_ndcg=pareto_min_ndcg,
            pareto_swap_cap=pareto_swap_cap,
            pareto_w_target=pareto_w_target,
            pareto_w_tol=pareto_w_tol,
            br_lambda=br_lambda,
            br_min_keep_div=br_min_keep_div,
            br_lambda_safe=br_lambda_safe,
            br_lambda_attack=br_lambda_attack,
            br_gini_threshold=br_gini_threshold,
            br_delta_lattice=br_delta_lattice,
            delta_mode=delta_mode,
            gini_bin_edges=gini_bin_edges,
            delta_tiers=delta_tiers,
            evict_gate_threshold=evict_gate_threshold,
            online_gini_scheduler=online_gini_scheduler,
        )
    if strategy == "rankkv_freq_dynamic_per_layer":
        return RankKVPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            delta=delta,
            n_buffer=overflow_ratio,
            freq_gamma=freq_gamma,
            ndcg_mode=ndcg_mode,
            g0=g0,
            g1=g1,
            window_p=window_p,
            w_cap=w_cap,
            w_fixed=w_fixed,
            foam_alpha=foam_alpha,
            foam_w_cap=foam_w_cap,
            foam_k_floor_ratio=foam_k_floor_ratio,
            foam_kappa_gate=foam_kappa_gate,
            foam_w_min=foam_w_min,
            foam_abstain_gini=foam_abstain_gini,
            pareto_min_ndcg=pareto_min_ndcg,
            pareto_swap_cap=pareto_swap_cap,
            pareto_w_target=pareto_w_target,
            pareto_w_tol=pareto_w_tol,
            br_lambda=br_lambda,
            br_min_keep_div=br_min_keep_div,
            br_lambda_safe=br_lambda_safe,
            br_lambda_attack=br_lambda_attack,
            br_gini_threshold=br_gini_threshold,
            br_delta_lattice=br_delta_lattice,
            delta_mode=delta_mode,
            gini_bin_edges=gini_bin_edges,
            delta_tiers=delta_tiers,
            evict_gate_threshold=evict_gate_threshold,
            online_gini_scheduler=online_gini_scheduler,
        )
    if strategy == "v2o_dynamic_per_layer":
        return V2OPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=0.0,
        )
    if strategy == "rankkv_value_dynamic_per_layer":
        return V2OPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=overflow_ratio,
        )
    if strategy == "random_dynamic_per_layer":
        return RandomPolicy(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=overflow_ratio,
            seed=seed,
        )
    if strategy == "marginal_vfill_dynamic_per_layer":
        if anchor_budget is None:
            raise ValueError("marginal_vfill requires anchor_budget")
        return MarginalVFillPolicy(
            budget=budget,
            anchor_budget=int(anchor_budget),
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=0.0,
        )
    raise ValueError(f"Unsupported dynamic strategy: {strategy}")


def _strategy_uses_value_signal(strategy: str) -> bool:
    return strategy in {
        "rankkv_dynamic_per_layer",
        "pyramid_rankkv_dynamic_per_layer",
        "snap_rankkv_dynamic_per_layer",
        "ada_snap_rankkv_dynamic_per_layer",
        "rankkv_freq_dynamic_per_layer",
        "v2o_dynamic_per_layer",
        "rankkv_value_dynamic_per_layer",
        "marginal_vfill_dynamic_per_layer",
    }


def _strategy_uses_rankkv_policy(strategy: str) -> bool:
    return strategy in {
        "rankkv_dynamic_per_layer",
        "pyramid_rankkv_dynamic_per_layer",
        "snap_rankkv_dynamic_per_layer",
        "ada_snap_rankkv_dynamic_per_layer",
        "rankkv_freq_dynamic_per_layer",
        "rankkv_value_dynamic_per_layer",
    }


def _fmt_online_edges(edges) -> str | None:
    if edges is None:
        return None
    return ",".join(f"{float(x):.4f}" for x in edges)


def _resolve_band_scheduler(injected, policies) -> OnlineKeepGiniBandScheduler | None:
    if isinstance(injected, OnlineKeepGiniBandScheduler):
        return injected
    if policies:
        for pol in policies.values():
            sched = getattr(pol, "online_gini_scheduler", None)
            if isinstance(sched, OnlineKeepGiniBandScheduler):
                return sched
    return None


def _apply_band_diag(stats: DynamicRunStats, sched) -> None:
    if not isinstance(sched, OnlineKeepGiniBandScheduler):
        return
    d = sched.diagnostics()
    stats.online_n = int(d["online_n"] or 0)
    stats.online_n_commits = int(d["online_n_commits"] or 0)
    stats.online_stable = bool(d["online_stable"])
    stats.online_edges_policy = _fmt_online_edges(d.get("online_edges_policy"))
    stats.online_edges_shadow = _fmt_online_edges(d.get("online_edges_shadow"))


def _install_vnorm_hooks(model) -> tuple[list, dict[int, object]]:
    """v_proj → ||V||_2 mean-over-heads; store **GPU tensor** (D2H deferred).

    Bit-identical to the legacy in-hook ``.float().cpu().numpy()`` once materialized
    with the same cast order via ``_materialize_vnorm_vals`` / ``_flush_decode_vnorm``.
    """
    layer_values: dict[int, object] = {}
    hooks = []
    layers = model.model.layers

    def make_hook(layer_idx: int):
        def pre_hook(module, args, kwargs):
            hs = kwargs.get("hidden_states", None)
            if hs is None and args:
                hs = args[0]
            if hs is None:
                return None
            with torch.no_grad():
                v = module.v_proj(hs)
                # Same reduction as legacy; only the host copy is deferred.
                layer_values[layer_idx] = v.norm(dim=-1).mean(dim=0).detach()
            return None

        return pre_hook

    for i, layer in enumerate(layers):
        hooks.append(layer.self_attn.register_forward_pre_hook(make_hook(i), with_kwargs=True))
    return hooks, layer_values


def _materialize_vnorm_vals(raw, q_len: int) -> list[float]:
    """Hook output (GPU tensor or list) → float list padded/truncated to cover ``q_len``."""
    if raw is None:
        return [0.0] * q_len
    if isinstance(raw, torch.Tensor):
        arr = raw.detach().float().reshape(-1).cpu().numpy()
        vals = [float(x) for x in arr.tolist()]
    else:
        vals = [float(x) for x in list(raw)] if raw else []
    if not vals:
        return [0.0] * q_len
    if len(vals) < q_len:
        vals = list(vals) + [float(vals[-1])] * (q_len - len(vals))
    return vals


def _flush_decode_vnorm(
    *,
    layer_vnorm_current: dict[int, object],
    per_layer_vnorm: dict[int, list[float]],
    n_layers: int,
) -> None:
    """Append one decode-step vnorm scalar per layer; group D2H when batched path is on."""
    tensors: dict[int, "torch.Tensor"] = {}
    for li in range(n_layers):
        raw = layer_vnorm_current.get(li)
        if isinstance(raw, torch.Tensor):
            tensors[li] = raw.detach().float().reshape(-1)[-1:]
    if tensors and _batched_transfer_enabled():
        np_map = _batched_vecs_to_numpy(tensors)
        for li in range(n_layers):
            if li in np_map:
                per_layer_vnorm[li].append(float(np_map[li][-1]))
            else:
                per_layer_vnorm[li].append(0.0)
        return
    for li in range(n_layers):
        raw = layer_vnorm_current.get(li)
        if isinstance(raw, torch.Tensor):
            per_layer_vnorm[li].append(float(raw.detach().float().reshape(-1)[-1].item()))
        elif raw:
            per_layer_vnorm[li].append(float(list(raw)[-1]))
        else:
            per_layer_vnorm[li].append(0.0)


def _attn_vec_per_layer(attentions) -> dict[int, np.ndarray]:
    out = {}
    if attentions is None:
        return out
    for i, att in enumerate(attentions):
        if att is None:
            continue
        # [bs, heads, q_len=1, kv_len] -> [kv_len]
        vec = att.detach().float().mean(dim=1).squeeze(0).squeeze(0).cpu().numpy()
        out[i] = vec
    return out


def _attn_heads_per_layer(attentions) -> dict[int, np.ndarray]:
    """Per-head scores [H, kv_len] (mean over query positions)."""
    out: dict[int, np.ndarray] = {}
    if attentions is None:
        return out
    for i, att in enumerate(attentions):
        if att is None:
            continue
        # [bs, heads, q_len, kv_len] -> [heads, kv_len]
        heads = att.detach().float().mean(dim=2).squeeze(0).cpu().numpy()
        out[i] = np.asarray(heads, dtype=float)
    return out


def _strategy_needs_head_attn(strategy: str) -> bool:
    return strategy in {
        "ada_snapkv_dynamic_per_layer",
        "ada_snap_rankkv_dynamic_per_layer",
    }


def _att_tensor_to_policy_input(att: "torch.Tensor", *, want_heads: bool):
    """Convert attention tensor to policy input (1D mean numpy, or 2D heads on-device)."""
    # Expected [bs, heads, q_len, kv_len] (decode q_len often 1).
    if want_heads:
        # Keep on GPU — Ada policies accumulate then D2H only on collapse.
        return _attn_heads_col_sum_torch(att)
    return att.detach().float().mean(dim=1).squeeze(0).squeeze(0).cpu().numpy()


def _use_streaming_attention_path(model) -> bool:
    import os

    if os.environ.get("RANKKV_LEGACY_FULL_ATTN", "").strip() in {"1", "true", "yes"}:
        return False
    return _is_llama_like_causal_lm(model)


def _batched_transfer_enabled() -> bool:
    """Switch for the ``batched_transfer_v1`` grouped D2H path.

    Default is **ON** (identical GPU reductions; only copy timing changes — see
    ``tests/phase1/test_batched_transfer_parity.py``). Set
    ``RANKKV_BATCHED_TRANSFER=0`` / ``legacy`` / ``off`` to force the old
    per-layer ``.cpu().numpy()`` path for one-key rollback.
    """
    import os

    raw = os.environ.get("RANKKV_BATCHED_TRANSFER", "").strip().lower()
    if raw in {"0", "false", "no", "off", "legacy"}:
        return False
    if raw in {"1", "true", "yes", "on"}:
        return True
    return True  # unset → optimized (semantic no-op on discrete decisions)



def implementation_variant() -> str:
    """Provenance tag for the active runtime transfer path (stamped into reports)."""
    return "batched_transfer_v1" if _batched_transfer_enabled() else "legacy"


def _parity_trace_enabled(parity_trace: bool = False) -> bool:
    """Opt-in only: kwarg or ``RANKKV_PARITY_TRACE`` env. Default off → no collection."""
    import os

    if parity_trace:
        return True
    return os.environ.get("RANKKV_PARITY_TRACE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def bool_mask_sha256(mask: np.ndarray) -> str:
    """Stable SHA256 of a bool keep-mask (length-prefixed packed bits)."""
    arr = np.asarray(mask, dtype=bool).reshape(-1)
    packed = np.packbits(arr.astype(np.uint8), bitorder="big")
    h = hashlib.sha256()
    h.update(int(arr.size).to_bytes(8, "little"))
    h.update(packed.tobytes())
    return h.hexdigest()


def keep_masks_sha256_by_layer(keep_by_layer: dict[int, np.ndarray]) -> dict[str, str]:
    """Per-layer keep-mask hashes keyed by layer index string (JSON-friendly)."""
    return {
        str(int(li)): bool_mask_sha256(keep)
        for li, keep in sorted(keep_by_layer.items(), key=lambda kv: int(kv[0]))
    }


def frozen_algorithm_fingerprint(
    *,
    budget_tokens: int,
    sink_size: int,
    local_size: int,
    overflow_ratio: float,
    ndcg_mode: str,
    delta_mode: str,
    decode_guard: bool = False,
    decode_guard_version: int = 1,
    adaptive_guard_version: int = 1,
    decode_guard_tau_mode: str = "fixed",
) -> dict:
    """Frozen algorithm / runtime provenance for legacy↔optimized parity gates."""
    return {
        "budget_tokens": int(budget_tokens),
        "sink_size": int(sink_size),
        "local_size": int(local_size),
        "overflow_ratio": float(overflow_ratio),
        "ndcg_mode": str(ndcg_mode),
        "delta_mode": str(delta_mode),
        "decode_guard": bool(decode_guard),
        "decode_guard_version": int(decode_guard_version) if decode_guard else 1,
        "adaptive_guard_version": int(adaptive_guard_version),
        "decode_guard_tau_mode": str(decode_guard_tau_mode),
        "implementation_variant": implementation_variant(),
    }


def _layer_select_stats_for_parity(
    policies: dict[int, object],
    keep_by_layer: dict[int, np.ndarray],
) -> dict[str, dict]:
    """Extract G4 / RankKV discrete select fields when present on last_select_stats."""
    out: dict[str, dict] = {}
    keys = ("delta_layer", "mu_star", "ndcg_final", "swap_count", "swap_ratio")
    for layer_idx in sorted(keep_by_layer):
        stats = getattr(policies.get(layer_idx), "last_select_stats", None)
        if not stats:
            continue
        row: dict = {}
        for key in keys:
            if key not in stats or stats[key] is None:
                continue
            val = stats[key]
            if hasattr(val, "item"):
                val = val.item()
            if key == "swap_count":
                row[key] = int(val)
            else:
                row[key] = float(val)
        if row:
            out[str(int(layer_idx))] = row
    return out


def _assemble_parity_trace(
    *,
    generated_token_ids: list[int],
    prefill_keep_mask_sha256: dict[str, str],
    decode_evictions: list[dict],
    cache_seq_lens_after_prefill: dict[str, int],
    layer_select_stats: dict[str, dict],
    fallback_phase: str,
    fallback_step: int | None,
    algorithm_fingerprint: dict,
) -> dict:
    """JSON-serializable SemanticParityTrace payload (no behavior side effects)."""
    return {
        "generated_token_ids": [int(t) for t in generated_token_ids],
        "prefill_keep_mask_sha256": dict(prefill_keep_mask_sha256),
        "decode_evictions": list(decode_evictions),
        "cache_seq_lens_after_prefill": {
            str(k): int(v) for k, v in cache_seq_lens_after_prefill.items()
        },
        "layer_select_stats": dict(layer_select_stats),
        "fallback_phase": str(fallback_phase or ""),
        "fallback_step": (
            None if fallback_step is None else int(fallback_step)
        ),
        "algorithm_fingerprint": dict(algorithm_fingerprint),
    }


@dataclass
class SemanticParityTrace:
    """Lightweight container; prefer ``to_dict()`` on DynamicRunStats.parity_trace."""

    generated_token_ids: list[int]
    prefill_keep_mask_sha256: dict[str, str]
    decode_evictions: list[dict]
    cache_seq_lens_after_prefill: dict[str, int]
    layer_select_stats: dict[str, dict]
    fallback_phase: str
    fallback_step: int | None
    algorithm_fingerprint: dict

    def to_dict(self) -> dict:
        return _assemble_parity_trace(
            generated_token_ids=self.generated_token_ids,
            prefill_keep_mask_sha256=self.prefill_keep_mask_sha256,
            decode_evictions=self.decode_evictions,
            cache_seq_lens_after_prefill=self.cache_seq_lens_after_prefill,
            layer_select_stats=self.layer_select_stats,
            fallback_phase=self.fallback_phase,
            fallback_step=self.fallback_step,
            algorithm_fingerprint=self.algorithm_fingerprint,
        )


def _batched_vecs_to_numpy(vecs_t: dict[int, "torch.Tensor"]) -> dict[int, np.ndarray]:
    """Deferred, grouped device→host copy of per-layer 1-D score vectors.

    Semantics-preserving: each value equals ``vec.cpu().numpy()`` of the *same* GPU
    reduction that the legacy path computes. Grouping tensors that share
    ``(device, length, dtype)`` into a single ``stack().cpu()`` only changes the
    number of CUDA syncs (from one-per-layer to one-per-group), never the values.
    Returned arrays are independent copies (no aliasing into the staged buffer).
    """
    out: dict[int, np.ndarray] = {}
    if not vecs_t:
        return out
    by_key: dict[tuple, list[int]] = {}
    for li, t in vecs_t.items():
        by_key.setdefault((t.device, int(t.shape[-1]), t.dtype), []).append(li)
    for _key, lis in by_key.items():
        if len(lis) == 1:
            li = lis[0]
            out[li] = vecs_t[li].detach().cpu().numpy()
            continue
        stacked = torch.stack([vecs_t[li] for li in lis], dim=0).detach().cpu().numpy()
        for row, li in enumerate(lis):
            out[li] = np.array(stacked[row], copy=True)
    return out


def _attn_rows_per_layer(attentions) -> dict[int, np.ndarray]:
    out: dict[int, np.ndarray] = {}
    if attentions is None:
        return out
    for i, att in enumerate(attentions):
        if att is None:
            continue
        # [bs, heads, q_len, kv_len] -> [q_len, kv_len]
        rows = att.detach().float().mean(dim=1).squeeze(0).cpu().numpy()
        out[i] = rows
    return out


def _is_llama_like_causal_lm(model) -> bool:
    """True if ``model`` looks like HF ``LlamaForCausalLM`` (manual layer loop for streaming attention)."""
    inner = getattr(model, "model", None)
    return bool(
        inner is not None
        and hasattr(model, "lm_head")
        and hasattr(inner, "embed_tokens")
        and hasattr(inner, "layers")
        and hasattr(inner, "config")
    )


def _module_device(module) -> torch.device:
    try:
        return next(module.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _model_input_device(model) -> torch.device:
    """Device of ``embed_tokens`` (correct under ``device_map=auto`` multi-GPU)."""
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "embed_tokens"):
        return _module_device(inner.embed_tokens)
    return next(model.parameters()).device


def _tensor_to(t: torch.Tensor | None, device: torch.device) -> torch.Tensor | None:
    if t is None:
        return None
    if isinstance(t, torch.Tensor) and t.device != device:
        return t.to(device)
    return t



def _build_streaming_causal_mask(
    inner,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    cache_position: torch.Tensor,
    past_key_values,
    position_ids: torch.Tensor,
    *,
    mask_layer_idx: int | None = None,
):
    """Match HF LlamaModel causal mask (transformers >=4.53 uses ``create_causal_mask``)."""
    try:
        from transformers.masking_utils import (
            ALL_MASK_ATTENTION_FUNCTIONS,
            _preprocess_mask_arguments,
            causal_mask_function,
            create_causal_mask,
        )

        if mask_layer_idx is None:
            return create_causal_mask(
                config=inner.config,
                input_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

        early_exit, attention_mask, packed_sequence_mask, kv_length, kv_offset = (
            _preprocess_mask_arguments(
                inner.config,
                inputs_embeds,
                attention_mask,
                cache_position,
                past_key_values,
                position_ids,
                mask_layer_idx,
            )
        )
        if early_exit:
            return attention_mask
        batch_size, dtype = inputs_embeds.shape[0], inputs_embeds.dtype
        mask_interface = ALL_MASK_ATTENTION_FUNCTIONS[inner.config._attn_implementation]
        allow_is_causal_skip = (
            not past_key_values.is_compileable if past_key_values is not None else True
        )
        return mask_interface(
            batch_size=batch_size,
            cache_position=cache_position,
            kv_length=kv_length,
            kv_offset=kv_offset,
            mask_function=causal_mask_function,
            attention_mask=attention_mask,
            allow_is_causal_skip=allow_is_causal_skip,
            dtype=dtype,
            config=inner.config,
        )
    except ImportError:
        if hasattr(inner, "_update_causal_mask"):
            return inner._update_causal_mask(
                attention_mask,
                inputs_embeds,
                cache_position,
                past_key_values,
                True,
            )
        raise


def _forward_causal_lm_streaming_layer_attentions(
    model,
    input_ids: torch.Tensor,
    past_key_values,
    cache_position: torch.Tensor,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    *,
    process_layer_attention,
) -> tuple[torch.Tensor, object]:
    """Run Llama-like ``model.model`` one chunk, with ``output_attentions=True`` per layer but
    calling ``process_layer_attention(layer_idx, attn_weights)`` and **not** retaining all layers
    (peak ~1 layer of attention on GPU).

    ``process_layer_attention`` should copy to CPU quickly; tensors may be freed after it returns.

    Rebuild the causal mask **per layer**: Pyramid (+ RankKV buffer) can make deeper layers
    longer than layer 0; a single L0-sized eager mask then fails on dim-3 slice.
    """
    inner = model.model
    embed_dev = _module_device(inner.embed_tokens)
    input_ids = _tensor_to(input_ids, embed_dev)
    cache_position = _tensor_to(cache_position, embed_dev)
    position_ids = _tensor_to(position_ids, embed_dev) if position_ids is not None else None
    attention_mask = _tensor_to(attention_mask, embed_dev)
    inputs_embeds = inner.embed_tokens(input_ids)
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)
    if past_key_values is None:
        past_key_values = DynamicCache()
    hidden_states = inputs_embeds
    for layer_idx, decoder_layer in enumerate(inner.layers):
        layer_dev = _module_device(decoder_layer)
        hidden_states = _tensor_to(hidden_states, layer_dev)
        # Rebuild rotary on the layer device (device_map shards may cross GPUs).
        pos_ids_l = _tensor_to(position_ids, layer_dev)
        cache_pos_l = _tensor_to(cache_position, layer_dev)
        attn_mask_l = _tensor_to(attention_mask, layer_dev)
        embeds_l = _tensor_to(inputs_embeds, layer_dev)
        position_embeddings = None
        if hasattr(inner, "rotary_emb"):
            position_embeddings = inner.rotary_emb(hidden_states, pos_ids_l)
        causal_mask = _build_streaming_causal_mask(
            inner,
            embeds_l if embeds_l is not None else hidden_states,
            attn_mask_l,
            cache_pos_l,
            past_key_values,
            pos_ids_l,
            mask_layer_idx=int(layer_idx),
        )
        if isinstance(causal_mask, torch.Tensor):
            causal_mask = _tensor_to(causal_mask, layer_dev)
        layer_kwargs = dict(
            hidden_states=hidden_states,
            attention_mask=causal_mask,
            position_ids=pos_ids_l,
            past_key_value=past_key_values,
            output_attentions=True,
            use_cache=True,
            cache_position=cache_pos_l,
        )
        if position_embeddings is not None:
            layer_kwargs["position_embeddings"] = position_embeddings
        try:
            layer_outputs = decoder_layer(**layer_kwargs)
        except TypeError:
            layer_kwargs.pop("position_embeddings", None)
            layer_outputs = decoder_layer(**layer_kwargs)
        hidden_states = layer_outputs[0]
        attn_weights = layer_outputs[1]
        if attn_weights is not None:
            process_layer_attention(int(layer_idx), attn_weights)
            del attn_weights
        del layer_outputs
    hidden_states = _tensor_to(hidden_states, _module_device(inner.norm))
    hidden_states = inner.norm(hidden_states)
    hidden_states = _tensor_to(hidden_states, _module_device(model.lm_head))
    logits = model.lm_head(hidden_states)
    return logits, past_key_values


def _forward_single_decoder_layer_attn(
    model,
    layer_idx: int,
    hidden_states: torch.Tensor,
    past_key_values,
    cache_position: torch.Tensor,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    *,
    process_layer_attention=None,
) -> tuple[torch.Tensor, object]:
    """Run one decoder layer with ``output_attentions=True`` (streaming prefill Path A)."""
    inner = model.model
    decoder_layer = inner.layers[layer_idx]
    layer_dev = _module_device(decoder_layer)
    hidden_states = _tensor_to(hidden_states, layer_dev)
    cache_position = _tensor_to(cache_position, layer_dev)
    position_ids = _tensor_to(position_ids, layer_dev) if position_ids is not None else None
    attention_mask = _tensor_to(attention_mask, layer_dev)
    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)
    if past_key_values is None:
        past_key_values = DynamicCache()
    causal_mask = _build_streaming_causal_mask(
        inner,
        hidden_states,
        attention_mask,
        cache_position,
        past_key_values,
        position_ids,
        mask_layer_idx=int(layer_idx),
    )
    if isinstance(causal_mask, torch.Tensor):
        causal_mask = _tensor_to(causal_mask, layer_dev)
    position_embeddings = None
    if hasattr(inner, "rotary_emb"):
        position_embeddings = inner.rotary_emb(hidden_states, position_ids)
    layer_kwargs = dict(
        hidden_states=hidden_states,
        attention_mask=causal_mask,
        position_ids=position_ids,
        past_key_value=past_key_values,
        output_attentions=True,
        use_cache=True,
        cache_position=cache_position,
    )
    if position_embeddings is not None:
        layer_kwargs["position_embeddings"] = position_embeddings
    try:
        layer_outputs = decoder_layer(**layer_kwargs)
    except TypeError:
        layer_kwargs.pop("position_embeddings", None)
        layer_outputs = decoder_layer(**layer_kwargs)
    hidden_out = layer_outputs[0]
    attn_weights = layer_outputs[1]
    if attn_weights is not None and process_layer_attention is not None:
        process_layer_attention(int(layer_idx), attn_weights)
    del layer_outputs
    if attn_weights is not None:
        del attn_weights
    return hidden_out, past_key_values


def _attn_col_sum_gpu(att: torch.Tensor) -> np.ndarray:
    return (
        att.detach()
        .float()
        .mean(dim=1)
        .squeeze(0)
        .sum(dim=0)
        .cpu()
        .numpy()
    )


def _attn_col_sum_gpu_tensor(att: torch.Tensor) -> "torch.Tensor":
    """Same reduction as ``_attn_col_sum_gpu`` but keeps the [kv_len] result on device.

    Used by ``batched_transfer_v1`` prefill so the per-chunk device->host copy is
    deferred out of the streaming forward loop; the numpy float64 cross-chunk merge
    that follows is byte-identical to the legacy interleaved path.
    """
    return att.detach().float().mean(dim=1).squeeze(0).sum(dim=0)


def _attn_heads_col_sum_gpu(att: torch.Tensor) -> np.ndarray:
    """Per-head query-sum: [bs, H, q_len, kv_len] -> [H, kv_len] (reduce on GPU)."""
    heads = att.detach().sum(dim=2).squeeze(0)
    return heads.float().cpu().numpy()


def _attn_heads_col_sum_torch(att: torch.Tensor) -> "torch.Tensor":
    """Keep per-head col-sum on device: [bs, H, q, kv] -> [H, kv]."""
    return att.detach().sum(dim=2).squeeze(0)


def _accumulate_prefill_heads_torch(
    prefill_t: dict[int, "torch.Tensor"],
    layer_idx: int,
    heads: "torch.Tensor",
) -> None:
    """In-place GPU accumulate of [H, kv] head scores (no D2H)."""
    kv = int(heads.shape[-1])
    cur = prefill_t.get(layer_idx)
    if cur is None:
        prefill_t[layer_idx] = heads.clone()
        return
    if cur.shape[-1] < kv:
        grown = torch.zeros(
            (cur.shape[0], kv), device=cur.device, dtype=cur.dtype
        )
        grown[:, : cur.shape[-1]] = cur
        cur = grown
    cur[:, :kv] += heads.to(dtype=cur.dtype)
    prefill_t[layer_idx] = cur


def _attn_seq_len(attn) -> int:
    shape = getattr(attn, "shape", None)
    if shape is not None:
        return int(shape[-1])
    return int(np.asarray(attn).shape[-1])


def _merge_prefill_attn_chunk(
    prefill_scores: dict[int, np.ndarray],
    layer_payload: dict[int, np.ndarray],
    *,
    t0: int,
    q_len: int,
    want_heads: bool,
) -> dict[int, np.ndarray]:
    if want_heads:
        return accumulate_prefill_attn_heads_chunk(
            prefill_scores, layer_payload, t0=t0, q_len=q_len
        )
    return accumulate_prefill_attn_chunk(
        prefill_scores, layer_payload, t0=t0, q_len=q_len
    )


def _extend_layer_vnorm_chunk(
    *,
    layer_vnorm_current: dict[int, object],
    per_layer_vnorm: dict[int, list[float]],
    layer_idx: int,
    q_len: int,
    n_layers: int,
) -> None:
    vals = _materialize_vnorm_vals(layer_vnorm_current.get(layer_idx), q_len)
    per_layer_vnorm[layer_idx].extend(vals[:q_len])


def _collect_token_idf_metadata(
    token_ids: list[int],
    *,
    token_ids_l0: list[int],
    idf_counts: dict[int, int],
) -> int:
    total = 0
    for token_id in token_ids:
        tid = int(token_id)
        token_ids_l0.append(tid)
        total += 1
        idf_counts[tid] = idf_counts.get(tid, 0) + 1
    return total


def _make_policies(
    *,
    strategy: str,
    n_layers: int,
    budget_tokens: int,
    sink_size: int,
    local_size: int,
    overflow_ratio: float,
    delta: float,
    seed: int,
    freq_gamma: float,
    ndcg_mode: str = "set",
    g0: float = 1.0,
    g1: float = 0.8,
    window_p: float = 1.0,
    w_cap: float = 0.15,
    w_fixed: float | None = None,
    foam_alpha: float = 2.0,
    foam_w_cap: float = 0.20,
    foam_k_floor_ratio: float = 0.05,
    foam_kappa_gate: float = 0.0,
    foam_w_min: float = 0.0,
    foam_abstain_gini: float | None = None,
    pareto_min_ndcg: float = 0.85,
    pareto_swap_cap: float = 0.40,
    pareto_w_target: float | None = None,
    pareto_w_tol: float = 0.025,
    br_lambda: float = 1.0,
    br_min_keep_div: float = 0.0,
    br_lambda_safe: float = 1.0,
    br_lambda_attack: float = 0.5,
    br_gini_threshold: float = 0.28,
    br_delta_lattice: tuple[float, ...] | None = None,
    anchor_budget_tokens: int | None = None,
    delta_mode: str = "fixed",
    gini_bin_edges: tuple[float, ...] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
    evict_gate_threshold: float | None = None,
    online_gini_scheduler=None,
) -> dict[int, object]:
    online_sched = online_gini_scheduler
    if online_sched is None and delta_mode == "adaptive_keep_gini_online_quantile_v1":
        online_sched = OnlineKeepGiniQuantileScheduler(
            delta_tiers=tuple(delta_tiers) if delta_tiers is not None else DELTA_TIERS_V2
        )
    elif online_sched is None and delta_mode in ONLINE_BAND_DELTA_MODES:
        online_sched = OnlineKeepGiniBandScheduler(
            mode="band" if str(delta_mode).endswith("band_v1") else "quartile",
            delta_tiers=tuple(delta_tiers) if delta_tiers is not None else DELTA_TIERS_V2,
        )
    if (
        isinstance(online_sched, OnlineKeepGiniBandScheduler)
        and _strategy_uses_rankkv_policy(strategy)
    ):
        online_sched.begin_sample()
    policies: dict[int, object] = {}
    for layer_idx in range(n_layers):
        policies[layer_idx] = _policy_factory(
            strategy=strategy,
            budget=budget_tokens,
            sink_size=sink_size,
            local_size=local_size,
            overflow_ratio=overflow_ratio,
            delta=delta,
            seed=seed + layer_idx,
            freq_gamma=freq_gamma,
            ndcg_mode=ndcg_mode,
            g0=g0,
            g1=g1,
            window_p=window_p,
            w_cap=w_cap,
            w_fixed=w_fixed,
            foam_alpha=foam_alpha,
            foam_w_cap=foam_w_cap,
            foam_k_floor_ratio=foam_k_floor_ratio,
            foam_kappa_gate=foam_kappa_gate,
            foam_w_min=foam_w_min,
            foam_abstain_gini=foam_abstain_gini,
            pareto_min_ndcg=pareto_min_ndcg,
            pareto_swap_cap=pareto_swap_cap,
            pareto_w_target=pareto_w_target,
            pareto_w_tol=pareto_w_tol,
            br_lambda=br_lambda,
            br_min_keep_div=br_min_keep_div,
            br_lambda_safe=br_lambda_safe,
            br_lambda_attack=br_lambda_attack,
            br_gini_threshold=br_gini_threshold,
            br_delta_lattice=br_delta_lattice,
            anchor_budget=anchor_budget_tokens,
            delta_mode=delta_mode,
            gini_bin_edges=gini_bin_edges,
            delta_tiers=delta_tiers,
            evict_gate_threshold=evict_gate_threshold,
            layer_idx=layer_idx,
            num_layers=n_layers,
            online_gini_scheduler=online_sched,
        )
    return policies


def _finalize_prefill_batch(
    *,
    cache: DynamicCache,
    policies: dict[int, object],
    keep_by_layer: dict[int, np.ndarray],
    per_layer_vnorm: dict[int, list[float]],
    token_ids_l0: list[int],
    surf_by_layer: dict[int, list[float]] | None = None,
) -> int:
    """Apply all layer keep masks at once (legacy schedule)."""
    evicted = _apply_keep_mask_to_cache(cache, keep_by_layer)
    _sync_policies_after_crop(policies, keep_by_layer)
    _sync_aux_after_crop(
        keep_by_layer=keep_by_layer,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        surf_by_layer=surf_by_layer,
    )
    return evicted


def _finalize_prefill_per_layer_aux(
    *,
    keep_by_layer: dict[int, np.ndarray],
    per_layer_vnorm: dict[int, list[float]],
    token_ids_l0: list[int],
    surf_by_layer: dict[int, list[float]] | None = None,
) -> None:
    """Sync aux tensors after per-layer KV crops (defer until all layers inited)."""
    _sync_aux_after_crop(
        keep_by_layer=keep_by_layer,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        surf_by_layer=surf_by_layer,
    )


def _prefill_parity_snapshot(
    *,
    cache: DynamicCache,
    policies: dict[int, object],
    keep_by_layer: dict[int, np.ndarray],
    last_logits: torch.Tensor | None,
) -> PrefillParitySnapshot:
    cache_seq_lens = {
        int(li): _cache_seq_len(cache, li)
        for li in range(_cache_num_layers(cache))
    }
    h = hashlib.sha256()
    for layer_idx in sorted(policies):
        cum = getattr(policies[layer_idx], "cumulative", None)
        if cum is not None:
            h.update(np.asarray(cum, dtype=float).tobytes())
    ndcgs = []
    for layer_idx in sorted(keep_by_layer):
        stats = getattr(policies.get(layer_idx), "last_select_stats", None)
        if stats:
            ndcgs.append(float(stats.get("ndcg_final", 1.0)))
    last_argmax = -1
    if last_logits is not None:
        last_argmax = int(torch.argmax(last_logits[:, -1, :], dim=-1).item())
    return PrefillParitySnapshot(
        keep_by_layer={k: np.asarray(v, dtype=bool).copy() for k, v in keep_by_layer.items()},
        cache_seq_lens=cache_seq_lens,
        policy_cumulative_hash=h.hexdigest(),
        last_logits_argmax=last_argmax,
        ndcg_prefill_aggregate=(float(np.mean(ndcgs)) if ndcgs else None),
    )


def _maybe_inject_adaptive_delta(
    *,
    delta_mode: str,
    prefill_scores: dict[int, np.ndarray],
    sink_size: int,
    local_size: int,
    budget_tokens: int,
    gini_lo: float,
    gini_hi: float,
    delta_hi: float,
    delta_lo: float,
    policies: dict[int, object],
) -> tuple[float | None, float | None]:
    """Compute the sample monopoly (Gini) signal and, in adaptive mode, push delta_sample.

    The Gini signal is always computed (cheap) so fixed-mode runs also record
    ``gini_sample`` for offline calibration of ``g_lo``/``g_hi``. ``set_delta`` is only
    called when ``delta_mode == "adaptive_gini"``; in that case ``delta_sample`` is the
    mapped floor, otherwise ``delta_sample`` is None.

    Called once prefill attention is available for the signal layer(s): on the streaming
    per-layer path that is Layer 0 only (evicted first); on the batch path, all layers.
    """
    g_sample = sample_monopoly_signal(prefill_scores, sink_size, local_size, budget_tokens)
    if delta_mode == "adaptive_gini":
        d_sample = gini_to_delta(
            g_sample, g_lo=gini_lo, g_hi=gini_hi, delta_hi=delta_hi, delta_lo=delta_lo
        )
        for pol in policies.values():
            if hasattr(pol, "set_delta"):
                pol.set_delta(d_sample)
        return float(g_sample), float(d_sample)
    return float(g_sample), None


def _prefill_batch_crop(
    *,
    model,
    prompt_ids: torch.Tensor,
    prompt_len: int,
    n_layers: int,
    strategy: str,
    budget_tokens: int,
    sink_size: int,
    local_size: int,
    overflow_ratio: float,
    delta: float,
    seed: int,
    freq_gamma: float,
    alpha: float,
    prefill_chunk_size: int,
    profile_dynamic: bool,
    layer_vnorm_current: dict[int, list[float]],
    ndcg_mode: str = "set",
    delta_mode: str = "fixed",
    gini_lo: float = 0.30,
    gini_hi: float = 0.70,
    delta_hi: float = 0.99,
    delta_lo: float = 0.85,
    g0: float = 1.0,
    g1: float = 0.8,
    window_p: float = 1.0,
    w_cap: float = 0.15,
    w_fixed: float | None = None,
    foam_alpha: float = 2.0,
    foam_w_cap: float = 0.20,
    foam_k_floor_ratio: float = 0.05,
    foam_kappa_gate: float = 0.0,
    foam_w_min: float = 0.0,
    foam_abstain_gini: float | None = None,
    pareto_min_ndcg: float = 0.85,
    pareto_swap_cap: float = 0.40,
    pareto_w_target: float | None = None,
    pareto_w_tol: float = 0.025,
    br_lambda: float = 1.0,
    br_min_keep_div: float = 0.0,
    br_lambda_safe: float = 1.0,
    br_lambda_attack: float = 0.5,
    br_gini_threshold: float = 0.28,
    br_delta_lattice: tuple[float, ...] | None = None,
    anchor_budget_tokens: int | None = None,
    gini_bin_edges: tuple[float, ...] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
    evict_gate_threshold: float | None = None,
    eviction_viz_collector: EvictionVizCollector | None = None,
    online_gini_scheduler=None,
) -> PrefillPhaseResult:
    device = prompt_ids.device
    cache = _new_dynamic_cache(model)
    prefill_scores: dict[int, np.ndarray] = {}
    per_layer_vnorm: dict[int, list[float]] = {i: [] for i in range(n_layers)}
    token_ids_l0: list[int] = []
    idf_counts: dict[int, int] = {}
    idf_total_tokens = 0
    last_logits = None
    t_pf_fwd = 0.0
    t_pf_post = 0.0
    rerank_prefill_total = 0.0
    rerank_by_layer_total: dict[int, float] = {}
    attention_prefill_path_actual = (
        "streaming_hook" if _use_streaming_attention_path(model) else "output_attentions_tuple"
    )
    chunk = max(1, int(prefill_chunk_size))
    want_heads = _strategy_needs_head_attn(strategy)
    prefill_heads_t: dict[int, torch.Tensor] = {}
    for t0 in range(0, prompt_len, chunk):
        t1 = min(prompt_len, t0 + chunk)
        q_len = t1 - t0
        tok = prompt_ids[:, t0:t1]
        cache_pos = torch.arange(t0, t1, device=device, dtype=torch.long)
        if profile_dynamic:
            t_start = time.perf_counter()
        use_stream = _use_streaming_attention_path(model)

        def _prefill_attn_cb(layer_idx: int, att: torch.Tensor) -> None:
            if want_heads:
                _accumulate_prefill_heads_torch(
                    prefill_heads_t, layer_idx, _attn_heads_col_sum_torch(att)
                )
                return
            payload = _attn_col_sum_gpu(att)
            layer_rows = {layer_idx: payload}
            merged = _merge_prefill_attn_chunk(
                prefill_scores, layer_rows, t0=t0, q_len=q_len, want_heads=False
            )
            prefill_scores.clear()
            prefill_scores.update(merged)

        if use_stream:
            attention_prefill_path_actual = "streaming_hook"
            logits_chunk, cache = _forward_causal_lm_streaming_layer_attentions(
                model,
                tok,
                cache,
                cache_pos,
                cache_pos.unsqueeze(0),
                None,
                process_layer_attention=_prefill_attn_cb,
            )
            outputs = SimpleNamespace(past_key_values=cache, logits=logits_chunk)
        else:
            attention_prefill_path_actual = "output_attentions_tuple"
            outputs = model(
                input_ids=tok,
                past_key_values=cache,
                cache_position=cache_pos,
                position_ids=cache_pos.unsqueeze(0),
                use_cache=True,
                output_attentions=True,
                return_dict=True,
            )
            if outputs.attentions is not None:
                for li, att in enumerate(outputs.attentions):
                    if att is None:
                        continue
                    if want_heads:
                        _accumulate_prefill_heads_torch(
                            prefill_heads_t, li, _attn_heads_col_sum_torch(att)
                        )
                    else:
                        layer_rows = {li: _attn_col_sum_gpu(att)}
                        merged = _merge_prefill_attn_chunk(
                            prefill_scores, layer_rows, t0=t0, q_len=q_len, want_heads=False
                        )
                        prefill_scores.clear()
                        prefill_scores.update(merged)
        if profile_dynamic:
            t_pf_fwd += time.perf_counter() - t_start
            t_post = time.perf_counter()
        cache = outputs.past_key_values
        last_logits = outputs.logits
        idf_total_tokens += _collect_token_idf_metadata(
            tok[0].detach().cpu().tolist(),
            token_ids_l0=token_ids_l0,
            idf_counts=idf_counts,
        )
        for layer_idx in range(n_layers):
            _extend_layer_vnorm_chunk(
                layer_vnorm_current=layer_vnorm_current,
                per_layer_vnorm=per_layer_vnorm,
                layer_idx=layer_idx,
                q_len=q_len,
                n_layers=n_layers,
            )
        if profile_dynamic:
            t_pf_post += time.perf_counter() - t_post

    if profile_dynamic:
        _cuda_sync()

    # One-shot D2H for Ada head scores (chunk loop stayed on GPU).
    if want_heads and prefill_heads_t:
        for li, tens in prefill_heads_t.items():
            prefill_scores[int(li)] = tens.detach().float().cpu().numpy()
        prefill_heads_t.clear()

    policies = _make_policies(
        strategy=strategy,
        n_layers=n_layers,
        budget_tokens=budget_tokens,
        sink_size=sink_size,
        local_size=local_size,
        overflow_ratio=overflow_ratio,
        delta=delta,
        seed=seed,
        freq_gamma=freq_gamma,
        ndcg_mode=ndcg_mode,
        g0=g0,
        g1=g1,
        window_p=window_p,
        w_cap=w_cap,
        w_fixed=w_fixed,
        foam_alpha=foam_alpha,
        foam_w_cap=foam_w_cap,
        foam_k_floor_ratio=foam_k_floor_ratio,
        foam_kappa_gate=foam_kappa_gate,
        foam_w_min=foam_w_min,
        foam_abstain_gini=foam_abstain_gini,
        pareto_min_ndcg=pareto_min_ndcg,
        pareto_swap_cap=pareto_swap_cap,
        pareto_w_target=pareto_w_target,
        pareto_w_tol=pareto_w_tol,
        br_lambda=br_lambda,
        br_min_keep_div=br_min_keep_div,
        br_lambda_safe=br_lambda_safe,
        br_lambda_attack=br_lambda_attack,
        br_gini_threshold=br_gini_threshold,
        br_delta_lattice=br_delta_lattice,
        anchor_budget_tokens=anchor_budget_tokens,
        delta_mode=delta_mode,
        gini_bin_edges=gini_bin_edges,
        delta_tiers=delta_tiers,
        evict_gate_threshold=evict_gate_threshold,
        online_gini_scheduler=online_gini_scheduler,
    )
    gini_sample, delta_sample = _maybe_inject_adaptive_delta(
        delta_mode=delta_mode,
        prefill_scores=prefill_scores,
        sink_size=sink_size,
        local_size=local_size,
        budget_tokens=budget_tokens,
        gini_lo=gini_lo,
        gini_hi=gini_hi,
        delta_hi=delta_hi,
        delta_lo=delta_lo,
        policies=policies,
    )
    # v3.2: BR scores G from same-layer ranking v — no cross-layer surf broadcast.
    surf_by_layer = None
    keep_by_layer, layer_policy_prefill_s = _serial_prefill_initialize(
        strategy=strategy,
        policies=policies,
        prefill_scores=prefill_scores,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        idf_total_tokens=idf_total_tokens,
        idf_counts=idf_counts,
        alpha_l0=alpha,
        cache=cache,
        n_layers=n_layers,
        surf_by_layer=surf_by_layer,
        delta_mode=delta_mode,
    )
    for layer_idx, sec in layer_policy_prefill_s.items():
        rerank_by_layer_total[layer_idx] = rerank_by_layer_total.get(layer_idx, 0.0) + float(sec)
        rerank_prefill_total += float(sec)

    full_prompt_token_ids = prompt_ids[0].detach().cpu().tolist()
    _record_prefill_viz_layers(
        eviction_viz_collector,
        policies,
        keep_by_layer,
        full_prompt_token_ids,
        sink_size=sink_size,
        local_size=local_size,
        budget_tokens=budget_tokens,
    )

    prefill_evicted = _finalize_prefill_batch(
        cache=cache,
        policies=policies,
        keep_by_layer=keep_by_layer,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        surf_by_layer=surf_by_layer,
    )
    return PrefillPhaseResult(
        cache=cache,
        policies=policies,
        keep_by_layer=keep_by_layer,
        last_logits=last_logits,
        layer_policy_prefill_s=layer_policy_prefill_s,
        prefill_evicted=prefill_evicted,
        attention_prefill_path_actual=attention_prefill_path_actual,
        t_pf_fwd=t_pf_fwd,
        t_pf_post=t_pf_post,
        rerank_prefill_total=rerank_prefill_total,
        rerank_by_layer_total=rerank_by_layer_total,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        idf_total_tokens=idf_total_tokens,
        idf_counts=idf_counts,
        surf_by_layer=surf_by_layer,
        gini_sample=gini_sample,
        delta_sample=delta_sample,
    )


def _copy_layer_cache_slot(
    dest: DynamicCache, src: DynamicCache, layer_idx: int
) -> None:
    """Copy one layer's KV from ``src`` into ``dest`` (post-crop merge for Path A)."""
    s_key, s_val = _cache_get_kv(src, layer_idx)
    _cache_set_kv(dest, layer_idx, s_key.clone(), s_val.clone())


def _prefill_per_layer_early_crop(
    *,
    model,
    prompt_ids: torch.Tensor,
    prompt_len: int,
    n_layers: int,
    strategy: str,
    budget_tokens: int,
    sink_size: int,
    local_size: int,
    overflow_ratio: float,
    delta: float,
    seed: int,
    freq_gamma: float,
    alpha: float,
    prefill_chunk_size: int,
    profile_dynamic: bool,
    layer_vnorm_current: dict[int, list[float]],
    ndcg_mode: str = "set",
    delta_mode: str = "fixed",
    gini_lo: float = 0.30,
    gini_hi: float = 0.70,
    delta_hi: float = 0.99,
    delta_lo: float = 0.85,
    g0: float = 1.0,
    g1: float = 0.8,
    window_p: float = 1.0,
    w_cap: float = 0.15,
    w_fixed: float | None = None,
    foam_alpha: float = 2.0,
    foam_w_cap: float = 0.20,
    foam_k_floor_ratio: float = 0.05,
    foam_kappa_gate: float = 0.0,
    foam_w_min: float = 0.0,
    foam_abstain_gini: float | None = None,
    pareto_min_ndcg: float = 0.85,
    pareto_swap_cap: float = 0.40,
    pareto_w_target: float | None = None,
    pareto_w_tol: float = 0.025,
    br_lambda: float = 1.0,
    br_min_keep_div: float = 0.0,
    br_lambda_safe: float = 1.0,
    br_lambda_attack: float = 0.5,
    br_gini_threshold: float = 0.28,
    br_delta_lattice: tuple[float, ...] | None = None,
    anchor_budget_tokens: int | None = None,
    gini_bin_edges: tuple[float, ...] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
    evict_gate_threshold: float | None = None,
    eviction_viz_collector: EvictionVizCollector | None = None,
    online_gini_scheduler=None,
) -> PrefillPhaseResult:
    if not _use_streaming_attention_path(model):
        raise ValueError(
            "prefill_eviction_schedule='per_layer' requires streaming hook path "
            "(Llama-like model; set RANKKV_LEGACY_FULL_ATTN=0)"
        )
    device = prompt_ids.device
    inner = model.model
    cache = _new_dynamic_cache(model)
    per_layer_vnorm: dict[int, list[float]] = {i: [] for i in range(n_layers)}
    token_ids_l0: list[int] = []
    idf_counts: dict[int, int] = {}
    idf_total_tokens = _collect_token_idf_metadata(
        prompt_ids[0].detach().cpu().tolist(),
        token_ids_l0=token_ids_l0,
        idf_counts=idf_counts,
    )
    full_prompt_token_ids = prompt_ids[0].detach().cpu().tolist()
    # v3.2: BR scores G from same-layer ranking v — no cross-layer surf broadcast.
    surf_by_layer = None
    hidden_states = inner.embed_tokens(prompt_ids)
    policies = _make_policies(
        strategy=strategy,
        n_layers=n_layers,
        budget_tokens=budget_tokens,
        sink_size=sink_size,
        local_size=local_size,
        overflow_ratio=overflow_ratio,
        delta=delta,
        seed=seed,
        freq_gamma=freq_gamma,
        ndcg_mode=ndcg_mode,
        g0=g0,
        g1=g1,
        window_p=window_p,
        w_cap=w_cap,
        w_fixed=w_fixed,
        foam_alpha=foam_alpha,
        foam_w_cap=foam_w_cap,
        foam_k_floor_ratio=foam_k_floor_ratio,
        foam_kappa_gate=foam_kappa_gate,
        foam_w_min=foam_w_min,
        foam_abstain_gini=foam_abstain_gini,
        pareto_min_ndcg=pareto_min_ndcg,
        pareto_swap_cap=pareto_swap_cap,
        pareto_w_target=pareto_w_target,
        pareto_w_tol=pareto_w_tol,
        br_lambda=br_lambda,
        br_min_keep_div=br_min_keep_div,
        br_lambda_safe=br_lambda_safe,
        br_lambda_attack=br_lambda_attack,
        br_gini_threshold=br_gini_threshold,
        br_delta_lattice=br_delta_lattice,
        anchor_budget_tokens=anchor_budget_tokens,
        delta_mode=delta_mode,
        gini_bin_edges=gini_bin_edges,
        delta_tiers=delta_tiers,
        evict_gate_threshold=evict_gate_threshold,
        online_gini_scheduler=online_gini_scheduler,
    )
    keep_by_layer: dict[int, np.ndarray] = {}
    layer_policy_prefill_s: dict[int, float] = {}
    rerank_prefill_total = 0.0
    rerank_by_layer_total: dict[int, float] = {}
    prefill_evicted = 0
    t_pf_fwd = 0.0
    t_pf_post = 0.0
    chunk = max(1, int(prefill_chunk_size))
    attention_prefill_path_actual = "streaming_hook_per_layer"
    gini_sample: float | None = None
    delta_sample: float | None = None

    want_heads = _strategy_needs_head_attn(strategy)
    pf_batched = _batched_transfer_enabled() and not want_heads
    for layer_idx in range(n_layers):
        layer_scores: dict[int, np.ndarray] = {}
        layer_heads_t: dict[int, torch.Tensor] = {}
        # batched_transfer_v1 prefill staging: (t0, q_len, gpu_col_sum) per chunk.
        pf_chunk_cols: list[tuple[int, int, "torch.Tensor"]] = []
        per_layer_vnorm[layer_idx] = []
        layer_vnorm_current.clear()
        # Isolated cache: only this layer's KV grows during chunk forwards. Using the
        # global multi-layer cache after prior crops breaks causal-mask kv_len (5120 vs
        # 5119) because cropped layers no longer match absolute cache_position.
        fwd_cache = _SingleLayerMaskCache(layer_idx)

        for t0 in range(0, prompt_len, chunk):
            t1 = min(prompt_len, t0 + chunk)
            q_len = t1 - t0
            h_chunk = hidden_states[:, t0:t1]
            cache_pos = torch.arange(t0, t1, device=device, dtype=torch.long)
            if profile_dynamic:
                t_start = time.perf_counter()
            cur_layer = layer_idx

            def _prefill_attn_cb(li: int, att: torch.Tensor, *, _cur=cur_layer) -> None:
                if li != _cur:
                    return
                if want_heads:
                    # Stay on GPU across chunks; one D2H after the layer's chunk loop.
                    _accumulate_prefill_heads_torch(
                        layer_heads_t, li, _attn_heads_col_sum_torch(att)
                    )
                    return
                if pf_batched:
                    # Defer the D2H out of the forward loop; identical float64 numpy
                    # merge is replayed (in chunk order) after the layer completes.
                    pf_chunk_cols.append((t0, q_len, _attn_col_sum_gpu_tensor(att)))
                    return
                payload = _attn_col_sum_gpu(att)
                merged = _merge_prefill_attn_chunk(
                    layer_scores,
                    {li: payload},
                    t0=t0,
                    q_len=q_len,
                    want_heads=False,
                )
                layer_scores.clear()
                layer_scores.update(merged)

            h_out, fwd_cache = _forward_single_decoder_layer_attn(
                model,
                layer_idx,
                h_chunk,
                fwd_cache,
                cache_pos,
                cache_pos.unsqueeze(0),
                None,
                process_layer_attention=_prefill_attn_cb,
            )
            hidden_states[:, t0:t1] = h_out
            if profile_dynamic:
                t_pf_fwd += time.perf_counter() - t_start
                t_post = time.perf_counter()
            _extend_layer_vnorm_chunk(
                layer_vnorm_current=layer_vnorm_current,
                per_layer_vnorm=per_layer_vnorm,
                layer_idx=layer_idx,
                q_len=q_len,
                n_layers=n_layers,
            )
            if profile_dynamic:
                t_pf_post += time.perf_counter() - t_post

        if pf_batched and pf_chunk_cols:
            # Grouped D2H after the forward loop, then the identical numpy merge.
            for (ct0, cq, col_t) in pf_chunk_cols:
                payload = col_t.detach().cpu().numpy()
                merged = _merge_prefill_attn_chunk(
                    layer_scores,
                    {layer_idx: payload},
                    t0=ct0,
                    q_len=cq,
                    want_heads=False,
                )
                layer_scores.clear()
                layer_scores.update(merged)
            pf_chunk_cols.clear()

        if want_heads and layer_heads_t:
            for li, tens in layer_heads_t.items():
                layer_scores[int(li)] = tens.detach().float().cpu().numpy()
            layer_heads_t.clear()

        if layer_idx == 0 and gini_sample is None:
            gini_sample, delta_sample = _maybe_inject_adaptive_delta(
                delta_mode=delta_mode,
                prefill_scores=layer_scores,
                sink_size=sink_size,
                local_size=local_size,
                budget_tokens=budget_tokens,
                gini_lo=gini_lo,
                gini_hi=gini_hi,
                delta_hi=delta_hi,
                delta_lo=delta_lo,
                policies=policies,
            )

        t_init = time.perf_counter()
        li, keep = _prefill_init_one_layer(
            layer_idx=layer_idx,
            strategy=strategy,
            policies=policies,
            prefill_scores=layer_scores,
            per_layer_vnorm=per_layer_vnorm,
            token_ids_l0=token_ids_l0,
            idf_total_tokens=idf_total_tokens,
            idf_counts=idf_counts,
            alpha_l0=alpha,
            cache=fwd_cache,
            surf_by_layer=surf_by_layer,
            delta_mode=delta_mode,
        )
        layer_policy_prefill_s[li] = time.perf_counter() - t_init
        rerank_by_layer_total[li] = layer_policy_prefill_s[li]
        rerank_prefill_total += layer_policy_prefill_s[li]
        keep_by_layer[li] = keep
        if eviction_viz_collector is not None:
            eviction_viz_collector.record_layer(
                layer_idx=int(li),
                policy=policies[li],
                keep_mask=np.asarray(keep, dtype=bool),
                token_ids=full_prompt_token_ids,
                sink_size=sink_size,
                local_size=local_size,
                budget=budget_tokens,
            )
        prefill_evicted += _apply_keep_mask_to_cache(fwd_cache, {li: keep})
        _sync_policies_after_crop(policies, {li: keep})
        _copy_layer_cache_slot(cache, fwd_cache, li)

    _finalize_prefill_per_layer_aux(
        keep_by_layer=keep_by_layer,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        surf_by_layer=surf_by_layer,
    )

    if profile_dynamic:
        _cuda_sync()

    hidden_states = inner.norm(hidden_states)
    last_logits = model.lm_head(hidden_states)
    return PrefillPhaseResult(
        cache=cache,
        policies=policies,
        keep_by_layer=keep_by_layer,
        last_logits=last_logits,
        layer_policy_prefill_s=layer_policy_prefill_s,
        prefill_evicted=prefill_evicted,
        attention_prefill_path_actual=attention_prefill_path_actual,
        t_pf_fwd=t_pf_fwd,
        t_pf_post=t_pf_post,
        rerank_prefill_total=rerank_prefill_total,
        rerank_by_layer_total=rerank_by_layer_total,
        per_layer_vnorm=per_layer_vnorm,
        token_ids_l0=token_ids_l0,
        idf_total_tokens=idf_total_tokens,
        idf_counts=idf_counts,
        surf_by_layer=surf_by_layer,
        gini_sample=gini_sample,
        delta_sample=delta_sample,
    )


class _SingleLayerMaskCache(DynamicCache):
    """DynamicCache whose mask sizes follow ``active_layer_idx`` (Path A prefill)."""

    def __init__(self, active_layer_idx: int):
        super().__init__()
        self.active_layer_idx = int(active_layer_idx)

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]:
        _ = layer_idx
        query_length = int(cache_position.shape[0])
        past_seen = self.get_seq_length(self.active_layer_idx)
        return query_length + past_seen, 0


class _PerLayerMaskCache(DynamicCache):
    """Multi-layer cache whose mask sizes honor the requested ``layer_idx``.

    HF ``DynamicCache.get_mask_sizes`` ignores ``layer_idx`` and always reads layer 0.
    Pyramid + RankKV buffer can invert lengths across layers; decode must size the
    eager causal mask from the layer being forwarded.
    """

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]:
        query_length = int(cache_position.shape[0])
        past_seen = self.get_seq_length(int(layer_idx))
        return query_length + past_seen, 0


def _new_dynamic_cache(model) -> DynamicCache:
    inner = getattr(model, "model", None)
    config = getattr(inner, "config", None) if inner is not None else None
    if config is not None:
        try:
            return _PerLayerMaskCache(config=config)
        except TypeError:
            pass
    return _PerLayerMaskCache()


def _cache_num_layers(cache: DynamicCache) -> int:
    if hasattr(cache, "layers"):
        return len(cache.layers)
    if hasattr(cache, "key_cache") and cache.key_cache is not None:
        return len(cache.key_cache)
    return 0


def _cache_get_kv(cache: DynamicCache, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(cache, "layers"):
        layer = cache.layers[layer_idx]
        if layer.keys is None or layer.values is None:
            raise RuntimeError(f"cache layer {layer_idx} is not initialized")
        return layer.keys, layer.values
    if hasattr(cache, "key_cache") and cache.key_cache is not None:
        if layer_idx >= len(cache.key_cache):
            raise RuntimeError(f"cache layer {layer_idx} is not initialized")
        return cache.key_cache[layer_idx], cache.value_cache[layer_idx]
    raise RuntimeError("unsupported DynamicCache layout")


def _cache_set_kv(
    cache: DynamicCache, layer_idx: int, key: torch.Tensor, value: torch.Tensor
) -> None:
    if hasattr(cache, "layers"):
        cache.layers[layer_idx].keys = key
        cache.layers[layer_idx].values = value
        cache.layers[layer_idx].is_initialized = True
        return
    if hasattr(cache, "key_cache"):
        if cache.key_cache is None:
            cache.key_cache = []
            cache.value_cache = []
        while len(cache.key_cache) <= layer_idx:
            cache.key_cache.append(torch.tensor([]))
            cache.value_cache.append(torch.tensor([]))
        cache.key_cache[layer_idx] = key
        cache.value_cache[layer_idx] = value
        return
    raise RuntimeError("unsupported DynamicCache layout")


def _cache_seq_len(cache: DynamicCache, layer_idx: int) -> int:
    key, _ = _cache_get_kv(cache, layer_idx)
    return int(key.shape[2])


def _apply_keep_mask_to_cache(cache: DynamicCache, keep_by_layer: dict[int, np.ndarray]) -> int:
    evicted_total = 0
    for layer_idx, keep_mask in keep_by_layer.items():
        if layer_idx >= _cache_num_layers(cache):
            continue
        keep_mask = np.asarray(keep_mask, dtype=bool)
        key, value = _cache_get_kv(cache, layer_idx)
        seq_len = int(key.shape[2])
        if keep_mask.shape[0] != seq_len:
            # best-effort truncate/pad if policy/cache drift happened unexpectedly
            m = min(keep_mask.shape[0], seq_len)
            keep_mask = keep_mask[:m]
            if m < seq_len:
                pad = np.ones(seq_len - m, dtype=bool)
                keep_mask = np.concatenate([keep_mask, pad], axis=0)
        if keep_mask.all():
            continue
        keep_idx = np.where(keep_mask)[0]
        evicted_total += seq_len - int(len(keep_idx))
        idx_t = torch.as_tensor(keep_idx, device=key.device, dtype=torch.long)
        _cache_set_kv(
            cache,
            layer_idx,
            key.index_select(2, idx_t),
            value.index_select(2, idx_t),
        )
    return evicted_total


def _sync_policies_after_crop(policies: dict[int, object], keep_by_layer: dict[int, np.ndarray]) -> None:
    for layer_idx, keep_mask in keep_by_layer.items():
        pol = policies.get(layer_idx)
        if pol is None:
            continue
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if keep_mask.size == 0 or bool(keep_mask.all()):
            continue
        heads = getattr(pol, "cumulative_heads", None)
        if heads is not None:
            heads = np.asarray(heads, dtype=float)
            if heads.ndim == 2 and heads.shape[1] == len(keep_mask):
                pol.cumulative_heads = heads[:, keep_mask]
        heads_t = getattr(pol, "cumulative_heads_t", None)
        if heads_t is not None and hasattr(heads_t, "shape"):
            if int(heads_t.shape[1]) == len(keep_mask):
                import torch

                idx = torch.as_tensor(
                    np.flatnonzero(keep_mask), device=heads_t.device, dtype=torch.long
                )
                pol.cumulative_heads_t = heads_t.index_select(1, idx)
                # Keep numpy mirror in sync when present.
                if getattr(pol, "cumulative_heads", None) is not None:
                    pol.cumulative_heads = pol.cumulative_heads_t.detach().float().cpu().numpy()
        last_s = getattr(pol, "last_s_ada", None)
        if last_s is not None and len(np.asarray(last_s)) == len(keep_mask):
            pol.last_s_ada = np.asarray(last_s, dtype=float)[keep_mask]
        # AdaSnapRankKVPolicy proxies cumulative to inner; also sync inner aux scores.
        targets = [pol]
        inner = getattr(pol, "inner", None)
        if inner is not None and inner is not pol:
            targets.append(inner)
        for target in targets:
            if getattr(target, "cumulative", None) is not None and len(target.cumulative) == len(
                keep_mask
            ):
                target.cumulative = np.asarray(target.cumulative, dtype=float)[keep_mask]
            for attr in ("value_scores", "surf_scores", "risk_scores"):
                arr = getattr(target, attr, None)
                if arr is not None and len(arr) == len(keep_mask):
                    setattr(target, attr, np.asarray(arr, dtype=float)[keep_mask])
            if hasattr(target, "keep_mask"):
                target.keep_mask = np.ones(int(keep_mask.sum()), dtype=bool)
        if not hasattr(pol, "inner"):
            pol.keep_mask = np.ones(int(keep_mask.sum()), dtype=bool)


def _sync_aux_after_crop(
    *,
    keep_by_layer: dict[int, np.ndarray],
    per_layer_vnorm: dict[int, list[float]],
    token_ids_l0: list[int],
    surf_by_layer: dict[int, list[float]] | None = None,
) -> None:
    for layer_idx, keep_mask in keep_by_layer.items():
        keep_mask = np.asarray(keep_mask, dtype=bool)
        if keep_mask.size == 0 or bool(keep_mask.all()):
            continue
        v = per_layer_vnorm.get(layer_idx, None)
        if v is not None and len(v) == len(keep_mask):
            per_layer_vnorm[layer_idx] = list(np.asarray(v, dtype=float)[keep_mask])
        if surf_by_layer is not None:
            s = surf_by_layer.get(layer_idx, None)
            if s is not None and len(s) == len(keep_mask):
                surf_by_layer[layer_idx] = list(np.asarray(s, dtype=float)[keep_mask])
    l0_keep = keep_by_layer.get(0, None)
    if l0_keep is not None:
        l0_arr = np.asarray(l0_keep, dtype=bool)
        if (
            l0_arr.size > 0
            and not bool(l0_arr.all())
            and len(token_ids_l0) == len(l0_arr)
        ):
            token_arr = np.asarray(token_ids_l0, dtype=np.int64)
            token_ids_l0[:] = token_arr[l0_arr].tolist()


def _build_surf_by_layer(
    *,
    n_layers: int,
    token_ids: list[int],
    idf_total_tokens: int,
    idf_counts: dict[int, int],
) -> dict[int, list[float]]:
    surf = build_surface_carrier_signal(token_ids, idf_total_tokens, idf_counts)
    vals = [float(x) for x in np.asarray(surf, dtype=float).tolist()]
    return {i: list(vals) for i in range(n_layers)}


def _build_idf_signal(token_ids: list[int], total_tokens: int, counts: dict[int, int]) -> np.ndarray:
    if not token_ids:
        return np.array([], dtype=float)
    t = max(int(total_tokens), 1)
    vals = np.array(
        [np.log(t / max(1, int(counts.get(int(tok), 0)))) for tok in token_ids],
        dtype=float,
    )
    return minmax_norm(vals)


def _build_rankkv_values_lazy(
    *,
    layer_idx: int,
    per_layer_vnorm: dict[int, list[float]],
    token_ids_l0: list[int],
    idf_total_tokens: int,
    idf_counts: dict[int, int],
    alpha_l0: float,
) -> tuple[np.ndarray, str]:
    vnorm = minmax_norm(np.asarray(per_layer_vnorm.get(layer_idx, []), dtype=float))
    if layer_idx != 0:
        return vnorm, "vnorm_only"
    idf_signal = _build_idf_signal(token_ids_l0, idf_total_tokens, idf_counts)
    att_len = min(len(idf_signal), len(vnorm))
    if att_len == 0:
        return np.array([], dtype=float), "mix_l0_lazy"
    value = alpha_l0 * idf_signal[:att_len] + (1.0 - alpha_l0) * vnorm[:att_len]
    return minmax_norm(value), "mix_l0_lazy"


def _resolve_dynamic_alias(strategy: str) -> str:
    aliases = {
        "h2o_dynamic_real_per_layer": "h2o_dynamic_per_layer",
        "h2o_matched": "h2o_matched_dynamic_per_layer",
        "h2o_matched_dynamic": "h2o_matched_dynamic_per_layer",
        "rankkv_dynamic_real_per_layer": "rankkv_dynamic_per_layer",
        "rankkv_freq_dynamic": "rankkv_freq_dynamic_per_layer",
        "rankkv_freq_dynamic_real": "rankkv_freq_dynamic_per_layer",
        "rankkv_freq_dynamic_real_per_layer": "rankkv_freq_dynamic_per_layer",
        "random_dynamic_real_per_layer": "random_dynamic_per_layer",
        "h2o_dynamic_real": "h2o_dynamic_per_layer",
        "rankkv_dynamic_real": "rankkv_dynamic_per_layer",
        "random_dynamic_real": "random_dynamic_per_layer",
        "v2o_dynamic": "v2o_dynamic_per_layer",
        "v2o_dynamic_real": "v2o_dynamic_per_layer",
        "v2o_dynamic_real_per_layer": "v2o_dynamic_per_layer",
        "rankkv_value_dynamic": "rankkv_value_dynamic_per_layer",
        "rankkv_value_dynamic_real": "rankkv_value_dynamic_per_layer",
        "rankkv_value_dynamic_real_per_layer": "rankkv_value_dynamic_per_layer",
        "marginal_vfill_dynamic": "marginal_vfill_dynamic_per_layer",
        "marginal_vfill_dynamic_real": "marginal_vfill_dynamic_per_layer",
        "marginal_vfill_dynamic_real_per_layer": "marginal_vfill_dynamic_per_layer",
        "pyramidkv_dynamic": "pyramidkv_dynamic_per_layer",
        "pyramidkv_dynamic_real": "pyramidkv_dynamic_per_layer",
        "pyramidkv_dynamic_real_per_layer": "pyramidkv_dynamic_per_layer",
        "pyramid_rankkv_dynamic": "pyramid_rankkv_dynamic_per_layer",
        "pyramid_rankkv_dynamic_real": "pyramid_rankkv_dynamic_per_layer",
        "pyramid_rankkv_dynamic_real_per_layer": "pyramid_rankkv_dynamic_per_layer",
        "snapkv_dynamic": "snapkv_dynamic_per_layer",
        "snapkv_dynamic_real": "snapkv_dynamic_per_layer",
        "snapkv_dynamic_real_per_layer": "snapkv_dynamic_per_layer",
        "snap_rankkv_dynamic": "snap_rankkv_dynamic_per_layer",
        "snap_rankkv_dynamic_real": "snap_rankkv_dynamic_per_layer",
        "snap_rankkv_dynamic_real_per_layer": "snap_rankkv_dynamic_per_layer",
        "ada_snapkv_dynamic": "ada_snapkv_dynamic_per_layer",
        "ada_snapkv_dynamic_real": "ada_snapkv_dynamic_per_layer",
        "ada_snapkv_dynamic_real_per_layer": "ada_snapkv_dynamic_per_layer",
        "ada_snap_rankkv_dynamic": "ada_snap_rankkv_dynamic_per_layer",
        "ada_snap_rankkv_dynamic_real": "ada_snap_rankkv_dynamic_per_layer",
        "ada_snap_rankkv_dynamic_real_per_layer": "ada_snap_rankkv_dynamic_per_layer",
    }
    return aliases.get(strategy, strategy)


def _collect_rankkv_layer_stats(
    policies: dict[int, object],
    keep_by_layer: dict[int, np.ndarray],
    event_idx: int,
    layer_policy_time_s: dict[int, float] | None = None,
) -> dict | None:
    rows = []
    ndcgs = []
    mu_stars = []
    iters = []
    swaps = []
    pools = []
    keep_ginis = []
    border_rhos = []
    w_ratios = []
    set_ndcgs = []
    keep_divs = []
    swap_yields = []
    delta_layers = []
    pareto_candidate_counts = []
    pareto_frontier_counts = []
    pareto_feasible_counts = []
    pareto_value_gains = []
    pareto_attention_distortions = []
    ep_fracs = []
    gate_offs = []
    br_lambda_effs = []
    br_regimes = []
    br_g_maxs = []
    br_g_tildes = []
    br_d_tildes = []
    violations = 0
    per_layer_time: list[float] = []
    for layer_idx in sorted(keep_by_layer):
        pol = policies.get(layer_idx)
        stats = getattr(pol, "last_select_stats", None)
        if not stats:
            continue
        ndcg = float(stats.get("ndcg_final", 1.0))
        mu_star = float(stats.get("mu_star", 0.0))
        bi = int(stats.get("bisect_iters", 0))
        sw = int(stats.get("swap_count", 0))
        ps = int(stats.get("pool_size", 0))
        kg = float(stats.get("keep_gini", 0.0))
        br = float(stats.get("border_rho", 0.0))
        wr = float(stats.get("w_ratio", 0.0))
        snd = float(stats.get("set_ndcg", ndcg))
        sy = float(stats.get("swap_yield", stats.get("swap_ratio", 0.0)))
        kd = float(stats.get("keep_div", 0.0))
        dl = float(stats.get("delta_layer", 0.0))
        pcc = int(stats.get("pareto_candidate_count", 0))
        pfc = int(stats.get("pareto_frontier_count", 0))
        pfe = int(stats.get("pareto_feasible_count", 0))
        pvg = float(stats.get("pareto_value_gain", 0.0))
        pad = float(stats.get("pareto_attention_distortion", 0.0))
        epf = float(stats.get("evict_above_keep_vmean_frac", 0.0))
        goff = 1.0 if str(stats.get("branch", "")) == "evict_gate_off" else 0.0
        br_le = stats.get("br_lambda_effective", stats.get("br_lambda"))
        br_reg = stats.get("br_gini_regime")
        br_gmax = stats.get("br_g_max")
        br_gt = stats.get("br_g_tilde")
        br_dt = stats.get("br_d_tilde")
        violations += int(bool(stats.get("ndcg_violation_flag", False)))
        ndcgs.append(ndcg)
        mu_stars.append(mu_star)
        iters.append(bi)
        swaps.append(sw)
        pools.append(ps)
        keep_ginis.append(kg)
        border_rhos.append(br)
        w_ratios.append(wr)
        set_ndcgs.append(snd)
        keep_divs.append(kd)
        swap_yields.append(sy)
        if br_le is not None:
            br_lambda_effs.append(float(br_le))
        if br_reg is not None:
            br_regimes.append(str(br_reg))
        if br_gmax is not None:
            br_g_maxs.append(float(br_gmax))
        if br_gt is not None:
            br_g_tildes.append(float(br_gt))
        if br_dt is not None:
            br_d_tildes.append(float(br_dt))
        if stats.get("delta_layer") is not None:
            delta_layers.append(dl)
        pareto_candidate_counts.append(pcc)
        pareto_frontier_counts.append(pfc)
        pareto_feasible_counts.append(pfe)
        pareto_value_gains.append(pvg)
        pareto_attention_distortions.append(pad)
        ep_fracs.append(epf)
        gate_offs.append(goff)
        rows.append(
            {
                "layer_idx": int(layer_idx),
                "ndcg_final": ndcg,
                "mu_star": mu_star,
                "bisect_iters": bi,
                "expand_steps": int(stats.get("expand_steps", 0)),
                "ndcg_violation_flag": bool(stats.get("ndcg_violation_flag", False)),
                "branch": str(stats.get("branch", "")),
                "freq_gamma": stats.get("freq_gamma", None),
                "value_mode": str(stats.get("value_mode", "")),
                "alpha_l0": stats.get("alpha_l0", None),
                "ndcg_mode": str(stats.get("ndcg_mode", "set")),
                "swap_count": sw,
                "pool_size": ps,
                "swap_ratio": float(stats.get("swap_ratio", 0.0)),
                "keep_gini": kg,
                "border_rho": br,
                "k_mid": int(stats.get("k_mid", 0)),
                "w_ratio": wr,
                "set_ndcg": snd,
                "swap_yield": sy,
                "keep_div": kd,
                "delta_layer": dl,
                "pareto_candidate_count": pcc,
                "pareto_frontier_count": pfc,
                "pareto_feasible_count": pfe,
                "pareto_value_gain": pvg,
                "pareto_attention_distortion": pad,
                "pareto_swap_cap": stats.get("pareto_swap_cap", None),
                "pareto_min_ndcg": stats.get("pareto_min_ndcg", None),
                "pareto_selected_frontier": bool(
                    stats.get("pareto_selected_frontier", False)
                ),
                "evict_above_keep_vmean_frac": epf,
                "evict_gate_off": bool(goff),
                "br_pure_h2o": bool(stats.get("br_pure_h2o", False)),
                "br_delta_selected": stats.get("br_delta_selected", None),
                "br_lambda_effective": (
                    float(br_le) if br_le is not None else None
                ),
                "br_gini_regime": br_reg,
                "br_g_max": (float(br_gmax) if br_gmax is not None else None),
                "br_g_tilde": (float(br_gt) if br_gt is not None else None),
                "br_d_tilde": (float(br_dt) if br_dt is not None else None),
                "rerank_time_s": (
                    float(layer_policy_time_s.get(layer_idx, 0.0))
                    if layer_policy_time_s is not None
                    else None
                ),
            }
        )
        if layer_policy_time_s is not None:
            per_layer_time.append(float(layer_policy_time_s.get(layer_idx, 0.0)))
    if not rows:
        return None
    swap_arr = np.asarray(swaps, dtype=float) if swaps else np.array([0.0])
    pool_arr = np.asarray(pools, dtype=float) if pools else np.array([0.0])
    swap_ratio_mean = float(np.mean(swaps) / np.mean(pools)) if np.mean(pools) > 0 else 0.0
    return {
        "event_idx": int(event_idx),
        "per_layer": rows,
        "ndcg_mean": float(np.mean(ndcgs)),
        "ndcg_min": float(np.min(ndcgs)),
        "mu_star_mean": float(np.mean(mu_stars)),
        "mu_star_min": float(np.min(mu_stars)),
        "rerank_iters_mean": float(np.mean(iters)),
        "rerank_iters_min": int(np.min(iters)),
        "ndcg_violation_count": int(violations),
        "swap_count_mean": float(np.mean(swap_arr)),
        "swap_count_min": int(np.min(swap_arr)),
        "swap_count_max": int(np.max(swap_arr)),
        "pool_size_mean": float(np.mean(pool_arr)),
        "keep_gini_mean": float(np.mean(keep_ginis)) if keep_ginis else 0.0,
        "border_rho_mean": float(np.mean(border_rhos)) if border_rhos else 0.0,
        "w_ratio_mean": float(np.mean(w_ratios)) if w_ratios else 0.0,
        "set_ndcg_mean": float(np.mean(set_ndcgs)) if set_ndcgs else 1.0,
        "keep_div_mean": float(np.mean(keep_divs)) if keep_divs else 0.0,
        "swap_yield_mean": float(np.mean(swap_yields)) if swap_yields else 0.0,
        "delta_layer_mean": float(np.mean(delta_layers)) if delta_layers else None,
        "pareto_candidate_count_mean": (
            float(np.mean(pareto_candidate_counts)) if pareto_candidate_counts else None
        ),
        "pareto_frontier_count_mean": (
            float(np.mean(pareto_frontier_counts)) if pareto_frontier_counts else None
        ),
        "pareto_feasible_count_mean": (
            float(np.mean(pareto_feasible_counts)) if pareto_feasible_counts else None
        ),
        "pareto_value_gain_mean": (
            float(np.mean(pareto_value_gains)) if pareto_value_gains else None
        ),
        "pareto_attention_distortion_mean": (
            float(np.mean(pareto_attention_distortions))
            if pareto_attention_distortions
            else None
        ),
        "evict_above_keep_vmean_frac_mean": float(np.mean(ep_fracs)) if ep_fracs else None,
        "evict_gate_off_frac": float(np.mean(gate_offs)) if gate_offs else None,
        "br_lambda_effective_mean": (
            float(np.mean(br_lambda_effs)) if br_lambda_effs else None
        ),
        "br_gini_attack_frac": (
            float(sum(1 for r in br_regimes if r == "attack") / len(br_regimes))
            if br_regimes
            else None
        ),
        "br_gini_safe_frac": (
            float(sum(1 for r in br_regimes if r == "safe") / len(br_regimes))
            if br_regimes
            else None
        ),
        "br_g_max_mean": (float(np.mean(br_g_maxs)) if br_g_maxs else None),
        "br_g_tilde_mean": (float(np.mean(br_g_tildes)) if br_g_tildes else None),
        "br_d_tilde_mean": (float(np.mean(br_d_tildes)) if br_d_tildes else None),
        "swap_ratio_mean": float(swap_ratio_mean),
        "br_pure_h2o_all": bool(
            rows
            and all(
                bool(r.get("br_pure_h2o"))
                or (
                    float(r.get("keep_div", 0.0)) <= 1e-12
                    and float(r.get("mu_star", 0.0)) <= 1e-12
                )
                for r in rows
            )
        ),
        "rerank_policy_total_s": float(np.sum(per_layer_time)) if per_layer_time else None,
        "rerank_policy_mean_s": float(np.mean(per_layer_time)) if per_layer_time else None,
    }


def _rankkv_event_diagnostic_fields(
    rankkv_events: list[dict],
) -> dict[str, float | int | str | None]:
    """Pack prefill/decode RankKV event aggregates for ``DynamicRunStats``.

    Prefill-only early returns must use this; otherwise ``keep_div_*`` /
    Pareto audit columns stay empty and dose gates falsely refuse EVAL.
    """
    if not rankkv_events:
        return {
            "ndcg_mean_after_eviction": None,
            "ndcg_min_after_eviction": None,
            "ndcg_prefill_event": None,
            "ndcg_prefill_event_min": None,
            "mu_star_mean": None,
            "mu_star_min": None,
            "rerank_iters_mean": None,
            "rerank_iters_min": None,
            "ndcg_violation_count": 0,
            "swap_count_mean": None,
            "swap_count_min": None,
            "swap_count_max": None,
            "swap_ratio_mean": None,
            "swap_count_prefill_mean": None,
            "swap_count_prefill_max": None,
            "swap_ratio_prefill_mean": None,
            "pool_size_mean": None,
            "keep_gini_mean": None,
            "keep_gini_prefill_mean": None,
            "rho_sample": None,
            "rho_prefill_mean": None,
            "w_ratio_mean": None,
            "w_ratio_prefill_mean": None,
            "set_ndcg_mean": None,
            "set_ndcg_prefill_mean": None,
            "keep_div_mean": None,
            "keep_div_prefill_mean": None,
            "swap_yield_mean": None,
            "swap_yield_prefill_mean": None,
            "delta_layer_mean": None,
            "delta_layer_prefill_mean": None,
            "pareto_candidate_count_mean": None,
            "pareto_candidate_count_prefill_mean": None,
            "pareto_frontier_count_mean": None,
            "pareto_frontier_count_prefill_mean": None,
            "pareto_feasible_count_mean": None,
            "pareto_feasible_count_prefill_mean": None,
            "pareto_value_gain_mean": None,
            "pareto_value_gain_prefill_mean": None,
            "pareto_attention_distortion_mean": None,
            "pareto_attention_distortion_prefill_mean": None,
            "evict_above_keep_vmean_frac_mean": None,
            "evict_gate_off_frac": None,
            "eviction_layer_stats_json": "[]",
        }
    ev0 = rankkv_events[0]
    ndcg_vals = [float(e["ndcg_mean"]) for e in rankkv_events]
    ndcg_mins = [float(e["ndcg_min"]) for e in rankkv_events]
    mu_means = [float(e["mu_star_mean"]) for e in rankkv_events]
    mu_mins = [float(e["mu_star_min"]) for e in rankkv_events]
    iter_means = [float(e["rerank_iters_mean"]) for e in rankkv_events]
    iter_mins = [int(e["rerank_iters_min"]) for e in rankkv_events]
    violation_counts = [int(e["ndcg_violation_count"]) for e in rankkv_events]
    swap_means = [float(e.get("swap_count_mean", 0.0)) for e in rankkv_events]
    swap_mins = [int(e.get("swap_count_min", 0)) for e in rankkv_events]
    swap_maxs = [int(e.get("swap_count_max", 0)) for e in rankkv_events]
    swap_ratio_means = [float(e.get("swap_ratio_mean", 0.0)) for e in rankkv_events]
    pool_means = [float(e.get("pool_size_mean", 0.0)) for e in rankkv_events]
    keep_gini_means = [float(e.get("keep_gini_mean", 0.0)) for e in rankkv_events]
    border_rho_means = [float(e.get("border_rho_mean", 0.0)) for e in rankkv_events]
    w_ratio_means = [float(e.get("w_ratio_mean", 0.0)) for e in rankkv_events]
    set_ndcg_means = [float(e.get("set_ndcg_mean", 1.0)) for e in rankkv_events]
    keep_div_means = [float(e.get("keep_div_mean", 0.0)) for e in rankkv_events]
    swap_yield_means = [float(e.get("swap_yield_mean", 0.0)) for e in rankkv_events]
    delta_layer_means = [
        float(e["delta_layer_mean"])
        for e in rankkv_events
        if e.get("delta_layer_mean") is not None
    ]
    pareto_candidate_count_means = [
        float(e["pareto_candidate_count_mean"])
        for e in rankkv_events
        if e.get("pareto_candidate_count_mean") is not None
    ]
    pareto_frontier_count_means = [
        float(e["pareto_frontier_count_mean"])
        for e in rankkv_events
        if e.get("pareto_frontier_count_mean") is not None
    ]
    pareto_feasible_count_means = [
        float(e["pareto_feasible_count_mean"])
        for e in rankkv_events
        if e.get("pareto_feasible_count_mean") is not None
    ]
    pareto_value_gain_means = [
        float(e["pareto_value_gain_mean"])
        for e in rankkv_events
        if e.get("pareto_value_gain_mean") is not None
    ]
    pareto_attention_distortion_means = [
        float(e["pareto_attention_distortion_mean"])
        for e in rankkv_events
        if e.get("pareto_attention_distortion_mean") is not None
    ]
    ep_frac_means = [
        float(e["evict_above_keep_vmean_frac_mean"])
        for e in rankkv_events
        if e.get("evict_above_keep_vmean_frac_mean") is not None
    ]
    gate_off_fracs = [
        float(e["evict_gate_off_frac"])
        for e in rankkv_events
        if e.get("evict_gate_off_frac") is not None
    ]
    return {
        "ndcg_mean_after_eviction": float(np.mean(ndcg_vals)),
        "ndcg_min_after_eviction": float(np.min(ndcg_mins)),
        "ndcg_prefill_event": float(ev0["ndcg_mean"]),
        "ndcg_prefill_event_min": float(ev0["ndcg_min"]),
        "mu_star_mean": float(np.mean(mu_means)),
        "mu_star_min": float(np.min(mu_mins)),
        "rerank_iters_mean": float(np.mean(iter_means)),
        "rerank_iters_min": int(np.min(iter_mins)),
        "ndcg_violation_count": int(sum(violation_counts)),
        "swap_count_mean": float(np.mean(swap_means)),
        "swap_count_min": int(np.min(swap_mins)),
        "swap_count_max": int(np.max(swap_maxs)),
        "swap_ratio_mean": float(np.mean(swap_ratio_means)),
        "swap_count_prefill_mean": float(ev0.get("swap_count_mean", 0.0)),
        "swap_count_prefill_max": int(ev0.get("swap_count_max", 0)),
        "swap_ratio_prefill_mean": float(ev0.get("swap_ratio_mean", 0.0)),
        "pool_size_mean": float(np.mean(pool_means)),
        "keep_gini_mean": float(np.mean(keep_gini_means)),
        "keep_gini_prefill_mean": float(ev0.get("keep_gini_mean", 0.0)),
        "rho_sample": float(np.mean(border_rho_means)),
        "rho_prefill_mean": float(ev0.get("border_rho_mean", 0.0)),
        "w_ratio_mean": float(np.mean(w_ratio_means)),
        "w_ratio_prefill_mean": float(ev0.get("w_ratio_mean", 0.0)),
        "set_ndcg_mean": float(np.mean(set_ndcg_means)),
        "set_ndcg_prefill_mean": float(ev0.get("set_ndcg_mean", 1.0)),
        "keep_div_mean": float(np.mean(keep_div_means)),
        "keep_div_prefill_mean": float(ev0.get("keep_div_mean", 0.0)),
        "swap_yield_mean": float(np.mean(swap_yield_means)),
        "swap_yield_prefill_mean": float(ev0.get("swap_yield_mean", 0.0)),
        "delta_layer_mean": (
            float(np.mean(delta_layer_means)) if delta_layer_means else None
        ),
        "delta_layer_prefill_mean": (
            float(ev0["delta_layer_mean"])
            if ev0.get("delta_layer_mean") is not None
            else None
        ),
        "pareto_candidate_count_mean": (
            float(np.mean(pareto_candidate_count_means))
            if pareto_candidate_count_means
            else None
        ),
        "pareto_candidate_count_prefill_mean": (
            float(ev0["pareto_candidate_count_mean"])
            if ev0.get("pareto_candidate_count_mean") is not None
            else None
        ),
        "pareto_frontier_count_mean": (
            float(np.mean(pareto_frontier_count_means))
            if pareto_frontier_count_means
            else None
        ),
        "pareto_frontier_count_prefill_mean": (
            float(ev0["pareto_frontier_count_mean"])
            if ev0.get("pareto_frontier_count_mean") is not None
            else None
        ),
        "pareto_feasible_count_mean": (
            float(np.mean(pareto_feasible_count_means))
            if pareto_feasible_count_means
            else None
        ),
        "pareto_feasible_count_prefill_mean": (
            float(ev0["pareto_feasible_count_mean"])
            if ev0.get("pareto_feasible_count_mean") is not None
            else None
        ),
        "pareto_value_gain_mean": (
            float(np.mean(pareto_value_gain_means)) if pareto_value_gain_means else None
        ),
        "pareto_value_gain_prefill_mean": (
            float(ev0["pareto_value_gain_mean"])
            if ev0.get("pareto_value_gain_mean") is not None
            else None
        ),
        "pareto_attention_distortion_mean": (
            float(np.mean(pareto_attention_distortion_means))
            if pareto_attention_distortion_means
            else None
        ),
        "pareto_attention_distortion_prefill_mean": (
            float(ev0["pareto_attention_distortion_mean"])
            if ev0.get("pareto_attention_distortion_mean") is not None
            else None
        ),
        "evict_above_keep_vmean_frac_mean": (
            float(np.mean(ep_frac_means)) if ep_frac_means else None
        ),
        "evict_gate_off_frac": (
            float(np.mean(gate_off_fracs)) if gate_off_fracs else None
        ),
        "eviction_layer_stats_json": json.dumps(rankkv_events, ensure_ascii=False),
    }


def _cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _prefill_init_one_layer(
    *,
    layer_idx: int,
    strategy: str,
    policies: dict[int, object],
    prefill_scores: dict[int, np.ndarray],
    per_layer_vnorm: dict[int, list[float]],
    token_ids_l0: list[int],
    idf_total_tokens: int,
    idf_counts: dict[int, int],
    alpha_l0: float,
    cache: DynamicCache,
    surf_by_layer: dict[int, list[float]] | None = None,
    delta_mode: str = "fixed",
) -> tuple[int, np.ndarray]:
    pol = policies[layer_idx]
    att = prefill_scores.get(layer_idx)
    if att is None:
        seq = _cache_seq_len(cache, layer_idx)
        att = np.ones(seq, dtype=float)
    att_len = _attn_seq_len(att)
    if _strategy_uses_value_signal(strategy):
        v, value_mode = _build_rankkv_values_lazy(
            layer_idx=layer_idx,
            per_layer_vnorm=per_layer_vnorm,
            token_ids_l0=token_ids_l0,
            idf_total_tokens=idf_total_tokens,
            idf_counts=idf_counts,
            alpha_l0=alpha_l0,
        )
        if v.shape[0] != att_len:
            if v.shape[0] < att_len:
                pad = np.zeros(att_len - v.shape[0], dtype=float)
                v = np.concatenate([v, pad])
            else:
                v = v[:att_len]
        keep = pol.initialize(
            prefill_attn_per_key=att,
            v_override=v,
        )
        if getattr(pol, "last_select_stats", None) is None:
            pol.last_select_stats = {}
        pol.last_select_stats["value_mode"] = value_mode
        pol.last_select_stats["alpha_l0"] = alpha_l0
        return layer_idx, keep
    keep = pol.initialize(prefill_attn_per_key=att)
    return layer_idx, keep


def _serial_prefill_initialize(
    *,
    strategy: str,
    policies: dict[int, object],
    prefill_scores: dict[int, np.ndarray],
    per_layer_vnorm: dict[int, list[float]],
    token_ids_l0: list[int],
    idf_total_tokens: int,
    idf_counts: dict[int, int],
    alpha_l0: float,
    cache: DynamicCache,
    n_layers: int,
    surf_by_layer: dict[int, list[float]] | None = None,
    delta_mode: str = "fixed",
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    keep_by_layer: dict[int, np.ndarray] = {}
    layer_time_s: dict[int, float] = {}
    for layer_idx in range(n_layers):
        t0 = time.perf_counter()
        li, keep = _prefill_init_one_layer(
            layer_idx=layer_idx,
            strategy=strategy,
            policies=policies,
            prefill_scores=prefill_scores,
            per_layer_vnorm=per_layer_vnorm,
            token_ids_l0=token_ids_l0,
            idf_total_tokens=idf_total_tokens,
            idf_counts=idf_counts,
            alpha_l0=alpha_l0,
            cache=cache,
            surf_by_layer=surf_by_layer,
            delta_mode=delta_mode,
        )
        keep_by_layer[li] = keep
        layer_time_s[li] = time.perf_counter() - t0
    return keep_by_layer, layer_time_s


def _serial_decode_step_keep(
    *,
    strategy: str,
    policies: dict[int, object],
    attn_by_layer: dict[int, np.ndarray],
    per_layer_vnorm: dict[int, list[float]],
    token_ids_l0: list[int],
    idf_total_tokens: int,
    idf_counts: dict[int, int],
    alpha_l0: float,
    n_layers: int,
    surf_by_layer: dict[int, list[float]] | None = None,
    delta_mode: str = "fixed",
) -> tuple[dict[int, np.ndarray], dict[int, float]]:
    keep_by_layer: dict[int, np.ndarray] = {}
    layer_time_s: dict[int, float] = {}
    for layer_idx in range(n_layers):
        vec = attn_by_layer.get(layer_idx)
        if vec is None:
            continue
        pol = policies[layer_idx]
        vec_len = _attn_seq_len(vec)
        if _strategy_uses_value_signal(strategy) and (
            isinstance(pol, RankKVPolicy) or isinstance(pol, AdaSnapRankKVPolicy)
        ):
            # Lazy value construction: only refresh when this step may trigger selection.
            prev_len = int(pol.cumulative.shape[0]) if pol.cumulative is not None else 0
            kept_now = int(pol.keep_mask.sum()) if pol.keep_mask is not None else prev_len
            will_append = 1 if vec_len == prev_len + 1 else 0
            if kept_now + will_append > pol.B_max:
                values, value_mode = _build_rankkv_values_lazy(
                    layer_idx=layer_idx,
                    per_layer_vnorm=per_layer_vnorm,
                    token_ids_l0=token_ids_l0,
                    idf_total_tokens=idf_total_tokens,
                    idf_counts=idf_counts,
                    alpha_l0=alpha_l0,
                )
                if values.shape[0] != vec_len:
                    if values.shape[0] < vec_len:
                        values = np.concatenate(
                            [values, np.zeros(vec_len - values.shape[0], dtype=float)]
                        )
                    else:
                        values = values[:vec_len]
                clen = int(pol.cumulative.shape[0]) if pol.cumulative is not None else values.shape[0]
                if values.shape[0] != clen:
                    if values.shape[0] > clen:
                        values = values[:clen]
                    else:
                        values = np.concatenate(
                            [values, np.zeros(clen - values.shape[0], dtype=float)]
                        )
                pol.set_value_scores(values)
                if getattr(pol, "last_select_stats", None) is None:
                    pol.last_select_stats = {}
                pol.last_select_stats["value_mode"] = value_mode
                pol.last_select_stats["alpha_l0"] = alpha_l0
        t0 = time.perf_counter()
        keep_by_layer[layer_idx] = pol.step(vec)
        layer_time_s[layer_idx] = time.perf_counter() - t0
    return keep_by_layer, layer_time_s


def run_real_dynamic_generation(
    *,
    model,
    tokenizer,
    prompt: str,
    strategy: str,
    budget_ratio: float,
    overflow_ratio: float = 0.10,
    alpha: float = 0.7,
    delta: float = 0.9,
    sink_size: int = 4,
    local_size: int = 256,
    max_length: int = 4096,
    max_new_tokens: int = 128,
    seed: int = 42,
    profile_dynamic: bool = False,
    prefill_chunk_size: int = 1,
    freq_gamma: float = 0.0,
    prefill_eviction_schedule: PrefillEvictionSchedule = "per_layer",
    parity_snapshot_out: list[PrefillParitySnapshot] | None = None,
    ndcg_mode: str = "set",
    delta_mode: str = "fixed",
    gini_lo: float = 0.30,
    gini_hi: float = 0.70,
    delta_hi: float = 0.99,
    delta_lo: float = 0.85,
    g0: float = 1.0,
    g1: float = 0.8,
    window_p: float = 1.0,
    w_cap: float = 0.15,
    w_fixed: float | None = None,
    foam_alpha: float = 2.0,
    foam_w_cap: float = 0.20,
    foam_k_floor_ratio: float = 0.05,
    foam_kappa_gate: float = 0.0,
    foam_w_min: float = 0.0,
    foam_abstain_gini: float | None = None,
    pareto_min_ndcg: float = 0.85,
    pareto_swap_cap: float = 0.40,
    pareto_w_target: float | None = None,
    pareto_w_tol: float = 0.025,
    br_lambda: float = 1.0,
    br_min_keep_div: float = 0.0,
    br_lambda_safe: float = 1.0,
    br_lambda_attack: float = 0.5,
    br_gini_threshold: float = 0.28,
    br_delta_lattice: tuple[float, ...] | None = None,
    anchor_budget_ratio: float = 0.5,
    decode_guard: bool = False,
    decode_guard_tau: float = DEFAULT_REP4_TAU,
    decode_guard_tau_mode: str = "fixed",
    decode_guard_tau_beta: float = DEFAULT_DECODE_GUARD_TAU_BETA,
    decode_guard_tau_l_ref: int = DEFAULT_DECODE_GUARD_TAU_L_REF,
    decode_guard_tau_max: float = DEFAULT_DECODE_GUARD_TAU_MAX,
    decode_guard_window: int = 64,
    decode_guard_version: int = 1,
    adaptive_guard_version: int = 1,
    gini_bin_edges: tuple[float, ...] | None = None,
    delta_tiers: tuple[float, ...] | None = None,
    evict_gate_threshold: float | None = None,
    online_gini_scheduler=None,
    _skip_decode_fallback: bool = False,
    eviction_viz_collector: EvictionVizCollector | None = None,
    prefill_only: bool = False,
    parity_trace: bool = False,
) -> tuple[str, DynamicRunStats]:
    strategy = _resolve_dynamic_alias(strategy)
    _want_parity = _parity_trace_enabled(parity_trace)
    _parity_prefill_keep_hashes: dict[str, str] = {}
    _parity_decode_evictions: list[dict] = []
    _parity_cache_seq_lens: dict[str, int] = {}
    _parity_layer_select: dict[str, dict] = {}
    if strategy not in {
        "h2o_dynamic_per_layer",
        "h2o_matched_dynamic_per_layer",
        "pyramidkv_dynamic_per_layer",
        "pyramid_rankkv_dynamic_per_layer",
        "snapkv_dynamic_per_layer",
        "snap_rankkv_dynamic_per_layer",
        "ada_snapkv_dynamic_per_layer",
        "ada_snap_rankkv_dynamic_per_layer",
        "rankkv_dynamic_per_layer",
        "rankkv_freq_dynamic_per_layer",
        "v2o_dynamic_per_layer",
        "rankkv_value_dynamic_per_layer",
        "random_dynamic_per_layer",
        "marginal_vfill_dynamic_per_layer",
    }:
        raise ValueError(f"Unsupported real dynamic strategy: {strategy}")

    if gini_bin_edges is None and delta_mode == "adaptive_keep_gini_discrete":
        gini_bin_edges = load_gini_bin_edges(version=1)
    elif gini_bin_edges is None and delta_mode == "adaptive_keep_gini_discrete_v2":
        gini_bin_edges, delta_tiers = load_gini_bins_config(version=2)
    elif gini_bin_edges is None and delta_mode == "adaptive_keep_gini_discrete_v2_rev":
        # Same bins/tiers as G4; polarity inverted in RankKVPolicy.
        gini_bin_edges, delta_tiers = load_gini_bins_config(version=2)
    elif gini_bin_edges is None and delta_mode == "adaptive_keep_gini_discrete_v3":
        gini_bin_edges, delta_tiers = load_gini_bins_config(version=3)
    elif gini_bin_edges is None and delta_mode == "adaptive_keep_gini_discrete_v4":
        gini_bin_edges, delta_tiers = load_gini_bins_config(version=4)
    elif gini_bin_edges is None and delta_mode == "adaptive_keep_gini_discrete_v5":
        gini_bin_edges, delta_tiers = load_gini_bins_config(version=5)
    elif gini_bin_edges is None and delta_mode == "adaptive_keep_gini_discrete_d9":
        gini_bin_edges, delta_tiers = load_gini_bins_config(version="d9")
    elif gini_bin_edges is None and delta_mode == "adaptive_keep_entropy_discrete_v2":
        gini_bin_edges, delta_tiers = load_entropy_bins_config(version=2)
    elif gini_bin_edges is None and delta_mode == "adaptive_keep_entropy_discrete_v5":
        gini_bin_edges, delta_tiers = load_entropy_bins_config(version=5)
    elif gini_bin_edges is None and delta_mode == "adaptive_border_rho_discrete_v1":
        gini_bin_edges, delta_tiers = load_rho_bins_config()
    elif delta_mode == "adaptive_keep_gini_online_quantile_v1":
        # Absolute edges unused; retain G4 tiers only.
        if delta_tiers is None:
            delta_tiers = DELTA_TIERS_V2
        gini_bin_edges = None
    elif delta_mode in ONLINE_BAND_DELTA_MODES:
        if delta_tiers is None:
            delta_tiers = DELTA_TIERS_V2
        gini_bin_edges = None

    device = _model_input_device(model)
    enc = tokenizer(prompt, truncation=True, max_length=max_length, return_tensors="pt")
    prompt_ids = enc["input_ids"].to(device)
    prompt_len = int(prompt_ids.shape[1])
    if prompt_len == 0:
        return "", DynamicRunStats(
            prefill_tokens=0,
            budget_tokens=0,
            strategy=strategy,
            overflow_ratio=overflow_ratio,
            decode_steps=0,
            eviction_events=0,
            evicted_tokens_total=0,
            layer_parallel=False,
        )

    budget_tokens = max(1, int(prompt_len * budget_ratio))
    if budget_tokens <= sink_size + local_size:
        budget_tokens = sink_size + local_size + 1
    anchor_budget_tokens = max(1, int(prompt_len * anchor_budget_ratio))
    if anchor_budget_tokens <= sink_size + local_size:
        anchor_budget_tokens = sink_size + local_size + 1

    # Attention-only arms never read vnorm — skip the v_proj hook (semantic no-op,
    # large win on H2O / Full / Random / Ada-bare / Snap / Pyramid).
    if _strategy_uses_value_signal(strategy):
        hooks, layer_vnorm_current = _install_vnorm_hooks(model)
    else:
        hooks, layer_vnorm_current = [], {}
    n_layers = model.config.num_hidden_layers

    last_logits = None
    rankkv_events: list[dict] = []
    gini_sample: float | None = None
    delta_sample: float | None = None
    t_pf_fwd = 0.0
    t_pf_post = 0.0
    t_dec_fwd = 0.0
    t_dec_pol = 0.0
    t_dec_cache = 0.0
    rerank_prefill_total = 0.0
    rerank_decode_total = 0.0
    rerank_by_layer_total: dict[int, float] = {}
    attention_prefill_path_actual = (
        "streaming_hook" if _use_streaming_attention_path(model) else "output_attentions_tuple"
    )
    prefill_common = dict(
        model=model,
        prompt_ids=prompt_ids,
        prompt_len=prompt_len,
        n_layers=n_layers,
        strategy=strategy,
        budget_tokens=budget_tokens,
        sink_size=sink_size,
        local_size=local_size,
        overflow_ratio=overflow_ratio,
        delta=delta,
        seed=seed,
        freq_gamma=freq_gamma,
        alpha=alpha,
        prefill_chunk_size=prefill_chunk_size,
        profile_dynamic=profile_dynamic,
        layer_vnorm_current=layer_vnorm_current,
        ndcg_mode=ndcg_mode,
        delta_mode=delta_mode,
        gini_lo=gini_lo,
        gini_hi=gini_hi,
        delta_hi=delta_hi,
        delta_lo=delta_lo,
        g0=g0,
        g1=g1,
        window_p=window_p,
        w_cap=w_cap,
        w_fixed=w_fixed,
        foam_alpha=foam_alpha,
        foam_w_cap=foam_w_cap,
        foam_k_floor_ratio=foam_k_floor_ratio,
        foam_kappa_gate=foam_kappa_gate,
        foam_w_min=foam_w_min,
        foam_abstain_gini=foam_abstain_gini,
        pareto_min_ndcg=pareto_min_ndcg,
        pareto_swap_cap=pareto_swap_cap,
        pareto_w_target=pareto_w_target,
        pareto_w_tol=pareto_w_tol,
        br_lambda=br_lambda,
        br_min_keep_div=br_min_keep_div,
        br_lambda_safe=br_lambda_safe,
        br_lambda_attack=br_lambda_attack,
        br_gini_threshold=br_gini_threshold,
        br_delta_lattice=br_delta_lattice,
        anchor_budget_tokens=anchor_budget_tokens,
        gini_bin_edges=gini_bin_edges,
        delta_tiers=delta_tiers,
        evict_gate_threshold=evict_gate_threshold,
        eviction_viz_collector=eviction_viz_collector,
        online_gini_scheduler=online_gini_scheduler,
    )
    decode_fallback_triggered = False
    decode_fallback_step: int | None = None
    decode_guard_rep4_peak = 0.0
    decode_guard_phase = ""
    decode_guard_rep4_mid: float | None = None
    decode_guard_rep4_final: float | None = None
    decode_guard_tau_mid: float | None = None
    decode_guard_tau_final: float | None = None
    mid_check_at = max(1, int(max_new_tokens // 2))
    tau_check_kwargs = dict(
        tau_mode=decode_guard_tau_mode,
        tau_fixed=decode_guard_tau,
        tau_0=decode_guard_tau,
        l_ref=decode_guard_tau_l_ref,
        beta=decode_guard_tau_beta,
        tau_min=decode_guard_tau,
        tau_max=decode_guard_tau_max,
    )
    band_state: dict = {"sched": online_gini_scheduler, "closed": False, "begun": False}

    def _close_band_into(stats: DynamicRunStats | None = None) -> None:
        sched = band_state["sched"]
        if (
            not band_state["closed"]
            and band_state["begun"]
            and isinstance(sched, OnlineKeepGiniBandScheduler)
        ):
            sched.end_sample()
            band_state["closed"] = True
        if stats is not None:
            _apply_band_diag(stats, band_state["sched"])

    try:
        with torch.no_grad():
            if prefill_eviction_schedule == "per_layer":
                pf = _prefill_per_layer_early_crop(**prefill_common)
            else:
                pf = _prefill_batch_crop(**prefill_common)

            cache = pf.cache
            policies = pf.policies
            keep_by_layer = pf.keep_by_layer
            last_logits = pf.last_logits
            layer_policy_prefill_s = pf.layer_policy_prefill_s
            t_pf_fwd = pf.t_pf_fwd
            t_pf_post = pf.t_pf_post
            rerank_prefill_total = pf.rerank_prefill_total
            rerank_by_layer_total = dict(pf.rerank_by_layer_total)
            attention_prefill_path_actual = pf.attention_prefill_path_actual
            per_layer_vnorm = pf.per_layer_vnorm
            token_ids_l0 = pf.token_ids_l0
            idf_total_tokens = pf.idf_total_tokens
            idf_counts = pf.idf_counts
            surf_by_layer = pf.surf_by_layer
            gini_sample = pf.gini_sample
            delta_sample = pf.delta_sample
            resolved_band = _resolve_band_scheduler(band_state["sched"], policies)
            if resolved_band is not None:
                band_state["sched"] = resolved_band
                if _strategy_uses_rankkv_policy(strategy):
                    band_state["begun"] = True
                    resolved_band.end_prefill()

            if parity_snapshot_out is not None:
                parity_snapshot_out.append(
                    _prefill_parity_snapshot(
                        cache=cache,
                        policies=policies,
                        keep_by_layer=keep_by_layer,
                        last_logits=last_logits,
                    )
                )

            if _want_parity:
                _parity_prefill_keep_hashes = keep_masks_sha256_by_layer(keep_by_layer)
                _parity_cache_seq_lens = {
                    str(int(li)): int(_cache_seq_len(cache, li))
                    for li in range(_cache_num_layers(cache))
                }
                _parity_layer_select = _layer_select_stats_for_parity(
                    policies, keep_by_layer
                )

            eviction_events = 0
            evicted_tokens_total = 0
            if pf.prefill_evicted > 0:
                eviction_events += 1
                evicted_tokens_total += pf.prefill_evicted
                event_stats = _collect_rankkv_layer_stats(
                    policies,
                    keep_by_layer,
                    event_idx=eviction_events - 1,
                    layer_policy_time_s=layer_policy_prefill_s,
                )
                if event_stats is not None:
                    rankkv_events.append(event_stats)

            if prefill_only or max_new_tokens <= 0:
                # Must retain RankKV prefill diagnostics (keep_div / Pareto / NDCG).
                # Dropping them made CAL dose gates see empty keep_div and refuse EVAL.
                _prefill_only_stats = DynamicRunStats(
                    prefill_tokens=prompt_len,
                    budget_tokens=budget_tokens,
                    strategy=strategy,
                    overflow_ratio=overflow_ratio,
                    decode_steps=0,
                    eviction_events=eviction_events,
                    evicted_tokens_total=evicted_tokens_total,
                    ndcg_mode=str(ndcg_mode),
                    delta_mode=str(delta_mode),
                    gini_sample=(
                        float(gini_sample) if gini_sample is not None else None
                    ),
                    delta_sample=(
                        float(delta_sample) if delta_sample is not None else None
                    ),
                    adaptive_guard_version=int(adaptive_guard_version),
                    decode_guard_version=int(decode_guard_version) if decode_guard else 1,
                    layer_parallel=False,
                    profile_prefill_forward_s=(round(t_pf_fwd, 3) if profile_dynamic else None),
                    profile_prefill_post_s=(round(t_pf_post, 3) if profile_dynamic else None),
                    profile_decode_forward_s=None,
                    profile_decode_policy_s=None,
                    profile_decode_cache_s=None,
                    rerank_policy_total_s=round(rerank_prefill_total, 6),
                    rerank_policy_prefill_s=round(rerank_prefill_total, 6),
                    rerank_policy_decode_s=0.0,
                    rerank_policy_by_layer_json=json.dumps(
                        {str(k): round(v, 6) for k, v in sorted(rerank_by_layer_total.items())},
                        ensure_ascii=False,
                    ),
                    attention_prefill_path_actual=attention_prefill_path_actual,
                    prefill_eviction_schedule=prefill_eviction_schedule,
                    parity_trace=(
                        _assemble_parity_trace(
                            generated_token_ids=[],
                            prefill_keep_mask_sha256=_parity_prefill_keep_hashes,
                            decode_evictions=[],
                            cache_seq_lens_after_prefill=_parity_cache_seq_lens,
                            layer_select_stats=_parity_layer_select,
                            fallback_phase="",
                            fallback_step=None,
                            algorithm_fingerprint=frozen_algorithm_fingerprint(
                                budget_tokens=budget_tokens,
                                sink_size=sink_size,
                                local_size=local_size,
                                overflow_ratio=overflow_ratio,
                                ndcg_mode=ndcg_mode,
                                delta_mode=delta_mode,
                                decode_guard=decode_guard,
                                decode_guard_version=decode_guard_version,
                                adaptive_guard_version=adaptive_guard_version,
                                decode_guard_tau_mode=decode_guard_tau_mode,
                            ),
                        )
                        if _want_parity
                        else None
                    ),
                    **_rankkv_event_diagnostic_fields(rankkv_events),
                )
                _close_band_into(_prefill_only_stats)
                return "", _prefill_only_stats

            generated_ids = []
            if last_logits is None:
                _empty_logits_stats = DynamicRunStats(
                    prefill_tokens=prompt_len,
                    budget_tokens=budget_tokens,
                    strategy=strategy,
                    overflow_ratio=overflow_ratio,
                    decode_steps=0,
                    eviction_events=eviction_events,
                    evicted_tokens_total=evicted_tokens_total,
                    ndcg_mode=str(ndcg_mode),
                    delta_mode=str(delta_mode),
                    gini_sample=(
                        float(gini_sample) if gini_sample is not None else None
                    ),
                    delta_sample=(
                        float(delta_sample) if delta_sample is not None else None
                    ),
                    adaptive_guard_version=int(adaptive_guard_version),
                    decode_guard_version=int(decode_guard_version) if decode_guard else 1,
                    layer_parallel=False,
                    profile_prefill_forward_s=(round(t_pf_fwd, 3) if profile_dynamic else None),
                    profile_prefill_post_s=(round(t_pf_post, 3) if profile_dynamic else None),
                    profile_decode_forward_s=None,
                    profile_decode_policy_s=None,
                    profile_decode_cache_s=None,
                    rerank_policy_total_s=round(rerank_prefill_total, 6),
                    rerank_policy_prefill_s=round(rerank_prefill_total, 6),
                    rerank_policy_decode_s=0.0,
                    rerank_policy_by_layer_json=json.dumps(
                        {str(k): round(v, 6) for k, v in sorted(rerank_by_layer_total.items())},
                        ensure_ascii=False,
                    ),
                    attention_prefill_path_actual=attention_prefill_path_actual,
                    prefill_eviction_schedule=prefill_eviction_schedule,
                    **_rankkv_event_diagnostic_fields(rankkv_events),
                )
                _close_band_into(_empty_logits_stats)
                return "", _empty_logits_stats
            next_token = torch.argmax(last_logits[:, -1, :], dim=-1, keepdim=True)
            for _step in range(max_new_tokens):
                generated_ids.append(int(next_token.item()))
                if (
                    decode_guard
                    and strategy
                    in {
                        "rankkv_dynamic_per_layer",
                        "pyramid_rankkv_dynamic_per_layer",
                        "snap_rankkv_dynamic_per_layer",
                    }
                ):
                    step_1based = int(_step + 1)
                    if int(decode_guard_version) == 2:
                        if step_1based == mid_check_at:
                            partial_text = tokenizer.decode(
                                generated_ids, skip_special_tokens=True
                            )
                            rep4 = float(compute_repetition_stats(partial_text)["rep4"])
                            decode_guard_rep4_mid = rep4
                            decode_guard_rep4_peak = max(decode_guard_rep4_peak, rep4)
                            tau_eff = decode_guard_tau_at_check(
                                step_1based, **tau_check_kwargs
                            )
                            decode_guard_tau_mid = tau_eff
                            if rep4 > float(tau_eff):
                                decode_fallback_triggered = True
                                decode_fallback_step = step_1based
                                decode_guard_phase = "mid"
                                break
                    elif _step < int(decode_guard_window):
                        partial_text = tokenizer.decode(
                            generated_ids, skip_special_tokens=True
                        )
                        rep4 = float(compute_repetition_stats(partial_text)["rep4"])
                        decode_guard_rep4_peak = max(decode_guard_rep4_peak, rep4)
                        tau_eff = decode_guard_tau_at_check(
                            step_1based, **tau_check_kwargs
                        )
                        if rep4 > float(tau_eff):
                            decode_fallback_triggered = True
                            decode_fallback_step = step_1based
                            break
                new_tok = int(next_token.item())
                token_ids_l0.append(new_tok)
                idf_total_tokens += 1
                idf_counts[new_tok] = idf_counts.get(new_tok, 0) + 1
                if surf_by_layer is not None:
                    tok_surf = float(
                        build_surface_carrier_signal(
                            [new_tok], idf_total_tokens, idf_counts
                        )[0]
                    )
                    for _li in range(n_layers):
                        surf_by_layer.setdefault(_li, []).append(tok_surf)
                abs_pos = prompt_len + _step
                cache_pos = torch.tensor([abs_pos], device=device, dtype=torch.long)
                use_stream_dec = _use_streaming_attention_path(model)
                want_heads_dec = _strategy_needs_head_attn(strategy)
                attn_by_layer: dict[int, np.ndarray] = {}
                # batched_transfer_v1: defer the per-layer decode D2H for 1-D (non-head)
                # policies and flush once after the full forward. Bit-identical to the
                # legacy path (same GPU reduction, only the copy timing changes).
                dec_batched = _batched_transfer_enabled() and not want_heads_dec
                dec_reduce_t: dict[int, "torch.Tensor"] = {}
                if profile_dynamic:
                    t0 = time.perf_counter()
                if use_stream_dec:
                    if dec_batched:

                        def _dec_cb(layer_idx: int, att: torch.Tensor) -> None:
                            # identical reduction to _att_tensor_to_policy_input(non-heads),
                            # minus the trailing .cpu().numpy() (deferred to a grouped flush)
                            dec_reduce_t[layer_idx] = (
                                att.detach().float().mean(dim=1).squeeze(0).squeeze(0)
                            )

                    else:

                        def _dec_cb(layer_idx: int, att: torch.Tensor) -> None:
                            attn_by_layer[layer_idx] = _att_tensor_to_policy_input(
                                att, want_heads=want_heads_dec
                            )

                    logits_step, cache = _forward_causal_lm_streaming_layer_attentions(
                        model,
                        next_token,
                        cache,
                        cache_pos,
                        cache_pos.unsqueeze(0),
                        None,
                        process_layer_attention=_dec_cb,
                    )
                    if dec_batched:
                        attn_by_layer = _batched_vecs_to_numpy(dec_reduce_t)
                    outputs = SimpleNamespace(past_key_values=cache, logits=logits_step)
                else:
                    outputs = model(
                        input_ids=next_token,
                        past_key_values=cache,
                        cache_position=cache_pos,
                        position_ids=cache_pos.unsqueeze(0),
                        use_cache=True,
                        output_attentions=True,
                        return_dict=True,
                    )
                    if want_heads_dec:
                        attn_by_layer = {}
                        if outputs.attentions is not None:
                            for li, att in enumerate(outputs.attentions):
                                if att is None:
                                    continue
                                attn_by_layer[li] = _attn_heads_col_sum_torch(att)
                    else:
                        attn_by_layer = _attn_vec_per_layer(outputs.attentions)
                if profile_dynamic:
                    t_dec_fwd += time.perf_counter() - t0
                    t0 = time.perf_counter()
                cache = outputs.past_key_values
                last_logits = outputs.logits
                if hooks:
                    _flush_decode_vnorm(
                        layer_vnorm_current=layer_vnorm_current,
                        per_layer_vnorm=per_layer_vnorm,
                        n_layers=n_layers,
                    )
                else:
                    for layer_idx in range(n_layers):
                        per_layer_vnorm[layer_idx].append(0.0)
                step_evicted = 0
                keep_by_layer, layer_policy_decode_s = _serial_decode_step_keep(                    strategy=strategy,
                    policies=policies,
                    attn_by_layer=attn_by_layer,
                    per_layer_vnorm=per_layer_vnorm,
                    token_ids_l0=token_ids_l0,
                    idf_total_tokens=idf_total_tokens,
                    idf_counts=idf_counts,
                    alpha_l0=alpha,
                    n_layers=n_layers,
                    surf_by_layer=surf_by_layer,
                    delta_mode=delta_mode,
                )
                for layer_idx, sec in layer_policy_decode_s.items():
                    rerank_by_layer_total[layer_idx] = rerank_by_layer_total.get(layer_idx, 0.0) + float(sec)
                    rerank_decode_total += float(sec)
                if profile_dynamic:
                    t_dec_pol += time.perf_counter() - t0
                    t0 = time.perf_counter()
                if keep_by_layer:
                    step_evicted = _apply_keep_mask_to_cache(cache, keep_by_layer)
                    if step_evicted > 0:
                        _sync_policies_after_crop(policies, keep_by_layer)
                        _sync_aux_after_crop(
                            keep_by_layer=keep_by_layer,
                            per_layer_vnorm=per_layer_vnorm,
                            token_ids_l0=token_ids_l0,
                            surf_by_layer=surf_by_layer,
                        )
                if profile_dynamic:
                    t_dec_cache += time.perf_counter() - t0
                if step_evicted > 0:
                    eviction_events += 1
                    evicted_tokens_total += step_evicted
                    event_stats = _collect_rankkv_layer_stats(
                        policies,
                        keep_by_layer,
                        event_idx=eviction_events - 1,
                        layer_policy_time_s=layer_policy_decode_s,
                    )
                    if event_stats is not None:
                        rankkv_events.append(event_stats)
                    if _want_parity:
                        _parity_decode_evictions.append(
                            {
                                "step": int(_step + 1),
                                "generated_len": int(len(generated_ids)),
                                "keep_mask_sha256": keep_masks_sha256_by_layer(
                                    keep_by_layer
                                ),
                            }
                        )
                next_token = torch.argmax(last_logits[:, -1, :], dim=-1, keepdim=True)

    finally:
        if (
            not band_state["closed"]
            and band_state["begun"]
            and isinstance(band_state["sched"], OnlineKeepGiniBandScheduler)
        ):
            band_state["sched"].end_sample()
            band_state["closed"] = True
        for h in hooks:
            h.remove()
        try:
            del cache, outputs, last_logits, attn_by_layer
        except NameError:
            pass
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if (
        decode_guard
        and int(decode_guard_version) == 2
        and not decode_fallback_triggered
        and strategy == "rankkv_dynamic_per_layer"
        and generated_ids
    ):
        partial_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        rep4_final = float(compute_repetition_stats(partial_text)["rep4"])
        decode_guard_rep4_final = rep4_final
        decode_guard_rep4_peak = max(decode_guard_rep4_peak, rep4_final)
        end_len = max(1, len(generated_ids))
        tau_eff = decode_guard_tau_at_check(end_len, **tau_check_kwargs)
        decode_guard_tau_final = tau_eff
        if rep4_final > float(tau_eff):
            decode_fallback_triggered = True
            decode_fallback_step = len(generated_ids)
            decode_guard_phase = "end"

    text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    ndcg_vals = [float(e["ndcg_mean"]) for e in rankkv_events]
    ndcg_mins = [float(e["ndcg_min"]) for e in rankkv_events]
    # rankkv_events[0] is the prefill-compression event (appended before decode loop).
    ndcg_prefill_event = float(rankkv_events[0]["ndcg_mean"]) if rankkv_events else None
    ndcg_prefill_event_min = float(rankkv_events[0]["ndcg_min"]) if rankkv_events else None
    mu_means = [float(e["mu_star_mean"]) for e in rankkv_events]
    mu_mins = [float(e["mu_star_min"]) for e in rankkv_events]
    iter_means = [float(e["rerank_iters_mean"]) for e in rankkv_events]
    iter_mins = [int(e["rerank_iters_min"]) for e in rankkv_events]
    violation_counts = [int(e["ndcg_violation_count"]) for e in rankkv_events]
    swap_means = [float(e.get("swap_count_mean", 0.0)) for e in rankkv_events]
    swap_mins = [int(e.get("swap_count_min", 0)) for e in rankkv_events]
    swap_maxs = [int(e.get("swap_count_max", 0)) for e in rankkv_events]
    swap_ratio_means = [float(e.get("swap_ratio_mean", 0.0)) for e in rankkv_events]
    pool_means = [float(e.get("pool_size_mean", 0.0)) for e in rankkv_events]
    keep_gini_means = [float(e.get("keep_gini_mean", 0.0)) for e in rankkv_events]
    border_rho_means = [float(e.get("border_rho_mean", 0.0)) for e in rankkv_events]
    w_ratio_means = [float(e.get("w_ratio_mean", 0.0)) for e in rankkv_events]
    set_ndcg_means = [float(e.get("set_ndcg_mean", 1.0)) for e in rankkv_events]
    keep_div_means = [float(e.get("keep_div_mean", 0.0)) for e in rankkv_events]
    swap_yield_means = [float(e.get("swap_yield_mean", 0.0)) for e in rankkv_events]
    delta_layer_means = [
        float(e["delta_layer_mean"])
        for e in rankkv_events
        if e.get("delta_layer_mean") is not None
    ]
    pareto_candidate_count_means = [
        float(e["pareto_candidate_count_mean"])
        for e in rankkv_events
        if e.get("pareto_candidate_count_mean") is not None
    ]
    pareto_frontier_count_means = [
        float(e["pareto_frontier_count_mean"])
        for e in rankkv_events
        if e.get("pareto_frontier_count_mean") is not None
    ]
    pareto_feasible_count_means = [
        float(e["pareto_feasible_count_mean"])
        for e in rankkv_events
        if e.get("pareto_feasible_count_mean") is not None
    ]
    pareto_value_gain_means = [
        float(e["pareto_value_gain_mean"])
        for e in rankkv_events
        if e.get("pareto_value_gain_mean") is not None
    ]
    pareto_attention_distortion_means = [
        float(e["pareto_attention_distortion_mean"])
        for e in rankkv_events
        if e.get("pareto_attention_distortion_mean") is not None
    ]
    ep_frac_means = [
        float(e["evict_above_keep_vmean_frac_mean"])
        for e in rankkv_events
        if e.get("evict_above_keep_vmean_frac_mean") is not None
    ]
    gate_off_fracs = [
        float(e["evict_gate_off_frac"])
        for e in rankkv_events
        if e.get("evict_gate_off_frac") is not None
    ]
    br_lambda_eff_means = [
        float(e["br_lambda_effective_mean"])
        for e in rankkv_events
        if e.get("br_lambda_effective_mean") is not None
    ]
    br_attack_fracs = [
        float(e["br_gini_attack_frac"])
        for e in rankkv_events
        if e.get("br_gini_attack_frac") is not None
    ]
    br_safe_fracs = [
        float(e["br_gini_safe_frac"])
        for e in rankkv_events
        if e.get("br_gini_safe_frac") is not None
    ]
    br_g_max_means = [
        float(e["br_g_max_mean"])
        for e in rankkv_events
        if e.get("br_g_max_mean") is not None
    ]
    br_g_tilde_means = [
        float(e["br_g_tilde_mean"])
        for e in rankkv_events
        if e.get("br_g_tilde_mean") is not None
    ]
    br_d_tilde_means = [
        float(e["br_d_tilde_mean"])
        for e in rankkv_events
        if e.get("br_d_tilde_mean") is not None
    ]
    ev0 = rankkv_events[0] if rankkv_events else {}

    stats = DynamicRunStats(
        prefill_tokens=prompt_len,
        budget_tokens=budget_tokens,
        strategy=strategy,
        overflow_ratio=overflow_ratio,
        decode_steps=max_new_tokens,
        eviction_events=eviction_events,
        evicted_tokens_total=evicted_tokens_total,
        ndcg_mean_after_eviction=(float(np.mean(ndcg_vals)) if ndcg_vals else None),
        ndcg_min_after_eviction=(float(np.min(ndcg_mins)) if ndcg_mins else None),
        ndcg_prefill_event=ndcg_prefill_event,
        ndcg_prefill_event_min=ndcg_prefill_event_min,
        mu_star_mean=(float(np.mean(mu_means)) if mu_means else None),
        mu_star_min=(float(np.min(mu_mins)) if mu_mins else None),
        rerank_iters_mean=(float(np.mean(iter_means)) if iter_means else None),
        rerank_iters_min=(int(np.min(iter_mins)) if iter_mins else None),
        ndcg_violation_count=int(sum(violation_counts)),
        swap_count_mean=(float(np.mean(swap_means)) if swap_means else None),
        swap_count_min=(int(np.min(swap_mins)) if swap_mins else None),
        swap_count_max=(int(np.max(swap_maxs)) if swap_maxs else None),
        swap_ratio_mean=(float(np.mean(swap_ratio_means)) if swap_ratio_means else None),
        swap_count_prefill_mean=(float(rankkv_events[0].get("swap_count_mean", 0.0)) if rankkv_events else None),
        swap_count_prefill_max=(int(rankkv_events[0].get("swap_count_max", 0)) if rankkv_events else None),
        swap_ratio_prefill_mean=(float(rankkv_events[0].get("swap_ratio_mean", 0.0)) if rankkv_events else None),
        pool_size_mean=(float(np.mean(pool_means)) if pool_means else None),
        ndcg_mode=str(ndcg_mode),
        delta_mode=str(delta_mode),
        gini_sample=(float(gini_sample) if gini_sample is not None else None),
        delta_sample=(float(delta_sample) if delta_sample is not None else None),
        keep_gini_mean=(float(np.mean(keep_gini_means)) if keep_gini_means else None),
        keep_gini_prefill_mean=(float(ev0.get("keep_gini_mean", 0.0)) if ev0 else None),
        rho_sample=(float(np.mean(border_rho_means)) if border_rho_means else None),
        rho_prefill_mean=(float(ev0.get("border_rho_mean", 0.0)) if ev0 else None),
        w_ratio_mean=(float(np.mean(w_ratio_means)) if w_ratio_means else None),
        w_ratio_prefill_mean=(float(ev0.get("w_ratio_mean", 0.0)) if ev0 else None),
        set_ndcg_mean=(float(np.mean(set_ndcg_means)) if set_ndcg_means else None),
        set_ndcg_prefill_mean=(float(ev0.get("set_ndcg_mean", 1.0)) if ev0 else None),
        keep_div_mean=(float(np.mean(keep_div_means)) if keep_div_means else None),
        keep_div_prefill_mean=(float(ev0.get("keep_div_mean", 0.0)) if ev0 else None),
        swap_yield_mean=(float(np.mean(swap_yield_means)) if swap_yield_means else None),
        swap_yield_prefill_mean=(float(ev0.get("swap_yield_mean", 0.0)) if ev0 else None),
        delta_layer_mean=(float(np.mean(delta_layer_means)) if delta_layer_means else None),
        delta_layer_prefill_mean=(
            float(ev0["delta_layer_mean"]) if ev0.get("delta_layer_mean") is not None else None
        ),
        pareto_candidate_count_mean=(
            float(np.mean(pareto_candidate_count_means))
            if pareto_candidate_count_means
            else None
        ),
        pareto_candidate_count_prefill_mean=(
            float(ev0["pareto_candidate_count_mean"])
            if ev0.get("pareto_candidate_count_mean") is not None
            else None
        ),
        pareto_frontier_count_mean=(
            float(np.mean(pareto_frontier_count_means))
            if pareto_frontier_count_means
            else None
        ),
        pareto_frontier_count_prefill_mean=(
            float(ev0["pareto_frontier_count_mean"])
            if ev0.get("pareto_frontier_count_mean") is not None
            else None
        ),
        pareto_feasible_count_mean=(
            float(np.mean(pareto_feasible_count_means))
            if pareto_feasible_count_means
            else None
        ),
        pareto_feasible_count_prefill_mean=(
            float(ev0["pareto_feasible_count_mean"])
            if ev0.get("pareto_feasible_count_mean") is not None
            else None
        ),
        pareto_value_gain_mean=(
            float(np.mean(pareto_value_gain_means)) if pareto_value_gain_means else None
        ),
        pareto_value_gain_prefill_mean=(
            float(ev0["pareto_value_gain_mean"])
            if ev0.get("pareto_value_gain_mean") is not None
            else None
        ),
        pareto_attention_distortion_mean=(
            float(np.mean(pareto_attention_distortion_means))
            if pareto_attention_distortion_means
            else None
        ),
        pareto_attention_distortion_prefill_mean=(
            float(ev0["pareto_attention_distortion_mean"])
            if ev0.get("pareto_attention_distortion_mean") is not None
            else None
        ),
        br_lambda_effective_mean=(
            float(np.mean(br_lambda_eff_means)) if br_lambda_eff_means else None
        ),
        br_gini_attack_frac=(
            float(np.mean(br_attack_fracs)) if br_attack_fracs else None
        ),
        br_gini_safe_frac=(float(np.mean(br_safe_fracs)) if br_safe_fracs else None),
        br_g_max_mean=(
            float(np.mean(br_g_max_means)) if br_g_max_means else None
        ),
        br_g_tilde_mean=(
            float(np.mean(br_g_tilde_means)) if br_g_tilde_means else None
        ),
        br_d_tilde_mean=(
            float(np.mean(br_d_tilde_means)) if br_d_tilde_means else None
        ),
        evict_above_keep_vmean_frac_mean=(
            float(np.mean(ep_frac_means)) if ep_frac_means else None
        ),
        evict_gate_off_frac=(float(np.mean(gate_off_fracs)) if gate_off_fracs else None),
        decode_fallback_triggered=bool(decode_fallback_triggered),
        decode_fallback_step=decode_fallback_step,
        decode_guard_rep4_peak=(
            round(float(decode_guard_rep4_peak), 6) if decode_guard else None
        ),
        adaptive_guard_version=int(adaptive_guard_version),
        decode_guard_version=int(decode_guard_version) if decode_guard else 1,
        decode_guard_phase=str(decode_guard_phase) if decode_guard else "",
        decode_guard_rep4_mid=(
            round(float(decode_guard_rep4_mid), 6)
            if decode_guard and decode_guard_rep4_mid is not None
            else None
        ),
        decode_guard_rep4_final=(
            round(float(decode_guard_rep4_final), 6)
            if decode_guard and decode_guard_rep4_final is not None
            else None
        ),
        decode_guard_tau_mid=(
            round(float(decode_guard_tau_mid), 6)
            if decode_guard and decode_guard_tau_mid is not None
            else None
        ),
        decode_guard_tau_final=(
            round(float(decode_guard_tau_final), 6)
            if decode_guard and decode_guard_tau_final is not None
            else None
        ),
        eviction_layer_stats_json=json.dumps(rankkv_events, ensure_ascii=False),
        layer_parallel=False,
        profile_prefill_forward_s=(round(t_pf_fwd, 3) if profile_dynamic else None),
        profile_prefill_post_s=(round(t_pf_post, 3) if profile_dynamic else None),
        profile_decode_forward_s=(round(t_dec_fwd, 3) if profile_dynamic else None),
        profile_decode_policy_s=(round(t_dec_pol, 3) if profile_dynamic else None),
        profile_decode_cache_s=(round(t_dec_cache, 3) if profile_dynamic else None),
        rerank_policy_total_s=round(rerank_prefill_total + rerank_decode_total, 6),
        rerank_policy_prefill_s=round(rerank_prefill_total, 6),
        rerank_policy_decode_s=round(rerank_decode_total, 6),
        rerank_policy_by_layer_json=json.dumps(
            {str(k): round(v, 6) for k, v in sorted(rerank_by_layer_total.items())},
            ensure_ascii=False,
        ),
        attention_prefill_path_actual=attention_prefill_path_actual,
        prefill_eviction_schedule=prefill_eviction_schedule,
        parity_trace=(
            _assemble_parity_trace(
                generated_token_ids=list(generated_ids),
                prefill_keep_mask_sha256=_parity_prefill_keep_hashes,
                decode_evictions=list(_parity_decode_evictions),
                cache_seq_lens_after_prefill=_parity_cache_seq_lens,
                layer_select_stats=_parity_layer_select,
                fallback_phase=(
                    str(decode_guard_phase) if decode_fallback_triggered else ""
                ),
                fallback_step=(
                    decode_fallback_step if decode_fallback_triggered else None
                ),
                algorithm_fingerprint=frozen_algorithm_fingerprint(
                    budget_tokens=budget_tokens,
                    sink_size=sink_size,
                    local_size=local_size,
                    overflow_ratio=overflow_ratio,
                    ndcg_mode=ndcg_mode,
                    delta_mode=delta_mode,
                    decode_guard=decode_guard,
                    decode_guard_version=decode_guard_version,
                    adaptive_guard_version=adaptive_guard_version,
                    decode_guard_tau_mode=decode_guard_tau_mode,
                ),
            )
            if _want_parity
            else None
        ),
    )
    _close_band_into(stats)
    if profile_dynamic:
        _cuda_sync()
        print(
            f"[real_dynamic profile] strategy={strategy} layer_parallel=False "
            f"(CPU wall; use for A/B only — async GPU work may overlap) "
            f"prefill_fwd={t_pf_fwd:.3f}s prefill_post={t_pf_post:.3f}s "
            f"decode_fwd={t_dec_fwd:.3f}s decode_policy={t_dec_pol:.3f}s decode_cache={t_dec_cache:.3f}s",
            flush=True,
        )
    if (
        decode_guard
        and not _skip_decode_fallback
        and decode_fallback_triggered
        and strategy
        in {
            "rankkv_dynamic_per_layer",
            "pyramid_rankkv_dynamic_per_layer",
            "snap_rankkv_dynamic_per_layer",
            "ada_snap_rankkv_dynamic_per_layer",
        }
    ):
        # v3.2: if RankKV never left the H2O anchor (δ=1 / μ*=0 / keep_div=0),
        # a full-sample H2O restart is redundant — keep the current output.
        br_equiv_pure_h2o = bool(
            delta_mode in BENEFIT_RISK_DELTA_MODES
            and rankkv_events
            and all(bool(e.get("br_pure_h2o_all")) for e in rankkv_events)
        )
        if br_equiv_pure_h2o:
            stats.decode_fallback_triggered = False
            stats.decode_fallback_step = None
            return text, stats
        rk_prefill_json = stats.eviction_layer_stats_json
        rk_delta_layer_mean = stats.delta_layer_mean
        rk_keep_gini_prefill = stats.keep_gini_prefill_mean
        rk_keep_div_prefill = stats.keep_div_prefill_mean
        rk_swap_yield_prefill = stats.swap_yield_prefill_mean
        rk_ndcg_prefill = stats.ndcg_prefill_event
        rk_pareto_candidate_count_prefill = stats.pareto_candidate_count_prefill_mean
        rk_pareto_frontier_count_prefill = stats.pareto_frontier_count_prefill_mean
        rk_pareto_feasible_count_prefill = stats.pareto_feasible_count_prefill_mean
        rk_pareto_value_gain_prefill = stats.pareto_value_gain_prefill_mean
        rk_pareto_attention_distortion_prefill = stats.pareto_attention_distortion_prefill_mean
        rk_parity_trace = stats.parity_trace
        # Orthogonal composition: fall back to the matching macro baseline
        # (uniform H2O vs PyramidKV vs SnapKV), not a different budget schedule.
        if strategy == "pyramid_rankkv_dynamic_per_layer":
            fallback_strategy = "pyramidkv_dynamic_per_layer"
        elif strategy == "snap_rankkv_dynamic_per_layer":
            fallback_strategy = "snapkv_dynamic_per_layer"
        elif strategy == "ada_snap_rankkv_dynamic_per_layer":
            fallback_strategy = "ada_snapkv_dynamic_per_layer"
        else:
            fallback_strategy = "h2o_dynamic_per_layer"
        h2o_text, h2o_stats = run_real_dynamic_generation(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            strategy=fallback_strategy,
            budget_ratio=budget_ratio,
            overflow_ratio=overflow_ratio,
            alpha=alpha,
            delta=delta,
            sink_size=sink_size,
            local_size=local_size,
            max_length=max_length,
            max_new_tokens=max_new_tokens,
            seed=seed,
            profile_dynamic=profile_dynamic,
            prefill_chunk_size=prefill_chunk_size,
            freq_gamma=freq_gamma,
            prefill_eviction_schedule=prefill_eviction_schedule,
            parity_snapshot_out=None,
            ndcg_mode=ndcg_mode,
            delta_mode=delta_mode,
            gini_lo=gini_lo,
            gini_hi=gini_hi,
            delta_hi=delta_hi,
            delta_lo=delta_lo,
            g0=g0,
            g1=g1,
            window_p=window_p,
            w_cap=w_cap,
            w_fixed=w_fixed,
            foam_alpha=foam_alpha,
            foam_w_cap=foam_w_cap,
            foam_k_floor_ratio=foam_k_floor_ratio,
            foam_kappa_gate=foam_kappa_gate,
            foam_w_min=foam_w_min,
            foam_abstain_gini=foam_abstain_gini,
            pareto_min_ndcg=pareto_min_ndcg,
            pareto_swap_cap=pareto_swap_cap,
            pareto_w_target=pareto_w_target,
            pareto_w_tol=pareto_w_tol,
            br_lambda=br_lambda,
            br_min_keep_div=br_min_keep_div,
            br_lambda_safe=br_lambda_safe,
            br_lambda_attack=br_lambda_attack,
            br_gini_threshold=br_gini_threshold,
            br_delta_lattice=br_delta_lattice,
            anchor_budget_ratio=anchor_budget_ratio,
            decode_guard=False,
            gini_bin_edges=gini_bin_edges,
            _skip_decode_fallback=True,
            parity_trace=False,
        )
        h2o_stats.decode_fallback_triggered = True
        h2o_stats.decode_fallback_step = decode_fallback_step
        h2o_stats.decode_guard_rep4_peak = round(float(decode_guard_rep4_peak), 6)
        h2o_stats.adaptive_guard_version = int(adaptive_guard_version)
        h2o_stats.decode_guard_version = int(decode_guard_version)
        h2o_stats.decode_guard_phase = str(decode_guard_phase)
        if decode_guard_rep4_mid is not None:
            h2o_stats.decode_guard_rep4_mid = round(float(decode_guard_rep4_mid), 6)
        if decode_guard_rep4_final is not None:
            h2o_stats.decode_guard_rep4_final = round(float(decode_guard_rep4_final), 6)
        if decode_guard_tau_mid is not None:
            h2o_stats.decode_guard_tau_mid = round(float(decode_guard_tau_mid), 6)
        if decode_guard_tau_final is not None:
            h2o_stats.decode_guard_tau_final = round(float(decode_guard_tau_final), 6)
        h2o_stats.eviction_layer_stats_json = rk_prefill_json
        h2o_stats.delta_layer_mean = rk_delta_layer_mean
        h2o_stats.delta_layer_prefill_mean = rk_delta_layer_mean
        h2o_stats.keep_gini_prefill_mean = rk_keep_gini_prefill
        h2o_stats.keep_div_prefill_mean = rk_keep_div_prefill
        h2o_stats.swap_yield_prefill_mean = rk_swap_yield_prefill
        h2o_stats.pareto_candidate_count_prefill_mean = rk_pareto_candidate_count_prefill
        h2o_stats.pareto_frontier_count_prefill_mean = rk_pareto_frontier_count_prefill
        h2o_stats.pareto_feasible_count_prefill_mean = rk_pareto_feasible_count_prefill
        h2o_stats.pareto_value_gain_prefill_mean = rk_pareto_value_gain_prefill
        h2o_stats.pareto_attention_distortion_prefill_mean = (
            rk_pareto_attention_distortion_prefill
        )
        if rk_ndcg_prefill is not None:
            h2o_stats.ndcg_prefill_event = rk_ndcg_prefill
        if rk_parity_trace is not None:
            h2o_stats.parity_trace = rk_parity_trace
        h2o_stats.online_n = stats.online_n
        h2o_stats.online_n_commits = stats.online_n_commits
        h2o_stats.online_stable = stats.online_stable
        h2o_stats.online_edges_policy = stats.online_edges_policy
        h2o_stats.online_edges_shadow = stats.online_edges_shadow
        return h2o_text, h2o_stats
    return text, stats

