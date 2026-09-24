from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.longbench import (
    get_answers,
    get_context_text,
    get_sample_id,
    load_longbench_dataset,
)
from eval.ab_metrics import (
    compute_b_f1_optional,
    compute_fact_recall_components,
    compute_fact_recall_components_v4,
    compute_h_ab_optional,
    compute_native_score_bundle,
    compute_output_length_stats,
    compute_unsupported_rate_proxy,
    extract_factual_units,
)
from eval.judge_context import prefill_grounding_text
from eval.metrics import token_f1_score
from eval.real_dynamic import (
    _use_streaming_attention_path,
    implementation_variant,
    run_real_dynamic_generation,
)
from rankkv.adaptive_delta import (
    DEFAULT_BINS_JSON_D9,
    DEFAULT_BINS_JSON_ENTROPY_V2,
    DEFAULT_BINS_JSON_ENTROPY_V5,
    DEFAULT_BINS_JSON_RHO_V1,
    DEFAULT_BINS_JSON_V2,
    DEFAULT_BINS_JSON_V3,
    DEFAULT_BINS_JSON_V4,
    DEFAULT_BINS_JSON_V5,
    DELTA_TIERS_V2,
    ONLINE_BAND_DELTA_MODES,
    ONLINE_BAND_WINDOW_LARGE,
    ONLINE_BAND_WINDOW_SAMPLES,
    OnlineKeepGiniBandScheduler,
    load_entropy_bins_config,
    load_gini_bin_edges,
    load_gini_bins_config,
    load_rho_bins_config,
)
from eval.simulation import simulate_kv_compression
from model.loader import DEFAULT_MODEL_PATH, default_dual_gpu_max_memory, load_model_and_tokenizer
from scripts.extract_attention import build_prompt

RESULTS_DIR = ROOT / "results"
DEFAULT_OUTPUT_PATH = RESULTS_DIR / "headroom.csv"
DEFAULT_STRATEGIES = ["full_kv", "h2o_dynamic_per_layer", "rankkv_dynamic_per_layer"]
# Run dynamic strategies before full_kv on each sample so 16k full attention does not block H2O/RankKV.
STRATEGY_RUN_ORDER = {
    "h2o_dynamic_per_layer": 0,
    "h2o_matched_dynamic_per_layer": 0,
    "pyramidkv_dynamic_per_layer": 0,
    "snapkv_dynamic_per_layer": 0,
    "ada_snapkv_dynamic_per_layer": 0,
    "v2o_dynamic_per_layer": 0,
    "random_dynamic_per_layer": 0,
    "rankkv_value_dynamic_per_layer": 1,
    "rankkv_dynamic_per_layer": 1,
    "rankkv_freq_dynamic_per_layer": 1,
    "pyramid_rankkv_dynamic_per_layer": 1,
    "snap_rankkv_dynamic_per_layer": 1,
    "ada_snap_rankkv_dynamic_per_layer": 1,
    "full_kv": 2,
}
DEFAULT_ALPHAS = [0.7]


def _release_cuda_memory() -> None:
    """Best-effort CUDA reclaim. Never abort a sample/run on cleanup failure.

    Poisoned GPUs (prior OOM / unspecified launch failure) can make
    ``empty_cache`` raise; swallowing that preserves error rows / rem CSV
    instead of spinning empty rem relaunches.
    """
    import torch

    gc.collect()
    if not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 — CUDA cleanup must not kill the run
        print(f"[run_headroom] WARN empty_cache skipped: {exc}", flush=True)


def _log_cuda_device() -> None:
    import torch

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "(not set)")
    print(f"[run_headroom] CUDA_VISIBLE_DEVICES={vis}", flush=True)
    if vis != "(not set)" and vis.strip():
        print(
            "[run_headroom] NOTE: PyTorch OOM messages say 'GPU 0' = logical device 0 "
            f"(physical GPU {vis.split(',')[0]} when only one GPU is visible).",
            flush=True,
        )
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        alloc = torch.cuda.memory_allocated(0) / (1024**3)
        print(f"[run_headroom] torch cuda:0 = {name} ({total_gb:.1f} GiB total, {alloc:.2f} GiB allocated)", flush=True)
    else:
        print("[run_headroom] WARNING: CUDA not available", flush=True)


def _apply_gpu_arg(gpu: str | None) -> None:
    if gpu is None or str(gpu).strip() == "":
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu).strip()
    print(f"[run_headroom] set CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']}", flush=True)


def _sort_strategies_for_run(strategies: list[str]) -> list[str]:
    return sorted(strategies, key=lambda s: STRATEGY_RUN_ORDER.get(_resolve_strategy(s), 99))

WANDB_PROJECT = "RankKV"
WANDB_ENTITY = "wugl-hkust"
WANDB_GROUP = "phase1_bgap"
WANDB_TAGS = ["phase1", "bgap", "headroom", "adaptive_length"]

STRATEGY_ALIAS = {
    "h2o_dynamic": "h2o_dynamic_per_layer",
    "h2o_matched": "h2o_matched_dynamic_per_layer",
    "h2o_matched_dynamic": "h2o_matched_dynamic_per_layer",
    "rankkv_dynamic": "rankkv_dynamic_per_layer",
    "rankkv_freq_dynamic": "rankkv_freq_dynamic_per_layer",
    "random_dynamic": "random_dynamic_per_layer",
    "h2o_dynamic_real": "h2o_dynamic_per_layer",
    "rankkv_dynamic_real": "rankkv_dynamic_per_layer",
    "rankkv_freq_dynamic_real": "rankkv_freq_dynamic_per_layer",
    "random_dynamic_real": "random_dynamic_per_layer",
    "h2o_dynamic_real_per_layer": "h2o_dynamic_per_layer",
    "rankkv_dynamic_real_per_layer": "rankkv_dynamic_per_layer",
    "rankkv_freq_dynamic_real_per_layer": "rankkv_freq_dynamic_per_layer",
    "random_dynamic_real_per_layer": "random_dynamic_per_layer",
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


def _hash_short(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:12]


def _resolve_strategy(strategy: str) -> str:
    return STRATEGY_ALIAS.get(strategy, strategy)


def _strategy_alphas(strategy: str, alphas: list[float]) -> list[float | None]:
    if (
        strategy.startswith("rankkv")
        or strategy.startswith("v2o")
        or strategy.startswith("marginal_vfill")
        or strategy.startswith("pyramid_rankkv")
        or strategy.startswith("snap_rankkv")
        or strategy.startswith("ada_snap_rankkv")
    ):
        return [0.7]
    return [None]


def _is_real_dynamic_strategy(strategy: str) -> bool:
    return strategy in {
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
    }


def _infer_granularity(strategy: str) -> str:
    if "per_layer" in strategy or "layerwise" in strategy:
        return "per_layer"
    if "global" in strategy:
        return "global"
    return "none"


def _set_legacy_metrics(row: dict, prediction: str, answers: list[str]) -> None:
    row["prediction"] = prediction
    row["token_f1"] = token_f1_score(prediction, answers)


def _set_ab_metrics(
    row: dict,
    *,
    dataset: str,
    prediction: str,
    reference: str,
    context: str,
    source_context: str = "",
) -> None:
    native_bundle = compute_native_score_bundle(dataset, prediction, reference)
    native = float(native_bundle["native_penalized"])
    # rankkv_ab_v4: Tail/Head split by source-document context frequency (tail=freq<=2);
    # FactRecall itself is unchanged vs v3. Falls back to v3 split when no source context.
    if source_context:
        fact_recall, tail_recall, head_recall = compute_fact_recall_components_v4(
            prediction, reference, source_context
        )
    else:
        fact_recall, tail_recall, head_recall = compute_fact_recall_components(prediction, reference)
    unsupported = compute_unsupported_rate_proxy(prediction, context)
    length_stats = compute_output_length_stats(prediction, reference)
    b_f1 = compute_b_f1_optional(fact_recall, unsupported)
    h_ab = compute_h_ab_optional(native, b_f1)
    row["NativeScore"] = round(float(native), 4)
    row["NativeScore_raw"] = round(float(native_bundle["native_raw"]), 4)
    row["Rep4"] = round(float(native_bundle["rep4"]), 4)
    row["Distinct2"] = round(float(native_bundle["distinct2"]), 4)
    row["Degenerate_flag"] = int(bool(native_bundle["degenerate_flag"]))
    ds = (dataset or "").lower()
    row["NativeScore_metric"] = str(native_bundle["metric"])
    row["metrics_protocol"] = (
        "rankkv_ab_v4" if source_context else "rankkv_ab_v3_proxy_rerun_ns_u_fullprefill"
    )
    row["FactRecall_proxy"] = round(float(fact_recall), 4)
    row["TailFactRecall_proxy"] = (
        round(float(tail_recall), 4) if tail_recall is not None else ""
    )
    row["HeadFactRecall_proxy"] = (
        round(float(head_recall), 4) if head_recall is not None else ""
    )
    row["UnsupportedRate_proxy"] = round(float(unsupported), 4)
    row["OutputLength"] = int(length_stats["OutputLength"])
    len_ratio = length_stats["LenRatio"]
    try:
        row["LenRatio"] = round(float(len_ratio), 4) if len_ratio == len_ratio else ""
    except (TypeError, ValueError):
        row["LenRatio"] = ""
    row["FactDensity"] = round(float(length_stats["FactDensity"]), 4)
    row["B_F1_optional"] = round(float(b_f1), 4)
    row["H_AB_optional"] = round(float(h_ab), 4)


def _compact_eviction_stats(
    strategy: str,
    eviction_events,
    ndcg_min_after_eviction,
    mu_star_min,
    rerank_iters_mean,
    ndcg_violation_count,
) -> str:
    if not strategy.startswith("rankkv"):
        if eviction_events in ("", None):
            return ""
        return f"events={eviction_events}"
    parts = []
    if eviction_events not in ("", None):
        parts.append(f"events={eviction_events}")
    if ndcg_min_after_eviction not in ("", None):
        parts.append(f"ndcg_min={ndcg_min_after_eviction}")
    if mu_star_min not in ("", None):
        parts.append(f"mu_min={mu_star_min}")
    if rerank_iters_mean not in ("", None):
        parts.append(f"iters_mean={rerank_iters_mean}")
    if ndcg_violation_count not in ("", None):
        parts.append(f"viol={ndcg_violation_count}")
    return ";".join(parts)


def _select_reference(answers: list[str]) -> str:
    if not answers:
        return ""
    return max(answers, key=lambda x: len(x or ""))


def _load_sample_ids_file(path: Path) -> list[str]:
    if path is None or not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _filter_samples_by_ids(samples: list[dict], sample_ids: list[str]) -> list[dict]:
    if not sample_ids:
        return samples
    wanted = set(sample_ids)
    selected: list[dict] = []
    for index, sample in enumerate(samples):
        sid = get_sample_id(sample, default=f"sample_{index:05d}")
        if sid in wanted:
            selected.append(sample)
    if len(selected) != len(sample_ids):
        missing = wanted - {get_sample_id(s, default=f"sample_{i:05d}") for i, s in enumerate(samples)}
        print(f"[warn] {len(missing)} sample id(s) not found: {sorted(missing)[:5]}{' ...' if len(missing) > 5 else ''}", flush=True)
    return selected


def maybe_init_wandb(args, dataset_name: str, strategy: str, alpha: float | None, n_actual: int):
    if args.no_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("[warn] wandb not installed; skipping W&B logging", flush=True)
        return None
    name = f"p1_{dataset_name}_{strategy}_b{int(args.budget_ratio * 100):02d}_n{n_actual}_s{args.seed}"
    if alpha is not None:
        name += f"_a{int(alpha * 100):03d}"
    config = {
        "phase": "phase1",
        "stage": "bgap_headroom",
        "dataset": dataset_name,
        "strategy": strategy,
        "alpha": alpha,
        "budget_ratio": args.budget_ratio,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "truncation_mode": args.truncation_mode,
        "delta": args.delta,
        "sink_size": args.sink_size,
        "local_size": args.local_size,
        "seed": args.seed,
        "overflow_ratio": args.overflow_ratio,
        "n_samples": n_actual,
        "sample_ids_file": str(args.sample_ids_file) if args.sample_ids_file else None,
        "output_json_ndjson": True,
        "dynamic_layer_parallel": False,
        "profile_dynamic": getattr(args, "profile_dynamic", False),
        "prefill_chunk_size": int(getattr(args, "prefill_chunk_size", 1)),
        "freq_gamma": float(getattr(args, "freq_gamma", 0.0)),
        "ndcg_mode": getattr(args, "ndcg_mode", "set"),
        "delta_mode": getattr(args, "delta_mode", "fixed"),
        "gini_lo": float(getattr(args, "gini_lo", 0.30)),
        "gini_hi": float(getattr(args, "gini_hi", 0.70)),
        "delta_hi": float(getattr(args, "delta_hi", 0.99)),
        "delta_lo": float(getattr(args, "delta_lo", 0.85)),
        "g0": float(getattr(args, "g0", 1.0)),
        "g1": float(getattr(args, "g1", 0.8)),
        "window_p": float(getattr(args, "window_p", 1.0)),
        "w_cap": float(getattr(args, "w_cap", 0.15)),
        "w_fixed": getattr(args, "w_fixed", None),
    }
    return wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        group=WANDB_GROUP,
        job_type="bgap_headroom",
        name=name,
        tags=WANDB_TAGS + [f"strategy:{strategy}"],
        config=config,
        reinit=True,
    )


def log_strategy_run(
    run,
    rows: list[dict],
    dataset_name: str,
    strategy: str,
    csv_path: Path,
    json_path: Path | None,
    *,
    profile_dir: Path | None = None,
):
    if run is None:
        return
    import wandb

    successful = [r for r in rows if not r.get("error")]
    if successful:
        for key in ("NativeScore", "FactRecall_proxy", "TailFactRecall_proxy", "HeadFactRecall_proxy",
                    "UnsupportedRate_proxy", "OutputLength",
                    "prefill_tokens", "LenRatio", "FactDensity", "B_F1_optional", "H_AB_optional",
                    "token_f1"):
            values = [r.get(key) for r in successful if isinstance(r.get(key), (int, float))]
            if values:
                run.summary[f"{strategy}/{key}/mean"] = float(statistics.fmean(values))
                if len(values) >= 2:
                    run.summary[f"{strategy}/{key}/stdev"] = float(statistics.pstdev(values))
        run.summary[f"{strategy}/n_effective"] = len(successful)
        run.summary[f"{strategy}/n_failed"] = len(rows) - len(successful)

    sample_cols = [
        "sample_id", "strategy", "alpha", "prefill_chunk_size", "attention_prefill_path",
        "NativeScore", "FactRecall_proxy", "TailFactRecall_proxy", "HeadFactRecall_proxy",
        "UnsupportedRate_proxy",
        "OutputLength", "prefill_tokens", "LenRatio", "FactDensity", "B_F1_optional", "H_AB_optional",
        "token_f1", "error",
    ]
    table = wandb.Table(columns=sample_cols)
    def _cell(row: dict, col: str):
        v = row.get(col, "")
        if v == "" and col not in ("sample_id", "strategy", "alpha", "error"):
            return None
        return v

    for row in rows:
        table.add_data(*[_cell(row, c) for c in sample_cols])
    run.log({f"phase1/{dataset_name}/{strategy}/per_sample": table})

    artifact = wandb.Artifact(
        f"phase1_bgap_{dataset_name}_{strategy}",
        type="evaluation",
        description=f"Phase 1 B-gap headroom outputs for {dataset_name} / {strategy}",
    )
    if csv_path.exists():
        artifact.add_file(str(csv_path))
    if json_path is not None and json_path.exists():
        artifact.add_file(str(json_path))
    run.log_artifact(artifact)

    if profile_dir is not None and profile_dir.is_dir() and any(profile_dir.iterdir()):
        prof_art = wandb.Artifact(
            f"phase1_profile_{dataset_name}_{strategy}",
            type="profile",
            description=f"rankkv/results/phase1/profile snapshot for {dataset_name} (first W&B strategy upload only)",
        )
        prof_art.add_dir(str(profile_dir))
        run.log_artifact(prof_art)


def _stamp_output_path(path: Path, ts: str, enabled: bool) -> Path:
    if not enabled or not ts:
        return path
    return path.with_name(f"{path.stem}_{ts}{path.suffix}")


def run(
    *,
    args,
    model,
    tokenizer,
    samples: list[dict],
    dataset_name: str,
    model_full_kv=None,
):
    dynamic_attn_path = (
        "streaming_hook" if _use_streaming_attention_path(model) else "output_attentions_tuple"
    )
    output_path = Path(args.output)
    output_path = _stamp_output_path(output_path, args.output_timestamp, args.output_timestamp_enabled)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = output_path.with_suffix(".json")
    print(f"[run_headroom] writing csv={output_path} json={json_path}", flush=True)

    _dm = str(getattr(args, "delta_mode", "fixed"))
    online_gini_scheduler = None
    if _dm in ONLINE_BAND_DELTA_MODES:
        n_samp = len(samples)
        window = ONLINE_BAND_WINDOW_LARGE if n_samp >= 64 else ONLINE_BAND_WINDOW_SAMPLES
        online_gini_scheduler = OnlineKeepGiniBandScheduler(
            mode="band" if _dm.endswith("band_v1") else "quartile",
            window_samples=window,
            delta_tiers=(
                tuple(args.delta_tiers_resolved)
                if getattr(args, "delta_tiers_resolved", None)
                else DELTA_TIERS_V2
            ),
        )
        print(
            f"[run_headroom] {_dm} cross-sample hysteresis "
            f"mode={online_gini_scheduler.mode} window={window} "
            f"n_samples={n_samp} tau={online_gini_scheduler.commit_tau} "
            f"(production G4 JSON untouched)",
            flush=True,
        )

    fieldnames = [
        "sample_id", "dataset", "budget_ratio", "strategy", "granularity", "alpha",
        "ndcg_floor", "freq_gamma",
        "sink_size", "local_size",
        "NativeScore", "NativeScore_raw", "NativeScore_metric", "Rep4", "Distinct2", "Degenerate_flag",
        "metrics_protocol",
        "FactRecall_proxy", "TailFactRecall_proxy", "HeadFactRecall_proxy",
        "UnsupportedRate_proxy",
        "OutputLength", "prefill_tokens", "LenRatio", "FactDensity",
        "B_F1_optional", "H_AB_optional",
        "token_f1",
        "reference_tokens", "reference_fact_count",
        "prediction", "reference",
        "context_hash", "prompt_hash", "max_length", "max_new_tokens",
        "prefill_chunk_size", "attention_prefill_path",
        "eviction_events", "evicted_tokens_total", "budget_tokens", "overflow_ratio",
        "ndcg_mean_after_eviction", "ndcg_min_after_eviction",
        "ndcg_prefill_event", "ndcg_prefill_event_min",
        "mu_star_mean", "mu_star_min",
        "rerank_iters_mean", "rerank_iters_min",
        "ndcg_violation_count",
        "ndcg_mode", "delta_mode", "pareto_min_ndcg", "pareto_swap_cap",
        "pareto_w_target", "pareto_w_tol", "br_lambda", "br_min_keep_div", "br_lambda_safe", "br_lambda_attack", "br_gini_threshold", "br_lambda_effective_mean", "br_gini_attack_frac", "br_gini_safe_frac", "br_g_max_mean", "br_g_tilde_mean", "br_d_tilde_mean", "gini_sample", "delta_sample",
        "swap_count_mean", "swap_count_min", "swap_count_max",
        "swap_ratio_mean", "pool_size_mean",
        "swap_count_prefill_mean", "swap_count_prefill_max",
        "swap_ratio_prefill_mean",
        "keep_gini_mean", "keep_gini_prefill_mean",
        "rho_sample", "rho_prefill_mean",
        "w_ratio_mean", "w_ratio_prefill_mean",
        "set_ndcg_mean", "set_ndcg_prefill_mean",
        "keep_div_mean", "keep_div_prefill_mean",
        "swap_yield_mean", "swap_yield_prefill_mean",
        "delta_layer_mean", "delta_layer_prefill_mean",
        "online_n", "online_n_commits", "online_stable",
        "online_edges_policy", "online_edges_shadow",
        "pareto_candidate_count_mean", "pareto_candidate_count_prefill_mean",
        "pareto_frontier_count_mean", "pareto_frontier_count_prefill_mean",
        "pareto_feasible_count_mean", "pareto_feasible_count_prefill_mean",
        "pareto_value_gain_mean", "pareto_value_gain_prefill_mean",
        "pareto_attention_distortion_mean", "pareto_attention_distortion_prefill_mean",
        "evict_v_top_ratio_mean", "evict_v_top_ratio_prefill_mean",
        "evict_v_beat_frac_mean", "evict_v_beat_frac_prefill_mean",
        "evict_r_margin_mean", "evict_r_margin_prefill_mean",
        "evict_above_keep_vmean_frac_mean", "evict_gate_off_frac",
        "decode_fallback_triggered", "decode_fallback_step", "decode_guard_rep4_peak",
        "adaptive_guard_version", "decode_guard_version", "decode_guard_phase",
        "decode_guard_rep4_mid", "decode_guard_rep4_final",
        "decode_guard_tau_mode", "decode_guard_tau_beta",
        "decode_guard_tau_mid", "decode_guard_tau_final",
        "rerank_policy_total_s",
        "rerank_policy_prefill_s",
        "rerank_policy_decode_s",
        "rerank_policy_by_layer_json",
        "runtime_seconds",
        "eviction_layer_stats_json",
        "implementation_variant",
        "error",
    ]
    if getattr(args, "parity_trace", False):
        # Optional heavy JSON; append-only before error so merges keep extrasaction=ignore.
        fieldnames = fieldnames[:-1] + ["parity_trace_json", "error"]
    if getattr(args, "profile_dynamic", False):
        fieldnames = fieldnames[:-1] + [
            "layer_parallel",
            "dyn_profile_prefill_forward_s",
            "dyn_profile_prefill_post_s",
            "dyn_profile_decode_forward_s",
            "dyn_profile_decode_policy_s",
            "dyn_profile_decode_cache_s",
            "error",
        ]
    if getattr(args, "shuffle_v", False):
        fieldnames = fieldnames[:-1] + ["shuffle_v", "shuffle_v_seed", "error"]

    csv_fp = output_path.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(csv_fp, fieldnames=fieldnames)
    writer.writeheader()
    csv_fp.flush()

    # One JSON stream file: newline-delimited JSON (NDJSON), one object per sample×strategy row.
    json_fp = json_path.open("w", encoding="utf-8")
    json_fp.write(
        json.dumps(
            {
                "_headroom_meta": {
                    "schema": "ndjson_v1",
                    "dataset": dataset_name,
                    "started_at": datetime.now().isoformat(timespec="seconds"),
                    "csv_path": str(output_path),
                    "prefill_chunk_size": int(getattr(args, "prefill_chunk_size", 1)),
                    "attention_prefill_path_dynamic": dynamic_attn_path,
                }
            },
            ensure_ascii=False,
        )
        + "\n"
    )
    json_fp.flush()

    rows_by_strategy: dict[str, list[dict]] = {}

    try:
        for sample_idx, sample in enumerate(samples):
            sample_id = get_sample_id(sample, default=f"sample_{sample_idx:05d}")
            sample_for_prompt = dict(sample)
            sample_for_prompt.setdefault("dataset", dataset_name)
            prompt, context_char_start, context_char_end = build_prompt(
                sample_for_prompt,
                tokenizer=tokenizer,
                max_length=args.max_length,
                truncation_mode=args.truncation_mode,
            )
            answers = get_answers(sample)
            reference = _select_reference(answers)
            ref_units = extract_factual_units(reference)
            context_text_full = get_context_text(sample) or ""
            ctx_hash = _hash_short(context_text_full)
            prompt_hash = _hash_short(prompt)
            # unify reference length semantics to word-count for clearer interpretability
            ref_tokens_count = len(reference.split()) if reference else 0
            ref_fact_count = len(ref_units)
            grounding_row = {
                "max_length": int(args.max_length),
                "truncation_mode": str(args.truncation_mode),
            }
            faithfulness_ctx, _ = prefill_grounding_text(
                sample_for_prompt, grounding_row, model_path=str(args.model_path or DEFAULT_MODEL_PATH)
            )

            _release_cuda_memory()
            for strategy_raw in _sort_strategies_for_run(args.strategies):
                strategy = _resolve_strategy(strategy_raw)
                for alpha in _strategy_alphas(strategy, args.alphas):
                    row = {
                        "sample_id": sample_id,
                        "dataset": dataset_name,
                        "budget_ratio": float(args.budget_ratio),
                        "strategy": strategy,
                        "granularity": _infer_granularity(strategy),
                        "alpha": "" if alpha is None else float(alpha),
                        "ndcg_floor": float(
                            getattr(args, "pareto_min_ndcg", args.delta)
                            if getattr(args, "delta_mode", "fixed")
                            in {"pareto_swap_cap_v1", "pareto_target_dose_band_v1", "benefit_risk_v2", "benefit_risk_fixed_dose_v2", "benefit_risk_max_u_v2", "benefit_risk_teacher_dose_v2", "benefit_risk_gini_lambda_v1", "normalized_benefit_risk_v1"}
                            else args.delta
                        ),
                        "freq_gamma": float(getattr(args, "freq_gamma", 0.0)) if strategy == "rankkv_freq_dynamic_per_layer" else "",
                        "sink_size": int(args.sink_size),
                        "local_size": int(args.local_size),
                        "NativeScore": "", "NativeScore_metric": "rouge_l_f1",
                        "metrics_protocol": "rankkv_ab_v3_proxy_rerun_ns_u_fullprefill",
                        "FactRecall_proxy": "", "TailFactRecall_proxy": "", "HeadFactRecall_proxy": "",
                        "UnsupportedRate_proxy": "",
                        "OutputLength": "", "prefill_tokens": "", "LenRatio": "",
                        "FactDensity": "", "B_F1_optional": "", "H_AB_optional": "",
                        "token_f1": "",
                        "reference_tokens": ref_tokens_count,
                        "reference_fact_count": ref_fact_count,
                        "prediction": "",
                        "reference": reference,
                        "context_hash": ctx_hash,
                        "prompt_hash": prompt_hash,
                        "max_length": int(args.max_length),
                        "max_new_tokens": int(args.max_new_tokens),
                        "prefill_chunk_size": int(getattr(args, "prefill_chunk_size", 1)),
                        "attention_prefill_path": (
                            dynamic_attn_path
                            if _is_real_dynamic_strategy(strategy)
                            else "sdpa_chunked_no_attn"
                        ),
                        "eviction_events": "",
                        "evicted_tokens_total": "",
                        "budget_tokens": "",
                        "overflow_ratio": float(args.overflow_ratio),
                        "ndcg_mean_after_eviction": "",
                        "ndcg_min_after_eviction": "",
                        "mu_star_mean": "",
                        "mu_star_min": "",
                        "rerank_iters_mean": "",
                        "rerank_iters_min": "",
                        "ndcg_violation_count": "",
                        "ndcg_mode": getattr(args, "ndcg_mode", "set"),
                        "delta_mode": getattr(args, "delta_mode", "fixed"),
                        "pareto_min_ndcg": (
                            float(getattr(args, "pareto_min_ndcg", 0.85))
                            if getattr(args, "delta_mode", "fixed")
                            in {"pareto_swap_cap_v1", "pareto_target_dose_band_v1", "benefit_risk_v2", "benefit_risk_fixed_dose_v2", "benefit_risk_max_u_v2", "benefit_risk_teacher_dose_v2", "benefit_risk_gini_lambda_v1", "normalized_benefit_risk_v1"}
                            else ""
                        ),
                        "pareto_swap_cap": (
                            float(getattr(args, "pareto_swap_cap", 0.40))
                            if getattr(args, "delta_mode", "fixed")
                            in {"pareto_swap_cap_v1", "pareto_target_dose_band_v1", "benefit_risk_v2", "benefit_risk_fixed_dose_v2", "benefit_risk_max_u_v2", "benefit_risk_teacher_dose_v2", "benefit_risk_gini_lambda_v1", "normalized_benefit_risk_v1"}
                            else ""
                        ),
                        "pareto_w_target": (
                            float(getattr(args, "pareto_w_target"))
                            if getattr(args, "delta_mode", "fixed")
                            in {"pareto_target_dose_band_v1", "benefit_risk_fixed_dose_v2", "benefit_risk_teacher_dose_v2"}
                            and getattr(args, "pareto_w_target", None) is not None
                            else ""
                        ),
                        "pareto_w_tol": (
                            float(getattr(args, "pareto_w_tol", 0.025))
                            if getattr(args, "delta_mode", "fixed")
                            in {"pareto_target_dose_band_v1", "benefit_risk_fixed_dose_v2", "benefit_risk_teacher_dose_v2"}
                            else ""
                        ),
                        "br_lambda": (
                            float(getattr(args, "br_lambda", 1.0))
                            if getattr(args, "delta_mode", "fixed")
                            in {"benefit_risk_v2", "benefit_risk_fixed_dose_v2", "benefit_risk_max_u_v2", "benefit_risk_teacher_dose_v2", "benefit_risk_gini_lambda_v1", "normalized_benefit_risk_v1"}
                            else ""
                        ),
                        "br_min_keep_div": (
                            float(getattr(args, "br_min_keep_div", 0.0))
                            if getattr(args, "delta_mode", "fixed")
                            in {"benefit_risk_v2", "benefit_risk_fixed_dose_v2", "benefit_risk_max_u_v2", "benefit_risk_teacher_dose_v2", "benefit_risk_gini_lambda_v1", "normalized_benefit_risk_v1"}
                            else ""
                        ),
                        "br_lambda_safe": (
                            float(getattr(args, "br_lambda_safe", 1.0))
                            if getattr(args, "delta_mode", "fixed")
                            == "benefit_risk_gini_lambda_v1"
                            else ""
                        ),
                        "br_lambda_attack": (
                            float(getattr(args, "br_lambda_attack", 0.5))
                            if getattr(args, "delta_mode", "fixed")
                            == "benefit_risk_gini_lambda_v1"
                            else ""
                        ),
                        "br_gini_threshold": (
                            float(getattr(args, "br_gini_threshold", 0.28))
                            if getattr(args, "delta_mode", "fixed")
                            == "benefit_risk_gini_lambda_v1"
                            else ""
                        ),
                        "br_lambda_effective_mean": "",
                        "br_gini_attack_frac": "",
                        "br_gini_safe_frac": "",
                        "br_g_max_mean": "",
                        "br_g_tilde_mean": "",
                        "br_d_tilde_mean": "",
                        "gini_sample": "",
                        "delta_sample": "",
                        "swap_count_mean": "",
                        "swap_count_min": "",
                        "swap_count_max": "",
                        "swap_ratio_mean": "",
                        "pool_size_mean": "",
                        "swap_count_prefill_mean": "",
                        "swap_count_prefill_max": "",
                        "swap_ratio_prefill_mean": "",
                        "keep_gini_mean": "",
                        "keep_gini_prefill_mean": "",
                        "rho_sample": "",
                        "rho_prefill_mean": "",
                        "w_ratio_mean": "",
                        "w_ratio_prefill_mean": "",
                        "set_ndcg_mean": "",
                        "set_ndcg_prefill_mean": "",
                        "keep_div_mean": "",
                        "keep_div_prefill_mean": "",
                        "swap_yield_mean": "",
                        "swap_yield_prefill_mean": "",
                        "delta_layer_mean": "",
                        "delta_layer_prefill_mean": "",
                        "online_n": "",
                        "online_n_commits": "",
                        "online_stable": "",
                        "online_edges_policy": "",
                        "online_edges_shadow": "",
                        "pareto_candidate_count_mean": "",
                        "pareto_candidate_count_prefill_mean": "",
                        "pareto_frontier_count_mean": "",
                        "pareto_frontier_count_prefill_mean": "",
                        "pareto_feasible_count_mean": "",
                        "pareto_feasible_count_prefill_mean": "",
                        "pareto_value_gain_mean": "",
                        "pareto_value_gain_prefill_mean": "",
                        "pareto_attention_distortion_mean": "",
                        "pareto_attention_distortion_prefill_mean": "",
                        "evict_v_top_ratio_mean": "",
                        "evict_v_top_ratio_prefill_mean": "",
                        "evict_v_beat_frac_mean": "",
                        "evict_v_beat_frac_prefill_mean": "",
                        "evict_r_margin_mean": "",
                        "evict_r_margin_prefill_mean": "",
                        "evict_above_keep_vmean_frac_mean": "",
                        "evict_gate_off_frac": "",
                        "decode_fallback_triggered": "",
                        "decode_fallback_step": "",
                        "decode_guard_rep4_peak": "",
                        "adaptive_guard_version": "",
                        "decode_guard_version": "",
                        "decode_guard_phase": "",
                        "decode_guard_rep4_mid": "",
                        "decode_guard_rep4_final": "",
                        "decode_guard_tau_mode": "",
                        "decode_guard_tau_beta": "",
                        "decode_guard_tau_mid": "",
                        "decode_guard_tau_final": "",
                        "rerank_policy_total_s": "",
                        "rerank_policy_prefill_s": "",
                        "rerank_policy_decode_s": "",
                        "rerank_policy_by_layer_json": "{}",
                        "runtime_seconds": "",
                        "eviction_layer_stats_json": "[]",
                        "implementation_variant": implementation_variant(),
                        "error": "",
                    }
                    if getattr(args, "parity_trace", False):
                        row["parity_trace_json"] = ""
                    if getattr(args, "profile_dynamic", False):
                        row["layer_parallel"] = ""
                        row["dyn_profile_prefill_forward_s"] = ""
                        row["dyn_profile_prefill_post_s"] = ""
                        row["dyn_profile_decode_forward_s"] = ""
                        row["dyn_profile_decode_policy_s"] = ""
                        row["dyn_profile_decode_cache_s"] = ""
                    if getattr(args, "shuffle_v", False):
                        row["shuffle_v"] = 1
                        row["shuffle_v_seed"] = int(getattr(args, "shuffle_v_seed", 42))
                    full_layer_stats_json = "[]"
                    started = time.perf_counter()
                    try:
                        if _is_real_dynamic_strategy(strategy):
                            prediction, dyn_stats = run_real_dynamic_generation(
                                model=model,
                                tokenizer=tokenizer,
                                prompt=prompt,
                                strategy=strategy,
                                budget_ratio=args.budget_ratio,
                                overflow_ratio=args.overflow_ratio,
                                alpha=0.0 if alpha is None else float(alpha),
                                delta=args.delta,
                                sink_size=args.sink_size,
                                local_size=args.local_size,
                                max_length=args.max_length,
                                max_new_tokens=args.max_new_tokens,
                                seed=args.seed,
                                profile_dynamic=args.profile_dynamic,
                                prefill_chunk_size=args.prefill_chunk_size,
                                freq_gamma=getattr(args, "freq_gamma", 0.0),
                                ndcg_mode=getattr(args, "ndcg_mode", "set"),
                                delta_mode=getattr(args, "delta_mode", "fixed"),
                                gini_lo=float(getattr(args, "gini_lo", 0.30)),
                                gini_hi=float(getattr(args, "gini_hi", 0.70)),
                                delta_hi=float(getattr(args, "delta_hi", 0.99)),
                                delta_lo=float(getattr(args, "delta_lo", 0.85)),
                                g0=float(getattr(args, "g0", 1.0)),
                                g1=float(getattr(args, "g1", 0.8)),
                                window_p=float(getattr(args, "window_p", 1.0)),
                                w_cap=float(getattr(args, "w_cap", 0.15)),
                                w_fixed=getattr(args, "w_fixed", None),
                                foam_alpha=float(getattr(args, "foam_alpha", 2.0)),
                                foam_w_cap=float(getattr(args, "foam_w_cap", 0.20)),
                                foam_k_floor_ratio=float(
                                    getattr(args, "foam_k_floor_ratio", 0.05)
                                ),
                                foam_kappa_gate=float(
                                    getattr(args, "foam_kappa_gate", 0.0)
                                ),
                                foam_w_min=float(getattr(args, "foam_w_min", 0.0)),
                                foam_abstain_gini=getattr(args, "foam_abstain_gini", None),
                                pareto_min_ndcg=float(
                                    getattr(args, "pareto_min_ndcg", 0.85)
                                ),
                                pareto_swap_cap=float(
                                    getattr(args, "pareto_swap_cap", 0.40)
                                ),
                                pareto_w_target=getattr(args, "pareto_w_target", None),
                                pareto_w_tol=float(getattr(args, "pareto_w_tol", 0.025)),
                                br_lambda=float(getattr(args, "br_lambda", 1.0)),
                                br_min_keep_div=float(getattr(args, "br_min_keep_div", 0.0)),
                                br_lambda_safe=float(getattr(args, "br_lambda_safe", 1.0)),
                                br_lambda_attack=float(getattr(args, "br_lambda_attack", 0.5)),
                                br_gini_threshold=float(getattr(args, "br_gini_threshold", 0.28)),
                                br_delta_lattice=(
                                    tuple(float(x) for x in getattr(args, "br_delta_lattice"))
                                    if getattr(args, "br_delta_lattice", None)
                                    else None
                                ),
                                anchor_budget_ratio=float(
                                    getattr(args, "anchor_budget_ratio", 0.5)
                                ),
                                decode_guard=bool(getattr(args, "decode_guard", False)),
                                decode_guard_tau=float(getattr(args, "decode_guard_tau", 0.3)),
                                decode_guard_tau_mode=str(
                                    getattr(args, "decode_guard_tau_mode", "fixed")
                                ),
                                decode_guard_tau_beta=float(
                                    getattr(args, "decode_guard_tau_beta", 0.15)
                                ),
                                decode_guard_tau_l_ref=int(
                                    getattr(args, "decode_guard_tau_l_ref", 128)
                                ),
                                decode_guard_tau_max=float(
                                    getattr(args, "decode_guard_tau_max", 0.65)
                                ),
                                decode_guard_window=int(getattr(args, "decode_guard_window", 64)),
                                decode_guard_version=int(getattr(args, "decode_guard_version", 1)),
                                adaptive_guard_version=int(getattr(args, "adaptive_guard_version", 1)),
                                gini_bin_edges=getattr(args, "gini_bin_edges_resolved", None),
                                delta_tiers=getattr(args, "delta_tiers_resolved", None),
                                evict_gate_threshold=getattr(args, "evict_gate_threshold", None),
                                online_gini_scheduler=online_gini_scheduler,
                                parity_trace=bool(getattr(args, "parity_trace", False)),
                            )
                            row["implementation_variant"] = implementation_variant()
                            if getattr(args, "parity_trace", False):
                                _pt = getattr(dyn_stats, "parity_trace", None)
                                row["parity_trace_json"] = (
                                    ""
                                    if _pt is None
                                    else json.dumps(_pt, ensure_ascii=False)
                                )
                            row["eviction_events"] = dyn_stats.eviction_events
                            row["evicted_tokens_total"] = dyn_stats.evicted_tokens_total
                            row["prefill_tokens"] = dyn_stats.prefill_tokens
                            row["budget_tokens"] = dyn_stats.budget_tokens
                            row["ndcg_mean_after_eviction"] = (
                                "" if dyn_stats.ndcg_mean_after_eviction is None
                                else round(float(dyn_stats.ndcg_mean_after_eviction), 6)
                            )
                            row["ndcg_min_after_eviction"] = (
                                "" if dyn_stats.ndcg_min_after_eviction is None
                                else round(float(dyn_stats.ndcg_min_after_eviction), 6)
                            )
                            row["ndcg_prefill_event"] = (
                                "" if dyn_stats.ndcg_prefill_event is None
                                else round(float(dyn_stats.ndcg_prefill_event), 6)
                            )
                            row["ndcg_prefill_event_min"] = (
                                "" if dyn_stats.ndcg_prefill_event_min is None
                                else round(float(dyn_stats.ndcg_prefill_event_min), 6)
                            )
                            row["mu_star_mean"] = (
                                "" if dyn_stats.mu_star_mean is None else round(float(dyn_stats.mu_star_mean), 6)
                            )
                            row["mu_star_min"] = (
                                "" if dyn_stats.mu_star_min is None else round(float(dyn_stats.mu_star_min), 6)
                            )
                            row["rerank_iters_mean"] = (
                                "" if dyn_stats.rerank_iters_mean is None
                                else round(float(dyn_stats.rerank_iters_mean), 6)
                            )
                            row["rerank_iters_min"] = (
                                "" if dyn_stats.rerank_iters_min is None else int(dyn_stats.rerank_iters_min)
                            )
                            row["ndcg_violation_count"] = int(dyn_stats.ndcg_violation_count)
                            row["ndcg_mode"] = getattr(dyn_stats, "ndcg_mode", getattr(args, "ndcg_mode", "set"))
                            row["delta_mode"] = getattr(dyn_stats, "delta_mode", getattr(args, "delta_mode", "fixed"))
                            row["gini_sample"] = (
                                "" if dyn_stats.gini_sample is None else round(float(dyn_stats.gini_sample), 6)
                            )
                            row["delta_sample"] = (
                                "" if dyn_stats.delta_sample is None else round(float(dyn_stats.delta_sample), 6)
                            )
                            for _swk, _swf in (
                                ("swap_count_mean", "swap_count_mean"),
                                ("swap_count_min", "swap_count_min"),
                                ("swap_count_max", "swap_count_max"),
                                ("swap_ratio_mean", "swap_ratio_mean"),
                                ("pool_size_mean", "pool_size_mean"),
                                ("swap_count_prefill_mean", "swap_count_prefill_mean"),
                                ("swap_count_prefill_max", "swap_count_prefill_max"),
                                ("swap_ratio_prefill_mean", "swap_ratio_prefill_mean"),
                                ("keep_gini_mean", "keep_gini_mean"),
                                ("keep_gini_prefill_mean", "keep_gini_prefill_mean"),
                                ("br_lambda_effective_mean", "br_lambda_effective_mean"),
                                ("br_gini_attack_frac", "br_gini_attack_frac"),
                                ("br_gini_safe_frac", "br_gini_safe_frac"),
                                ("br_g_max_mean", "br_g_max_mean"),
                                ("br_g_tilde_mean", "br_g_tilde_mean"),
                                ("br_d_tilde_mean", "br_d_tilde_mean"),
                                ("rho_sample", "rho_sample"),
                                ("rho_prefill_mean", "rho_prefill_mean"),
                                ("w_ratio_mean", "w_ratio_mean"),
                                ("w_ratio_prefill_mean", "w_ratio_prefill_mean"),
                                ("set_ndcg_mean", "set_ndcg_mean"),
                                ("set_ndcg_prefill_mean", "set_ndcg_prefill_mean"),
                                ("keep_div_mean", "keep_div_mean"),
                                ("keep_div_prefill_mean", "keep_div_prefill_mean"),
                                ("swap_yield_mean", "swap_yield_mean"),
                                ("swap_yield_prefill_mean", "swap_yield_prefill_mean"),
                                ("delta_layer_mean", "delta_layer_mean"),
                                ("delta_layer_prefill_mean", "delta_layer_prefill_mean"),
                                ("pareto_candidate_count_mean", "pareto_candidate_count_mean"),
                                (
                                    "pareto_candidate_count_prefill_mean",
                                    "pareto_candidate_count_prefill_mean",
                                ),
                                ("pareto_frontier_count_mean", "pareto_frontier_count_mean"),
                                (
                                    "pareto_frontier_count_prefill_mean",
                                    "pareto_frontier_count_prefill_mean",
                                ),
                                ("pareto_feasible_count_mean", "pareto_feasible_count_mean"),
                                (
                                    "pareto_feasible_count_prefill_mean",
                                    "pareto_feasible_count_prefill_mean",
                                ),
                                ("pareto_value_gain_mean", "pareto_value_gain_mean"),
                                (
                                    "pareto_value_gain_prefill_mean",
                                    "pareto_value_gain_prefill_mean",
                                ),
                                (
                                    "pareto_attention_distortion_mean",
                                    "pareto_attention_distortion_mean",
                                ),
                                (
                                    "pareto_attention_distortion_prefill_mean",
                                    "pareto_attention_distortion_prefill_mean",
                                ),
                                ("evict_v_top_ratio_mean", "evict_v_top_ratio_mean"),
                                ("evict_v_top_ratio_prefill_mean", "evict_v_top_ratio_prefill_mean"),
                                ("evict_v_beat_frac_mean", "evict_v_beat_frac_mean"),
                                ("evict_v_beat_frac_prefill_mean", "evict_v_beat_frac_prefill_mean"),
                                ("evict_r_margin_mean", "evict_r_margin_mean"),
                                ("evict_r_margin_prefill_mean", "evict_r_margin_prefill_mean"),
                                ("evict_above_keep_vmean_frac_mean", "evict_above_keep_vmean_frac_mean"),
                                ("evict_gate_off_frac", "evict_gate_off_frac"),
                            ):
                                _val = getattr(dyn_stats, _swf, None)
                                if _val is None:
                                    row[_swk] = ""
                                elif _swf.endswith("_max") or _swf.endswith("_min"):
                                    row[_swk] = int(_val)
                                else:
                                    row[_swk] = round(float(_val), 6)
                            _on = getattr(dyn_stats, "online_n", None)
                            row["online_n"] = "" if _on is None else int(_on)
                            _onc = getattr(dyn_stats, "online_n_commits", None)
                            row["online_n_commits"] = "" if _onc is None else int(_onc)
                            _ost = getattr(dyn_stats, "online_stable", None)
                            row["online_stable"] = (
                                "" if _ost is None else (1 if _ost else 0)
                            )
                            _oep = getattr(dyn_stats, "online_edges_policy", None)
                            row["online_edges_policy"] = "" if _oep is None else str(_oep)
                            _oes = getattr(dyn_stats, "online_edges_shadow", None)
                            row["online_edges_shadow"] = "" if _oes is None else str(_oes)
                            if _is_real_dynamic_strategy(strategy) and getattr(
                                args, "decode_guard", False
                            ):
                                row["decode_fallback_triggered"] = (
                                    1 if getattr(dyn_stats, "decode_fallback_triggered", False) else 0
                                )
                            else:
                                row["decode_fallback_triggered"] = (
                                    "" if not getattr(dyn_stats, "decode_fallback_triggered", False) else 1
                                )
                            _dfs = getattr(dyn_stats, "decode_fallback_step", None)
                            row["decode_fallback_step"] = "" if _dfs is None else int(_dfs)
                            _drp = getattr(dyn_stats, "decode_guard_rep4_peak", None)
                            row["decode_guard_rep4_peak"] = (
                                "" if _drp is None else round(float(_drp), 6)
                            )
                            row["adaptive_guard_version"] = int(
                                getattr(dyn_stats, "adaptive_guard_version", getattr(args, "adaptive_guard_version", 1))
                            )
                            row["decode_guard_version"] = (
                                int(getattr(dyn_stats, "decode_guard_version", 1))
                                if getattr(args, "decode_guard", False)
                                else ""
                            )
                            _phase = getattr(dyn_stats, "decode_guard_phase", "") or ""
                            row["decode_guard_phase"] = _phase if getattr(args, "decode_guard", False) else ""
                            _drm = getattr(dyn_stats, "decode_guard_rep4_mid", None)
                            row["decode_guard_rep4_mid"] = (
                                "" if _drm is None else round(float(_drm), 6)
                            )
                            _drf = getattr(dyn_stats, "decode_guard_rep4_final", None)
                            row["decode_guard_rep4_final"] = (
                                "" if _drf is None else round(float(_drf), 6)
                            )
                            if getattr(args, "decode_guard", False):
                                row["decode_guard_tau_mode"] = str(
                                    getattr(args, "decode_guard_tau_mode", "fixed")
                                )
                                row["decode_guard_tau_beta"] = float(
                                    getattr(args, "decode_guard_tau_beta", 0.15)
                                )
                            else:
                                row["decode_guard_tau_mode"] = ""
                                row["decode_guard_tau_beta"] = ""
                            _dtm = getattr(dyn_stats, "decode_guard_tau_mid", None)
                            row["decode_guard_tau_mid"] = (
                                "" if _dtm is None else round(float(_dtm), 6)
                            )
                            _dtf = getattr(dyn_stats, "decode_guard_tau_final", None)
                            row["decode_guard_tau_final"] = (
                                "" if _dtf is None else round(float(_dtf), 6)
                            )
                            row["rerank_policy_total_s"] = (
                                "" if dyn_stats.rerank_policy_total_s is None else dyn_stats.rerank_policy_total_s
                            )
                            row["rerank_policy_prefill_s"] = (
                                "" if dyn_stats.rerank_policy_prefill_s is None else dyn_stats.rerank_policy_prefill_s
                            )
                            row["rerank_policy_decode_s"] = (
                                "" if dyn_stats.rerank_policy_decode_s is None else dyn_stats.rerank_policy_decode_s
                            )
                            row["rerank_policy_by_layer_json"] = dyn_stats.rerank_policy_by_layer_json
                            if getattr(dyn_stats, "attention_prefill_path_actual", ""):
                                row["attention_prefill_path"] = dyn_stats.attention_prefill_path_actual
                            if args.profile_dynamic:
                                row["layer_parallel"] = int(dyn_stats.layer_parallel)
                                row["dyn_profile_prefill_forward_s"] = (
                                    "" if dyn_stats.profile_prefill_forward_s is None
                                    else dyn_stats.profile_prefill_forward_s
                                )
                                row["dyn_profile_prefill_post_s"] = (
                                    "" if dyn_stats.profile_prefill_post_s is None
                                    else dyn_stats.profile_prefill_post_s
                                )
                                row["dyn_profile_decode_forward_s"] = (
                                    "" if dyn_stats.profile_decode_forward_s is None
                                    else dyn_stats.profile_decode_forward_s
                                )
                                row["dyn_profile_decode_policy_s"] = (
                                    "" if dyn_stats.profile_decode_policy_s is None
                                    else dyn_stats.profile_decode_policy_s
                                )
                                row["dyn_profile_decode_cache_s"] = (
                                    "" if dyn_stats.profile_decode_cache_s is None
                                    else dyn_stats.profile_decode_cache_s
                                )
                            full_layer_stats_json = dyn_stats.eviction_layer_stats_json
                            row["eviction_layer_stats_json"] = _compact_eviction_stats(
                                strategy,
                                row.get("eviction_events"),
                                row.get("ndcg_min_after_eviction"),
                                row.get("mu_star_min"),
                                row.get("rerank_iters_mean"),
                                row.get("ndcg_violation_count"),
                            )
                        else:
                            m_infer = model_full_kv if strategy == "full_kv" and model_full_kv is not None else model
                            prediction = simulate_kv_compression(
                                m_infer, tokenizer, prompt,
                                context_char_start=context_char_start,
                                context_char_end=context_char_end,
                                budget_ratio=args.budget_ratio,
                                strategy=strategy,
                                alpha=0.0 if alpha is None else float(alpha),
                                delta=args.delta,
                                sink_size=args.sink_size,
                                local_size=args.local_size,
                                max_length=args.max_length,
                                max_new_tokens=args.max_new_tokens,
                                prefill_chunk_size=getattr(args, "prefill_chunk_size", 256),
                            )
                        _set_legacy_metrics(row, prediction, answers)
                        _set_ab_metrics(row, dataset=dataset_name, prediction=prediction,
                                        reference=reference, context=faithfulness_ctx,
                                        source_context=context_text_full)
                    except Exception as exc:
                        row["error"] = str(exc)
                    finally:
                        _release_cuda_memory()
                    row["runtime_seconds"] = round(float(time.perf_counter() - started), 3)
                    if row["eviction_layer_stats_json"] == "[]":
                        row["eviction_layer_stats_json"] = _compact_eviction_stats(
                            strategy,
                            row.get("eviction_events"),
                            row.get("ndcg_min_after_eviction"),
                            row.get("mu_star_min"),
                            row.get("rerank_iters_mean"),
                            row.get("ndcg_violation_count"),
                        )
                    writer.writerow(row)
                    csv_fp.flush()
                    payload = {k: row[k] for k in row}
                    # CSV already stores compact eviction_layer_stats_json. The full
                    # per-layer dump is ~15 MB/sample on Pyramid/Snap and filled /home.
                    json_fp.write(json.dumps(payload, ensure_ascii=False) + "\n")
                    json_fp.flush()
                    rows_by_strategy.setdefault(strategy, []).append(row)
                    print(
                        f"[{sample_idx + 1}/{len(samples)}] {sample_id} {strategy_raw}->{strategy} "
                        f"alpha={row['alpha']} NativeScore={row.get('NativeScore', '')} "
                        f"FactRecall={row.get('FactRecall_proxy', '')} Unsupp={row.get('UnsupportedRate_proxy', '')} "
                        f"evict={row.get('evicted_tokens_total', '')} "
                        f"err={row['error'][:80] if row['error'] else ''}",
                        flush=True,
                    )
    finally:
        csv_fp.close()
        json_fp.close()

    print(f"saved headroom CSV: {output_path}", flush=True)
    print(f"saved headroom JSON (NDJSON): {json_path}", flush=True)

    if not args.no_wandb:
        profile_snap = ROOT / "results" / "phase1" / "profile"
        _profile_uploaded = False
        for strategy, rows in rows_by_strategy.items():
            alpha_for_run = None
            if rows and rows[0].get("alpha") not in (None, ""):
                try:
                    alpha_for_run = float(rows[0]["alpha"])
                except (TypeError, ValueError):
                    alpha_for_run = None
            run = maybe_init_wandb(args, dataset_name, strategy, alpha_for_run, n_actual=len(samples))
            prof_arg = profile_snap if not _profile_uploaded else None
            log_strategy_run(
                run, rows, dataset_name, strategy, output_path, json_path, profile_dir=prof_arg
            )
            if prof_arg is not None:
                _profile_uploaded = True
            if run is not None:
                run.finish()

    return rows_by_strategy


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Phase 1 B-gap / RankKV headroom evaluation",
        epilog=(
            "--eval-batch-size: default 1 (one sample per forward). Values >1 are not implemented; "
            "use multi-process × multi-GPU with batch=1 per process for throughput. "
            "Future batch>1 requires identical max_length and aligned prompt templates."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n-samples", type=int, default=20)
    parser.add_argument("--max-length", type=int, default=4096,
                        help="Adaptive smoke max length for this dataset (recommended_smoke_max_length)")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--budget-ratio", type=float, default=0.5)
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="CSV path; sibling .json (NDJSON) is always written. Default basename gets _YYYYMMDD_HHMMSS unless disabled.",
    )
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES,
                        help="Strategy names; prefer full_kv/h2o_dynamic_per_layer/rankkv_dynamic_per_layer/random_dynamic_per_layer")
    parser.add_argument("--delta", type=float, default=0.9)
    parser.add_argument(
        "--freq-gamma",
        type=float,
        default=0.0,
        help="Frequency discount gamma for rankkv_freq_dynamic_per_layer (0=canonical RankKV).",
    )
    parser.add_argument(
        "--ndcg-mode",
        choices=["set", "pos", "window", "entropy_foam", "entropy_foam_v2"],
        default="set",
        help="NDCG variant for RankKV re-ranking: 'set' (canonical attention coverage), "
             "'pos' (FairSort-style 1/log2(pos+1) position discount), 'window' "
             "(猜想3 Gini-gated 回马枪: no delta/bisection, W from keep-Gini, NDCG>=1-w), "
             "'entropy_foam' (v1: K_eff=⌊M−N_eff⌋ + μ@δ), "
             "or 'entropy_foam_v2' (calibrated α·κ·M + w_cap + K_floor + μ@δ).",
    )
    parser.add_argument(
        "--delta-mode",
        choices=[
            "fixed",
            "adaptive_gini",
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
        ],
        default="fixed",
        help="Delta policy: fixed | adaptive_gini (sample-level) | "
             "pareto_swap_cap_v1 (cap + max-u; not equal-dose) | "
             "pareto_target_dose_band_v1 (CAL-matched w_target±tol + max-u) | "
             "benefit_risk_v2 (Gini-free G−λD on δ lattice; G=Δv/B, D=1−NDCG) | "
             "benefit_risk_gini_lambda_v1 (keep-Gini → λ_eff; high Gini → low λ) | "
             "normalized_benefit_risk_v1 (NBR: G̃−λ̃D̃; G̃=G/G_max, D̃=D/0.15) | "
             "benefit_risk_fixed_dose_v2 / teacher_dose_v2 / max_u_v2 (ablations) | "
             "adaptive_keep_gini_discrete (per-layer keep-Gini five tiers) | "
             "adaptive_keep_gini_discrete_v2 (four tiers, no 0.80) | "
             "adaptive_keep_gini_discrete_v2_rev (G4 bins/tiers, reverse polarity) | "
             "adaptive_keep_gini_discrete_v3 (three tiers, no 0.80/0.85) | "
             "adaptive_keep_gini_discrete_v4 (five tiers incl. 0.80, guard v2) | "
             "adaptive_keep_gini_discrete_v5 (six safer-dense tiers, rare 0.85) | "
             "adaptive_keep_gini_discrete_d9 (nine mid-dense tiers) | "
             "adaptive_keep_gini_online_quantile_v1 (sample-local equal-mass rank→G4 tiers) | "
             "adaptive_keep_gini_online_band_v1 (cross-sample Q25 band + hysteresis) | "
             "adaptive_keep_gini_online_quartile_v2 (cross-sample empirical quartiles + hysteresis) | "
             "adaptive_keep_entropy_discrete_v2 (four tiers via keep Shannon H_norm) | "
             "adaptive_keep_entropy_discrete_v5 (six safer-dense tiers via H_norm) | "
             "adaptive_border_rho_discrete_v1 (four tiers via border-rho gate).",
    )
    parser.add_argument(
        "--gini-bins-json",
        type=Path,
        default=None,
        help="JSON with bin_edges for adaptive_keep_gini_discrete (default: keep_gini_quintile_bins.json).",
    )
    parser.add_argument(
        "--gini-bin-edges",
        type=float,
        nargs=4,
        default=None,
        metavar=("E0", "E1", "E2", "E3"),
        help="Override four ascending Gini bin edges for adaptive_keep_gini_discrete.",
    )
    parser.add_argument("--gini-lo", type=float, default=0.30, help="Low Gini anchor for adaptive_gini mapping.")
    parser.add_argument("--gini-hi", type=float, default=0.70, help="High Gini anchor for adaptive delta mapping.")
    parser.add_argument("--delta-hi", type=float, default=0.99, help="delta at gini_lo (low monopoly -> conservative).")
    parser.add_argument("--delta-lo", type=float, default=0.85, help="delta at gini_hi (high monopoly -> aggressive).")
    parser.add_argument("--g0", type=float, default=1.0,
                        help="Window-mode Gini gate: keep_gini < g0 -> W=0 (pure H2O). "
                             "g0=1.0 = Gini-probe (all W=0, dump keep_gini only).")
    parser.add_argument("--g1", type=float, default=0.8,
                        help="Window-mode Gini upper anchor: w = w_cap * clip((g-g0)/(g1-g0),0,1)^p.")
    parser.add_argument("--window-p", type=float, default=1.0, help="Window-mode exponent on the Gini fraction.")
    parser.add_argument("--w-cap", type=float, default=0.15,
                        help="Window-mode cap on w=W/B_mid (NDCG>=1-w_cap=0.85 by construction).")
    parser.add_argument("--w-fixed", type=float, default=None,
                        help="Window-mode fixed W/B_mid ratio (bypasses Gini scaling; e.g. 0.1).")
    parser.add_argument(
        "--foam-alpha",
        type=float,
        default=2.0,
        help="EntropyFoam v2: scale on κ·M for K_raw (DESIGN-locked default 2.0).",
    )
    parser.add_argument(
        "--foam-w-cap",
        type=float,
        default=0.20,
        help="EntropyFoam v2: hard cap on K_eff/M (default 0.20).",
    )
    parser.add_argument(
        "--foam-k-floor-ratio",
        type=float,
        default=0.05,
        help="EntropyFoam v2: K_floor/M when κ gate passes (default 0.05).",
    )
    parser.add_argument(
        "--foam-kappa-gate",
        type=float,
        default=0.0,
        help=(
            "EntropyFoam v2: if >0 and κ≤gate → K_eff=0 (abstain); "
            "if 0, always apply K_floor (legacy DESIGN default)."
        ),
    )
    parser.add_argument(
        "--foam-w-min",
        type=float,
        default=0.0,
        help=(
            "EntropyFoam v2: if K_raw/M < w_min → K_eff=0 (tiny-window abstain). "
            "Default 0 disables. Prefer with --foam-k-floor-ratio 0."
        ),
    )
    parser.add_argument(
        "--foam-abstain-gini",
        type=float,
        default=None,
        help=(
            "EntropyFoam: keep_gini ≤ threshold → pure H2O (NDCG=1) on that layer. "
            "DESIGN probe: 0.26 matches G4 e026 δ=1 edge on QMSum n=20."
        ),
    )
    parser.add_argument(
        "--pareto-min-ndcg",
        type=float,
        default=0.85,
        help="Pareto controller hard attention-NDCG floor. This is a risk constraint, not a Gini tier.",
    )
    parser.add_argument(
        "--pareto-swap-cap",
        type=float,
        default=0.40,
        help="Pareto hard ceiling on keep-set intervention |S\\S*|/B (0=pure H2O).",
    )
    parser.add_argument(
        "--pareto-w-target",
        type=float,
        default=None,
        help="Target keep-div for pareto_target_dose_band_v1 (CAL action-matched; no outcome tuning).",
    )
    parser.add_argument(
        "--pareto-w-tol",
        type=float,
        default=0.025,
        help="Absolute dose band half-width around --pareto-w-target.",
    )
    parser.add_argument(
        "--br-lambda",
        type=float,
        default=1.0,
        help="Benefit–risk tradeoff λ for benefit_risk_* modes (score = G − λ·D, D=1−NDCG).",
    )
    parser.add_argument(
        "--br-min-keep-div",
        type=float,
        default=0.0,
        help="Optional keep_div floor for non-anchor benefit_risk candidates (0=disabled; MVP default).",
    )
    parser.add_argument(
        "--br-delta-lattice",
        type=float,
        nargs="+",
        default=None,
        help="δ action lattice for benefit_risk_* (default: 1.0 0.99 0.97 0.95 0.90 0.85).",
    )
    parser.add_argument(
        "--br-lambda-safe",
        type=float,
        default=1.0,
        help="BR-Gλ: λ when keep-Gini <= threshold (conservative / high risk price).",
    )
    parser.add_argument(
        "--br-lambda-attack",
        type=float,
        default=0.5,
        help="BR-Gλ: λ when keep-Gini > threshold (aggressive / low risk price).",
    )
    parser.add_argument(
        "--br-gini-threshold",
        type=float,
        default=0.28,
        help="BR-Gλ keep-Gini threshold (frozen default = G4 mid quartile edge 0.28).",
    )
    parser.add_argument(
        "--anchor-budget-ratio",
        type=float,
        default=0.5,
        help="Marginal v-fill anchor budget ratio (H2O keep at this B; extra capacity filled by v).",
    )
    parser.add_argument(
        "--evict-gate-threshold",
        type=float,
        default=None,
        help="Foam on/off: fire RankKV only when evict_above_keep_vmean_frac >= threshold "
             "(None=disabled). Typical probe 0.25. Gini still doses delta when open.",
    )
    parser.add_argument(
        "--decode-guard",
        action="store_true",
        help="Enable decode Rep4 guard: restart entire sample as H2O on repetition.",
    )
    parser.add_argument(
        "--decode-guard-tau",
        type=float,
        default=0.3,
        help="Rep4 threshold for decode guard (default 0.3).",
    )
    parser.add_argument(
        "--decode-guard-tau-mode",
        choices=("fixed", "length"),
        default="fixed",
        help="Decode guard tau: fixed constant or length-scaled tau(L).",
    )
    parser.add_argument(
        "--decode-guard-tau-beta",
        type=float,
        default=0.15,
        help="Beta for length-scaled tau(L)=tau_0+beta*log2(L/l_ref).",
    )
    parser.add_argument(
        "--decode-guard-tau-l-ref",
        type=int,
        default=128,
        help="Reference length L_ref for length-scaled decode guard tau.",
    )
    parser.add_argument(
        "--decode-guard-tau-max",
        type=float,
        default=0.65,
        help="Upper clamp for length-scaled decode guard tau.",
    )
    parser.add_argument(
        "--adaptive-guard-version",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="adaptive+guard v2: four delta tiers + mid/end Rep4 checks; "
             "v3: three tiers (no 0.85) + same guard; "
             "v4: five tiers (restore 0.80) + same guard (implies --decode-guard).",
    )
    parser.add_argument(
        "--shuffle-v",
        action="store_true",
        help="P1 ablation: permute production v among middle-region (eviction-eligible) "
             "tokens per layer per select. Same RankKV/G4/a/δ; pairing destroyed. "
             "Sets RANKKV_SHUFFLE_V=1 for RankKVPolicy (does not shuffle a).",
    )
    parser.add_argument(
        "--shuffle-v-seed",
        type=int,
        default=42,
        help="RNG seed for --shuffle-v permutations (default 42).",
    )
    parser.add_argument(
        "--decode-guard-window",
        type=int,
        default=64,
        help="Monitor Rep4 only within first N decode tokens (default 64).",
    )
    parser.add_argument("--sink-size", type=int, default=4)
    parser.add_argument("--local-size", type=int, default=256)
    parser.add_argument("--truncation-mode", choices=["left", "right", "middle"], default="middle")
    parser.add_argument("--sample-ids-file", type=Path, default=None,
                        help="Optional whitelist of sample ids (one per line)")
    parser.add_argument(
        "--save-outputs",
        action="store_true",
        help="Deprecated: JSON is always written; flag is ignored.",
    )
    parser.add_argument(
        "--no-output-timestamp",
        action="store_true",
        help="Do not append _YYYYMMDD_HHMMSS before .csv/.json suffix (default: append timestamp).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overflow-ratio", type=float, default=0.10,
                        help="RankKV high-water overflow ratio (B_high = B*(1+overflow_ratio)); H2O per-paper uses immediate >B trigger.")
    parser.add_argument(
        "--profile-dynamic",
        action="store_true",
        help="Record CPU wall-time breakdown for dynamic runs (perf_counter; no per-step CUDA sync) into CSV + stderr.",
    )
    parser.add_argument(
        "--parity-trace",
        action="store_true",
        help=(
            "Collect SemanticParityTrace into CSV/JSON column parity_trace_json "
            "(also enabled by RANKKV_PARITY_TRACE=1 inside real_dynamic; default off)."
        ),
    )
    parser.add_argument(
        "--prefill-chunk-size",
        type=int,
        default=1,
        help="Prefill chunk width. 1=token-by-token baseline; set >=max_length to run single-shot prefill.",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=1,
        help="Reserved: multi-sample batch (not implemented). Must be 1 for correct per-sample metrics.",
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="Physical GPU index(es), e.g. 7 or 6,7. Sets CUDA_VISIBLE_DEVICES before model load.",
    )
    parser.add_argument(
        "--device-map",
        type=str,
        default=None,
        help='HF device_map (e.g. "auto"). Auto-enabled when --gpu lists multiple devices.',
    )
    parser.add_argument(
        "--torch-dtype",
        type=str,
        default=None,
        choices=["float16", "bfloat16", "float32"],
        help="Override model dtype (default: float16; prefer bfloat16 for Qwen3-32B dual-GPU).",
    )
    return parser.parse_args()


def _resolve_device_map(args) -> str | None:
    explicit = getattr(args, "device_map", None)
    if explicit:
        return explicit
    gpu = getattr(args, "gpu", None)
    if gpu and "," in str(gpu):
        return "auto"
    return None


def _resolve_dtype(args) -> "torch.dtype":
    import torch

    name = getattr(args, "torch_dtype", None)
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    # Heuristic: Qwen3 / large multi-GPU → bf16
    path = str(getattr(args, "model_path", "") or "").lower()
    if "qwen3" in path or _resolve_device_map(args) == "auto":
        return torch.bfloat16
    return torch.float16


def main() -> int:
    args = parse_args()
    _apply_gpu_arg(getattr(args, "gpu", None))
    args.output_timestamp_enabled = not args.no_output_timestamp
    args.output_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if args.save_outputs:
        print("[run_headroom] note: --save-outputs is deprecated; JSON is always written.", flush=True)
    if getattr(args, "shuffle_v", False):
        os.environ["RANKKV_SHUFFLE_V"] = "1"
        os.environ["RANKKV_SHUFFLE_V_SEED"] = str(int(getattr(args, "shuffle_v_seed", 42)))
        print(
            "[run_headroom] shuffle-v ON: permute production v on middle-region "
            f"per layer per select (seed={getattr(args, 'shuffle_v_seed', 42)}); "
            "a / G4 δ / Algorithm 1 polarity unchanged",
            flush=True,
        )

    print(f"[run_headroom] dataset={args.dataset} max_length={args.max_length} "
          f"budget={args.budget_ratio} truncation={args.truncation_mode} strategies={args.strategies}", flush=True)
    print(
        f"[run_headroom] sample_ids_file={args.sample_ids_file} "
        f"output_ts={'on' if args.output_timestamp_enabled else 'off'} "

        f"dynamic_layer_parallel=False profile_dynamic={args.profile_dynamic} "
        f"eval_batch_size={getattr(args, 'eval_batch_size', 1)}",
        flush=True,
    )
    eb = int(getattr(args, "eval_batch_size", 1))
    if eb != 1:
        print(
            "[run_headroom] WARNING: --eval-batch-size>1 is not supported; forcing batch 1 per sample.",
            flush=True,
        )

    gini_bin_edges = None
    delta_tiers = None
    agv = int(getattr(args, "adaptive_guard_version", 1))
    if agv == 4:
        args.decode_guard = True
        args.decode_guard_version = 2
        _delta_mode_cli = any(
            a == "--delta-mode" or a.startswith("--delta-mode=") for a in sys.argv
        )
        if not _delta_mode_cli and getattr(args, "delta_mode", "fixed") == "fixed":
            args.delta_mode = "adaptive_keep_gini_discrete_v4"
        if not getattr(args, "gini_bins_json", None) and getattr(
            args, "delta_mode", ""
        ).startswith("adaptive_keep_gini"):
            args.gini_bins_json = DEFAULT_BINS_JSON_V4
    elif agv == 3:
        args.decode_guard = True
        args.decode_guard_version = 2
        _delta_mode_cli = any(
            a == "--delta-mode" or a.startswith("--delta-mode=") for a in sys.argv
        )
        if not _delta_mode_cli and getattr(args, "delta_mode", "fixed") == "fixed":
            args.delta_mode = "adaptive_keep_gini_discrete_v3"
        if not getattr(args, "gini_bins_json", None) and getattr(
            args, "delta_mode", ""
        ).startswith("adaptive_keep_gini"):
            args.gini_bins_json = DEFAULT_BINS_JSON_V3
    elif agv == 2:
        args.decode_guard = True
        args.decode_guard_version = 2
        # Convenience default → G4 only when user did NOT pass --delta-mode
        # (explicit `--delta-mode fixed --delta 0.99` must stay microsurgery).
        _delta_mode_cli = any(
            a == "--delta-mode" or a.startswith("--delta-mode=") for a in sys.argv
        )
        if not _delta_mode_cli and getattr(args, "delta_mode", "fixed") == "fixed":
            args.delta_mode = "adaptive_keep_gini_discrete_v2"
        if not getattr(args, "gini_bins_json", None) and getattr(
            args, "delta_mode", ""
        ).startswith("adaptive_keep_gini"):
            args.gini_bins_json = DEFAULT_BINS_JSON_V2
    else:
        args.decode_guard_version = 1

    # Entropy-foam: freeze δ₀=0.85 unless user explicitly passed --delta.
    if getattr(args, "ndcg_mode", "set") in {"entropy_foam", "entropy_foam_v2"}:
        _delta_cli = any(a == "--delta" or a.startswith("--delta=") for a in sys.argv)
        if not _delta_cli:
            args.delta = 0.85
        print(
            f"[run_headroom] {args.ndcg_mode}: delta(δ₀)={args.delta} "
            f"foam_alpha={getattr(args, 'foam_alpha', 2.0)} "
            f"foam_w_cap={getattr(args, 'foam_w_cap', 0.20)} "
            f"foam_k_floor_ratio={getattr(args, 'foam_k_floor_ratio', 0.05)} "
            f"foam_kappa_gate={getattr(args, 'foam_kappa_gate', 0.0)} "
            f"foam_w_min={getattr(args, 'foam_w_min', 0.0)} "
            f"foam_abstain_gini={getattr(args, 'foam_abstain_gini', None)}",
            flush=True,
        )

    if getattr(args, "gini_bin_edges", None):
        gini_bin_edges = tuple(float(x) for x in args.gini_bin_edges)
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_gini_discrete_v4":
        bins_json = getattr(args, "gini_bins_json", None)
        gini_bin_edges, delta_tiers = load_gini_bins_config(bins_json, version=4)
        print(
            f"[run_headroom] adaptive_keep_gini_discrete_v4 bin_edges={gini_bin_edges} "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_gini_discrete_v5":
        bins_json = getattr(args, "gini_bins_json", None) or DEFAULT_BINS_JSON_V5
        gini_bin_edges, delta_tiers = load_gini_bins_config(bins_json, version=5)
        print(
            f"[run_headroom] adaptive_keep_gini_discrete_v5 bin_edges={gini_bin_edges} "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_gini_discrete_d9":
        bins_json = getattr(args, "gini_bins_json", None) or DEFAULT_BINS_JSON_D9
        gini_bin_edges, delta_tiers = load_gini_bins_config(bins_json, version="d9")
        print(
            f"[run_headroom] adaptive_keep_gini_discrete_d9 bin_edges={gini_bin_edges} "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_gini_discrete_v3":
        bins_json = getattr(args, "gini_bins_json", None)
        gini_bin_edges, delta_tiers = load_gini_bins_config(bins_json, version=3)
        print(
            f"[run_headroom] adaptive_keep_gini_discrete_v3 bin_edges={gini_bin_edges} "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_gini_discrete_v2":
        bins_json = getattr(args, "gini_bins_json", None)
        gini_bin_edges, delta_tiers = load_gini_bins_config(bins_json, version=2)
        print(
            f"[run_headroom] adaptive_keep_gini_discrete_v2 bin_edges={gini_bin_edges} "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_gini_discrete_v2_rev":
        bins_json = getattr(args, "gini_bins_json", None)
        gini_bin_edges, delta_tiers = load_gini_bins_config(bins_json, version=2)
        print(
            f"[run_headroom] adaptive_keep_gini_discrete_v2_rev (reverse polarity) "
            f"bin_edges={gini_bin_edges} delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_gini_online_quantile_v1":
        gini_bin_edges = None
        delta_tiers = DELTA_TIERS_V2
        print(
            f"[run_headroom] adaptive_keep_gini_online_quantile_v1 "
            f"(sample-local equal-mass rank→δ) delta_tiers={delta_tiers} "
            f"(absolute bin_edges unused)",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") in {
        "adaptive_keep_gini_online_band_v1",
        "adaptive_keep_gini_online_quartile_v2",
    }:
        gini_bin_edges = None
        delta_tiers = DELTA_TIERS_V2
        print(
            f"[run_headroom] {args.delta_mode} "
            f"(cross-sample hysteresis; absolute bin_edges unused) "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_gini_discrete":
        bins_json = getattr(args, "gini_bins_json", None)
        gini_bin_edges = load_gini_bin_edges(bins_json, version=1)
        print(f"[run_headroom] adaptive_keep_gini_discrete bin_edges={gini_bin_edges}", flush=True)
    elif getattr(args, "delta_mode", "fixed") == "adaptive_border_rho_discrete_v1":
        bins_json = getattr(args, "gini_bins_json", None) or DEFAULT_BINS_JSON_RHO_V1
        gini_bin_edges, delta_tiers = load_rho_bins_config(bins_json)
        print(
            f"[run_headroom] adaptive_border_rho_discrete_v1 bin_edges={gini_bin_edges} "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_entropy_discrete_v2":
        bins_json = getattr(args, "gini_bins_json", None) or DEFAULT_BINS_JSON_ENTROPY_V2
        gini_bin_edges, delta_tiers = load_entropy_bins_config(bins_json, version=2)
        print(
            f"[run_headroom] adaptive_keep_entropy_discrete_v2 bin_edges={gini_bin_edges} "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    elif getattr(args, "delta_mode", "fixed") == "adaptive_keep_entropy_discrete_v5":
        bins_json = getattr(args, "gini_bins_json", None) or DEFAULT_BINS_JSON_ENTROPY_V5
        gini_bin_edges, delta_tiers = load_entropy_bins_config(bins_json, version=5)
        print(
            f"[run_headroom] adaptive_keep_entropy_discrete_v5 bin_edges={gini_bin_edges} "
            f"delta_tiers={delta_tiers}",
            flush=True,
        )
    args.gini_bin_edges_resolved = gini_bin_edges
    args.delta_tiers_resolved = delta_tiers

    sample_ids = _load_sample_ids_file(args.sample_ids_file) if args.sample_ids_file else []
    samples = list(load_longbench_dataset(dataset_name=args.dataset))
    if sample_ids:
        samples = _filter_samples_by_ids(samples, sample_ids)
    samples = samples[: args.n_samples]
    if not samples:
        print("[run_headroom] no samples to run; aborting", flush=True)
        return 1

    _log_cuda_device()
    resolved = {_resolve_strategy(s) for s in args.strategies}
    needs_dyn = any(_is_real_dynamic_strategy(s) for s in resolved)
    needs_full = "full_kv" in resolved
    model_full_kv = None
    device_map = _resolve_device_map(args)
    dtype = _resolve_dtype(args)
    max_memory = None
    if device_map is not None:
        # Qwen3-32B dual-GPU: G4 long-context OOM'd on logical GPU1 with only
        # ~10GiB reserve (weights packed too tight). Leave more activation headroom.
        path_l = str(getattr(args, "model_path", "") or "").lower()
        env_res = os.environ.get("RANKKV_MAX_MEMORY_RESERVE", "").strip()
        if env_res:
            reserve = float(env_res)
        else:
            reserve = 14.0 if "qwen3" in path_l else 10.0
        max_memory = default_dual_gpu_max_memory(reserve_gib=reserve)
    print(
        f"[run_headroom] loading model from {args.model_path} "
        f"dtype={dtype} device_map={device_map!r} max_memory={max_memory!r}",
        flush=True,
    )
    load_kw = dict(dtype=dtype, device_map=device_map, max_memory=max_memory)
    if needs_dyn and needs_full:
        if device_map is not None:
            # Dual-GPU 32B cannot host two full replicas; share one sharded model.
            model, tokenizer = load_model_and_tokenizer(
                args.model_path, attn_implementation="eager", **load_kw
            )
            model_full_kv = model
            print(
                "[run_headroom] device_map set → shared eager model for dynamic + full_kv",
                flush=True,
            )
        else:
            model, tokenizer = load_model_and_tokenizer(
                args.model_path, attn_implementation="eager", **load_kw
            )
            model_full_kv, _ = load_model_and_tokenizer(
                args.model_path, attn_implementation="sdpa", **load_kw
            )
            print("[run_headroom] loaded eager model for dynamic + sdpa model for full_kv", flush=True)
    elif needs_full:
        model, tokenizer = load_model_and_tokenizer(
            args.model_path, attn_implementation="sdpa", **load_kw
        )
        print("[run_headroom] loaded sdpa model (full_kv only run)", flush=True)
    else:
        model, tokenizer = load_model_and_tokenizer(
            args.model_path, attn_implementation="eager", **load_kw
        )
    _release_cuda_memory()
    print(f"[run_headroom] running on {len(samples)} samples", flush=True)
    started_at = datetime.now().isoformat(timespec="seconds")
    print(f"[run_headroom] started at {started_at}", flush=True)

    run(
        args=args,
        model=model,
        tokenizer=tokenizer,
        samples=samples,
        dataset_name=args.dataset,
        model_full_kv=model_full_kv,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
