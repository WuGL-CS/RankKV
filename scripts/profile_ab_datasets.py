from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
import textwrap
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
    get_question_text,
    get_sample_id,
    load_longbench_dataset,
)
from eval.ab_metrics import extract_factual_units, reference_fact_coverage
from scripts.extract_attention import build_prompt

DEFAULT_DATASETS = [
    "qmsum",
    "qasper",
    "gov_report",
    "multi_news",
    "multifieldqa_en",
    "narrativeqa",
    "hotpotqa",
]
DEFAULT_TOKENIZER = "/data/models/Meta-Llama-3.1-8B-Instruct"
DEFAULT_OUTPUT = ROOT / "results" / "phase1" / "profile" / "ab_dataset_profile_n100.csv"
DEFAULT_PER_SAMPLE = ROOT / "results" / "phase1" / "profile" / "ab_dataset_profile_n100_per_sample.jsonl"
DEFAULT_EXAMPLES_MD = ROOT / "results" / "phase1" / "profile" / "ab_dataset_examples.md"

WANDB_PROJECT = "RankKV"
WANDB_ENTITY = "wugl-hkust"
WANDB_GROUP = "phase1_bgap"
WANDB_TAGS = ["phase1", "bgap", "dataset_profile", "adaptive_length"]


def _round_up_to_1024(x: float) -> int:
    if x <= 0:
        return 1024
    return int(math.ceil(x / 1024.0) * 1024)


def _safe_quantile(values: list[int | float], q: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)


def _summary_for(values: list[int | float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0, "p25": 0.0, "p75": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "p25": _safe_quantile(values, 0.25),
        "p75": _safe_quantile(values, 0.75),
        "p90": _safe_quantile(values, 0.90),
        "p95": _safe_quantile(values, 0.95),
        "max": float(max(values)),
    }


def _select_reference(answers: list[str]) -> str:
    if not answers:
        return ""
    longest = max(answers, key=lambda x: len(x or ""))
    return longest


def _normalized_substring_in(reference: str, target: str) -> bool:
    from eval.metrics import normalize_answer_text
    if not reference or not target:
        return False
    ref_norm = normalize_answer_text(reference)
    tgt_norm = normalize_answer_text(target)
    if not ref_norm or not tgt_norm:
        return False
    return ref_norm in tgt_norm


def _safe_short(text: str, max_chars: int = 600) -> str:
    text = (text or "").strip().replace("\n", " ")
    if len(text) > max_chars:
        return text[:max_chars] + "…"
    return text


def _hash_short(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:12]


def _classify_role(mean_answer_tokens: float, mean_entities: float, dataset: str) -> str:
    is_main_strict = mean_answer_tokens >= 50 and mean_entities >= 5
    is_main_long_signal = mean_answer_tokens >= 80
    is_main = is_main_strict or is_main_long_signal
    is_candidate = mean_answer_tokens >= 25 and mean_entities >= 3
    if dataset == "qmsum" and is_main:
        return "P0_main"
    if dataset == "qasper":
        return "P0_qa_filtered"
    if dataset == "gov_report" and is_main:
        return "P1_bgap_pressure"
    if dataset == "multi_news" and is_main:
        return "P1_long_subset"
    if dataset == "multifieldqa_en":
        return "P2_aux"
    if dataset in {"hotpotqa", "narrativeqa"}:
        return "P2_sanity"
    if is_main:
        return "P1_candidate"
    if is_candidate:
        return "P2_aux"
    return "P2_sanity"


def profile_dataset(
    dataset: str,
    *,
    n_samples: int,
    tokenizer,
    hardware_cap: int,
    coverage_threshold: float,
) -> tuple[dict, list[dict]]:
    samples = list(load_longbench_dataset(dataset_name=dataset))
    samples = samples[: min(n_samples, len(samples))]

    per_sample_records: list[dict] = []
    answer_tokens: list[int] = []
    answer_entities: list[int] = []
    answer_numbers: list[int] = []
    context_tokens: list[int] = []
    prompt_tokens: list[int] = []
    answer_in_context_flags: list[int] = []
    coverage_4k: list[float] = []
    coverage_8k: list[float] = []

    for index, sample in enumerate(samples):
        sample_id = get_sample_id(sample, default=f"{dataset}_{index:05d}")
        context = get_context_text(sample) or ""
        question = get_question_text(sample) or ""
        answers = get_answers(sample)
        reference = _select_reference(answers)

        ref_tokens = len(tokenizer(reference, add_special_tokens=False)["input_ids"]) if reference else 0
        units = extract_factual_units(reference)
        ref_entity_count = len(units)
        ref_number_count = sum(1 for unit in units if any(ch.isdigit() for ch in unit))
        ctx_tokens = len(tokenizer(context, add_special_tokens=False)["input_ids"]) if context else 0
        prompt_full, _, _ = build_prompt(sample, tokenizer=None, max_length=None)
        prompt_token_count = len(tokenizer(prompt_full, add_special_tokens=False)["input_ids"]) if prompt_full else 0
        prompt_4k, ctx_start_4k, ctx_end_4k = build_prompt(sample, tokenizer=tokenizer, max_length=4096)
        prompt_8k, ctx_start_8k, ctx_end_8k = build_prompt(sample, tokenizer=tokenizer, max_length=8192)
        cov_4k = reference_fact_coverage(reference, prompt_4k) if reference else 0.0
        cov_8k = reference_fact_coverage(reference, prompt_8k) if reference else 0.0
        in_ctx = 1 if _normalized_substring_in(reference, context) else 0

        unanswerable = bool(answers) and all((a or "").strip().lower() in {"unanswerable", "unanswerable.", "n/a"} for a in answers)

        record = {
            "dataset": dataset,
            "sample_id": sample_id,
            "answer_tokens": ref_tokens,
            "answer_entity_count": ref_entity_count,
            "answer_number_count": ref_number_count,
            "context_tokens": ctx_tokens,
            "prompt_tokens": prompt_token_count,
            "answer_in_context": in_ctx,
            "reference_fact_coverage_under_4k": cov_4k,
            "reference_fact_coverage_under_8k": cov_8k,
            "context_hash": _hash_short(context),
            "prompt_hash": _hash_short(prompt_full or ""),
            "is_unanswerable": int(unanswerable),
            "question_short": _safe_short(question, max_chars=200),
            "reference_short": _safe_short(reference, max_chars=400),
            "context_snippet": _safe_short(context, max_chars=600),
            "reference_units_top": units[:8],
        }
        per_sample_records.append(record)

        answer_tokens.append(ref_tokens)
        answer_entities.append(ref_entity_count)
        answer_numbers.append(ref_number_count)
        context_tokens.append(ctx_tokens)
        prompt_tokens.append(prompt_token_count)
        answer_in_context_flags.append(in_ctx)
        if reference:
            coverage_4k.append(cov_4k)
            coverage_8k.append(cov_8k)

        if (index + 1) % 25 == 0:
            print(f"  [{dataset}] processed {index + 1}/{len(samples)} samples", flush=True)

    answer_summary = _summary_for(answer_tokens)
    entity_summary = _summary_for(answer_entities)
    number_summary = _summary_for(answer_numbers)
    context_summary = _summary_for(context_tokens)
    prompt_summary = _summary_for(prompt_tokens)

    rec_target = max(prompt_summary["p75"], prompt_summary["mean"] * 1.2)
    rec_smoke_max = min(hardware_cap, _round_up_to_1024(rec_target))
    rec_smoke_max = max(rec_smoke_max, 2048)

    no_truncation_count = sum(1 for p in prompt_tokens if p <= rec_smoke_max)
    truncated_answerable_count = sum(
        1
        for record, p in zip(per_sample_records, prompt_tokens)
        if p > rec_smoke_max and record["reference_fact_coverage_under_4k"] >= coverage_threshold
    )

    role = _classify_role(answer_summary["mean"], entity_summary["mean"], dataset)

    aggregate = {
        "dataset": dataset,
        "n": len(samples),
        "answer_tokens_mean": round(answer_summary["mean"], 2),
        "answer_tokens_median": round(answer_summary["median"], 2),
        "answer_tokens_p25": round(answer_summary["p25"], 2),
        "answer_tokens_p75": round(answer_summary["p75"], 2),
        "answer_entity_count_mean": round(entity_summary["mean"], 3),
        "answer_number_count_mean": round(number_summary["mean"], 3),
        "context_tokens_mean": round(context_summary["mean"], 1),
        "context_tokens_median": round(context_summary["median"], 1),
        "context_tokens_p75": round(context_summary["p75"], 1),
        "context_tokens_p90": round(context_summary["p90"], 1),
        "context_tokens_p95": round(context_summary["p95"], 1),
        "context_tokens_max": round(context_summary["max"], 1),
        "prompt_tokens_mean": round(prompt_summary["mean"], 1),
        "prompt_tokens_median": round(prompt_summary["median"], 1),
        "prompt_tokens_p75": round(prompt_summary["p75"], 1),
        "prompt_tokens_p90": round(prompt_summary["p90"], 1),
        "prompt_tokens_p95": round(prompt_summary["p95"], 1),
        "prompt_tokens_max": round(prompt_summary["max"], 1),
        "answer_in_context_rate": round(sum(answer_in_context_flags) / max(1, len(answer_in_context_flags)), 3),
        "reference_fact_coverage_under_4k": round(sum(coverage_4k) / max(1, len(coverage_4k)), 3) if coverage_4k else 0.0,
        "reference_fact_coverage_under_8k": round(sum(coverage_8k) / max(1, len(coverage_8k)), 3) if coverage_8k else 0.0,
        "recommended_smoke_max_length": int(rec_smoke_max),
        "no_truncation_candidate_count": int(no_truncation_count),
        "truncated_answerable_candidate_count": int(truncated_answerable_count),
        "recommended_role": role,
    }
    return aggregate, per_sample_records


def write_examples_md(per_sample_records: list[dict], out_path: Path, k_per_dataset: int = 5) -> None:
    lines = ["# AB Dataset Examples (auto-generated)\n"]
    lines.append(f"_Generated_: {datetime.now().isoformat(timespec='seconds')}\n")
    by_dataset: dict[str, list[dict]] = {}
    for rec in per_sample_records:
        by_dataset.setdefault(rec["dataset"], []).append(rec)
    for dataset, recs in by_dataset.items():
        lines.append(f"\n## {dataset}\n")
        for rec in recs[:k_per_dataset]:
            tag_main = "Yes" if (rec["answer_tokens"] >= 50 and rec["answer_entity_count"] >= 5) else (
                "Candidate" if (rec["answer_tokens"] >= 25 and rec["answer_entity_count"] >= 3) else "Sanity-only"
            )
            lines.append(f"### {rec['sample_id']}\n")
            lines.append(f"- Question: {rec['question_short'] or '(none)'}")
            lines.append(f"- Reference: {rec['reference_short'] or '(empty)'}")
            lines.append(f"- Reference factual units (top): {', '.join(rec['reference_units_top']) or '(none)'}")
            lines.append(
                "- Stats: "
                f"answer_tokens={rec['answer_tokens']}, "
                f"entities={rec['answer_entity_count']}, "
                f"context_tokens={rec['context_tokens']}, "
                f"prompt_tokens={rec['prompt_tokens']}, "
                f"in_context={'yes' if rec['answer_in_context'] else 'no'}, "
                f"cov_4k={rec['reference_fact_coverage_under_4k']:.2f}, "
                f"cov_8k={rec['reference_fact_coverage_under_8k']:.2f}, "
                f"unanswerable={'yes' if rec['is_unanswerable'] else 'no'}"
            )
            lines.append(f"- Suitable for AB main battlefield: {tag_main}")
            ctx_short = textwrap.shorten(rec["context_snippet"], width=600, placeholder="…")
            lines.append("- Context snippet:")
            lines.append(f"  > {ctx_short}\n")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_csv(rows: list[dict], out_path: Path, fieldnames: list[str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_jsonl(records: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")


def maybe_init_wandb(args, run_name: str):
    if args.no_wandb:
        return None
    try:
        import wandb
    except ImportError:
        print("[warn] wandb not installed; skipping W&B logging", flush=True)
        return None
    config = {
        "phase": "phase1",
        "stage": "dataset_profile",
        "datasets": args.datasets,
        "n_samples": args.n_samples,
        "max_length": args.max_length,
        "hardware_cap": args.hardware_cap,
        "coverage_threshold": args.coverage_threshold,
        "tokenizer_path": args.tokenizer_path,
        "seed": args.seed,
    }
    return wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        group=WANDB_GROUP,
        job_type="dataset_profile",
        name=run_name,
        tags=WANDB_TAGS,
        config=config,
    )


def log_to_wandb(run, aggregates: list[dict], per_sample: list[dict], artifacts: list[Path]):
    if run is None:
        return
    import wandb

    if aggregates:
        cols = list(aggregates[0].keys())
        agg_table = wandb.Table(columns=cols)
        for row in aggregates:
            agg_table.add_data(*[row.get(c, "") for c in cols])
        run.log({"phase1/dataset_profile_aggregate": agg_table})
        for row in aggregates:
            slug = row["dataset"]
            for key in ("answer_tokens_mean", "answer_entity_count_mean", "context_tokens_mean",
                        "prompt_tokens_p75", "prompt_tokens_p95", "answer_in_context_rate",
                        "reference_fact_coverage_under_4k", "reference_fact_coverage_under_8k",
                        "recommended_smoke_max_length", "no_truncation_candidate_count",
                        "truncated_answerable_candidate_count"):
                value = row.get(key)
                if isinstance(value, (int, float)):
                    run.summary[f"profile/{slug}/{key}"] = value
            run.summary[f"profile/{slug}/recommended_role"] = row.get("recommended_role", "")

    if per_sample:
        sample_cols = ["dataset", "sample_id", "answer_tokens", "answer_entity_count",
                       "context_tokens", "prompt_tokens", "answer_in_context",
                       "reference_fact_coverage_under_4k", "reference_fact_coverage_under_8k",
                       "is_unanswerable"]
        sample_table = wandb.Table(columns=sample_cols)
        for rec in per_sample[: 14 * 100]:
            sample_table.add_data(*[rec.get(c, "") for c in sample_cols])
        run.log({"phase1/dataset_profile_per_sample": sample_table})

    artifact = wandb.Artifact("phase1_dataset_profile", type="evaluation",
                              description="Phase 1 dataset profile (n=100) and example notes")
    for path in artifacts:
        if path.exists():
            artifact.add_file(str(path))
    run.log_artifact(artifact)


def parse_args():
    parser = argparse.ArgumentParser(description="Phase 1 dataset profiling for RankKV battlefield discovery")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--n-samples", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=4096,
                        help="Reference truncation length analyzed in coverage_under_4k (kept for backward compatibility)")
    parser.add_argument("--hardware-cap", type=int, default=16384,
                        help="Cap on recommended_smoke_max_length")
    parser.add_argument("--coverage-threshold", type=float, default=0.6,
                        help="Reference fact coverage threshold for truncated-answerable count")
    parser.add_argument("--tokenizer-path", default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--per-sample-output", default=str(DEFAULT_PER_SAMPLE))
    parser.add_argument("--examples-md", default=str(DEFAULT_EXAMPLES_MD))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_csv = Path(args.output)
    out_jsonl = Path(args.per_sample_output)
    out_md = Path(args.examples_md)

    print(f"[profile] datasets={args.datasets} n={args.n_samples} cap={args.hardware_cap}", flush=True)
    print(f"[profile] tokenizer={args.tokenizer_path}", flush=True)

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)

    run_name = args.run_name or f"p1_profile_n{args.n_samples}_s{args.seed}"
    run = maybe_init_wandb(args, run_name)

    aggregates: list[dict] = []
    all_samples: list[dict] = []
    for dataset in args.datasets:
        print(f"[profile] {dataset}: loading + analyzing", flush=True)
        try:
            agg, per_sample = profile_dataset(
                dataset,
                n_samples=args.n_samples,
                tokenizer=tokenizer,
                hardware_cap=args.hardware_cap,
                coverage_threshold=args.coverage_threshold,
            )
        except Exception as exc:
            print(f"[profile] FAILED on {dataset}: {exc}", flush=True)
            agg = {"dataset": dataset, "n": 0, "recommended_role": f"error:{exc}"}
            per_sample = []
        aggregates.append(agg)
        all_samples.extend(per_sample)

    fieldnames = [
        "dataset", "n",
        "answer_tokens_mean", "answer_tokens_median", "answer_tokens_p25", "answer_tokens_p75",
        "answer_entity_count_mean", "answer_number_count_mean",
        "context_tokens_mean", "context_tokens_median", "context_tokens_p75", "context_tokens_p90", "context_tokens_p95", "context_tokens_max",
        "prompt_tokens_mean", "prompt_tokens_median", "prompt_tokens_p75", "prompt_tokens_p90", "prompt_tokens_p95", "prompt_tokens_max",
        "answer_in_context_rate",
        "reference_fact_coverage_under_4k", "reference_fact_coverage_under_8k",
        "recommended_smoke_max_length", "no_truncation_candidate_count", "truncated_answerable_candidate_count",
        "recommended_role",
    ]
    write_csv(aggregates, out_csv, fieldnames)
    write_jsonl(all_samples, out_jsonl)
    write_examples_md(all_samples, out_md, k_per_dataset=5)
    print(f"[profile] saved {out_csv}", flush=True)
    print(f"[profile] saved {out_jsonl}", flush=True)
    print(f"[profile] saved {out_md}", flush=True)

    log_to_wandb(run, aggregates, all_samples, [out_csv, out_jsonl, out_md])
    if run is not None:
        run.finish()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
