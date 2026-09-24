from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


WANDB_PROJECT = "RankKV"
WANDB_ENTITY = "wugl-hkust"
WANDB_GROUP = "phase1_bgap"
WANDB_TAGS = ["phase1", "bgap", "answerable_subset"]


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def filter_records(
    records: list[dict],
    *,
    dataset: str,
    smoke_max_length: int,
    min_reference_tokens: int,
    min_reference_entities: int,
    coverage_threshold: float,
    drop_unanswerable: bool,
    min_context_tokens: int = 0,
) -> list[dict]:
    pool: list[dict] = []
    for rec in records:
        if rec.get("dataset") != dataset:
            continue
        if drop_unanswerable and rec.get("is_unanswerable"):
            continue
        if rec.get("answer_tokens", 0) < min_reference_tokens:
            continue
        if rec.get("answer_entity_count", 0) < min_reference_entities:
            continue
        if rec.get("context_tokens", 0) < min_context_tokens:
            continue
        prompt_tokens = rec.get("prompt_tokens", 0)
        if prompt_tokens <= smoke_max_length:
            rec["_truncation_status"] = "no_truncation"
            pool.append(rec)
            continue
        cov_under_4k = rec.get("reference_fact_coverage_under_4k", 0.0)
        cov_under_8k = rec.get("reference_fact_coverage_under_8k", 0.0)
        cov_basis = cov_under_8k if smoke_max_length >= 8192 else cov_under_4k
        if cov_basis >= coverage_threshold:
            rec["_truncation_status"] = "truncated_answerable"
            pool.append(rec)
    return pool


def _load_pin_ids(path: Path | None) -> list[str]:
    if path is None or not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def select_subset(
    pool: list[dict],
    n: int,
    seed: int,
    *,
    pin_ids: list[str] | None = None,
) -> list[dict]:
    if not pool:
        return []
    by_id = {rec["sample_id"]: rec for rec in pool}
    pinned: list[dict] = []
    missing_pins: list[str] = []
    for sid in pin_ids or []:
        rec = by_id.get(sid)
        if rec is not None:
            pinned.append(rec)
        else:
            missing_pins.append(sid)
    if missing_pins:
        raise ValueError(
            f"pin_ids not in candidate pool ({len(missing_pins)}): {missing_pins[:3]}..."
        )
    pin_set = {rec["sample_id"] for rec in pinned}
    remainder = [rec for rec in pool if rec["sample_id"] not in pin_set]
    no_trunc = [rec for rec in remainder if rec["_truncation_status"] == "no_truncation"]
    truncated = [rec for rec in remainder if rec["_truncation_status"] == "truncated_answerable"]
    rnd = random.Random(seed)
    rnd.shuffle(no_trunc)
    rnd.shuffle(truncated)
    need = max(0, n - len(pinned))
    chosen = list(pinned)
    chosen.extend(no_trunc[:need])
    if len(chosen) < n:
        chosen.extend(truncated[: n - len(chosen)])
    return chosen[:n]


def write_ids(path: Path, chosen: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        for rec in chosen:
            fp.write(rec["sample_id"] + "\n")


def write_meta(path: Path, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")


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
        "stage": "answerable_subset",
        "dataset": args.dataset,
        "n": args.n,
        "seed": args.seed,
        "smoke_max_length": args.smoke_max_length,
        "min_reference_tokens": args.min_reference_tokens,
        "min_reference_entities": args.min_reference_entities,
        "coverage_threshold": args.coverage_threshold,
        "drop_unanswerable": args.drop_unanswerable,
    }
    return wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        group=WANDB_GROUP,
        job_type="answerable_subset",
        name=run_name,
        tags=WANDB_TAGS,
        config=config,
    )


def log_to_wandb(run, meta: dict, ids_path: Path, meta_path: Path):
    if run is None:
        return
    import wandb

    cols = ["sample_id", "answer_tokens", "answer_entity_count", "prompt_tokens",
            "reference_fact_coverage_under_4k", "reference_fact_coverage_under_8k", "_truncation_status"]
    table = wandb.Table(columns=cols)
    for rec in meta.get("chosen_summary", []):
        table.add_data(*[rec.get(c, "") for c in cols])
    run.log({"phase1/answerable_subset": table})
    for key, value in meta.get("counts", {}).items():
        run.summary[f"subset/{meta['dataset']}/{key}"] = value
    artifact = wandb.Artifact(
        f"phase1_answerable_subset_{meta['dataset']}",
        type="dataset_subset",
        description="Phase 1 answerable subset id list and meta",
    )
    if ids_path.exists():
        artifact.add_file(str(ids_path))
    if meta_path.exists():
        artifact.add_file(str(meta_path))
    run.log_artifact(artifact)


def parse_args():
    parser = argparse.ArgumentParser(description="Build Phase 1 answerable subset for a single dataset")
    parser.add_argument("--per-sample-jsonl", required=True,
                        help="Per-sample JSONL produced by profile_ab_datasets.py")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-max-length", type=int, required=True)
    parser.add_argument("--min-reference-tokens", type=int, default=25)
    parser.add_argument("--min-reference-entities", type=int, default=3)
    parser.add_argument("--coverage-threshold", type=float, default=0.6)
    parser.add_argument("--drop-unanswerable", action="store_true")
    parser.add_argument("--min-context-tokens", type=int, default=0,
                        help="Optional context_tokens floor (e.g., 4096 for MultiNews long subset)")
    parser.add_argument("--output-ids", required=True)
    parser.add_argument("--output-meta", default=None)
    parser.add_argument(
        "--pin-ids-file",
        type=Path,
        default=None,
        help="Sample ids that must appear in the chosen subset (e.g. prior n=20 list)",
    )
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--run-name", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = load_jsonl(Path(args.per_sample_jsonl))
    pool = filter_records(
        records,
        dataset=args.dataset,
        smoke_max_length=args.smoke_max_length,
        min_reference_tokens=args.min_reference_tokens,
        min_reference_entities=args.min_reference_entities,
        coverage_threshold=args.coverage_threshold,
        drop_unanswerable=args.drop_unanswerable,
        min_context_tokens=args.min_context_tokens,
    )
    pin_ids = _load_pin_ids(args.pin_ids_file)
    pool_ids = {rec["sample_id"] for rec in pool}
    if pin_ids:
        for rec in records:
            sid = rec.get("sample_id")
            if sid in pin_ids and sid not in pool_ids:
                legacy = dict(rec)
                legacy["_truncation_status"] = "no_truncation"
                legacy["_pinned_legacy"] = True
                pool.append(legacy)
    try:
        chosen = select_subset(pool, args.n, args.seed, pin_ids=pin_ids or None)
    except ValueError as exc:
        print(f"[subset] ERROR: {exc}", flush=True)
        return 1
    ids_path = Path(args.output_ids)
    meta_path = Path(args.output_meta) if args.output_meta else ids_path.with_suffix(".meta.json")

    no_trunc = sum(1 for rec in chosen if rec.get("_truncation_status") == "no_truncation")
    truncated = sum(1 for rec in chosen if rec.get("_truncation_status") == "truncated_answerable")
    counts = {
        "candidate_pool_size": len(pool),
        "selected": len(chosen),
        "no_truncation": no_trunc,
        "truncated_answerable": truncated,
    }
    chosen_summary = [
        {
            "sample_id": rec["sample_id"],
            "answer_tokens": rec.get("answer_tokens"),
            "answer_entity_count": rec.get("answer_entity_count"),
            "prompt_tokens": rec.get("prompt_tokens"),
            "reference_fact_coverage_under_4k": rec.get("reference_fact_coverage_under_4k"),
            "reference_fact_coverage_under_8k": rec.get("reference_fact_coverage_under_8k"),
            "_truncation_status": rec.get("_truncation_status"),
        }
        for rec in chosen
    ]
    meta = {
        "dataset": args.dataset,
        "n": args.n,
        "seed": args.seed,
        "smoke_max_length": args.smoke_max_length,
        "filter": {
            "min_reference_tokens": args.min_reference_tokens,
            "min_reference_entities": args.min_reference_entities,
            "coverage_threshold": args.coverage_threshold,
            "drop_unanswerable": args.drop_unanswerable,
            "min_context_tokens": args.min_context_tokens,
        },
        "counts": counts,
        "pinned_ids": pin_ids,
        "chosen_summary": chosen_summary,
    }
    write_ids(ids_path, chosen)
    write_meta(meta_path, meta)
    print(f"[subset] {args.dataset} pool={len(pool)} chosen={len(chosen)} (no_trunc={no_trunc}, truncated={truncated})", flush=True)
    print(f"[subset] saved {ids_path}", flush=True)
    print(f"[subset] saved {meta_path}", flush=True)

    run = maybe_init_wandb(args, args.run_name or f"p1_subset_{args.dataset}_n{args.n}_s{args.seed}")
    log_to_wandb(run, meta, ids_path, meta_path)
    if run is not None:
        run.finish()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
