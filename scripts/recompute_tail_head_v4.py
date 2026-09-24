#!/usr/bin/env python3
"""Recompute Tail/Head fact recall under the rankkv_ab_v4 protocol (context frequency).

Patches, in place, for the given run directory and strategy:
  - passes/headroom_<strategy>.json / .csv (canonical pass files)
  - headroom.json / headroom.csv (merged), rows of that strategy only

Only TailFactRecall_proxy / HeadFactRecall_proxy / metrics_protocol are rewritten;
FactRecall and all other columns stay untouched. Attempt/log files are left as raw.

Usage:
  conda run -n rankkv python rankkv/scripts/recompute_tail_head_v4.py \
    --run-dir rankkv/experiments/phase1_bgap/govreport/runs/<version> \
    --strategy v2o_dynamic_per_layer \
    --dataset gov_report \
    --sample-ids-file rankkv/results/phase1/subsets/gov_report_answerable_n20_seed42.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.longbench import get_context_text, get_sample_id, load_longbench_samples  # noqa: E402
from eval.ab_metrics import compute_fact_recall_components_v4  # noqa: E402

PROTOCOL_V4 = "rankkv_ab_v4"


def _load_contexts(dataset: str, sample_ids_file: Path, n_load: int) -> dict[str, str]:
    wanted = set(sample_ids_file.read_text(encoding="utf-8").split())
    contexts: dict[str, str] = {}
    for sample in load_longbench_samples(n=n_load, dataset_name=dataset):
        sid = get_sample_id(sample)
        if sid in wanted:
            contexts[sid] = get_context_text(sample) or ""
    missing = wanted - set(contexts)
    if missing:
        raise SystemExit(f"missing contexts for {len(missing)} sample(s): {sorted(missing)[:3]}…")
    return contexts


def _fmt(value: float | None) -> str:
    return "" if value is None else f"{round(float(value), 4)}"


def _patch_row(row: dict, contexts: dict[str, str], stats: list) -> bool:
    """Mutates row in place; returns True if patched."""
    pred = row.get("prediction") or ""
    ref = row.get("reference") or ""
    sid = row.get("sample_id") or ""
    if not ref or sid not in contexts:
        return False
    fact, tail, head = compute_fact_recall_components_v4(pred, ref, contexts[sid])
    old_fact = row.get("FactRecall_proxy")
    if old_fact not in ("", None):
        # Sanity: v4 keeps FactRecall identical; mismatch means env drift.
        if abs(float(old_fact) - fact) > 5e-4:
            raise SystemExit(
                f"FactRecall mismatch on {sid[:12]}: stored={old_fact} recomputed={fact:.4f} "
                "(v4 must not change FactRecall — check spacy/env)"
            )
    if isinstance(row.get("NativeScore"), str):
        row["TailFactRecall_proxy"] = _fmt(tail)
        row["HeadFactRecall_proxy"] = _fmt(head)
    else:
        row["TailFactRecall_proxy"] = round(float(tail), 4) if tail is not None else ""
        row["HeadFactRecall_proxy"] = round(float(head), 4) if head is not None else ""
    row["metrics_protocol"] = PROTOCOL_V4
    stats.append((tail, head))
    return True


def _patch_jsonl(path: Path, strategy: str, contexts: dict[str, str]) -> list:
    stats: list = []
    lines_out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if "_headroom_meta" not in obj and obj.get("strategy") == strategy:
            _patch_row(obj, contexts, stats)
        lines_out.append(json.dumps(obj, ensure_ascii=False))
    path.write_text("\n".join(lines_out) + "\n", encoding="utf-8")
    return stats


def _patch_csv(path: Path, strategy: str, contexts: dict[str, str]) -> int:
    with path.open(encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    n = 0
    stats: list = []
    for row in rows:
        if row.get("strategy") == strategy and _patch_row(row, contexts, stats):
            n += 1
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--strategy", default="v2o_dynamic_per_layer")
    ap.add_argument("--dataset", default="gov_report")
    ap.add_argument("--sample-ids-file", type=Path, required=True)
    ap.add_argument("--n-load", type=int, default=200)
    args = ap.parse_args()

    contexts = _load_contexts(args.dataset, args.sample_ids_file, args.n_load)
    print(f"[v4-recompute] loaded {len(contexts)} context(s) for {args.dataset}")

    targets_json = [
        args.run_dir / "passes" / f"headroom_{args.strategy}.json",
        args.run_dir / "headroom.json",
    ]
    targets_csv = [
        args.run_dir / "passes" / f"headroom_{args.strategy}.csv",
        args.run_dir / "headroom.csv",
    ]

    all_stats: list = []
    for p in targets_json:
        if not p.is_file():
            print(f"[v4-recompute] skip (missing): {p}")
            continue
        stats = _patch_jsonl(p, args.strategy, contexts)
        all_stats = stats or all_stats
        print(f"[v4-recompute] patched {len(stats)} row(s) in {p}")
    for p in targets_csv:
        if not p.is_file():
            print(f"[v4-recompute] skip (missing): {p}")
            continue
        n = _patch_csv(p, args.strategy, contexts)
        print(f"[v4-recompute] patched {n} row(s) in {p}")

    tails = [t for t, _ in all_stats if t is not None]
    heads = [h for _, h in all_stats if h is not None]
    if tails:
        print(f"[v4-recompute] new Tail mean={statistics.fmean(tails):.4f} "
              f"Head mean={statistics.fmean(heads):.4f} (n={len(tails)})")


if __name__ == "__main__":
    main()
