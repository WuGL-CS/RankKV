"""Recompute all metrics on existing prediction CSVs without re-running the model."""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.entity_annotation import extract_entity_spans
from data.longbench import get_answers, get_sample_id, load_longbench_samples
from eval.metrics import answer_hit_rate, clean_prediction, fixed_entity_recall, token_f1_score

RESULTS_DIR = ROOT / "results"


def _gold_ner_entities(answers: list[str]) -> list[str]:
    entities = []
    for answer in answers:
        for span in extract_entity_spans(answer):
            entities.append(span["text"].lower())
    return entities


def _load_answers_map(dataset_name: str, n: int) -> dict[str, list[str]]:
    samples = load_longbench_samples(n=n, dataset_name=dataset_name)
    return {get_sample_id(s, default=f"sample_{i:03d}"): get_answers(s) for i, s in enumerate(samples)}


def _bootstrap_ci(values: list[float], n_boot: int = 2000, ci: float = 0.95) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    means = sorted(
        sum(random.choices(values, k=len(values))) / len(values)
        for _ in range(n_boot)
    )
    lo = int((1 - ci) / 2 * n_boot)
    hi = int((1 + ci) / 2 * n_boot)
    return (means[lo], means[min(hi, n_boot - 1)])


def recompute(
    input_path: str | Path,
    output_path: str | Path | None = None,
    dataset_name: str = "hotpotqa",
    n_samples: int = 200,
    n_boot: int = 2000,
):
    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.with_stem(input_path.stem + "_recomputed")
    output_path = Path(output_path)

    rows = list(csv.DictReader(input_path.open(encoding="utf-8")))
    answers_map = _load_answers_map(dataset_name, n_samples)

    out_rows = []
    for row in rows:
        if row.get("error"):
            out_rows.append({
                **row,
                "token_f1": "",
                "answer_hit_rate": "",
                "fixed_entity_recall": "",
                "cleaned_prediction": "",
                "cleaned_token_f1": "",
                "cleaned_answer_hit_rate": "",
                "cleaned_fixed_entity_recall": "",
            })
            continue
        prediction = row.get("prediction", "")
        cleaned = clean_prediction(prediction)
        sample_id = row.get("sample_id", "")
        answers = answers_map.get(sample_id, [])
        gold_ner = _gold_ner_entities(answers)

        out_rows.append({
            **row,
            "token_f1": token_f1_score(prediction, answers),
            "answer_hit_rate": answer_hit_rate(prediction, answers),
            "fixed_entity_recall": fixed_entity_recall(prediction, gold_ner),
            "cleaned_prediction": cleaned,
            "cleaned_token_f1": token_f1_score(cleaned, answers),
            "cleaned_answer_hit_rate": answer_hit_rate(cleaned, answers),
            "cleaned_fixed_entity_recall": fixed_entity_recall(cleaned, gold_ner),
        })

    fieldnames = list(out_rows[0].keys()) if out_rows else []
    with output_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"saved recomputed metrics to {output_path}")

    _print_summary(out_rows, n_boot)
    return out_rows


def _print_summary(rows: list[dict], n_boot: int):
    from collections import defaultdict
    groups: dict[tuple, list] = defaultdict(lambda: {
        "token_f1": [],
        "ahr": [],
        "fer": [],
        "cleaned_token_f1": [],
        "cleaned_ahr": [],
        "cleaned_fer": [],
    })

    for row in rows:
        if row.get("error"):
            continue
        key = (row["strategy"], row.get("alpha", ""))
        for row_key, group_key in (
            ("token_f1", "token_f1"),
            ("answer_hit_rate", "ahr"),
            ("cleaned_token_f1", "cleaned_token_f1"),
            ("cleaned_answer_hit_rate", "cleaned_ahr"),
        ):
            if row.get(row_key) != "":
                groups[key][group_key].append(float(row[row_key]))
        for row_key, group_key in (
            ("fixed_entity_recall", "fer"),
            ("cleaned_fixed_entity_recall", "cleaned_fer"),
        ):
            value = row.get(row_key, "")
            if value not in ("", "None", None):
                groups[key][group_key].append(float(value))

    print(f"\n{'strategy':<25} {'alpha':>5} {'n':>4}  "
          f"{'raw_f1':>8} {'raw_hit':>8} {'raw_fer':>8}  "
          f"{'clean_f1':>9} {'clean_hit':>9} {'clean_fer':>9} {'n_fer':>6}")
    print("-" * 105)

    for (strategy, alpha) in sorted(groups):
        g = groups[(strategy, alpha)]
        n = len(g["token_f1"])
        if n == 0:
            continue
        raw_f1 = sum(g["token_f1"]) / n
        raw_hit = sum(g["ahr"]) / len(g["ahr"]) if g["ahr"] else float("nan")
        raw_fer = sum(g["fer"]) / len(g["fer"]) if g["fer"] else float("nan")
        clean_f1 = sum(g["cleaned_token_f1"]) / len(g["cleaned_token_f1"]) if g["cleaned_token_f1"] else float("nan")
        clean_hit = sum(g["cleaned_ahr"]) / len(g["cleaned_ahr"]) if g["cleaned_ahr"] else float("nan")
        clean_fer = sum(g["cleaned_fer"]) / len(g["cleaned_fer"]) if g["cleaned_fer"] else float("nan")
        alpha_str = alpha if alpha else "none"
        print(
            f"{strategy:<25} {alpha_str:>5} {n:>4}  "
            f"{raw_f1:>8.4f} {raw_hit:>8.4f} {raw_fer:>8.4f}  "
            f"{clean_f1:>9.4f} {clean_hit:>9.4f} {clean_fer:>9.4f} {len(g['cleaned_fer']):>6}"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Recompute metrics on existing prediction CSVs")
    parser.add_argument("input", help="Path to existing headroom CSV")
    parser.add_argument("--output", default=None)
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument("--n-samples", type=int, default=200,
                        help="Max samples to load for answers lookup (should be >= samples in CSV)")
    parser.add_argument("--n-boot", type=int, default=2000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    recompute(
        input_path=args.input,
        output_path=args.output,
        dataset_name=args.dataset,
        n_samples=args.n_samples,
        n_boot=args.n_boot,
    )
