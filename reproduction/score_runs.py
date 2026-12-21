"""Check completed paired jobs and print task and equal-task mean FRI as CSV."""

import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean
import sys

from matrix_common import COUNTS, ROOT, STRATEGIES, TASKS, read, sha
from prepare_paired import METHODS
from run_matrix_arm import validate_resolved
from verify_generation_records import verify_csv_ndjson
from verify_results import fri

FIELDS = ("NativeScore", "FactRecall_proxy", "UnsupportedRate_proxy")
PAIR = ("prompt_hash", "context_hash", "reference", "metrics_protocol")


def load_run(job):
    """Use the resolved job to distinguish controls sharing one runner strategy."""
    path = Path(job["output"])
    receipt = read(path.with_suffix(".finished.json"))
    settings = read(path.with_suffix(".resolved.json"))
    if receipt["exit_code"] != 0 or receipt["error"] or receipt["job_id"] != job["job_id"]:
        raise ValueError(f"{path}: incomplete or failed job")
    override = None if job["arm"] in ("full", "g4") else "matrix_v1"
    if settings["experiment_job"] != job or settings["selector_override"] != override:
        raise ValueError(f"{path}: job or selector mismatch")
    validate_resolved(job, settings)
    for source, digest in job["source_sha256"].items():
        if sha(source) != digest:
            raise ValueError(f"Changed input: {source}")

    ids = Path(job["ids_file"]).read_text().split()
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (len(ids) != len(set(ids)) or len(ids) != job["n"] or len(rows) != len(ids)
            or {r["sample_id"] for r in rows} != set(ids)):
        raise ValueError(f"{path}: incorrect sample IDs or counts")
    strategy = "full_kv" if job["arm"] == "full" else STRATEGIES[job["host"]]
    for row in rows:
        if row["error"] != "" or row["strategy"] != strategy or row["dataset"] != job["dataset"]:
            raise ValueError(f"{path}: failed row or wrong strategy or dataset")
        if (int(row["max_length"]), int(row["max_new_tokens"]), int(row["prefill_chunk_size"])) != (
                job["max_length"], job["max_new_tokens"], job["chunk"]):
            raise ValueError(f"{path}: generation limit or prefill mismatch")
        if not all(row[k] for k in PAIR) or not all(0 <= float(row[k]) <= 1 for k in FIELDS):
            raise ValueError(f"{path}: missing pairing data or invalid metric")
    issues = verify_csv_ndjson(path, rows)
    if issues:
        raise ValueError(f"{path}: {', '.join(issues)}")

    paired = {r["sample_id"]: tuple(r[k] for k in PAIR) for r in rows}
    components = {k: mean(float(r[k]) for r in rows) for k in FIELDS}
    components["NativeScore_penalized"] = components.pop("NativeScore")
    return paired, components


def score(paths):
    jobs = [read(path) for path in paths]
    models = {(j["model"], j["model_path"], j["dtype"], j["chunk"]) for j in jobs}
    hosts = {j["host"] for j in jobs if j["arm"] != "full"}
    if len(models) != 1 or len(hosts) != 1 or not hosts.issubset(STRATEGIES):
        raise ValueError("Expected one model, checkpoint, dtype, prefill chunk and host")
    runs = {(j["dataset"], j["arm"]): j for j in jobs}
    arms = [arm for arm in METHODS if any(j["arm"] == arm for j in jobs)]
    if (not {"full", "host", "g4"}.issubset(arms) or len(runs) != len(jobs)
            or set(runs) != set(product(TASKS, arms))):
        raise ValueError("Supply full, host, g4 and any optional controls once per task")
    counts = tuple(runs[task, "full"]["n"] for task in TASKS)
    if counts not in COUNTS.values():
        raise ValueError("Expected all tasks from the same paired sample size")

    scores = {}
    for task in TASKS:
        expected, full = load_run(runs[task, "full"])
        if min(full["NativeScore_penalized"], full["FactRecall_proxy"], 1 - full["UnsupportedRate_proxy"]) <= 0:
            raise ValueError(f"{task}: undefined FRI with zero Full KV denominator")
        scores[task, "full"] = 1.0
        for arm in arms:
            if arm == "full":
                continue
            paired, components = load_run(runs[task, arm])
            if paired != expected:
                raise ValueError(f"{task}/{arm}: IDs, prompts, contexts, references or metrics protocol differ")
            scores[task, arm] = fri(components, full, "penalized")

    for arm in arms:
        scores["mean", arm] = mean(scores[t, arm] for t in TASKS)
    for task, count in zip((*TASKS, "mean"), (*counts, sum(counts)), strict=True):
        for arm in arms:
            value = scores[task, arm]
            yield (jobs[0]["model"], next(iter(hosts)), task, count, arm,
                   f"{value:.9f}", f"{value - scores[task, 'host']:.9f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, nargs="+", help="JSON paths from prepare_paired.py")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run this command from the repository root.")
    csv.field_size_limit(2**30)
    try:
        rows = list(score(args.jobs))
    except (KeyError, TypeError, ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("model", "host", "dataset", "n", "arm", "fri", "delta_vs_host"))
    writer.writerows(rows)


if __name__ == "__main__":
    main()
