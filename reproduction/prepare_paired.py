"""Write one run_matrix_arm.py job per task and method, without model inference."""

import argparse
from pathlib import Path

from matrix_common import COUNTS, HOSTS, LAMBDAS, MODELS, ROOT, TASKS, read, save, sha


# The published pure-value reference is shared across hosts. The optional
# value selector in run_matrix_arm.py implements a different comparison.
METHODS = ("full", "host", "g4", "fixed_lambda", "criticalkv")
LAYERS = {"llama8b": 32, "qwen25_14b": 48, "qwen3_32b": 64}
# (prompt length limit, maximum new tokens)
LIMITS = {"qmsum": (16384, 256), "gov_report": (15360, 1024), "arxiv": (16384, 512)}
PAIRED = Path("assets/paired")
BINS = Path("assets/bins/keep_gini_quartile_bins_v2.json")


def prepare(model, host, size, arms, out):
    if host not in HOSTS or not arms or set(arms) - set(METHODS) or len(set(arms)) != len(arms):
        raise ValueError("Choose one host and distinct paired comparison methods.")
    cfg = MODELS[model]
    manifest = (ROOT / PAIRED / "SHA256SUMS").read_text().splitlines()
    digests = {name: digest for digest, name in (line.split() for line in manifest)}
    jobs = {}
    for task, n in zip(TASKS, COUNTS[size], strict=True):
        name = f"{size}/{task}.txt"
        ids_file = PAIRED / name
        ids = (ROOT / ids_file).read_text().splitlines()
        if len(ids) != n or len(set(ids)) != n or sha(ROOT / ids_file) != digests[name]:
            raise ValueError(f"Unexpected paired IDs in {ids_file}")
        max_length, max_new = LIMITS[task]
        for arm in arms:
            group = "shared" if arm == "full" else host
            key = Path(str(size), model, group, arm, task)
            path = out / "jobs" / key.with_suffix(".json")
            job = {
                "job_id": "-".join(key.parts),
                "model": model,
                "model_path": cfg["path"],
                "dtype": cfg["dtype"],
                "chunk": cfg["chunk"],
                "gpu_count": cfg["gpus"],
                "num_layers": LAYERS[model],
                "host": group,
                "arm": arm,
                "dataset": task,
                "n": n,
                "ids_file": ids_file.as_posix(),
                "max_length": max_length,
                "max_new_tokens": max_new,
                "output": str(out / "runs" / key / "results.csv"),
                "source_sha256": {ids_file.as_posix(): digests[name]},
            }
            if arm == "fixed_lambda":
                job["lambda"] = LAMBDAS[task]
            elif arm == "criticalkv":
                job.update(first_stage_ratio=0.5, epsilon=1e-4)
            elif arm == "g4":
                job["source_sha256"][BINS.as_posix()] = sha(ROOT / BINS)
            if path.exists() and read(path) != job:
                raise FileExistsError(f"Different job at {path}. Select a new --out directory.")
            jobs[path] = job
    for path, job in jobs.items():
        if not path.exists():
            save(path, job)
    return list(jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--host", required=True, choices=HOSTS)
    parser.add_argument("--size", required=True, type=int, choices=COUNTS,
                        help="Prompts per method across all three tasks.")
    parser.add_argument("--arms", nargs="+", choices=METHODS, default=METHODS,
                        help="Methods to prepare. Defaults to all listed methods.")
    parser.add_argument("--out", type=Path, default=Path("outputs/paired"),
                        help="Parent of jobs/ and runs/ (default: outputs/paired).")
    args = parser.parse_args()
    if Path.cwd() != ROOT:
        parser.error("Run this command from the repository root.")
    try:
        paths = prepare(args.model, args.host, args.size, args.arms, args.out)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(*paths, sep="\n")


if __name__ == "__main__":
    main()
