"""Check the released CSVs and reconstruct the paper's aggregate comparisons."""

import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "results"
SETTINGS = list(product(("llama8b", "qwen25_14b", "qwen3_32b"), ("h2o", "snap", "pyramid", "ada")))
TASKS = ("qmsum", "gov_report", "arxiv")
COUNTS = {150: (36, 57, 57), 200: (48, 76, 76), 250: (60, 95, 95), 300: (70, 115, 115)}
CONTROLS = ("host", "fixed_lambda", "criticalkv", "value", "random_mean")
ARMS = ("full", "g4", *CONTROLS)
FIELDS = ("fri_penalized", "fri_raw", "NativeScore_penalized", "NativeScore_raw",
          "FactRecall_proxy", "UnsupportedRate_proxy", "Rep4", "OutputLength")


def require(valid, message):
    if not valid:
        raise ValueError(message)


def check(actual, expected, label):
    if not math.isclose(float(actual), float(expected), abs_tol=1e-10, rel_tol=0):
        raise ValueError(f"{label}: computed {actual}, expected {expected}")


def load_tables():
    entries = json.loads((ROOT / "source_manifest.json").read_text(encoding="utf-8"))["files"]
    tables = {}
    for entry in entries:
        path = ROOT / entry["file"]
        name = path.relative_to(ROOT / "evidence").as_posix()
        require(name not in tables, f"Duplicate manifest entry: {name}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == entry["sha256"], f"Checksum mismatch: {name}")
        with path.open(encoding="utf-8", newline="") as f:
            tables[name] = list(csv.DictReader(f))
        check(len(tables[name]), entry["rows"], f"{name} row count")
    print(f"Verified {len(tables)} CSVs ({sum(map(len, tables.values())):,} rows).")
    return tables


def index(rows, *columns):
    result = {}
    for row in rows:
        key = tuple(row[c] for c in columns)
        require(key not in result, f"Duplicate {columns}: {key}")
        result[key] = row
    return result


def fri(row, full, suffix):
    ns = "NativeScore_" + suffix
    native = row[ns] / full[ns]
    recall = row["FactRecall_proxy"] / full["FactRecall_proxy"]
    support = (1 - row["UnsupportedRate_proxy"]) / (1 - full["UnsupportedRate_proxy"])
    return (native * recall * support) ** (1 / 3)


def summary_scores(tables):
    """Compute ratios within tasks, average Random over seeds, then average tasks."""
    tasks = index(tables["nested_task_metrics.csv"], "endpoint", "model", "host", "dataset", "arm")
    scores = {}
    for n, counts in COUNTS.items():
        for model, host in SETTINGS:
            seeds = [f"random_seed_{i}" for i in range(43 if model == "qwen3_32b" else 42, 50)]
            values = defaultdict(list)
            for task, count in zip(TASKS, counts):
                key = (str(n), model, host, task)
                rows = {}
                for arm in (*ARMS, *seeds):
                    record = tasks.pop((*key, arm))
                    check(record["n"], count, (key, arm, "n"))
                    rows[arm] = {field: float(record[field]) for field in FIELDS}
                    values[arm].append(rows[arm])
                for arm, row in rows.items():
                    if arm == "random_mean":
                        # Averaging components before applying the cube root changes the result.
                        for field in FIELDS:
                            check(mean(rows[s][field] for s in seeds), row[field], (key, arm, field))
                    else:
                        for suffix in ("penalized", "raw"):
                            check(fri(row, rows["full"], suffix), row["fri_" + suffix], (key, arm, suffix))
            for arm in ARMS:
                scores[n, model, host, arm] = {
                    field: mean(r[field] for r in values[arm]) for field in FIELDS
                }
    require(not tasks, "Unexpected summarization task rows")
    return scores


def verify_summary(tables):
    scores = summary_scores(tables)
    fields = {"fri_global": "fri_penalized", "NativeScore": "NativeScore_penalized",
              **{field: field for field in FIELDS[4:]}}
    for name in ("logic2_strategy_master_rows.csv", "external_methods_master.csv"):
        for key, row in index(tables[name], "model", "host", "arm").items():
            check(row["n"], 300, key)
            check(row["n_documents"], 249, key)
            for column, field in fields.items():
                check(scores[(300, *key)][field], row[column], (key, column))

    for name in ("scoring_family_recovery_cost.csv", "external_methods_recovery_cost.csv"):
        rows = index(tables[name], "model", "host", "arm")
        for (model, host, arm), row in rows.items():
            base = rows[model, host, "host"]
            delta = scores[300, model, host, arm]["fri_penalized"] - scores[300, model, host, "host"]["fri_penalized"]
            check(delta, row["overall_fri_global_delta"], (name, model, host, arm))
            for group in ("healthy", "unhealthy"):
                check(row[group + "_n"], base[group + "_n"], (name, model, host, group))
                change = float(row[group + "_fri"]) - float(base[group + "_fri"])
                check(change, row[group + "_delta_fri"], (name, model, host, arm, group))

    def wins(n, control, field):
        return sum(scores[n, m, h, "g4"][field] > scores[n, m, h, control][field] for m, h in SETTINGS)

    comparisons = index(tables["nested_fri_wins.csv"], "n", "reference")
    print("RankKV FRI wins out of 12 (with / without repetition penalty)")
    print("  prompts   " + "".join(f"{c:>14}" for c in CONTROLS))
    for n in COUNTS:
        cells = []
        for arm in CONTROLS:
            row = comparisons.pop((str(n), arm))
            penalized, raw = wins(n, arm, "fri_penalized"), wins(n, arm, "fri_raw")
            check(penalized, row["wins"], (n, arm))
            check(len(SETTINGS), row["settings"], (n, arm))
            cells.append(f"{penalized:>9} / {raw:>2}")
        print(f"  {n:>7}   " + "".join(cells))
    require(not comparisons, "Unexpected nested comparison rows")

    rep4 = {arm: sum(scores[300, m, h, arm]["Rep4"] < scores[300, m, h, other]["Rep4"]
                     for m, h in SETTINGS for other in ARMS[1:] if arm != other)
            for arm in ARMS[1:]}
    print("Rep4 wins out of 60 at 300 prompts (lower is better)")
    print("  " + ", ".join(f"{k} {v}" for k, v in rep4.items()))


def verify_diagnostics(tables):
    points = index(tables["fixed_rankkv_coverage_points.csv"], "bin", "arm")
    contrasts = index(tables["coverage_rankkv_minus_fixed.csv"], "bin")
    for (b,), row in contrasts.items():
        rank, fixed = points[b, "g4"], points[b, "fixed_lambda"]
        for field in ("n", "coverage_mean", "qmsum_n", "gov_report_n", "arxiv_n"):
            check(rank[field], fixed[field], (b, field))
        check(float(rank["mean"]) - float(fixed["mean"]), row["mean"], ("coverage", b))
    print(f"Coverage bins: {sum(float(r['mean']) > 0 for r in contrasts.values())}/12 positive means, "
          f"{sum(float(r['lo']) > 0 for r in contrasts.values())}/12 pointwise intervals above zero.")

    groups = index(tables["group_components.csv"], "model", "host", "group", "arm")
    for group in ("H", "U"):
        drops = []
        for (m, h, g, arm), rank in groups.items():
            if (g, arm) != (group, "RankKV"):
                continue
            base = groups[m, h, g, "Base"]
            check(rank["n"], base["n"], (m, h, g, "group size"))
            check(rank["subset_n"], 718, (m, h, g, "sample size"))
            for field in ("fri", "fri_raw"):
                check(float(rank[field]) - float(base[field]), rank["d" + field], (m, h, g, field))
            drops.append(float(base["Rep4_percent"]) - float(rank["Rep4_percent"]))
        check(len(drops), 12, (group, "settings"))
        print(f"Rep4 lower than Base in {sum(d > 0 for d in drops)}/12 {group} groups (718-prompt analysis).")


def verify_transfer(tables, longbench):
    """Check both grouping schemes against one equally weighted mean per configuration."""
    if longbench:
        label, models, hosts, ntasks, total = "LongBench", ("llama", "second"), ("snap", "h2o", "pyramidkv"), 16, 3750
        tasks = index(tables["longbench_tasks.csv"], "model", "protocol", "task")
        overall = index(tables["longbench_overall.csv"], "model", "protocol", "keep", "scheme", "method")
        groups = index(tables["longbench_group_means.csv"], "model", "protocol", "keep", "scheme", "group")
    else:
        label, models, hosts, ntasks, total = "RULER", ("llama", "mistral"), ("snapkv", "h2o", "pyramidkv"), 13, 1300
        tasks = index(tables["ruler_N100/tasks.csv"], "model", "host", "task", "variant")
        overall = index(tables["ruler_N100/summary.csv"], "model", "host", "budget")
        groups = index(tables["ruler_N100/recovery_means.csv"], "model", "host", "budget", "scheme", "group")
    names = {key[2] for key in tasks}
    check(len(names), ntasks, label)
    differences = defaultdict(list)
    for key in product(models, hosts, ("40", "20")):
        model, host, budget = key
        means = {}
        for method in ("full", "base", "rankkv", "criticalkv"):
            if longbench:
                rows = [tasks[model, host, task] for task in names]
                field = "full" if method == "full" else f"{method}_{budget}"
            else:
                arm = "host" if method == "base" else method
                variant = "full" if arm == "full" else f"{arm}_r{budget}"
                rows = [tasks[model, host, task, variant] for task in names]
                require(all(r["n"] == "100" for r in rows), f"RULER task size: {key}")
                field = "unrounded"
            check(sum(int(r["n"]) for r in rows), total, (label, key))
            means[method] = mean(float(r[field]) for r in rows)
        gap = means["rankkv"] - means["criticalkv"]
        differences[host].append(means["rankkv"] - means["base"])
        for scheme, labels in (("absolute", "HUML"), ("relative", "HUMZ")):
            if longbench:
                for method in ("base", "rankkv", "criticalkv"):
                    row = overall[(*key, scheme, method)]
                    check(means[method], row["official_mean"], (label, key, method))
                    check(means["full"], row["full_mean"], (label, key, "full"))
            else:
                row = overall[key]
                for method, value in means.items():
                    check(value, row[method], (label, key, method))
            check(gap, row["rank_minus_critical"], (label, key, "gap"))
            subset = [groups[(*key, scheme, g)] for g in labels]
            check(sum(int(r["n"]) for r in subset), total, (label, key, scheme))
            check(sum(float(r["macro_mass"]) for r in subset), 1, (label, key, scheme))
            check(sum(float(r["contribution"]) for r in subset), gap, (label, key, scheme, "gap"))
    print(f"{label} RankKV minus Base ({ntasks} tasks, {len(models)*len(hosts)*2} settings)")
    for host, values in differences.items():
        print(f"  {host:10} {min(values):+6.2f} to {max(values):+6.2f} points")


def main():
    tables = load_tables()
    verify_summary(tables)
    verify_diagnostics(tables)
    verify_transfer(tables, longbench=True)
    verify_transfer(tables, longbench=False)
    print("All aggregate checks passed.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, ArithmeticError, csv.Error) as error:
        sys.exit(f"Result verification failed: {error}")
