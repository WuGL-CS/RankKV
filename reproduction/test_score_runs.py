"""Synthetic matrix-run outputs using the real paired ID lists."""

import csv
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from matrix_common import ROOT, STRATEGIES, read, save
from prepare_paired import METHODS, prepare
from score_runs import score


def write_run(job, mutate=None):
    path = Path(job["output"])
    arm, task = job["arm"], job["dataset"]
    guard = arm == "g4"
    settings = dict(
        experiment_job=job, selector_override=None if arm in ("full", "g4") else "matrix_v1",
        model_path=job["model_path"], dataset=task, n_samples=job["n"],
        max_length=job["max_length"], max_new_tokens=job["max_new_tokens"],
        prefill_chunk_size=job["chunk"], torch_dtype=job["dtype"], seed=42,
        budget_ratio=.5, sink_size=4, local_size=512, overflow_ratio=.1,
        truncation_mode="middle", decode_guard=guard, adaptive_guard_version=2 if guard else 1,
        ndcg_mode="set", delta_mode="adaptive_keep_gini_discrete_v2" if guard else "fixed",
        shuffle_v=False, freq_gamma=0., decode_guard_version=2, decode_guard_tau_mode="length",
        decode_guard_tau=.3, decode_guard_tau_l_ref=128, decode_guard_tau_beta=.15, decode_guard_tau_max=.65,
    )
    save(path.with_suffix(".resolved.json"), settings)
    save(path.with_suffix(".finished.json"), dict(job_id=job["job_id"], exit_code=0, error=None))
    ratio = {"qmsum": .6, "gov_report": .7, "arxiv": .8}[task] if guard else .5
    if arm == "full":
        ratio = 1.
    strategy = "full_kv" if arm == "full" else STRATEGIES[job["host"]]
    ids = (ROOT / job["ids_file"]).read_text().split()
    rows = [dict(sample_id=sid, strategy=strategy, dataset=task, error="", reference="reference",
                 prediction="sample\noutput", prompt_hash=sid[:12], context_hash=sid[-12:],
                 metrics_protocol="rankkv_ab_v4", max_length=job["max_length"],
                 max_new_tokens=job["max_new_tokens"], prefill_chunk_size=job["chunk"],
                 Rep4=0, NativeScore=.5*ratio, FactRecall_proxy=.5*ratio,
                 UnsupportedRate_proxy=1-.75*ratio) for sid in ids]
    if guard:
        # Average the component scores before taking the cube root.
        rows[0]["NativeScore"] = 0
        rows[1]["NativeScore"] *= 2
        rows.reverse()
    if mutate:
        mutate(rows)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    records = [{"_headroom_meta": {"dataset": task}}, *rows]
    path.with_suffix(".json").write_text("".join(json.dumps(r) + "\n" for r in records))


@pytest.mark.parametrize("arms", [("full", "host", "g4"), METHODS])
def test_task_and_macro_fri(tmp_path, arms):
    paths = prepare("llama8b", "snap", 150, arms, tmp_path)
    for path in paths:
        write_run(read(path))
    result = subprocess.run([sys.executable, "reproduction/score_runs.py", *paths[::-1]],
                            check=True, text=True, capture_output=True, cwd=ROOT)
    rows = list(csv.DictReader(io.StringIO(result.stdout)))
    assert len(rows) == 4 * len(arms)
    rankkv = [r for r in rows if r["arm"] == "g4"]
    assert [float(r["fri"]) for r in rankkv] == pytest.approx([.6, .7, .8, .7])
    assert [float(r["delta_vs_host"]) for r in rankkv] == pytest.approx([.1, .2, .3, .2])


@pytest.mark.parametrize("change, message", [
    (dict(prompt_hash="different"), "prompts"),
    (dict(context_hash="different"), "contexts"),
    (dict(sample_id="extra"), "sample IDs"),
    (dict(error="failed"), "failed row"),
    (dict(strategy="full_kv"), "wrong strategy"),
    (dict(FactRecall_proxy=float("nan")), "invalid metric"),
])
def test_invalid_run(tmp_path, change, message):
    paths = prepare("llama8b", "snap", 150, ["full", "host", "g4"], tmp_path)
    write_run(read(paths[0]))
    write_run(read(paths[1]), lambda rows: rows[0].update(change))
    with pytest.raises(ValueError, match=message):
        list(score(paths))


def test_incomplete_or_inconsistent_outputs(tmp_path):
    paths = prepare("llama8b", "h2o", 150, ["full", "host", "g4"], tmp_path)
    with pytest.raises(ValueError, match="once per task"):
        list(score(paths[:-1]))
    job = read(paths[0])
    write_run(job)
    ndjson = Path(job["output"]).with_suffix(".json")
    ndjson.write_text(ndjson.read_text().replace("reference", "changed"))
    with pytest.raises(ValueError, match="csv_ndjson_mismatch"):
        list(score(paths))
