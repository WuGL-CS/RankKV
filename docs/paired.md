# Paired summarization experiments

Choose one model, one compressor and one [prompt set](../assets/paired/README.md). The [job generator](../reproduction/prepare_paired.py) creates three task files per method. Each file is a complete input to [run_matrix_arm.py](../reproduction/run_matrix_arm.py).

## Prepare and inspect

From the repository root, run the following commands in Bash with Python 3.10 or newer. Both steps work offline with the Python standard library.

```bash
mkdir -p outputs/paired
python3 reproduction/prepare_paired.py --model llama8b --host h2o --size 300 \
  > outputs/paired/plan.txt

while IFS= read -r job; do
  python3 reproduction/run_matrix_arm.py --job "$job" --gpu 0 --check-only || break
done < outputs/paired/plan.txt
```

The generator writes 15 JSON files and prints one path per line. The loop checks the IDs and file digests and prints the underlying runner arguments. Use the JSON job with `run_matrix_arm.py` for inference because the runner also installs the comparison selectors.

- Use `--arms full host g4` for just Full KV, the base compressor and RankKV. The defaults also include `fixed_lambda` and `criticalkv`.
- Choose `--host h2o`, `snap`, `pyramid` or `ada`. Full KV is shared across compressors for a given model, task and size. Subsequent plans can omit it with `--arms host g4 fixed_lambda criticalkv`.
- Choose `--size 150`, `200`, `250` or `300`. Smaller lists are prefixes within each task. To compare multiple sizes, run the largest once and filter the scored rows by the smaller ID lists.
- Use `--out` to change the parent of `jobs/` and `runs/`. The generator reuses identical definitions and refuses to replace a different job. The inference runner refuses to overwrite existing results.

## Settings

| Model option | Local checkpoint override | Layers | Dtype | Prefill chunk | Example devices |
| --- | --- | ---: | --- | ---: | --- |
| `llama8b` | `RANKKV_LLAMA_MODEL` | 32 | float16 | 1,024 | `--gpu 0` |
| `qwen25_14b` | `RANKKV_QWEN25_MODEL` | 48 | float16 | 1,024 | `--gpu 0` |
| `qwen3_32b` | `RANKKV_QWEN3_MODEL` | 64 | bfloat16 | 256 | `--gpu 0,1` |

Set the checkpoint environment variable **before** creating the jobs. Otherwise each job uses the Hugging Face ID from [the model configuration](../reproduction/matrix_common.py).

| Task | Prompts at size 300 | Prompt limit | New tokens | Fixed μ |
| --- | ---: | ---: | ---: | ---: |
| QMSum | 70 | 16,384 | 256 | 0.1 |
| GovReport | 115 | 15,360 | 1,024 | 0.1 |
| arXiv | 115 | 16,384 | 512 | 0.3 |

All compressed methods use a 50% budget. RankKV uses the [four coverage floors](../assets/bins/keep_gini_quartile_bins_v2.json) and the length-scaled repetition restart. The controls run without the restart. CriticalKV uses a first-stage ratio of 0.5 and ε = 0.0001.

## Run one job

Complete the [evaluation setup](quickstart.md#prepare-model-evaluation). The [dataset loader](../data/longbench.py) uses QMSum and GovReport from LongBench and the document-level test and validation splits from [arXiv summarization](https://huggingface.co/datasets/ccdv/arxiv-summarization). The following command loads a model and runs the 70 QMSum prompts for RankKV on H2O.

```bash
python3 reproduction/run_matrix_arm.py --gpu 0 \
  --job outputs/paired/jobs/300/llama8b/h2o/g4/qmsum.json
```

Inspect `outputs/paired/runs/300/llama8b/h2o/g4/qmsum/results.csv` and its resolved configuration. For other methods and tasks, pass the corresponding job paths listed in `plan.txt`. Compare outputs by task and sample ID and verify matching prompt hashes. Compute [FRI](../results/README.md#paired-comparisons) from each task's aggregate metrics relative to Full KV, then average the three task scores equally.

The published pure-value comparison uses one set of outputs per model across all compressors. The runner's optional `value` selector applies host-specific settings, so the generator excludes it. The [released tables](../results/README.md) also cover Random. Reruns use a consistent prefill chunk per model. Some published comparisons reused outputs with different prefill schedules, so exact numerical agreement can vary.

## Score completed runs

After every job in the plan has finished, pass the entire plan to the [scorer](../reproduction/score_runs.py). Run this in Bash from the repository root.

```bash
mapfile -t jobs < outputs/paired/plan.txt
python3 reproduction/score_runs.py "${jobs[@]}"
```

Each row reports `fri` and `delta_vs_host`. Rows with `dataset=mean` give equal weight to the three tasks. The scorer checks the run settings, IDs, prompt and context hashes, references, and consistency between CSV and JSON records. It uses saved component scores. Recomputing the text metrics and estimating confidence intervals are separate steps.

Include Full KV, the host and RankKV for all three tasks. If your plan reused Full KV and omitted those jobs, append the three matching JSON paths to the scoring command. For the example above, use `outputs/paired/jobs/300/llama8b/shared/full/*.json`.
