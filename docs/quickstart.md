# From one eviction to a QMSum run

[CPU example](#inspect-one-eviction) · [Model setup](#prepare-model-evaluation) · [QMSum](#compare-four-strategies) · [Output checks](#check-the-outputs)

Run all commands from the repository root. The selector works with Python 3.10+ and NumPy. The evaluation instructions use Linux, Python 3.12 and a CUDA-enabled PyTorch installation.

## Inspect one eviction

![The host keeps positions 0, 1, 2 and 3. RankKV swaps position 3 for position 4 at 95.37% coverage.](https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/figures/quickstart.svg)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/quickstart.py
```

The [example](../examples/quickstart.py) passes eight synthetic attention and information-value scores to the [single-layer selector](../rankkv/algorithm.py). The four available slots exclude protected sink and recent tokens. No model, dataset or GPU is required.

```text
Host keeps     [0, 1, 2, 3]
RankKV keeps   [0, 1, 2, 4]
Swaps          1
Coverage       95.37% (floor 95.00%)
```

Position 4 has higher information value than position 3. The swap leaves 2.06 of the host's 2.16 attention mass. The Gini coefficient over the host's keep set selects a 0.95 floor from the [four tiers](../assets/bins/keep_gini_quartile_bins_v2.json). The example verifies the budget, coverage and swap count. Coverage here measures a single selection event.

To test the selector and cache with only NumPy and pytest, run

```bash
python -m pip install pytest
python -m pytest -q tests/phase3/test_algorithm.py tests/phase3/test_adaptive_delta.py \
  tests/phase3/test_info_value.py tests/phase3/test_buffer_eviction.py
```

## Prepare model evaluation

Use the same virtual environment with Python 3.12. Install the [evaluation dependencies](../requirements.txt) and the English spaCy pipeline used for factual units. We tested with `en_core_web_sm` 3.8.0. Missing spaCy models can change factual-unit scores.

```bash
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import spacy; print(spacy.load('en_core_web_sm').meta['version'])"
python scripts/run_headroom.py --help
python -m pytest -q
```

The core test suite runs offline. GPU parity tests are opt-in via `RANKKV_TEST_MODEL`, which should point to a local checkpoint. They also require CUDA and QMSum data.

| Input | How to supply it |
| --- | --- |
| [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Obtain access under the model license. Use a local checkpoint directory or an authenticated Hugging Face model ID. |
| [LongBench](https://huggingface.co/datasets/THUDM/LongBench) | The loader reads `data/qmsum.jsonl` from the official `data.zip`. To use an extracted copy, set `RANKKV_LONGBENCH_DIR` to the directory containing `qmsum.jsonl`. |
| [Three QMSum IDs](../assets/subsets/qmsum_expansion_protocol_smoke3_seed42.txt) | The runner checks membership and uniqueness and retains dataset order. The ID list contains no document text. |

For a fully local run, set `RANKKV_MODEL_PATH` to the checkpoint directory and `RANKKV_LONGBENCH_DIR` to the extracted dataset directory. Set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` after preparing the files.

## Compare four strategies

The following Bash block runs one strategy per process to release model memory between runs. It uses the same three inputs for all four strategies. Use this small cohort to check the pipeline before reproducing larger experiments.

```bash
MODEL="${RANKKV_MODEL_PATH:-meta-llama/Llama-3.1-8B-Instruct}"
IDS=assets/subsets/qmsum_expansion_protocol_smoke3_seed42.txt
OUT=outputs/qmsum-3

run_qmsum() {
  local strategy="$1"
  shift
  python scripts/run_headroom.py \
    --model-path "$MODEL" --torch-dtype float16 --dataset qmsum \
    --sample-ids-file "$IDS" --n-samples "$(wc -w < "$IDS")" \
    --max-length 16384 --max-new-tokens 256 --truncation-mode middle \
    --prefill-chunk-size 1024 --budget-ratio 0.5 --overflow-ratio 0.10 \
    --sink-size 4 --local-size 512 --seed 42 --strategies "$strategy" \
    --no-output-timestamp --no-wandb --output "$OUT/$strategy.csv" "$@"
}

run_qmsum full_kv
run_qmsum h2o_dynamic_per_layer
run_qmsum h2o_matched_dynamic_per_layer
run_qmsum rankkv_dynamic_per_layer \
  --ndcg-mode set --delta-mode adaptive_keep_gini_discrete_v2 \
  --gini-bins-json assets/bins/keep_gini_quartile_bins_v2.json \
  --adaptive-guard-version 2 --decode-guard --decode-guard-tau 0.30 \
  --decode-guard-tau-mode length --decode-guard-tau-beta 0.15 \
  --decode-guard-tau-l-ref 128 --decode-guard-tau-max 0.65
```

The last command uses RankKV on the H₂O host with the length-dependent repetition guard enabled. For the complete [124-example QMSum cohort](../assets/subsets/qmsum_expansion_full_eligible_seed42.txt), change `IDS` to `assets/subsets/qmsum_expansion_full_eligible_seed42.txt` and `OUT` to a new directory before running the block. Reusing an output directory overwrites files with the same names.

## Check the outputs

Each strategy writes a CSV and a sibling `.json` file in newline-delimited JSON format. The first JSON line is metadata. Each following line represents one sample. Outputs may contain predictions and reference text. Keep these files local and respect the model and dataset licenses.

The runner reports failed rows in the CSV `error` column and exits with a nonzero status. Run the following check in the same shell to verify that all strategies used exactly the requested IDs and identical prompts.

```bash
python - "$IDS" "$OUT" <<'PY'
import csv
from pathlib import Path
import sys

ids = set(Path(sys.argv[1]).read_text().split())
root = Path(sys.argv[2])
expected = None
for strategy in ("full_kv", "h2o_dynamic_per_layer", "h2o_matched_dynamic_per_layer",
                 "rankkv_dynamic_per_layer"):
    with (root / f"{strategy}.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(ids) and {r["sample_id"] for r in rows} == ids
    assert all(not r["error"] and r["strategy"] == strategy for r in rows)
    hashes = {r["sample_id"]: r["prompt_hash"] for r in rows}
    assert all(hashes.values())
    if expected is None:
        expected = hashes
    assert hashes == expected
    print(strategy, len(rows), "matched prompts")
PY
```

For each method, compare `NativeScore`, `FactRecall_proxy` and `UnsupportedRate_proxy` with Full KV on the same inputs. The [results guide](../results/README.md) describes task and per-prompt aggregation. The [additional experiments](../reproduction/README.md) document distinct comparison protocols and benchmark scoring.
