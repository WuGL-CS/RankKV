# Reproducing RankKV comparisons

[Check published results](#check-published-results) · [Run one comparison](#run-one-comparison) · [Benchmark components](#benchmark-components) · [Data guide](../results/README.md)

## Check published results

Run from the repository root. The first command uses the Python 3.10+ standard library. The second checks the three QMSum IDs in the example and prints the underlying generation arguments. Both run offline without a model or GPU.

```bash
python3 reproduction/verify_results.py
python3 reproduction/run_matrix_arm.py --job reproduction/qmsum_example.json --gpu 0 --check-only
```

The [verifier](verify_results.py) checks the released CSVs, then reconstructs FRI with and without the repetition penalty, Rep4 win counts, coverage contrasts and transfer scores. The [results guide](../results/README.md) explains the sample sets and metric definitions.

To run the CPU tests for paired statistics, selection controls and repetition restart, install NumPy and pytest and run

```bash
python3 -m pytest -q reproduction/
```

## Run one comparison

Follow the [model and data setup](../docs/quickstart.md#prepare-model-evaluation) first. The [example job](qmsum_example.json) uses Llama-3.1-8B-Instruct, three QMSum prompts, H2O and a 50% KV budget. Set `model_path` in a local copy to use a downloaded checkpoint. `RANKKV_LONGBENCH_DIR` can point to a directory containing the extracted LongBench JSONL files.

```bash
python3 reproduction/run_matrix_arm.py --job reproduction/qmsum_example.json --gpu 0
```

This command loads a model and writes predictions, metrics, resolved settings and run metadata to `outputs/qmsum-g4-check/`. Use a new output directory for each method and task. Each job runs in its own process because controls install a selector in the dynamic runner.

| Job field | Values and meaning |
| --- | --- |
| `arm` | `full` uses Full KV. `host` uses the matched Base. `g4` runs the main RankKV selector with the four [coverage floors](../assets/bins/keep_gini_quartile_bins_v2.json) and the length-scaled generation restart. |
| `arm` = `fixed_lambda` | Add `"lambda": 0.1` for QMSum or GovReport and `"lambda": 0.3` for arXiv. The [fixed selector](fixed_lambda_policy.py) separately max-scales attention and value and applies a constant weight. |
| `arm` = `value` | Rank eligible tokens by value, breaking ties by attention and position. This optional selector differs from the shared pure-value reference reported for each model. |
| `arm` = `criticalkv` | Add `"first_stage_ratio": 0.5` and `"epsilon": 0.0001`. The [dynamic adaptation](criticalkv_policy.py) uses projected values and layer-shared selection. |
| `host` | `h2o`, `snap`, `pyramid` or `ada`. See the [host selectors](matrix_policy.py) and [model settings](matrix_common.py). |
| `dataset`, `ids_file`, `n` | Supply one task, a file with one distinct sample ID per line, and the exact count. Match the IDs across methods. |
| `source_sha256` | Map local file paths to SHA-256 digests. The example pins the ID list. Update the corresponding digest whenever selecting a different file. |

Use the three-prompt example for an integration check. For the [paired 300-prompt comparison](../assets/paired/README.md), the three tasks contribute 70, 115 and 115 prompts respectively. The [paired job generator](../docs/paired.md) sets the input limits to 16,384 for QMSum and arXiv and 15,360 for GovReport. The generation limits are 256 for QMSum, 1,024 for GovReport and 512 for arXiv. Use one resolved checkpoint, dtype and prefill chunk size per model. The controls run without a generation restart. The `g4` job delegates to [the main runner](../scripts/run_headroom.py) with `--adaptive-guard-version 2 --decode-guard-tau-mode length`.

[Metric functions](matthew_metrics.py) implement Full-relative recovery and Base-defined damage groups. [Paired statistics](criticalkv_statistics.py) resample source documents and keep questions from one document together. The [statistics test](test_criticalkv_statistics.py) shows the expected per-prompt input structure. Repeating confidence intervals requires the individual scored outputs.

## Benchmark components

| Task | Entry points |
| --- | --- |
| Format and score LongBench v1 inputs | [`longbench_common.score`](transfer/longbench_common.py) calls the official task metric with the original reference semantics. |
| Compress the context before the question | [`context_question_input`, `make_press`, `context_only_generate`](transfer/longbench_snapkv.py) provide the native SnapKV path, with per-head selection and a 64-token observation window. Pass the retained fraction, 0.4 or 0.2, to `make_press`. |
| Apply the generation restart | [`DecodeGuard` and `replay`](transfer/longbench_guard_on/core.py) check Rep4 at midpoint and completion. [`resolve_rankkv`](transfer/ruler13/protocol.py) uses the matching bare-host result when a complete trace triggers the guard. |
| Score all 13 RULER tasks | [`contribution` and `aggregate`](transfer/ruler13/metrics.py) retain exact per-input fractions and check the upstream task score. |

For LongBench scoring, run `python -m pip install jieba fuzzywuzzy rouge` in the [evaluation environment](../requirements.txt). The [third-party directory](transfer/third_party/) includes source records and licenses for LongBench, RULER and the kvpress implementation used for native SnapKV and CriticalKV. Obtain model weights and benchmark inputs under the respective upstream terms.

To check RULER scoring with synthetic answers, run

```bash
PYTHONPATH="$PWD/reproduction/transfer" python3 - <<'PY'
from ruler13.metrics import contribution

# Either QA answer is sufficient. Retrieval requires each target.
assert contribution("qa_1", "blue", ["blue", "azure"])["score"] == 1.0
assert contribution("niah_multivalue", "red", ["red", "blue"])["score"] == 0.5
PY
```

The release includes scoring functions, the native generation adapter and the complete aggregate transfer tables. End-to-end generation for every transfer setting requires preparing the official benchmark inputs and connecting these components to the chosen model and host.
