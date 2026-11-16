# Additional controls and benchmark components

These frozen modules implement the new scoring controls and the benchmark components used in the rebuttal experiments. They are an incremental addition to the existing anonymous RankKV code release. Release adaptations change import/configuration locations and remove private infrastructure paths; scoring and selection arithmetic are retained.

- `fixed_lambda_policy.py`: `fixed_selection(...)` applies a fixed μ to independently max-scaled attention and value scores. The sink and recent-window positions remain protected. Historical Python names use `lambda`; the manuscript uses μ.
- `criticalkv_policy.py`: `critical_selection(...)` implements the dynamic, layer-shared CriticalKV adaptation used by the summarization comparison. `projected_norm(...)` constructs its projected-value signal. This module is distinct from the author's native CriticalKV press used in the SnapKV transfer experiments.

The two selector files above are copied unchanged from the frozen experiment code. The original RankKV selector remains in the existing release.

## Placement and dependencies

Merge this directory as `reproduction/` at the existing anonymous release root, alongside `rankkv/`, `eval/`, `baselines/`, `model/`, and `scripts/`. Install the existing release's requirements and editable package. NumPy is sufficient for the standalone selection functions; PyTorch is also required for `projected_norm` and the dynamic integration.

From the merged release root, this smoke check can be run without a model or GPU:

```bash
PYTHONPATH="$PWD:$PWD/reproduction" python - <<'PY'
import numpy as np
from fixed_lambda_policy import fixed_selection
from criticalkv_policy import critical_selection

attention = np.arange(1, 25, dtype=float)
value = np.arange(24, 0, -1, dtype=float)
fixed, fixed_stats = fixed_selection(attention, value, 10, 2, 3, 0.1)
critical, critical_stats = critical_selection(attention, value, 10, 2, 3, 0.5)
for mask in (fixed, critical):
    assert mask.sum() == 10
    assert mask[:2].all() and mask[-3:].all()
assert fixed_stats['floor_enforced'] is False
assert critical_stats['solver_calls'] == 0
print('Selector smoke check passed')
PY
```

Each module also exposes `install(...)` for integration with the existing `eval.dynamic_policies` / `eval.real_dynamic` runner. These functions replace module state and must be invoked in a fresh process for one control at a time. `callback` receives selection diagnostics. The CriticalKV integration targets the existing H2O-style `rankkv_dynamic_per_layer` interface; it must not be silently reused as the native SnapKV implementation.

## Twelve-setting comparison

`matrix_policy.py` applies the fixed and CriticalKV selectors behind the four summarization hosts. `matrix_common.py` records model/host identities and the frozen task weights. `run_matrix_arm.py` runs one explicitly specified job through the original dynamic runner, checking its sample IDs, source hashes, physical KV size and output identity. Run it with `--job JOB.json --gpu DEVICE` after configuring a job for your local model, input-ID and output paths. It is a single-job runner, not a multi-server scheduler.

`RANKKV_RELEASE_ROOT` defaults to the merged release root. Model defaults are Hugging Face identifiers; `RANKKV_LLAMA_MODEL`, `RANKKV_QWEN25_MODEL` and `RANKKV_QWEN3_MODEL` can point to downloaded models. Job-specific `model_path`, `ids_file`, output and source-hash entries must resolve in your environment. Existing inputs must keep their frozen IDs and generation settings. The original anonymous release supplies `assets/bins/keep_gini_quartile_bins_v2.json`.

This historical job runner generated new controls; its experimental `g4` option disables the restart. The final paper uses the archived RankKV configuration from the original release. Do not substitute this diagnostic arm for the final RankKV reference. Pure-value results are reused per model rather than regenerated per host.

`matthew_metrics.py` and `criticalkv_statistics.py` provide the FRI, grouping and paired source-document bootstrap computations. `fixed_lambda_audit.py` and `verify_generation_records.py` retain the corresponding record checks. Raw prediction/reference records are required to rerun these computations; the aggregate CSVs are sufficient to reconstruct the reported point tables.

## LongBench and RULER components

The `transfer/` directory includes:

- `longbench_snapkv.py`: the native SnapKV RankKV press, CriticalKV press integration, frozen input formatting, and context-only generation functions.
- `longbench_common.py`, `benchmark_scoring.py`: input identity helpers and official scoring. The latter's original RULER helper covers the initial two tasks; use `ruler13/metrics.py` for all thirteen tasks.
- `longbench_guard_on/core.py`, `ruler13/protocol.py`: the frozen repetition restart and raw-trace/fallback resolution.
- `ruler13/metrics.py`: all thirteen task families, official postprocessing and exact per-input fractions before task aggregation.
- `third_party/`: the exact relevant LongBench/RULER scoring files and native kvpress source, with upstream licenses and provenance. Model weights and benchmark datasets must be obtained separately under their respective terms.

From the merged release root, add `reproduction` and `reproduction/transfer` to `PYTHONPATH`. Install the original release requirements plus the dependencies listed in `transfer/third_party/kvpress_official/pyproject.toml` and the official benchmark scorers. `RANKKV_EXTRA_DEPS` optionally adds a local dependency directory. The optional guard evidence helper expects `paper/RankKV.tex` and the supplied `transfer/assets/decode_guard_tau_length_config.json`. Prepare its manuscript input from the included archive, at the merged release root:

```bash
tar -xzf paper/RankKV_source.tar.gz -C paper --strip-components=1 RankKV_source/RankKV.tex
```

Existing CPU checks can be run with:

```bash
PYTHONPATH="$PWD:$PWD/reproduction:$PWD/reproduction/transfer" python -m pytest -q \
  reproduction/test_criticalkv_statistics.py \
  reproduction/transfer/longbench_guard_on/test_guard.py \
  reproduction/transfer/ruler13/test_guard_protocol.py
```

This update provides the comparison job runner, generation/scoring components and frozen aggregate evidence. It does not provide a complete portable input-generation and launch workflow for every new LongBench/RULER configuration. Infrastructure scheduling, GPU leases and notifications are deliberately omitted. The aggregate-data README specifies the reported experiment scope.
