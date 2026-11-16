# Additional control selectors

These two frozen modules implement the new scoring controls. They are an incremental addition to the existing anonymous RankKV code release.

- `fixed_lambda_policy.py`: `fixed_selection(...)` applies a fixed μ to independently max-scaled attention and value scores. The sink and recent-window positions remain protected. Historical Python names use `lambda`; the manuscript uses μ.
- `criticalkv_policy.py`: `critical_selection(...)` implements the dynamic, layer-shared CriticalKV adaptation used by the summarization comparison. `projected_norm(...)` constructs its projected-value signal. This module is distinct from the author's native CriticalKV press used in the SnapKV transfer experiments.

The files are copied unchanged from the frozen experiment code. The original RankKV selector remains in the existing release.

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

This increment contains selector implementations and frozen aggregate evidence. It does not include a complete portable launcher, input-generation pipeline, or all dependencies for the new LongBench/RULER experiments. Existing experiment identities and the aggregate-data README specify the scope of the reported results.
