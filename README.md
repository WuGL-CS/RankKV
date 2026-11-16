# RankKV: reproducibility code and evidence

Training-free KV-cache reranking with an NDCG floor (`r_i = a_i + μ v_i`) and adaptive keep-Gini → δ (G4) plus decode guard.

This curated repository contains the RankKV implementation and evidence accompanying the revised manuscript.

## Rebuttal update

- [Revised paper](paper/RankKV.pdf) and [standalone LaTeX source](paper/RankKV_source.tar.gz).
- [Frozen evidence and experiment definitions](rebuttal_update/README.md): strategy comparisons, recovery/preservation, coverage, sample-count sensitivity, LongBench and final RULER results.
- [Rebuttal experiment code](reproduction/README.md): fixed μ/CriticalKV controls, paired statistics, native SnapKV and LongBench/RULER scoring components.

The original algorithm files remain unchanged. The evidence update includes all displayed method outcomes and a source/hash manifest.

## Layout

- `rankkv/` — core algorithm (`algorithm.py`, `adaptive_delta.py`, …)
- `eval/` — true-dynamic eviction (`real_dynamic.py`, `prefill_accum.py`, `dynamic_policies.py`) and metrics
- `baselines/` — H2O / PyramidKV / SnapKV / AdaKV / V2O
- `model/`, `analysis/`, `data/` — hooks, monopoly signals, LongBench loaders
- `scripts/run_headroom.py` — main sealed-protocol entry
- `assets/bins/keep_gini_quartile_bins_v2.json` — G4 quartile bins
- `assets/subsets/` — sealed sample-id lists

## Install

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Smoke

```bash
python scripts/env_check.py
python -m pytest tests/phase3 -q
```

## Sealed protocol (high level)

Same subset, prompt, `max_new_tokens`, `budget_ratio`, `sink`, `local_size=512`, `prefill_chunk_size=1024`, streaming attention hooks. Primary comparison is true-dynamic H2O vs RankKV (adaptive keep-Gini discrete v2 + decode guard v2). See paper appendix for wrap settings and FRI definitions.

Do **not** commit `.env.judge`, API keys, checkpoints, W&B caches, or unreviewed raw experiment dumps into this tree.
