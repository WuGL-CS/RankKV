# RankKV results

[Main figure](../assets/figures/summary.csv) · [Summarization](#summarization) · [Transfer](#longbench-and-ruler) · [Run experiments](../reproduction/README.md)

Run the following from the repository root with Python 3.10 or newer. The [verifier](../reproduction/verify_results.py) uses only the standard library.

```bash
python3 reproduction/verify_results.py
```

The script checks the [SHA-256 digests and row counts](source_manifest.json), recomputes task-level FRI, and checks the paired comparisons and transfer averages. The CSVs contain aggregate measurements. Repeating the bootstrap requires individual predictions, references and group membership.

## Summarization

Three models and four cache policies give **12 model–host settings**. The analyses below use different subsets and aggregation rules.

| Analysis | Evaluation unit | Data |
| --- | --- | --- |
| Main figure | 36 model × host × task cells at 50% retention. Values rounded to three decimals as in Fig. 4 | [Figure values](../assets/figures/summary.csv) |
| Component recovery and repetition | Fixed groups from positive, finite Base–RankKV pairs among 718 prompts per model | [Group components](evidence/group_components.csv) |
| Paired controls | 300 prompts from 249 source documents per setting | [Base, fixed μ, pure value, RankKV](evidence/logic2_strategy_master_rows.csv) · [Full KV, Base, RankKV, CriticalKV, Random](evidence/external_methods_master.csv) |
| Recovery and preservation | Base-defined groups on the 300-prompt subset | [Scoring controls](evidence/scoring_family_recovery_cost.csv) · [External methods](evidence/external_methods_recovery_cost.csv) |
| Sample count and repetition penalty | Nested 150, 200, 250 and 300 prompt subsets | [Per-task metrics and Random seeds](evidence/nested_task_metrics.csv) · [Win counts](evidence/nested_fri_wins.csv) |
| Attention coverage | 12 bins sorted by fixed-μ coverage, with identical members for both methods | [Both methods versus Base](evidence/fixed_rankkv_coverage_points.csv) · [Direct paired differences](evidence/coverage_rankkv_minus_fixed.csv) |

### Reading Figure 4

The [36 differences](../assets/figures/summary.csv) use the values printed in the paper. A displayed 0.000 can reflect rounding. The two strategy columns give the precise runner names. For H2O on Llama-3.1-8B, QMSum and GovReport use the matched host and arXiv uses the standard host. The [renderer](../scripts/render_summary.py) weights the twelve cells of each model equally. Run `python3 scripts/render_summary.py --check` to compare the figure with the CSV, or omit `--check` to rebuild it.

### Paired comparisons

The [final 300 prompts](../assets/paired/README.md) comprise 70 QMSum, 115 GovReport and 115 arXiv inputs. Each task contributes one third of the overall score. A win means RankKV has higher FRI in one model–host setting. Settings share inputs and some controls, and the nested subsets overlap. Treat the counts as descriptive point comparisons.

| RankKV wins out of 12 | Base | Fixed μ | CriticalKV | Pure value | Random |
| --- | ---: | ---: | ---: | ---: | ---: |
| FRI with the repetition penalty | 9 | 9 | 9 | 6 | 11 |
| FRI without the penalty | 8 | 10 | 6 | 7 | 11 |

Within each task, let $A$, $B$ and $U$ be mean NativeScore, FactRecall and UnsupportedRate. Subscript $F$ denotes Full KV. The task score is

$$
\mathrm{FRI} = \left(\frac{A}{A_F}\frac{B}{B_F}\frac{1-U}{1-U_F}\right)^{1/3}.
$$

`fri_global` is the arithmetic mean of the three task scores. `mean_sample_fri`, group FRI and coverage-bin FRI instead average per-prompt scores. Higher FRI, NativeScore and FactRecall are better. Lower UnsupportedRate and Rep4 are better.

* **Sensitivity.** NativeScore multiplies each output's ROUGE-L by $\min(1,(1-\mathrm{Rep4})/0.7)$. The `raw` columns remove this multiplier for both the method and Full KV on the same generated outputs. The generation restart remains unchanged.
* **Controls.** Fixed μ was chosen from nine values on 71 disjoint development prompts from 42 documents using official ROUGE-L. The coefficients are 0.1 for QMSum and GovReport, and 0.3 for arXiv. Pure-value and Random outputs are shared across hosts within each model. Random averages seed-level scores using seeds 42–49 for Llama and Qwen2.5, and 43–49 for Qwen3.
* **Groups.** Healthy (H) requires Base FRI above 0.98. Unhealthy (U) requires Base FRI at or below 0.90. In the 718-prompt analysis, `rA`, `rB`, `rU`, `rA_raw` and `rNR` are group means of per-prompt ratios to Full KV for NativeScore, FactRecall, source support, raw NativeScore and non-repetition. Only the first three components enter the primary FRI.
* **Coverage.** `coverage_mean` is the shared horizontal coordinate and `own_coverage_mean` is method-specific. The direct RankKV-minus-fixed difference is positive in 10 of 12 bins. Five pointwise intervals lie entirely above zero.

### Identifiers

| Field | Codes |
| --- | --- |
| Model | `llama8b` = Llama-3.1-8B-Instruct · `qwen25_14b` = Qwen2.5-14B-Instruct · `qwen3_32b` = Qwen3-32B |
| Host | `h2o` = H2O · `snap` = SnapKV · `pyramid` = PyramidKV · `ada` = Ada-SnapKV |
| Method | `full` = Full KV · `host` = Base · `g4` = RankKV · `fixed_lambda` = fixed μ · `value` = pure value · `criticalkv` = CriticalKV · `random_mean` = seed average |

## LongBench and RULER

The two models are Llama-3.1-8B-Instruct (`llama`) and Mistral-7B (`second` on LongBench, `mistral` on RULER). Each protocol has four settings across two models and two retention budgets, 40% and 20%. Compare methods within each setting. Scores use official task metrics on a 0–100 scale, with equal weight per task.

| RankKV minus Base, range across four settings | Native SnapKV | Dynamic H2O | Dynamic PyramidKV |
| --- | ---: | ---: | ---: |
| LongBench, 16 tasks and 3,750 inputs | +2.81 to +4.45 | −1.82 to +0.17 | −2.01 to +0.12 |
| RULER at 16k, 13 tasks and 1,300 inputs | +11.63 to +30.05 | −0.62 to +3.58 | −1.67 to +2.71 |

| Benchmark | Task scores | Overall scores | Group analysis |
| --- | --- | --- | --- |
| LongBench | [16 English and code tasks](evidence/longbench_tasks.csv) | [12 settings](evidence/longbench_overall.csv) | [Group means](evidence/longbench_group_means.csv) |
| RULER | [100 inputs per task](evidence/ruler_N100/tasks.csv) | [12 settings](evidence/ruler_N100/summary.csv) | [Recovery and preservation](evidence/ruler_N100/recovery_means.csv) |

For LongBench, filter `scheme` to `absolute` when aggregating overall results. The same scores repeat under `relative`. For RULER, average `unrounded` across tasks before rounding.

* **Absolute groups.** For Full ≥ 50, H has Full − Base ≤ 5 and U has Full − Base ≥ 20. The remaining inputs are middle (M) or low Full (L).
* **Relative groups.** For Full > 0, damage is $\max(0, 1-\mathrm{Base}/\mathrm{Full})$. H has damage below 0.02 and U has damage at least 0.10. Remaining inputs are middle (M) or zero Full (Z).

`rank_gain` and `critical_gain` measure changes from Base. `macro_mass` is the group's weight after equal weighting of tasks. The `contribution` values sum to the overall RankKV-minus-CriticalKV difference within each grouping scheme. Intervals are pointwise.
