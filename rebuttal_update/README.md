# RankKV: aggregate evidence update

This update supplies frozen aggregate data for the revised RankKV manuscript. It complements the original code release and original effectiveness experiments with intervention controls, external-method comparisons, sample-count sensitivity, and LongBench/RULER transfer evidence. No new model inference or score recomputation was performed for this export.

The [additional reproduction components](../reproduction/README.md) provide fixed-weight and dynamic CriticalKV strategies, the summarization comparison runner and statistics, native SnapKV generation, official LongBench/RULER scoring, and restart resolution. CPU checks and the supported integration scope are documented there.

## Manuscript

- `../paper/RankKV.pdf`: revised anonymous manuscript (34 pages).
- `../paper/RankKV_source.tar.gz`: self-contained LaTeX source; unpack and run `latexmk -pdf -interaction=nonstopmode -halt-on-error RankKV.tex`. The archive was rebuilt independently and verified against the supplied PDF.

## Evidence files

| Evidence | File | Evaluation unit |
|---|---|---|
| Base, fixed weight, pure value and RankKV | `evidence/logic2_strategy_master_rows.csv` | 300 prompts in each of twelve model/host settings |
| Healthy/unhealthy recovery for those strategies | `evidence/scoring_family_recovery_cost.csv` | The same Base-defined groups |
| Fixed-weight coverage diagnostic | `evidence/fixed_rankkv_coverage_points.csv` | Twelve shared coverage groups, two methods |
| Direct RankKV-minus-fixed contrasts | `evidence/coverage_rankkv_minus_fixed.csv` | Paired FRI contrasts within those groups |
| External-method component scores | `evidence/external_methods_master.csv` | Twelve settings; Full, Base, RankKV, CriticalKV and Random |
| External-method recovery and preservation | `evidence/external_methods_recovery_cost.csv` | The same Base-defined groups |
| Nested sample-count point wins | `evidence/nested_fri_wins.csv` | 150, 200, 250 and 300 prompts; twelve settings per endpoint |
| LongBench overall results | `evidence/longbench_overall.csv` | Twelve model/host/budget settings |
| LongBench group means | `evidence/longbench_group_means.csv` | Both frozen grouping schemes, all groups |
| RULER overall results | `evidence/ruler_N100/summary.csv` | Twelve settings; 1,300 inputs per setting |
| RULER task scores | `evidence/ruler_N100/tasks.csv` | Thirteen tasks; 100 inputs per task |
| RULER recovery and preservation | `evidence/ruler_N100/recovery_means.csv` | Both frozen grouping schemes, all groups |

`source_manifest.json` records row selections, source snapshot hashes and exported-file hashes. Source snapshot names identify archived inputs; they do not promise additional source files inside this update. The older preliminary RULER slice contained in the transfer snapshots is excluded. All RULER results here use the final 100-input-per-task endpoint.

## Method and experiment identity

- Summarization model codes: `llama8b` = Llama-3.1-8B, `qwen25_14b` = Qwen2.5-14B, and `qwen3_32b` = Qwen3-32B. Host codes `h2o`, `snap`, `pyramid`, `ada` mean H2O, SnapKV, PyramidKV and Ada-SnapKV.
- Method codes: `host`/`base` = Base, `g4`/`rankkv` = RankKV, `fixed_lambda` = fixed coefficient μ, `value` = pure value (μ→+∞), `criticalkv` = CriticalKV, and `random_mean` = the historical Random control averaged across its recorded seeds. Historical field names are retained to preserve correspondence with the frozen artifacts.
- Each final summarization setting contains 70 QMSum, 115 GovReport and 115 arXiv prompts from 249 source documents. Models/hosts reuse the declared evaluation inputs. The nested endpoints share prefixes; their win counts measure sample-count sensitivity.
- Fixed μ was selected from nine candidates on 71 development prompts from 42 documents disjoint from evaluation, using official ROUGE-L. The QMSum/GovReport/arXiv coefficients 0.1/0.1/0.3 were then frozen across target models and hosts. Pure value reuses one historical result set per model; it is shared across hosts.
- Transfer model codes `llama` and `second` in LongBench denote Llama-3.1-8B and Mistral-7B; RULER uses `llama` and `mistral`. LongBench includes sixteen English/code tasks and 3,750 inputs per model. RULER includes thirteen tasks at 16k, 100 inputs per task. Both use retention budgets 40% and 20% with native SnapKV, dynamic H2O and dynamic PyramidKV. Compare methods within the same protocol, model and budget.

## Reading scores and groups

`fri_global` is the archived field name for the manuscript's FRI: compute its NativeScore, FactRecall and unsupported-rate recovery components within each task, then average task-level FRI equally. `mean_sample_fri`, group FRI and coverage-bin FRI instead average per-prompt FRI. They are distinct aggregations. Higher FRI, NativeScore and FactRecall are better; lower UnsupportedRate and Rep4 are better. Output length and retained-attention coverage are descriptive quantities. The `_proxy` field names retain the original scorer labels.

Summarization healthy groups use Base per-prompt FRI > .98, and unhealthy groups use FRI ≤ .90. The two methods in the coverage diagnostic use identical members, sorted by fixed-weight coverage; `coverage_mean` is the shared horizontal coordinate and `own_coverage_mean` is the method's own coverage. Its `mean` is mean per-prompt FRI minus the same-input Base. The direct-contrast file contains RankKV minus fixed μ on those same members.

Transfer scores use each task's official metric on a 0–100 scale. Overall scores average tasks equally. Under the primary `absolute` grouping, U requires Full ≥ 50 and Full−Base ≥ 20; H requires Full ≥ 50 and Full−Base ≤ 5. Under the alternative `relative` grouping, for Full > 0, damage is max(0, 1−Base/Full), H uses damage < .02 and U uses damage ≥ .10. Middle, low-Full and zero-Full groups remain in overall accounting. Both grouping schemes are retained; overall scores repeated under the two schemes must not be counted twice.

`rank_gain` and `critical_gain` are within-group changes from Base. Their direct difference is recorded as `score_gap` or `rank_minus_critical`. `macro_mass` is a task-equal group weight, which can differ from a pooled sample share when task sizes differ. RULER has equal task sizes, so its group sample shares equal their task-equal weights. Confidence intervals use the paired resampling recorded for each analysis; the displayed intervals are pointwise. The aggregate CSVs support table reconstruction and numerical checks; raw predictions are needed to rerun bootstrap inference.

## Export integrity

All selected numeric cells retain their exact frozen string values. Only infrastructure source labels and a GPU inventory alias were sanitized: `RTX4090` denotes the recorded RTX 4090 device family, with counts preserved. Both favorable and unfavorable method outcomes remain. This directory contains no credentials, personal repository links, email records, internal correspondence, model weights or raw datasets.
