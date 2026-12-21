<p align="center">
  <img src="assets/figures/rankkv.svg" width="100%" alt="RankKV swaps token 3 for token 4 while keeping four slots and 95.37% of the host attention score.">
</p>

<h1 align="center">Reversing the Matthew Split in KV Retention</h1>

<p align="center">
  <a href="paper/RankKV.pdf"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="docs/quickstart.md"><strong>Quickstart</strong></a> &nbsp;·&nbsp;
  <a href="docs/paired.md"><strong>Experiments</strong></a> &nbsp;·&nbsp;
  <a href="results/README.md"><strong>Results</strong></a>
</p>

**Why does the same KV budget leave some answers intact and damage others?** We call this uneven loss the *Matthew split*. RankKV revisits the tokens a compressor chooses to keep. It can recover a token with high information value while preserving a minimum share of the original attention score.

RankKV works with **H2O, PyramidKV, SnapKV and Ada-SnapKV**. It keeps the same number of cache entries and requires no training.

## Try one eviction

With Python 3.10+ and NumPy, you can reproduce the example above on CPU.

```bash
git clone https://github.com/WuGL-CS/RankKV.git
cd RankKV
python -m pip install -e .
python examples/quickstart.py
```

```text
Host keeps     [0, 1, 2, 3]
RankKV keeps   [0, 1, 2, 4]
Swaps          1
Coverage       95.37% (floor 95.00%)
```

In this [eight-token example](examples/quickstart.py), token 4 has lower attention and higher information value than token 3. Swapping them leaves 2.06 of the original 2.16 attention mass. The floor applies to this selection step. Output quality is measured separately.

## How RankKV selects tokens

1. **Start from the host.** Keep the protected prefix and recent window. For the remaining $B$ slots, the host proposes a set $S^*$ using attention scores $a_i$.
2. **Set the floor.** The Gini coefficient of the scores in $S^*$ selects a [coverage floor](assets/bins/keep_gini_quartile_bins_v2.json) of 1.00, 0.95, 0.90 or 0.85. More concentrated attention allows more room for swaps.
3. **Rerank.** The [selector](rankkv/algorithm.py) finds the largest tested weight $\mu$ that satisfies the floor. The [information score](rankkv/info_value.py) $v_i$ uses value-vector norms, blended with token rarity at the first layer.

$$
r_i = a_i + \mu v_i, \qquad
S = \operatorname{TopB}(r), \qquad
\sum_{i\in S} a_i \geq \delta \sum_{i\in S^*} a_i .
$$

The [generation runner](scripts/run_headroom.py) also checks for repeated four-grams. When repetition exceeds the length-dependent threshold, generation restarts with the base compressor.

## Where it helps

At **50% KV retention**, the average change is positive for each model. The largest gain is on Llama-3.1-8B with SnapKV on QMSum. Five of the 24 Qwen comparisons are negative, all with PyramidKV or Ada-SnapKV.

[![Figure 4. Mean changes in FRI across 12 cells per model are +0.031 for Llama-3.1-8B, +0.018 for Qwen2.5-14B and +0.014 for Qwen3-32B.](assets/figures/summary.svg)](assets/figures/summary.csv)

The **Full-Referenced Index (FRI)** combines task score, factual recall and source support relative to Full KV. Each cell compares RankKV with its own host on identical prompts. [Figure data](assets/figures/summary.csv) · [Scoring details](results/README.md#paired-comparisons) · [Render the figure](scripts/render_summary.py)

**The trade-off is visible at the prompt level.** With H2O, mean per-prompt FRI rose by 0.095 to 0.141 across the three models on prompts that lost at least 10% under compression. It fell by 0.022 to 0.036 on prompts that lost less than 2%. The paper reports the sample counts and component scores in Section 6.

### Paired controls and transfer

On a matched [300-prompt subset](assets/paired/README.md), RankKV scored higher than the base compressor in **9 of 12** model–host settings. It also led in 9 of 12 settings against a tuned fixed weight, 9 of 12 against the CriticalKV adaptation and 6 of 12 against pure value. These are task-averaged FRI point comparisons.

The transfer experiments use **official benchmark points**. Each range covers two models at 20% and 40% retention. Gains were consistent for native SnapKV and mixed for the two dynamic hosts.

| RankKV minus host | Native SnapKV | Dynamic H2O | Dynamic PyramidKV |
| :--- | ---: | ---: | ---: |
| [LongBench · 16 tasks](results/evidence/longbench_tasks.csv) | +2.81 to +4.45 | −1.82 to +0.17 | −2.01 to +0.12 |
| [RULER · 13 tasks at 16k](results/evidence/ruler_N100/tasks.csv) | +11.63 to +30.05 | −0.62 to +3.58 | −1.67 to +2.71 |

## Reproduce the results

Check the aggregate tables and Figure 4 offline with the Python standard library.

```bash
python3 reproduction/verify_results.py
python3 scripts/render_summary.py --check
```

| Goal | Start here | Requirements |
| :--- | :--- | :--- |
| Inspect a token swap | [CPU example](examples/quickstart.py) | NumPy |
| Compare four strategies on three prompts | [QMSum walkthrough](docs/quickstart.md#compare-four-strategies) | Model, data and CUDA |
| Prepare paired experiments and score local runs | [Job generator and settings](docs/paired.md) | Python for setup and scoring, GPU for inference |
| Check the published comparisons | [Results and metric definitions](results/README.md) | Python |
| Adapt LongBench or RULER evaluation | [Scorers and generation components](reproduction/README.md#benchmark-components) | Upstream data and model integration |
| Rebuild the paper | [Source archive and build instructions](paper/README.md) | TeX Live |

The repository includes sample IDs and aggregate measurements. Obtain datasets and weights under their upstream terms. Regenerating individual outputs and bootstrap intervals requires running the models.

## Citation and license

If you use RankKV in your research, please cite [*Reversing the Matthew Split in KV Retention*](paper/RankKV.pdf) and record the Git commit you evaluated.

The RankKV code is released under the [MIT License](LICENSE). The included [LongBench](reproduction/transfer/third_party/longbench/LICENSE), [RULER](reproduction/transfer/third_party/ruler_official/LICENSE) and [kvpress](reproduction/transfer/third_party/kvpress_official/LICENSE) components retain their upstream licenses.
