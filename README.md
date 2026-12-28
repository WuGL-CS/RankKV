<h1 align="center">
  <a href="https://arxiv.org/abs/2612.41245"><img src="https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/figures/rankkv.png" width="100%" alt="RankKV — Reversing the Matthew Split in KV Retention"></a>
</h1>

<p align="center">
  <a href="https://arxiv.org/pdf/2612.41245"><img src="https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/badges/paper.png" width="126" height="28" alt="Paper · PDF"></a>
  <a href="docs/quickstart.md"><img src="https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/badges/quickstart.png" width="156" height="28" alt="Quickstart · CPU"></a>
  <a href="docs/paired.md"><img src="https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/badges/experiments.png" width="156" height="28" alt="Experiments · Paired"></a>
  <a href="results/README.md"><img src="https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/badges/results.png" width="126" height="28" alt="Results · CSV"></a>
</p>

<p align="center"><strong>Accepted at ICLR 2027</strong></p>

**RankKV reranks tokens at a fixed KV cache budget, without training.** It works with H2O, PyramidKV, SnapKV and Ada-SnapKV. When frequent words dominate attention, RankKV can recover a date or a number while preserving a minimum share of the original attention score.

[![Figure 2 from the paper. The top panel shows two token swaps. The lower panels show how RankKV searches for a feasible weight and sets the attention floor from the Gini coefficient.](https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/figures/method.png)](https://arxiv.org/pdf/2612.41245#page=5)

**[Figure 2](https://arxiv.org/pdf/2612.41245#page=5) · How RankKV works.** In panel (a), RankKV replaces two occurrences of “of” with **1987** and **12%**. Both selections use seven slots. The blue points in (b) meet the coverage floor set in (c).

## Try one eviction

Run a smaller example on CPU with Python 3.10+. The only dependency is NumPy.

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

In this [eight-token example](examples/quickstart.py), token 4 has lower attention and higher information value than token 3. The swap keeps 2.06 of the original 2.16 attention mass. The floor constrains this step. Output quality is measured separately.

<details>
<summary><strong>How does the selector decide which tokens to swap?</strong></summary>

1. **Start from the host.** Keep the protected prefix and recent window. For the remaining $B$ slots, the host proposes a set $S^*$ using attention scores $a_i$.
2. **Set the floor.** The Gini coefficient of the scores in $S^*$ selects a [coverage floor](assets/bins/keep_gini_quartile_bins_v2.json) of 1.00, 0.95, 0.90 or 0.85. More concentrated attention allows more room for swaps.
3. **Rerank.** The [selector](rankkv/algorithm.py) finds the largest tested weight $\mu$ that satisfies the floor. The [information score](rankkv/info_value.py) $v_i$ uses value-vector norms, blended with token rarity at the first layer.

<p align="center">
  <img src="https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/figures/selector_equation.png" width="520" alt="r_i equals a_i plus mu v_i; S equals TopB of r; the attention score of S is at least delta times the host score of S star.">
</p>

The [generation runner](scripts/run_headroom.py) also checks for repeated four-grams. When repetition exceeds the length-dependent threshold, generation restarts with the base compressor.

</details>

## Where it helps

At **50% KV retention**, the average change is positive for each model. The largest gain is on Llama-3.1-8B with SnapKV on QMSum. Five of the 24 Qwen comparisons are negative, all with PyramidKV or Ada-SnapKV.

[![Figure 4. Mean changes in FRI across 12 cells per model are +0.031 for Llama-3.1-8B, +0.018 for Qwen2.5-14B and +0.014 for Qwen3-32B.](https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/assets/figures/summary.png)](assets/figures/summary.csv)

The **Full-Referenced Index (FRI)** combines task score, factual recall and source support relative to Full KV. Each cell compares RankKV with its host on the same prompts. [Figure data](assets/figures/summary.csv) · [Scoring details](results/README.md#paired-comparisons) · [Render the figure](scripts/render_summary.py)

**The Matthew split.** At the same budget, some prompts lose very little fidelity while others degrade sharply. With H2O, RankKV helped the most on severely affected prompts. Prompts that H2O already handled well saw a smaller drop on average.

| Initial FRI loss with H2O | Llama-3.1-8B | Qwen2.5-14B | Qwen3-32B |
| :--- | ---: | ---: | ---: |
| At least 10% | +0.110 | +0.095 | +0.141 |
| Less than 2% | −0.036 | −0.022 | −0.034 |

These are mean **per-prompt** changes in FRI, pooled across tasks within each model. [Section 6](https://arxiv.org/pdf/2612.41245#page=7) gives the group sizes and component scores.

### Paired controls and transfer

On a matched [300-prompt subset](assets/paired/README.md), RankKV had higher task-averaged FRI than the host in **9 of 12** model–host settings. The [paired comparisons](results/README.md#paired-comparisons) also cover fixed weights, CriticalKV, pure value and random eviction.

The transfer experiments use **official benchmark points**. Each range covers two models at 20% and 40% retention. Gains were consistent for SnapKV and mixed for the two dynamic hosts.

| RankKV minus host | SnapKV | Dynamic H2O | Dynamic PyramidKV |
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
| Read or rebuild the paper | [PDF](https://arxiv.org/pdf/2612.41245) · [PDF mirror](https://cdn.jsdelivr.net/gh/WuGL-CS/RankKV@63c353de421bae92526ce0d60cc40b8a91a5eab1/paper/RankKV.pdf) · [LaTeX source](paper/README.md) | TeX Live to rebuild |

The repository includes sample IDs and aggregate measurements. Obtain datasets and weights under their upstream terms. Regenerating individual outputs and bootstrap intervals requires running the models.

## Citation and license

If you use RankKV in your research, please cite [*Reversing the Matthew Split in KV Retention*](https://arxiv.org/abs/2612.41245) by Guoli Wu and Zeyi Wen. Include the Git commit you evaluated.

The RankKV code is released under the [MIT License](LICENSE). The included [LongBench](reproduction/transfer/third_party/longbench/LICENSE), [RULER](reproduction/transfer/third_party/ruler_official/LICENSE) and [kvpress](reproduction/transfer/third_party/kvpress_official/LICENSE) components retain their upstream licenses.
