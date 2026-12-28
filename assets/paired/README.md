# Paired summarization prompts

Use [300/](300/) for the paired controls in the [paper](https://arxiv.org/pdf/2612.41245#page=9).
All 12 model and compressor combinations use the same 300 prompts. Several
QMSum queries can refer to one meeting, so these prompts cover 249 distinct
source documents. The main summarization experiments use the larger task
sets in [subsets/](../subsets/).

| Prompts per setting | QMSum | GovReport | arXiv | Source documents |
| ---: | ---: | ---: | ---: | ---: |
| [150](150/) | 36 | 57 | 57 | 130 |
| [200](200/) | 48 | 76 | 76 | 170 |
| [250](250/) | 60 | 95 | 95 | 208 |
| **[300](300/)** | **70** | **115** | **115** | **249** |

Each file contains one sample ID per line. QMSum and GovReport use LongBench
IDs. For arXiv, the [dataset loader](../../data/longbench.py) derives IDs from
the document-level test and validation splits of `ccdv/arxiv-summarization`.
Within each task, the smaller lists are exact prefixes of the 300-prompt list.

## Select a task

From the repository root, use these arguments with
[`scripts/run_headroom.py`](../../scripts/run_headroom.py) for the QMSum portion
of the 300-prompt comparison.

```sh
--dataset qmsum --sample-ids-file assets/paired/300/qmsum.txt --n-samples 70
```

Run each task separately. Use the matching file (`qmsum.txt`, `gov_report.txt`
or `arxiv.txt`) and set `--n-samples` to its row count. The runner filters by
ID and retains dataset order, so lowering the count alone can select different
prompts. Pair outputs by task and sample ID. For the overall FRI, compute FRI
from aggregate components within each task, then average the three task scores
with equal weights.

## Verify the 12 lists

```sh
cd assets/paired
sha256sum --check SHA256SUMS
```
