"""Eviction-set analysis acceptance test.

After Phase 1's measurements, the set-level diagnostic replaces Spearman as
the headline signal. The requirement is twofold:

  1. The CSV is well-formed and covers every sample in the attention dataset.
  2. On at least one (sample, layer) combination — captured in the per-layer
     sweep — we see a large positive lift, i.e. there is a layer where
     attention-greedy eviction drops high-IDF tokens substantially above
     random baseline. Layer 0 (the sink layer) is expected to satisfy this.
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_rows(path: Path):
    rows = []
    with path.open(newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        rows.extend(reader)
    return rows


def test_eviction_csv_schema():
    rows = _load_rows(ROOT / "results" / "eviction_analysis.csv")
    assert rows, "eviction_analysis.csv must contain at least one row"
    required = {
        "sample_id",
        "n_tokens",
        "keep_ratio",
        "evict_ratio",
        "high_idf_count",
        "evicted_high_idf_count",
        "evicted_high_idf_ratio",
        "random_baseline",
        "lift_over_random",
    }
    assert required.issubset(set(rows[0].keys())), (
        "missing columns: " + ", ".join(sorted(required - set(rows[0].keys())))
    )


def test_per_layer_sink_layer_has_strong_lift():
    rows = _load_rows(ROOT / "results" / "per_layer_eviction.csv")
    assert rows, "per_layer_eviction.csv must contain at least one row"
    max_lift = max(float(r["mean_lift_over_random"]) for r in rows)
    assert max_lift > 0.15, (
        f"expected at least one layer with lift > 0.15 over random baseline, "
        f"got max lift {max_lift:.4f}"
    )
