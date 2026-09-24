import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_gini_monotone():
    rows = []
    with (ROOT / "results" / "gini_results.csv").open(newline="", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        rows.extend(reader)
    ratio_20 = [float(row["ratio_20"]) for row in rows]
    ratio_50 = [float(row["ratio_50"]) for row in rows]
    ratio_80 = [float(row["ratio_80"]) for row in rows]
    assert sum(ratio_20) / len(ratio_20) < sum(ratio_50) / len(ratio_50)
    assert sum(ratio_50) / len(ratio_50) < sum(ratio_80) / len(ratio_80)
