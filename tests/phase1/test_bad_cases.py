import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_bad_cases_count():
    with (ROOT / "results" / "bad_cases.jsonl").open(encoding="utf-8") as fp:
        cases = [json.loads(line) for line in fp if line.strip()]
    assert len(cases) >= 10
    assert all("evicted_entities" in case for case in cases)
