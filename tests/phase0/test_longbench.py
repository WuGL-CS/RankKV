import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.longbench import get_context_text, load_longbench_samples


def test_longbench_sample_schema():
    sample = load_longbench_samples(n=1)[0]
    keys = set(sample.keys())
    assert "input" in keys or "context" in keys
    assert "answers" in keys or "answer" in keys
    assert len(get_context_text(sample)) > 0
