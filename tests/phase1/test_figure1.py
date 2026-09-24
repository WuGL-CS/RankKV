import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_figure1_exists():
    figure_path = ROOT / "results" / "figures" / "figure1_scatter.pdf"
    assert figure_path.exists()
    assert figure_path.stat().st_size > 0
