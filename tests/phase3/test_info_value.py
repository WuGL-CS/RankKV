import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rankkv.info_value import compute_info_value_scores


def test_info_value_shape_and_range():
    token_ids = [1, 2, 2, 3, 4]
    entropy_scores = np.array([0.1, 0.4, 0.5, 0.2, 0.3])
    v = compute_info_value_scores(token_ids, entropy_scores)
    assert v.shape == entropy_scores.shape
    assert np.all(np.isfinite(v))
    assert np.all(v >= 0)
    assert np.all(v <= 1)


def test_info_value_constant_inputs_no_nan():
    token_ids = [7, 7, 7]
    entropy_scores = np.array([0.5, 0.5, 0.5])
    v = compute_info_value_scores(token_ids, entropy_scores)
    assert np.all(np.isfinite(v))
    assert np.all(v == 0)
