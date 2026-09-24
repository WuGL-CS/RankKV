import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_attention_data_schema():
    data = np.load(ROOT / "results" / "attention_data.npy", allow_pickle=True)
    assert len(data) >= 1
    sample = data[0]
    assert "a_i" in sample and "token_ids" in sample and "answers" in sample and "offsets" in sample
    assert "context_token_mask" in sample
    a = np.asarray(sample["a_i"], dtype=float)
    token_ids = np.asarray(sample["token_ids"])
    offsets = np.asarray(sample["offsets"])
    context_token_mask = np.asarray(sample["context_token_mask"])
    assert a.ndim == 1
    assert token_ids.ndim == 1
    assert offsets.ndim == 2
    assert offsets.shape[1] == 2
    assert context_token_mask.ndim == 1
    assert len(a) == len(token_ids) == len(offsets) == len(context_token_mask)
    assert context_token_mask.any()
    assert abs(float(a.sum()) - 1.0) < 1e-3
