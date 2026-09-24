import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.attention_hook import aggregate_attention


def test_aggregation_shape_and_sum():
    t = 50
    fake_attns = {i: torch.softmax(torch.randn(8, t, t), dim=-1) for i in range(32)}
    a = aggregate_attention(fake_attns, num_tokens=t)
    assert a.shape == (t,)
    assert abs(float(a.sum()) - 1.0) < 1e-4
    assert np.all(a >= 0)


def test_sink_token_dominates():
    t = 50
    base = torch.full((8, t, t), 1e-3)
    base[:, :, 0] = 10.0
    fake_attns = {i: torch.softmax(base, dim=-1) for i in range(32)}
    a = aggregate_attention(fake_attns, num_tokens=t)
    assert a[0] > a.mean() * 2.0
