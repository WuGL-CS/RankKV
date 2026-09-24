import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rankkv.buffer_eviction import RankKVCache


def _random_step(cache, token_id: int):
    current_size = len(cache.token_ids)
    step_size = current_size + 1
    a_row = np.random.dirichlet(np.ones(step_size)) if current_size > 0 else np.array([1.0])
    attn_to_cache = np.random.rand(step_size)
    attn_to_cache /= attn_to_cache.sum()
    cache.update(token_id, a_row, attn_to_cache)


def test_buffer_eviction_size():
    cache = RankKVCache(budget=50, n=0.1, sink_size=4, local_size=8)
    steps_until_first_eviction = cache.B_max + 1
    for i in range(steps_until_first_eviction):
        _random_step(cache, i)
    assert len(cache.token_ids) == cache.B


def test_protected_tokens_never_evicted():
    sink, local = 4, 8
    cache = RankKVCache(budget=50, n=0.1, sink_size=sink, local_size=local)
    t = 70
    for i in range(t):
        _random_step(cache, i)
    assert all(i in cache.token_ids for i in range(sink))
    assert all(i in cache.token_ids for i in range(t - local, t))
