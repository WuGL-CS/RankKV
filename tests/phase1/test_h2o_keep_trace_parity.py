"""H2O keep-trace parity: official port vs in-repo H2OPolicy (restricted regime).

Locked official source:
  https://github.com/FMInference/H2O @ ac75c2a8a9e76832b2a4139b9363373b56336bfb
  h2o_hf/utils_real_drop/modify_llama.py :: H2OKVCache_LayerWise

Production protocol uses sink_size=4 + shared per-layer mask + deferred chunked
prefill eviction. Exact keep-set parity at that config is **not** claimed here;
see ``expansion_h2o_parity_gate.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.h2o import H2OPolicy
from baselines.h2o_official_port import (
    OFFICIAL_H2O_COMMIT,
    official_h2o_keep_set_1d,
)
from eval.dynamic_policies import RankKVPolicy
from eval.real_dynamic import _policy_factory


def _keep_set(mask: np.ndarray) -> set[int]:
    return {int(i) for i in np.flatnonzero(mask)}


def test_official_commit_lock_recorded():
    assert OFFICIAL_H2O_COMMIT == "ac75c2a8a9e76832b2a4139b9363373b56336bfb"


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 99])
def test_kernel_parity_sink0_single_head(seed: int):
    """Restricted regime: sink=0, H=1, single-shot → keep sets must match."""
    rng = np.random.default_rng(seed)
    t, local, b = 64, 16, 32
    hh = b - local
    scores = rng.random(t)
    # Unique scores avoid topk/argpartition tie ambiguity.
    scores = scores + np.linspace(0.0, 1e-3, t)

    official = official_h2o_keep_set_1d(scores, hh_size=hh, recent_size=local)
    ours = H2OPolicy(budget=b, sink_size=0, local_size=local, n_buffer=0.0)
    keep = ours.initialize(scores)
    assert keep.sum() == b
    assert _keep_set(keep) == official


def test_kernel_parity_sink4_documents_mismatch():
    """Protocol sink=4 is a registered adaptation: keep sets must diverge."""
    rng = np.random.default_rng(123)
    t, local, b, sink = 64, 16, 32, 4
    hh = b - local  # official has no sink; naive mapping
    scores = rng.random(t) + np.linspace(0.0, 1e-3, t)
    official = official_h2o_keep_set_1d(scores, hh_size=hh, recent_size=local)
    ours = H2OPolicy(budget=b, sink_size=sink, local_size=local, n_buffer=0.0)
    keep = ours.initialize(scores)
    # Sink tokens always kept by ours; official may drop them.
    assert all(keep[i] for i in range(sink))
    assert _keep_set(keep) != official


def test_matched_scheduler_triggers_at_b_high():
    policy = _policy_factory(
        strategy="h2o_matched_dynamic_per_layer",
        budget=4,
        sink_size=1,
        local_size=1,
        overflow_ratio=0.25,
        delta=0.9,
        seed=42,
    )
    assert isinstance(policy, H2OPolicy)
    assert policy.B == 4
    assert policy.B_max == 5
    keep = policy.initialize(np.ones(4, dtype=float))
    assert keep.sum() == 4
    keep = policy.step(np.ones(5, dtype=float))
    assert keep.sum() == 5
    keep = policy.step(np.ones(6, dtype=float))
    assert keep.sum() == 4


def test_matched_h2o_equals_rankkv_delta_one():
    """Causal matched control: same scheduler + δ=1.0 RankKV ⇒ identical keep."""
    rng = np.random.default_rng(11)
    t, b, sink, local = 48, 20, 4, 8
    scores = rng.random(t) + np.linspace(0.0, 1e-3, t)
    v = rng.random(t)
    h2o = H2OPolicy(budget=b, sink_size=sink, local_size=local, n_buffer=0.10)
    rk = RankKVPolicy(
        budget=b, sink_size=sink, local_size=local, n_buffer=0.10, delta=1.0
    )
    keep_h = h2o.initialize(scores)
    keep_r = rk.initialize(scores, v_override=v)
    assert np.array_equal(keep_h, keep_r)
    assert h2o.B_max == rk.B_max == int(b * 1.10)


def test_upstream_h2o_still_n_buffer_zero():
    pol = _policy_factory(
        strategy="h2o_dynamic_per_layer",
        budget=8,
        sink_size=1,
        local_size=2,
        overflow_ratio=0.10,
        delta=0.9,
        seed=0,
    )
    assert pol.B_max == 8
