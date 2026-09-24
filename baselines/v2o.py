"""V2O baseline: Value-Heavy Oracle (pure v-greedy dynamic KV eviction).

Dual pole to H2O (attention heavy-hitter): keep top-B tokens in the middle
region by RankKV-compatible value signal only. Same sink/local protection and
``n_buffer=0`` eviction trigger as H2O.
"""

from __future__ import annotations

import numpy as np

from eval.dynamic_policies import RankKVPolicy


class V2OPolicy(RankKVPolicy):
    """Greedy v-only eviction; reuses RankKV value_scores lifecycle."""

    name = "v2o"

    def __init__(self, budget: int, sink_size: int, local_size: int, n_buffer: float = 0.0):
        super().__init__(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            delta=0.9,
            n_buffer=n_buffer,
        )

    def _select_keep(self, scores: np.ndarray, t: int) -> np.ndarray:
        if self.value_scores is None:
            raise RuntimeError("V2O requires value_scores before eviction")
        attn = np.asarray(scores, dtype=float)
        v = np.asarray(self.value_scores, dtype=float)
        if v.shape[0] < t:
            v = np.append(v, np.zeros(t - v.shape[0], dtype=float))
        v = v[:t]
        protected = self._protected_indices(t)
        middle = [i for i in range(t) if i not in protected]
        keep = np.zeros(t, dtype=bool)
        for idx in protected:
            keep[idx] = True
        b_eff = max(0, self.B - len(protected))
        if b_eff <= 0 or not middle:
            return keep
        if len(middle) <= b_eff:
            for idx in middle:
                keep[idx] = True
            return keep
        mid_scores = v[middle]
        top_local = np.argpartition(mid_scores, -b_eff)[-b_eff:]
        self._record_middle_ndcg(attn, middle, top_local, b_eff, branch="v2o_greedy")
        for j in top_local:
            keep[middle[int(j)]] = True
        return keep
