import math
from collections import Counter

import numpy as np

from .algorithm import rankkv_single_layer
from .info_value import compute_info_value_scores


class RankKVCache:
    def __init__(
        self,
        budget: int,
        n: float = 0.1,
        delta: float = 0.9,
        sink_size: int | None = None,
        local_size: int | None = None,
        mu_max_hint: float | None = None,
    ):
        if sink_size is None or local_size is None:
            raise ValueError("sink_size/local_size must be set explicitly")
        self.B = int(budget)
        self.B_max = math.floor(budget * (1 + n))
        self.B_eff = budget - sink_size - local_size
        if self.B_eff <= 0:
            raise ValueError(
                f"B_eff={self.B_eff} ≤ 0: budget({budget}) must > sink_size({sink_size}) + local_size({local_size})"
            )
        self.delta = float(delta)
        self.sink_size = int(sink_size)
        self.local_size = int(local_size)
        self.mu_max_hint = mu_max_hint
        self.token_ids: list[int] = []
        self.entropy_scores: list[float] = []
        self.token_counter: Counter = Counter()
        self.cumulative_attn: np.ndarray | None = None

    def update(self, new_token_id: int, new_attn_row: np.ndarray, new_attn_to_cache: np.ndarray):
        new_attn_row = np.asarray(new_attn_row, dtype=float)
        new_attn_to_cache = np.asarray(new_attn_to_cache, dtype=float)
        prev_size = len(self.token_ids)
        expected = prev_size + 1
        if len(new_attn_row) != expected or len(new_attn_to_cache) != expected:
            raise ValueError("attention rows must have length equal to previous cache size + 1")

        self.token_ids.append(int(new_token_id))

        p = np.clip(new_attn_row, 1e-10, 1.0)
        self.entropy_scores.append(float(-np.sum(p * np.log(p))))
        self.token_counter[int(new_token_id)] += 1

        if self.cumulative_attn is None:
            self.cumulative_attn = new_attn_to_cache.copy()
        else:
            self.cumulative_attn = np.append(self.cumulative_attn, 0.0)
            self.cumulative_attn += new_attn_to_cache

        if len(self.token_ids) > self.B_max:
            self._batch_evict()

    def _batch_evict(self):
        t = len(self.token_ids)
        ca = self.cumulative_attn
        a = (ca - ca.min()) / (ca.max() - ca.min() + 1e-10)

        protected = set(range(self.sink_size)) | set(range(max(0, t - self.local_size), t))
        middle = [idx for idx in range(t) if idx not in protected]
        if len(middle) < self.B_eff:
            raise ValueError("middle region smaller than B_eff; adjust sink/local sizes")

        mid_entropy = np.array([self.entropy_scores[idx] for idx in middle], dtype=float)
        mid_ids = [self.token_ids[idx] for idx in middle]
        v = compute_info_value_scores(mid_ids, mid_entropy)

        s_mid = rankkv_single_layer(
            a[middle],
            v,
            self.B_eff,
            delta=self.delta,
            mu_max_hint=self.mu_max_hint,
        )

        keep = sorted(protected | {middle[idx] for idx in s_mid})
        evicted = sorted(set(range(t)) - set(keep))

        for idx in evicted:
            token_id = self.token_ids[idx]
            self.token_counter[token_id] -= 1
            if self.token_counter[token_id] <= 0:
                del self.token_counter[token_id]

        self.token_ids = [self.token_ids[idx] for idx in keep]
        self.entropy_scores = [self.entropy_scores[idx] for idx in keep]
        self.cumulative_attn = self.cumulative_attn[keep]
