"""SnapKV true-dynamic policy (KVCache-Factory SnapKVCluster-faithful scoring).

Fair protocol (expansion_protocol_card_v2.md §3.3):
- Same base capacity C, sink, local as H2O/RankKV arms.
- Distinctive op: avg/max pool (kernel=5) on middle-region attention scores
  before top-k — mirrors official SnapKVCluster pooling on observation scores.
- Uniform layer budget (unlike PyramidKV).
"""

from __future__ import annotations

import numpy as np

from baselines.h2o import H2OPolicy

OFFICIAL_SNAPKV_KERNEL = 5
OFFICIAL_SNAPKV_POOLING = "avgpool"


def _pool1d(x: np.ndarray, kernel_size: int, pooling: str) -> np.ndarray:
    """Reflect-pad + 1D pool (numpy), matching F.avg/max_pool1d padding=k//2."""
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.size == 0:
        return arr
    k = max(1, int(kernel_size))
    if k == 1 or arr.size == 1:
        return arr.copy()
    pad = k // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    # sliding window
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    if pooling == "maxpool":
        out = windows.max(axis=-1)
    else:
        out = windows.mean(axis=-1)
    # sliding_window_view length = len(padded)-k+1 = len(arr)+2pad-k+1
    # with pad=k//2 → ≈ len(arr) for odd k
    if out.size > arr.size:
        out = out[: arr.size]
    elif out.size < arr.size:
        out = np.pad(out, (0, arr.size - out.size), mode="edge")
    return out


class SnapKVPolicy(H2OPolicy):
    """H2O-family eviction with SnapKV-style pooled middle scores."""

    name = "snapkv"

    def __init__(
        self,
        budget: int,
        sink_size: int,
        local_size: int,
        *,
        n_buffer: float = 0.0,
        kernel_size: int = OFFICIAL_SNAPKV_KERNEL,
        pooling: str = OFFICIAL_SNAPKV_POOLING,
    ):
        super().__init__(
            budget=budget,
            sink_size=sink_size,
            local_size=local_size,
            n_buffer=n_buffer,
        )
        if pooling not in {"avgpool", "maxpool"}:
            raise ValueError(f"unsupported SnapKV pooling={pooling!r}")
        self.kernel_size = int(kernel_size)
        self.pooling = str(pooling)

    def _select_keep(self, scores: np.ndarray, t: int) -> np.ndarray:
        protected = self._protected_indices(t)
        middle = [i for i in range(t) if i not in protected]
        keep = np.zeros(t, dtype=bool)
        for idx in protected:
            keep[idx] = True
        b_eff = max(0, self.B - len(protected))
        if b_eff <= 0 or not middle:
            self._record_middle_ndcg(scores, middle, np.asarray([], dtype=int), b_eff, branch="snapkv_protected_only")
            if self.last_select_stats is not None:
                self.last_select_stats.update(
                    {
                        "snapkv_kernel": self.kernel_size,
                        "snapkv_pooling": self.pooling,
                    }
                )
            return keep
        if len(middle) <= b_eff:
            for idx in middle:
                keep[idx] = True
            chosen = np.arange(len(middle), dtype=int)
            self._record_middle_ndcg(scores, middle, chosen, b_eff, branch="snapkv_keep_all_middle")
            if self.last_select_stats is not None:
                self.last_select_stats.update(
                    {
                        "snapkv_kernel": self.kernel_size,
                        "snapkv_pooling": self.pooling,
                    }
                )
            return keep

        mid_scores = np.asarray(scores, dtype=float)[middle]
        pooled = _pool1d(mid_scores, self.kernel_size, self.pooling)
        # top-k by pooled score
        order = np.argsort(-pooled)[:b_eff]
        for j in order:
            keep[middle[int(j)]] = True
        self._record_middle_ndcg(scores, middle, order.astype(int), b_eff, branch="snapkv_pooled_topk")
        if self.last_select_stats is not None:
            self.last_select_stats.update(
                {
                    "snapkv_kernel": self.kernel_size,
                    "snapkv_pooling": self.pooling,
                    "snapkv_middle": len(middle),
                    "snapkv_b_eff": int(b_eff),
                }
            )
        return keep


def load_snapkv_baseline():
    return SnapKVPolicy
